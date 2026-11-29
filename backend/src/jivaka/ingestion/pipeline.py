import logging
import threading
import uuid
import time
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from falkordb import Graph

from jivaka.config import Settings, get_settings
from jivaka.db.graph_reader import (
    LEGACY_UPLOADER,
    document_signatures,
    find_documents_by_content_hash,
    find_documents_by_hash,
    get_document_graph,
)
from jivaka.db.schema import ensure_schema
from jivaka.deid import Deidentifier, build_deidentifier
from jivaka.ingestion.chunking.selector import get_chunker
from jivaka.ingestion.embedder import Embedder, OllamaEmbedder
from jivaka.ingestion.extraction.base import EntityExtractor
from jivaka.ingestion.extraction.llm_client import OpenRouterClient, build_extraction_client
from jivaka.ingestion.extraction.llm_extractor import LLMEntityExtractor
from jivaka.ingestion.fingerprint import NEAR_DUPLICATE_THRESHOLD, Fingerprint, fingerprint, similarity
from jivaka.ingestion.graph_writer import GraphWriter
from jivaka.ingestion.intake import LoadedDocument, load_document
from jivaka.ingestion.linking.base import DefinitionSource
from jivaka.ingestion.linking.selector import get_definition_source
from jivaka.ingestion.models import (
    Chunk,
    ChunkExtraction,
    Definition,
    Document,
    DocType,
    Entity,
    EntityRelation,
    IngestionResult,
    is_patient_doc,
)
from jivaka.ingestion.ocr.detector import needs_ocr
from jivaka.ingestion.ocr.easyocr_backend import ocr_image
from jivaka.ingestion.summarizer import DocumentSummarizer, LLMDocumentSummarizer
from jivaka.ingestion.text_utils import display_filename, normalize_term

logger = logging.getLogger(__name__)

MAX_SUMMARY_KEY_TERMS = 20
MAX_SUMMARY_EXCERPT_CHARS = 3500

# Chunk embeddings come from the local Ollama even when extraction runs on
# OpenRouter, so they get their own small limit rather than OpenRouter's.
_embed_slots = threading.BoundedSemaphore(2)

ChunkEventCallback = Callable[[str, int, int], None]


# Serializes ingests of identical content within this process, so two
# concurrent uploads of the same file can't both pass the duplicate check (or
# one delete the other's in-progress document as a leftover).
_hash_locks: defaultdict[str, threading.Lock] = defaultdict(threading.Lock)


# Caps LLM extractions running at once across every ingest in this process
# (FastAPI runs each upload's ingest in its own thread), so several uploads
# share the Ollama host instead of each adding INGEST_MAX_CONCURRENCY calls.
# Each provider has its own slots, so an OpenRouter ingest doesn't hold up a
# patient record extracting on Ollama.
_llm_slots: dict[tuple[str, int], threading.BoundedSemaphore] = {}
_llm_slots_lock = threading.Lock()


def _llm_semaphore(provider: str, size: int) -> threading.BoundedSemaphore:
    with _llm_slots_lock:
        key = (provider, size)
        if key not in _llm_slots:
            _llm_slots[key] = threading.BoundedSemaphore(size)
        return _llm_slots[key]


class IngestionCancelled(Exception):
    """Raised from an on_progress/on_document callback to stop an ingest.
    The pipeline deletes the partly written document before re-raising."""


class NearDuplicateFound(Exception):
    """The text is very similar to documents already ingested (another scan
    or edition of the same book, say). Nothing was written. Ingest again
    with allow_near_duplicate=True to go ahead anyway."""

    def __init__(self, matches: list[dict]):
        super().__init__(f"Very similar to {len(matches)} document(s) already ingested")
        self.matches = matches


def ingest_document(
    path: Path,
    doc_type: DocType,
    graph: Graph,
    extractor: Optional[EntityExtractor] = None,
    definition_source: Optional[DefinitionSource] = None,
    on_progress: Optional[Callable[[int, int], None]] = None,
    deidentifier: Optional[Deidentifier] = None,
    on_document: Optional[Callable[[str], None]] = None,
    uploaded_by: tuple[str, str] = ("", ""),
    allow_near_duplicate: bool = False,
    on_chunk_event: Optional[ChunkEventCallback] = None,
    on_stage: Optional[Callable[[str], None]] = None,
    embedder: Optional[Embedder] = None,
    summarizer: Optional[DocumentSummarizer] = None,
) -> IngestionResult:
    """Orchestrates intake -> OCR fallback -> chunking -> embedding + entity
    extraction -> definition linking -> graph write -> summary for a single
    document.

    on_document(doc_id) is called once the Document node is written, and
    on_progress(done, total) after each chunk (with done=0 once chunking is
    finished). Either may raise IngestionCancelled to stop the run; they run
    between chunks, so they can also block to pause it.

    on_chunk_event(event, index, total) reports per-chunk progress for the
    page's checklist: "chunk_count", then "resumed" for chunks reused from an
    interrupted run, and "embedding" / "extracting" / "writing" / "done" per
    chunk (index is the chunk's 0-based order). It may be called from worker
    threads. on_stage(label) names document-level steps ("summarizing")
    and may raise IngestionCancelled too.

    uploaded_by is the uploader's (email, name), stored on the document.
    Text identical to an already ingested document (whatever its filename)
    returns that document as a duplicate. Text that is merely very similar
    raises NearDuplicateFound unless allow_near_duplicate is set."""
    start = time.monotonic()
    settings = get_settings()
    provider, max_concurrency = "ollama", settings.ingest_max_concurrency
    if extractor is None:
        client = build_extraction_client(doc_type)
        if isinstance(client, OpenRouterClient):
            provider, max_concurrency = "openrouter", settings.openrouter_max_concurrency
        extractor = LLMEntityExtractor(client=client)
        logger.info("Extracting %s with %s (%s at once)", path.name, provider, max_concurrency)
    definition_source = definition_source or get_definition_source(settings.definition_source)
    if embedder is None and settings.ingest_embed_chunks:
        embedder = OllamaEmbedder()
    if summarizer is None and settings.ingest_summaries:
        summarizer = LLMDocumentSummarizer()

    ensure_schema(graph)
    writer = GraphWriter(graph)

    loaded = load_document(path)

    with _hash_locks[loaded.source_hash]:
        existing, interrupted = _find_existing(graph, writer, loaded.source_hash, doc_type)
        if existing is not None:
            return _result_from_existing(graph, existing, elapsed=time.monotonic() - start)
        return _ingest_loaded(
            graph,
            loaded,
            doc_type,
            writer,
            extractor,
            definition_source,
            settings,
            on_progress,
            start,
            deidentifier,
            on_document,
            resume_from=interrupted,
            llm=(provider, max_concurrency),
            uploaded_by=uploaded_by,
            allow_near_duplicate=allow_near_duplicate,
            on_chunk_event=on_chunk_event,
            on_stage=on_stage,
            embedder=embedder,
            summarizer=summarizer,
        )


def _find_existing(
    graph: Graph, writer: GraphWriter, source_hash: str, doc_type: DocType
) -> tuple[Optional[dict], Optional[dict]]:
    """Returns (completed, interrupted) documents for this content.

    `completed` is an already fully ingested document, if any. Otherwise
    `interrupted` is the most recent document left incomplete by a failed or
    killed earlier run, which the new run resumes. Any other incomplete
    copies are deleted so they don't sit next to the resumed one."""
    completed = None
    incomplete: list[dict] = []
    for props in find_documents_by_hash(graph, source_hash, doc_type):
        if props.get("ingestion_complete") is False:
            incomplete.append(props)
        elif completed is None:
            # Documents from before the completion flag existed have no
            # ingestion_complete property; treat them as complete.
            completed = props

    if completed is not None:
        for props in incomplete:
            writer.delete_document(props["id"])
        return completed, None

    interrupted = incomplete[-1] if incomplete else None  # ordered by ingested_at
    for props in incomplete[:-1]:
        writer.delete_document(props["id"])
    return None, interrupted


def _finished_chunks(graph: Graph, doc_id: str) -> tuple[dict[int, dict], list[dict]]:
    """Returns (finished chunks by order, all existing chunks) of a document
    from an interrupted run. A chunk is finished once its extraction was
    fully written. Chunks written before that was recorded carry no flag;
    for those, every chunk but the last one was finished, since chunks are
    processed one after another."""
    rows = graph.query(
        "MATCH (:Document {id: $doc_id})-[:HAS_CHUNK]->(c:Chunk) "
        "RETURN c.id, c.order, c.text, c.extracted ORDER BY c.order",
        params={"doc_id": doc_id},
    ).result_set
    chunks = [{"id": r[0], "order": r[1], "text": r[2], "extracted": r[3]} for r in rows]
    if any(c["extracted"] is not None for c in chunks):
        finished = [c for c in chunks if c["extracted"]]
    else:
        last_order = max((c["order"] for c in chunks), default=-1)
        finished = [c for c in chunks if c["order"] < last_order]
    return {c["order"]: c for c in finished}, chunks


def _chunk_stats(graph: Graph, doc_id: str) -> dict[str, tuple[int, int, int]]:
    """(entities, relations, entities with a definition) per chunk id, for
    counting the chunks a resumed run skips."""
    stats: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    queries = (
        "MATCH (c:Chunk {doc_id: $doc_id})-[:MENTIONS]->(e:Entity) RETURN c.id, count(e)",
        "MATCH (c:Chunk {doc_id: $doc_id})-[:MENTIONS]->(:Entity)-[r:RELATED_TO]->(:Entity) RETURN c.id, count(r)",
        "MATCH (c:Chunk {doc_id: $doc_id})-[:MENTIONS]->(e:Entity)-[:DEFINED_AS]->(:Definition) "
        "RETURN c.id, count(DISTINCT e)",
    )
    for index, cypher in enumerate(queries):
        for chunk_id, count in graph.query(cypher, params={"doc_id": doc_id}).result_set:
            stats[chunk_id][index] = count
    return {chunk_id: tuple(values) for chunk_id, values in stats.items()}


def _result_from_existing(graph: Graph, props: dict, elapsed: float, reason: str = "") -> IngestionResult:
    document = Document(
        id=props["id"],
        filename=props["filename"],
        doc_type=props["doc_type"],
        source_hash=props["source_hash"],
        ocr_used=props.get("ocr_used", False),
        ingested_at=datetime.fromisoformat(props["ingested_at"]),
        ingested_by=props.get("ingested_by") or LEGACY_UPLOADER,
        ingested_by_name=props.get("ingested_by_name") or ("Admin" if not props.get("ingested_by") else ""),
        content_hash=props.get("content_hash") or "",
    )
    if "chunk_count" in props:
        stats = {
            "chunk_count": props["chunk_count"],
            "entity_count": props["entity_count"],
            "relation_count": props["relation_count"],
            "definitions_matched": props["definitions_matched"],
            "definitions_missing": props["definitions_missing"],
            "ocr_pages_used": props["ocr_pages_used"],
        }
    else:
        # Older documents don't carry stored stats, so count from the graph.
        dump = get_document_graph(graph, props["id"]) or {"chunks": [], "relations": []}
        entities = [e for chunk in dump["chunks"] for e in chunk["entities"]]
        matched = sum(1 for e in entities if e["definition"] is not None)
        stats = {
            "chunk_count": len(dump["chunks"]),
            "entity_count": len(entities),
            "relation_count": len(dump["relations"]),
            "definitions_matched": matched,
            "definitions_missing": len(entities) - matched,
            "ocr_pages_used": 0,
        }
    return IngestionResult(
        document=document, elapsed_seconds=elapsed, duplicate=True, duplicate_reason=reason, **stats
    )


def _check_content_duplicates(
    graph: Graph, fp: Fingerprint, doc_type: DocType, resume_from: Optional[dict], allow_near_duplicate: bool
) -> Optional[dict]:
    """Returns an already ingested document of this type with the same text,
    if any. Raises NearDuplicateFound for very similar ones (unless
    allowed). Like the file check, a textbook never blocks a patient record
    with the same text or the other way round."""
    own_id = resume_from["id"] if resume_from else None
    for props in find_documents_by_content_hash(graph, fp.content_hash, doc_type):
        if props["id"] != own_id:
            return props
    if allow_near_duplicate or not fp.signature:
        return None
    matches = []
    for props, signature in document_signatures(graph, doc_type):
        if props["id"] == own_id:
            continue
        score = similarity(fp.signature, signature)
        if score >= NEAR_DUPLICATE_THRESHOLD:
            matches.append(
                {
                    "id": props["id"],
                    "filename": props.get("filename", ""),
                    "doc_type": props.get("doc_type", ""),
                    "ingested_by": props.get("ingested_by", ""),
                    "ingested_by_name": props.get("ingested_by_name", ""),
                    "ingested_at": props.get("ingested_at", ""),
                    "similarity": round(score, 3),
                }
            )
    if matches:
        raise NearDuplicateFound(sorted(matches, key=lambda m: -m["similarity"]))
    return None


def _ingest_loaded(
    graph: Graph,
    loaded: LoadedDocument,
    doc_type: DocType,
    writer: GraphWriter,
    extractor: EntityExtractor,
    definition_source: DefinitionSource,
    settings: Settings,
    on_progress: Optional[Callable[[int, int], None]],
    start: float,
    deidentifier: Optional[Deidentifier],
    on_document: Optional[Callable[[str], None]] = None,
    resume_from: Optional[dict] = None,
    llm: Optional[tuple[str, int]] = None,
    uploaded_by: tuple[str, str] = ("", ""),
    allow_near_duplicate: bool = False,
    on_chunk_event: Optional[ChunkEventCallback] = None,
    on_stage: Optional[Callable[[str], None]] = None,
    embedder: Optional[Embedder] = None,
    summarizer: Optional[DocumentSummarizer] = None,
) -> IngestionResult:
    llm = llm or ("ollama", settings.ingest_max_concurrency)

    def chunk_event(event: str, index: int = 0, total: int = 0) -> None:
        if on_chunk_event:
            on_chunk_event(event, index, total)

    full_text, ocr_pages_used = extract_text(loaded, settings)

    # Fingerprinted before de-identification, so the same record uploaded
    # twice matches even if the de-identifier's output changes.
    fp = fingerprint(full_text)
    if full_text.strip():
        same_text = _check_content_duplicates(graph, fp, doc_type, resume_from, allow_near_duplicate)
        if same_text is not None:
            return _result_from_existing(
                graph, same_text, elapsed=time.monotonic() - start, reason="same_content"
            )

    # Patient records are de-identified before chunking, so the graph (chunk
    # text, extracted entities) never holds names, IDs or other identifiers.
    is_patient_record = is_patient_doc(doc_type)
    if is_patient_record:
        deidentifier = deidentifier or build_deidentifier(
            settings.deid_use_ner, settings.deid_extra_id_patterns
        )
        full_text = deidentifier.deidentify(full_text)

    document = Document(
        filename=loaded.filename,
        doc_type=doc_type,
        source_hash=loaded.source_hash,
        ocr_used=ocr_pages_used > 0,
        ingested_by=uploaded_by[0],
        ingested_by_name=uploaded_by[1],
        content_hash=fp.content_hash,
    )
    if resume_from is not None:
        # Continue the interrupted run's document rather than starting over.
        document.id = resume_from["id"]
        document.ingested_at = datetime.fromisoformat(resume_from["ingested_at"])
        if resume_from.get("ingested_by"):
            document.ingested_by = resume_from["ingested_by"]
            document.ingested_by_name = resume_from.get("ingested_by_name", "")
    writer.write_document(document)
    writer.set_fingerprint(document.id, fp.content_hash, fp.signature)
    try:
        if on_document:
            on_document(document.id)
        if is_patient_record:
            writer.assign_pseudonym(document.id)

        chunker = get_chunker(doc_type, _chunk_size(settings, doc_type))
        chunks = chunker.chunk(document.id, full_text)
        for chunk in chunks:
            chunk.deidentified = is_patient_record
        chunk_event("chunk_count", 0, len(chunks))
        if on_progress:
            on_progress(0, len(chunks))

        entity_count = 0
        relation_count = 0
        definitions_matched = 0
        definitions_missing = 0
        resumed_chunks = 0

        finished: dict[int, dict] = {}
        existing_chunks: list[dict] = []
        stats: dict[str, tuple[int, int, int]] = {}
        if resume_from is not None:
            finished, existing_chunks = _finished_chunks(graph, document.id)
            stats = _chunk_stats(graph, document.id)
            # Drop chunks that won't be reused: unfinished ones, and any that
            # no longer match (e.g. the chunking settings changed).
            for old in existing_chunks:
                done = finished.get(old["order"])
                still_matches = (
                    done is not None and old["order"] < len(chunks) and chunks[old["order"]].text == old["text"]
                )
                if not still_matches:
                    finished.pop(old["order"], None)
                    writer.delete_chunk(old["id"])

        todo: list[Chunk] = []
        for chunk in chunks:
            done = finished.get(chunk.order)
            if done is None:
                todo.append(chunk)
                continue
            e_count, r_count, d_matched = stats.get(done["id"], (0, 0, 0))
            entity_count += e_count
            relation_count += r_count
            definitions_matched += d_matched
            definitions_missing += e_count - d_matched
            resumed_chunks += 1
            chunk_event("resumed", chunk.order)
        if on_progress and resumed_chunks:
            on_progress(resumed_chunks, len(chunks))

        failed_chunks = 0
        reused_extractions = 0
        chunks_embedded = 0
        key_terms: list[str] = []
        seen_terms: set[str] = set()
        progress = resumed_chunks
        extracted = _extract_concurrently(
            todo, extractor, definition_source, *llm, embedder=embedder, on_chunk_event=on_chunk_event
        )
        with closing(extracted):  # stops the workers right away if this loop raises
            for chunk, extraction, definitions, reused, embedding in extracted:
                chunk_event("writing", chunk.order)
                e_count, r_count, d_matched, d_missing = writer.write_extracted_chunk(chunk, extraction, definitions)
                if embedding is not None:
                    try:
                        writer.set_chunk_embedding(chunk.id, embedding)
                        chunks_embedded += 1
                    except Exception:
                        logger.exception("Storing the embedding failed for chunk %s", chunk.id)
                for entity in extraction.entities:
                    if len(key_terms) >= MAX_SUMMARY_KEY_TERMS:
                        break
                    key = normalize_term(entity.name)
                    if key not in seen_terms:
                        seen_terms.add(key)
                        key_terms.append(entity.name)
                chunk_event("done", chunk.order)
                entity_count += e_count
                relation_count += r_count
                definitions_matched += d_matched
                definitions_missing += d_missing
                failed_chunks += extraction.failed
                reused_extractions += reused
                progress += 1
                if on_progress:
                    on_progress(progress, len(chunks))

        # One extra call to the local model per document. Best-effort: a
        # missing summary never fails the ingest.
        # Transcripts get their own SOAP summary after the ingest instead.
        if summarizer is not None and doc_type != "patient_transcript":
            if on_stage:
                on_stage("summarizing")
            _write_summary(writer, document, chunks, key_terms, summarizer)
    except IngestionCancelled:
        writer.delete_document(document.id)
        raise

    elapsed = time.monotonic() - start

    result = IngestionResult(
        document=document,
        chunk_count=len(chunks),
        entity_count=entity_count,
        relation_count=relation_count,
        definitions_matched=definitions_matched,
        definitions_missing=definitions_missing,
        ocr_pages_used=ocr_pages_used,
        elapsed_seconds=elapsed,
        resumed_chunks=resumed_chunks,
        failed_chunks=failed_chunks,
        reused_extractions=reused_extractions,
        chunks_embedded=chunks_embedded,
    )
    writer.mark_document_complete(result)
    return result


def extract_text(loaded: LoadedDocument, settings: Settings) -> tuple[str, int]:
    """The document's full text, with OCR for pages that need it, and how
    many pages were OCR'd."""
    ocr_pages_used = 0
    page_texts: list[str] = []
    for page in loaded.pages:
        text = page.text
        if needs_ocr(text, page.image_area, settings.ocr_text_density_threshold):
            if page.image_bytes is not None:
                text = ocr_image(page.image_bytes)
                ocr_pages_used += 1
        page_texts.append(text)
    return "\n\n".join(page_texts), ocr_pages_used


def _write_summary(
    writer: GraphWriter,
    document: Document,
    chunks: list[Chunk],
    key_terms: list[str],
    summarizer: DocumentSummarizer,
) -> None:
    excerpt = ""
    for chunk in chunks:
        if len(excerpt) >= MAX_SUMMARY_EXCERPT_CHARS:
            break
        excerpt += chunk.text + "\n\n"
    try:
        summary = summarizer.summarize(
            display_filename(document.filename), excerpt, key_terms
        )
        if summary:
            writer.set_document_summary(document.id, summary)
    except Exception:
        logger.exception("Summary step failed for document %s", document.id)


def _embed(embedder: Optional[Embedder], chunk: Chunk) -> Optional[list[float]]:
    """Best-effort: a chunk that fails to embed keeps its entities and
    definitions; it just isn't found by vector search until
    `jivaka embed-backfill` fills it in."""
    if embedder is None:
        return None
    try:
        with _embed_slots:
            return embedder.embed_one(chunk.text)
    except Exception:
        logger.exception("Embedding failed for chunk %s", chunk.id)
        return None


def _chunk_size(settings: Settings, doc_type: DocType) -> int:
    if is_patient_doc(doc_type):
        return settings.patient_record_chunk_max_chars
    return settings.textbook_chunk_max_chars


_Extracted = tuple[ChunkExtraction, dict[str, Optional[Definition]]]


def _extract_concurrently(
    chunks: list[Chunk],
    extractor: EntityExtractor,
    definition_source: DefinitionSource,
    provider: str,
    max_concurrency: int,
    embedder: Optional[Embedder] = None,
    on_chunk_event: Optional[ChunkEventCallback] = None,
):
    """Yields (chunk, extraction, definitions by entity id, reused, embedding)
    in chunk order, while up to max_concurrency LLM extractions (each with
    its chunk's embedding) run in worker threads.

    Only the caller writes to the graph, so writes stay sequential and a
    chunk is only ever written once its extraction is done. A few chunks are
    queued ahead of the workers so the next call starts the moment one
    finishes, but no more, so memory stays flat on huge documents. Chunks
    whose text repeats an earlier chunk of this run reuse its extraction
    (with fresh entity ids) instead of calling the LLM again.

    If the caller stops early (cancel, error), queued chunks are dropped and
    the extractions still running finish in the background unwritten."""
    max_concurrency = max(1, max_concurrency)
    slots = _llm_semaphore(provider, max_concurrency)

    def event(name: str, chunk: Chunk) -> None:
        if on_chunk_event:
            on_chunk_event(name, chunk.order, 0)

    def work(chunk: Chunk) -> tuple[ChunkExtraction, dict[str, Optional[Definition]], Optional[list[float]]]:
        if embedder is not None:
            event("embedding", chunk)
        embedding = _embed(embedder, chunk)
        with slots:
            event("extracting", chunk)
            extraction = extractor.extract(chunk)
        definitions = {
            entity.id: definition_source.lookup(entity.normalized_name, entity.entity_type)
            for entity in extraction.entities
        }
        return extraction, definitions, embedding

    by_text: dict[str, Future] = {}
    pending: deque[tuple[Chunk, Future, bool]] = deque()
    queue_ahead = max_concurrency * 2
    executor = ThreadPoolExecutor(max_workers=max_concurrency, thread_name_prefix="ingest-extract")
    completed = False
    try:
        remaining = iter(chunks)
        while True:
            while len(pending) < queue_ahead:
                chunk = next(remaining, None)
                if chunk is None:
                    break
                earlier = by_text.get(chunk.text)
                if earlier is not None:
                    pending.append((chunk, earlier, True))
                else:
                    future = executor.submit(work, chunk)
                    by_text[chunk.text] = future
                    pending.append((chunk, future, False))
            if not pending:
                break
            chunk, future, reused = pending.popleft()
            extraction, definitions, embedding = future.result()
            if reused:
                if extraction.failed:
                    # Don't copy a failure; try this chunk on its own.
                    extraction, definitions, embedding = work(chunk)
                    reused = False
                else:
                    extraction, definitions = _copy_extraction(extraction, definitions, chunk)
            elif len(by_text) > 10_000:
                by_text.clear()  # bound memory on very large documents
            yield chunk, extraction, definitions, reused, embedding
        completed = True
    finally:
        executor.shutdown(wait=completed, cancel_futures=True)


def _copy_extraction(
    extraction: ChunkExtraction, definitions: dict[str, Optional[Definition]], chunk: Chunk
) -> _Extracted:
    """The same entities and relations for another chunk with identical
    text, under new ids so each chunk keeps its own Entity nodes."""
    new_ids: dict[str, str] = {}
    entities: list[Entity] = []
    new_definitions: dict[str, Optional[Definition]] = {}
    for entity in extraction.entities:
        copy = entity.model_copy(update={"id": str(uuid.uuid4()), "chunk_id": chunk.id, "doc_id": chunk.doc_id})
        new_ids[entity.id] = copy.id
        new_definitions[copy.id] = definitions.get(entity.id)
        entities.append(copy)
    relations = [
        EntityRelation(
            source_entity_id=new_ids[r.source_entity_id],
            target_entity_id=new_ids[r.target_entity_id],
            relation_type=r.relation_type,
        )
        for r in extraction.relations
        if r.source_entity_id in new_ids and r.target_entity_id in new_ids
    ]
    return ChunkExtraction(chunk_id=chunk.id, entities=entities, relations=relations), new_definitions
