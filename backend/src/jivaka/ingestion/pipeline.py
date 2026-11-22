import logging
import time
from pathlib import Path
from typing import Callable, Optional

from falkordb import Graph

from jivaka.config import get_settings
from jivaka.db.schema import ensure_schema
from jivaka.ingestion.embedder import Embedder, OllamaEmbedder
from jivaka.ingestion.chunking.selector import get_chunker
from jivaka.ingestion.extraction.base import EntityExtractor
from jivaka.ingestion.extraction.llm_extractor import LLMEntityExtractor
from jivaka.ingestion.graph_writer import GraphWriter
from jivaka.ingestion.intake import load_document
from jivaka.ingestion.linking.base import DefinitionSource
from jivaka.ingestion.linking.selector import get_definition_source
from jivaka.ingestion.models import Document, DocType, IngestionResult
from jivaka.ingestion.ocr.detector import needs_ocr
from jivaka.ingestion.ocr.easyocr_backend import ocr_image
from jivaka.ingestion.summarizer import DocumentSummarizer, LLMDocumentSummarizer
from jivaka.ingestion.text_utils import display_filename, normalize_term

logger = logging.getLogger(__name__)

MAX_SUMMARY_KEY_TERMS = 20
MAX_SUMMARY_EXCERPT_CHARS = 3500


class IngestionCancelled(Exception):
    """Raised when is_cancelled() reports a cancellation request. Carries
    document_id (set once a Document node has actually been written) so the
    caller can clean up partial graph data - see GraphWriter.delete_document_subgraph."""

    def __init__(self, document_id: Optional[str] = None):
        super().__init__("Ingestion was cancelled")
        self.document_id = document_id


def ingest_document(
    path: Path,
    doc_type: DocType,
    graph: Graph,
    extractor: Optional[EntityExtractor] = None,
    definition_source: Optional[DefinitionSource] = None,
    on_progress: Optional[Callable[[str, int, int], None]] = None,
    is_cancelled: Optional[Callable[[], bool]] = None,
    summarizer: Optional[DocumentSummarizer] = None,
    pause_gate: Optional[Callable[[], None]] = None,
    embedder: Optional[Embedder] = None,
) -> IngestionResult:
    """Orchestrates intake -> OCR fallback -> chunking -> entity extraction
    -> definition linking -> graph write for a single document.

    on_progress(event, chunk_index, total_chunks), if given, is called at
    each pipeline milestone: "loading", "chunking" (document-level, chunk
    counters are 0), "chunk_count" (total_chunks now known, before any
    extraction), then per-chunk "embedding"/"extracting"/"linking"/"writing"/"chunk_done"
    with chunk_index 1-based, and finally a document-level "summarizing".

    is_cancelled(), if given, is checked at chunk boundaries only (never
    mid-chunk) - a currently in-flight chunk always finishes; cancellation
    just stops the next one from starting. Raises IngestionCancelled rather
    than returning, so a cancelled run can't be mistaken for a completed one.

    pause_gate(), if given, is called at the same boundaries just before the
    cancel check and may block for as long as the caller wants the run
    paused; cancellation is re-checked when it returns, so a paused run can
    still be cancelled.
    """
    start = time.monotonic()
    settings = get_settings()
    extractor = extractor or LLMEntityExtractor()
    embedder = embedder or OllamaEmbedder()
    definition_source = definition_source or get_definition_source(settings.definition_source)

    if on_progress:
        on_progress("loading", 0, 0)

    ensure_schema(graph)
    writer = GraphWriter(graph)

    loaded = load_document(path)

    if on_progress:
        on_progress("chunking", 0, 0)

    ocr_pages_used = 0
    page_texts: list[str] = []
    for page in loaded.pages:
        text = page.text
        if needs_ocr(text, page.image_area, settings.ocr_text_density_threshold):
            if page.image_bytes is not None:
                text = ocr_image(page.image_bytes)
                ocr_pages_used += 1
        page_texts.append(text)

    full_text = "\n\n".join(page_texts)

    document = Document(
        filename=loaded.filename,
        doc_type=doc_type,
        source_hash=loaded.source_hash,
        ocr_used=ocr_pages_used > 0,
    )
    writer.write_document(document)

    chunker = get_chunker(doc_type)
    chunks = chunker.chunk(document.id, full_text)

    if on_progress:
        on_progress("chunk_count", 0, len(chunks))

    entity_count = 0
    relation_count = 0
    definitions_matched = 0
    definitions_missing = 0
    chunks_embedded = 0
    key_terms: list[str] = []
    seen_terms: set[str] = set()

    try:
        for i, chunk in enumerate(chunks, start=1):
            if pause_gate:
                pause_gate()
            if is_cancelled and is_cancelled():
                raise IngestionCancelled(document_id=document.id)

            writer.write_chunk(chunk)

            if on_progress:
                on_progress("embedding", i, len(chunks))
            if _embed_chunk(embedder, writer, chunk.id, chunk.text):
                chunks_embedded += 1

            if on_progress:
                on_progress("extracting", i, len(chunks))
            extraction = extractor.extract(chunk)
            for entity in extraction.entities:
                key = normalize_term(entity.name)
                if len(key_terms) < MAX_SUMMARY_KEY_TERMS and key not in seen_terms:
                    seen_terms.add(key)
                    key_terms.append(entity.name)

            if on_progress:
                on_progress("linking", i, len(chunks))
            definitions_by_entity_id = {
                entity.id: definition_source.lookup(entity.normalized_name, entity.entity_type)
                for entity in extraction.entities
            }

            if on_progress:
                on_progress("writing", i, len(chunks))
            e_count, r_count, d_matched, d_missing = writer.write_chunk_extraction(
                extraction, definitions_by_entity_id
            )
            entity_count += e_count
            relation_count += r_count
            definitions_matched += d_matched
            definitions_missing += d_missing

            if on_progress:
                on_progress("chunk_done", i, len(chunks))
    except IngestionCancelled:
        raise
    except Exception:
        # Left as "processing" forever would be indistinguishable from a
        # job that's still genuinely running - mark it so the UI can tell
        # the difference, then let the caller's own error handling proceed.
        writer.mark_document_status(document.id, "failed")
        raise

    # One extra LLM call per document. Cancellable at this boundary like any
    # chunk, and best-effort: a missing summary never fails the ingest.
    if pause_gate:
        pause_gate()
    if is_cancelled and is_cancelled():
        raise IngestionCancelled(document_id=document.id)
    if on_progress:
        on_progress("summarizing", 0, len(chunks))
    try:
        excerpt = ""
        for chunk in chunks:
            if len(excerpt) >= MAX_SUMMARY_EXCERPT_CHARS:
                break
            excerpt += chunk.text + "\n\n"
        summary = (summarizer or LLMDocumentSummarizer()).summarize(
            display_filename(document.filename), excerpt, key_terms
        )
        if summary:
            writer.set_document_summary(document.id, summary)
    except Exception:
        logger.exception("Summary step failed for document %s", document.id)

    writer.mark_document_status(document.id, "complete")

    elapsed = time.monotonic() - start

    return IngestionResult(
        document=document,
        chunk_count=len(chunks),
        entity_count=entity_count,
        relation_count=relation_count,
        definitions_matched=definitions_matched,
        definitions_missing=definitions_missing,
        ocr_pages_used=ocr_pages_used,
        chunks_embedded=chunks_embedded,
        elapsed_seconds=elapsed,
    )


def _embed_chunk(embedder: Embedder, writer: GraphWriter, chunk_id: str, text: str) -> bool:
    """Best-effort, like summaries: a chunk that fails to embed still keeps
    its entities/definitions, it just isn't reachable by vector search until
    `jivaka embed-backfill` fills it in. The miss is surfaced through
    IngestionResult.chunks_embedded rather than failing the whole ingest."""
    try:
        writer.set_chunk_embedding(chunk_id, embedder.embed_one(text))
        return True
    except Exception:
        logger.exception("Embedding failed for chunk %s", chunk_id)
        return False
