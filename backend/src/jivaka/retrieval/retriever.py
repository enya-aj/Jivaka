import logging
import re
from typing import Optional

from falkordb import Graph

from jivaka.config import get_settings
from jivaka.db.schema import CHUNK_EMBEDDING_PROPERTY
from jivaka.ingestion.embedder import Embedder, OllamaEmbedder
from jivaka.ingestion.text_utils import display_filename, normalize_term
from jivaka.retrieval.models import (
    RetrievalResult,
    RetrievedChunk,
    RetrievedDefinition,
    RetrievedEntity,
    RetrievedRelation,
)

logger = logging.getLogger(__name__)

# Standard reciprocal-rank-fusion constant. Fusing on ranks (not raw scores)
# sidesteps vector distances and entity-hit counts being on unrelated scales.
RRF_K = 60
MAX_TERM_NGRAM = 4
MAX_RELATIONS = 40

_TOKEN_RE = re.compile(r"[\w\-]+", re.UNICODE)
# Only filtered as standalone unigrams - multi-word terms keep them, so
# "vitamin d deficiency" or "loss of appetite" can still match.
_STOPWORDS = {
    "a", "an", "and", "are", "can", "could", "do", "does", "for", "from", "how", "i", "if", "in",
    "is", "it", "its", "of", "on", "or", "should", "that", "the", "this", "to", "was", "what",
    "when", "which", "who", "why", "with", "would",
}


def question_terms(question: str) -> list[str]:
    """Candidate entity names from the question: every 1-4 word n-gram,
    normalized the same way Entity.normalized_name is at ingest. Exact match
    only (via the Entity.normalized_name index); semantic matching is the
    vector search's job. Languages without spaces (e.g. Thai) mostly won't
    match here and rely on the multilingual vector search instead."""
    tokens = _TOKEN_RE.findall(normalize_term(question))
    terms: list[str] = []
    seen: set[str] = set()
    for n in range(1, MAX_TERM_NGRAM + 1):
        for i in range(len(tokens) - n + 1):
            term = " ".join(tokens[i : i + n])
            if n == 1 and (term in _STOPWORDS or len(term) < 2):
                continue
            if term not in seen:
                seen.add(term)
                terms.append(term)
    return terms


class Retriever:
    """Hybrid retrieval over the trinity graph: vector search on chunk
    embeddings + exact entity-name matching, fused by rank, then expanded
    with each chunk's entities, their Definitions, and RELATED_TO edges so
    the answer step can cite and explain."""

    def __init__(self, graph: Graph, embedder: Optional[Embedder] = None):
        self.graph = graph
        self.embedder = embedder or OllamaEmbedder()

    def retrieve(
        self, question: str, doc_ids: Optional[list[str]] = None, k: Optional[int] = None
    ) -> RetrievalResult:
        k = k or get_settings().retrieval_top_k
        # Empty list means "no documents selected", not "all" - treat it as
        # no filter only when it's None.
        result = RetrievalResult(question=question)
        if doc_ids is not None and not doc_ids:
            return result

        vector_hits = self._vector_search(question, doc_ids, k, result.warnings)
        entity_hits = self._entity_search(question, doc_ids, k)

        fused: dict[str, float] = {}
        for rank, chunk_id in enumerate(vector_hits, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)
        for rank, chunk_id in enumerate(entity_hits, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank)

        top_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:k]
        if not top_ids:
            return result

        chunks = self._load_chunks(top_ids)
        entities_by_chunk = self._load_entities(top_ids)

        for rank, chunk_id in enumerate(top_ids, start=1):
            props = chunks.get(chunk_id)
            if props is None:
                continue  # deleted between search and load
            signals = []
            if chunk_id in vector_hits:
                signals.append("vector")
            if chunk_id in entity_hits:
                signals.append("entity")
            result.chunks.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=chunk_id,
                    doc_id=props["doc_id"],
                    document_name=display_filename(props.get("filename") or ""),
                    doc_type=props.get("doc_type"),
                    page_number=props.get("page_number"),
                    order=props.get("order"),
                    text=props.get("text") or "",
                    vector_similarity=vector_hits.get(chunk_id),
                    entity_hits=entity_hits.get(chunk_id, 0),
                    signals=signals,
                    fused_score=fused[chunk_id],
                    entities=entities_by_chunk.get(chunk_id, []),
                )
            )

        entity_ids = [e.id for c in result.chunks for e in c.entities]
        result.relations = self._load_relations(entity_ids)
        return result

    def _vector_search(
        self, question: str, doc_ids: Optional[list[str]], k: int, warnings: list[str]
    ) -> dict[str, float]:
        """chunk_id -> cosine similarity, best first (dicts keep insertion
        order, which the RRF ranking relies on)."""
        try:
            vector = self.embedder.embed_one(question)
        except Exception as exc:
            logger.exception("Question embedding failed")
            warnings.append(f"Vector search skipped: embedding failed ({exc})")
            return {}

        # The doc filter is applied after the ANN search, so over-fetch when
        # filtering or a narrow scope could come back nearly empty.
        candidates = k * (5 if doc_ids else 2)
        try:
            rows = self.graph.query(
                f"CALL db.idx.vector.queryNodes('Chunk', '{CHUNK_EMBEDDING_PROPERTY}', $candidates, "
                "vecf32($vector)) YIELD node, score "
                "WITH node, score WHERE $doc_ids IS NULL OR node.doc_id IN $doc_ids "
                "RETURN node.id, score ORDER BY score ASC",
                params={"candidates": candidates, "vector": vector, "doc_ids": doc_ids},
            ).result_set
        except Exception as exc:
            # Most commonly: no vector index yet because nothing has been
            # ingested/backfilled since embeddings were introduced.
            logger.exception("Vector search failed")
            warnings.append(f"Vector search failed ({exc}); run `jivaka embed-backfill`?")
            return {}
        # score is cosine *distance* - see db/schema.py.
        return {row[0]: 1.0 - float(row[1]) for row in rows}

    def _entity_search(self, question: str, doc_ids: Optional[list[str]], k: int) -> dict[str, int]:
        """chunk_id -> number of distinct question terms it mentions, best first."""
        terms = question_terms(question)
        if not terms:
            return {}
        rows = self.graph.query(
            "MATCH (e:Entity) WHERE e.normalized_name IN $terms "
            "AND ($doc_ids IS NULL OR e.doc_id IN $doc_ids) "
            "MATCH (c:Chunk)-[:MENTIONS]->(e) "
            "RETURN c.id, count(DISTINCT e.normalized_name) AS hits "
            "ORDER BY hits DESC LIMIT $limit",
            params={"terms": terms, "doc_ids": doc_ids, "limit": k * 2},
        ).result_set
        return {row[0]: int(row[1]) for row in rows}

    def _load_chunks(self, chunk_ids: list[str]) -> dict[str, dict]:
        rows = self.graph.query(
            "MATCH (d:Document)-[:HAS_CHUNK]->(c:Chunk) WHERE c.id IN $ids "
            "RETURN c.id, c.doc_id, c.text, c.order, c.page_number, d.filename, d.doc_type",
            params={"ids": chunk_ids},
        ).result_set
        keys = ("doc_id", "text", "order", "page_number", "filename", "doc_type")
        return {row[0]: dict(zip(keys, row[1:])) for row in rows}

    def _load_entities(self, chunk_ids: list[str]) -> dict[str, list[RetrievedEntity]]:
        rows = self.graph.query(
            "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.id IN $ids "
            "OPTIONAL MATCH (e)-[:DEFINED_AS]->(def:Definition) "
            "RETURN c.id, e.id, e.name, e.entity_type, "
            "def.term, def.definition_text, def.source, def.source_id",
            params={"ids": chunk_ids},
        ).result_set
        by_chunk: dict[str, list[RetrievedEntity]] = {}
        for chunk_id, eid, name, etype, term, def_text, source, source_id in rows:
            definition = None
            if def_text:
                definition = RetrievedDefinition(
                    term=term or name, definition_text=def_text, source=source, source_id=source_id
                )
            by_chunk.setdefault(chunk_id, []).append(
                RetrievedEntity(id=eid, name=name, entity_type=etype, definition=definition)
            )
        return by_chunk

    def _load_relations(self, entity_ids: list[str]) -> list[RetrievedRelation]:
        if not entity_ids:
            return []
        rows = self.graph.query(
            "MATCH (a:Entity)-[r:RELATED_TO]->(b:Entity) WHERE a.id IN $ids "
            "RETURN DISTINCT a.name, r.relation_type, b.name LIMIT $limit",
            params={"ids": entity_ids, "limit": MAX_RELATIONS},
        ).result_set
        return [
            RetrievedRelation(source_name=a, relation_type=rel, target_name=b) for a, rel, b in rows
        ]
