import logging
from typing import Callable, Optional

from falkordb import Graph

from jivaka.db.schema import ensure_schema
from jivaka.ingestion.embedder import Embedder, OllamaEmbedder
from jivaka.ingestion.graph_writer import GraphWriter

logger = logging.getLogger(__name__)

DEFAULT_BATCH_SIZE = 16


def backfill_chunk_embeddings(
    graph: Graph,
    embedder: Optional[Embedder] = None,
    doc_id: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    on_batch: Optional[Callable[[int, int], None]] = None,
) -> tuple[int, int]:
    """Embeds every Chunk that has no embedding yet - documents ingested
    before embeddings existed, or chunks whose embedding failed during
    ingest (see pipeline._embed_chunk). Safe to re-run; already-embedded
    chunks are skipped. Returns (embedded, failed).

    on_batch(embedded, failed), if given, is called after each batch with
    running totals."""
    embedder = embedder or OllamaEmbedder()
    ensure_schema(graph)
    writer = GraphWriter(graph)

    embedded = 0
    # Failed ids are excluded from later batches, otherwise one chunk the
    # model can't embed would be re-fetched forever.
    failed_ids: list[str] = []

    while True:
        result = graph.query(
            "MATCH (c:Chunk) WHERE c.embedding IS NULL "
            "AND ($doc_id IS NULL OR c.doc_id = $doc_id) AND NOT c.id IN $skip "
            "RETURN c.id, c.text LIMIT $limit",
            params={"doc_id": doc_id, "skip": failed_ids, "limit": batch_size},
        )
        rows = result.result_set
        if not rows:
            break

        ids = [row[0] for row in rows]
        texts = [row[1] or "" for row in rows]
        try:
            vectors = embedder.embed(texts)
        except Exception:
            logger.exception("Embedding batch failed; retrying its chunks one at a time")
            vectors = [_embed_or_none(embedder, text) for text in texts]

        for chunk_id, vector in zip(ids, vectors):
            if vector is None:
                failed_ids.append(chunk_id)
                continue
            writer.set_chunk_embedding(chunk_id, vector)
            embedded += 1

        if on_batch:
            on_batch(embedded, len(failed_ids))

    return embedded, len(failed_ids)


def _embed_or_none(embedder: Embedder, text: str) -> Optional[list[float]]:
    try:
        return embedder.embed_one(text)
    except Exception:
        logger.exception("Embedding failed for one chunk")
        return None
