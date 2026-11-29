from falkordb import Graph

from jivaka.config import get_settings

CHUNK_EMBEDDING_PROPERTY = "embedding"

# (label, property) pairs to index. Keep in sync with the fields graph_writer.py
# and any future query code actually filter/match on.
INDEXES = [
    ("Document", "id"),
    ("Document", "source_hash"),
    ("Document", "content_hash"),
    ("Document", "pseudonym"),
    ("Chunk", "id"),
    ("Chunk", "doc_id"),
    ("Entity", "id"),
    ("Entity", "doc_id"),
    ("Entity", "normalized_name"),
    ("Definition", "normalized_term"),
    ("Definition", "source_id"),
]


def ensure_schema(graph: Graph) -> None:
    """Idempotently creates the indexes the ingestion pipeline and retrieval
    rely on, including the Chunk embedding vector index.

    FalkorDB's CREATE INDEX has no IF NOT EXISTS clause, so re-running this
    raises an "already indexed" error on repeat calls, which we swallow.
    That also means an existing vector index keeps its original dimension
    even if EMBEDDING_DIMENSION changes - see config.py.
    """
    for label, prop in INDEXES:
        _create_ignoring_existing(graph, f"CREATE INDEX FOR (n:{label}) ON (n.{prop})")

    # Cosine because Ollama's /api/embed returns normalized vectors. Note
    # that queryNodes then yields cosine *distance* (1 - similarity) as its
    # score, despite the FalkorDB docs calling it similarity.
    dimension = get_settings().embedding_dimension
    _create_ignoring_existing(
        graph,
        f"CREATE VECTOR INDEX FOR (c:Chunk) ON (c.{CHUNK_EMBEDDING_PROPERTY}) "
        f"OPTIONS {{dimension: {int(dimension)}, similarityFunction: 'cosine'}}",
    )


def _create_ignoring_existing(graph: Graph, cypher: str) -> None:
    try:
        graph.query(cypher)
    except Exception as exc:  # noqa: BLE001 - FalkorDB raises a generic exception
        if "already indexed" not in str(exc).lower():
            raise
