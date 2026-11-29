from jivaka.ingestion.embedder import Embedder
from jivaka.ingestion.embedding_backfill import backfill_chunk_embeddings


class FakeResult:
    def __init__(self, rows):
        self.result_set = rows


class ChunkStoreGraph:
    """Simulates just enough of FalkorDB for the backfill loop: a set of
    unembedded chunks that shrinks as embeddings are written."""

    def __init__(self, chunks: dict[str, str]):
        self.unembedded = dict(chunks)
        self.written: dict[str, list[float]] = {}

    def query(self, cypher, params=None):
        params = params or {}
        if "WHERE c.embedding IS NULL" in cypher:
            rows = [
                [cid, text]
                for cid, text in self.unembedded.items()
                if cid not in params["skip"]
                and (params["doc_id"] is None or cid.startswith(params["doc_id"]))
            ]
            return FakeResult(rows[: params["limit"]])
        if "SET c.embedding = vecf32(" in cypher:
            self.written[params["id"]] = params["embedding"]
            self.unembedded.pop(params["id"], None)
        return FakeResult([])


class FakeEmbedder(Embedder):
    def __init__(self, poison: str = ""):
        self.batch_sizes = []
        self.poison = poison

    def embed(self, texts):
        self.batch_sizes.append(len(texts))
        if self.poison in texts:
            raise RuntimeError("can't embed this")
        return [[float(len(t))] for t in texts]


def test_backfill_embeds_all_missing_chunks_in_batches():
    graph = ChunkStoreGraph({f"d1-c{i}": f"text {i}" for i in range(5)})
    embedder = FakeEmbedder()

    embedded, failed = backfill_chunk_embeddings(graph, embedder=embedder, batch_size=2)

    assert (embedded, failed) == (5, 0)
    assert embedder.batch_sizes == [2, 2, 1]
    assert set(graph.written) == {f"d1-c{i}" for i in range(5)}


def test_backfill_can_be_limited_to_one_document():
    graph = ChunkStoreGraph({"d1-c0": "a", "d2-c0": "b"})

    embedded, _ = backfill_chunk_embeddings(graph, embedder=FakeEmbedder(), doc_id="d2")

    assert embedded == 1
    assert set(graph.written) == {"d2-c0"}


def test_backfill_skips_unembeddable_chunk_instead_of_looping_forever():
    graph = ChunkStoreGraph({"d1-c0": "fine", "d1-c1": "POISON", "d1-c2": "also fine"})

    embedded, failed = backfill_chunk_embeddings(
        graph, embedder=FakeEmbedder(poison="POISON"), batch_size=10
    )

    assert (embedded, failed) == (2, 1)
    assert "d1-c1" not in graph.written
