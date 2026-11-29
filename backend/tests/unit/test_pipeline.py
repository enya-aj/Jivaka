"""Embedding, summary and per-chunk progress in the ingestion pipeline,
run against a fake graph (no FalkorDB or LLM needed)."""

import threading
from pathlib import Path

import pytest

from jivaka.ingestion.embedder import Embedder
from jivaka.ingestion.extraction.base import EntityExtractor
from jivaka.ingestion.models import Chunk, ChunkExtraction, Entity
from jivaka.ingestion.pipeline import IngestionCancelled, ingest_document
from jivaka.ingestion.summarizer import DocumentSummarizer


class FakeResult:
    result_set: list = []


class FakeGraph:
    """Captures query calls; every query returns no rows."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []
        self._lock = threading.Lock()

    def query(self, cypher, params=None):
        with self._lock:
            self.calls.append((cypher, params or {}))
        return FakeResult()

    def matching(self, fragment: str) -> list[tuple[str, dict]]:
        return [(c, p) for c, p in self.calls if fragment in c]


class NamingExtractor(EntityExtractor):
    """One entity per chunk, named after the chunk's order."""

    def extract(self, chunk: Chunk) -> ChunkExtraction:
        entity = Entity(
            chunk_id=chunk.id,
            doc_id=chunk.doc_id,
            name=f"Term {chunk.order}",
            normalized_name=f"term {chunk.order}",
            entity_type="other",
        )
        return ChunkExtraction(chunk_id=chunk.id, entities=[entity])


class FakeSummarizer(DocumentSummarizer):
    def __init__(self, result="A short summary."):
        self.result = result
        self.calls = []

    def summarize(self, name, excerpt, key_terms):
        self.calls.append((name, excerpt, key_terms))
        return self.result


class ExplodingSummarizer(DocumentSummarizer):
    def summarize(self, name, excerpt, key_terms):
        raise RuntimeError("summary exploded")


class FakeEmbedder(Embedder):
    def __init__(self, fail_texts_containing: str = ""):
        self.fail_texts_containing = fail_texts_containing

    def embed(self, texts):
        if self.fail_texts_containing and any(self.fail_texts_containing in t for t in texts):
            raise RuntimeError("embedding model unreachable")
        return [[0.1, 0.2, 0.3] for _ in texts]


@pytest.fixture
def multi_chunk_file(tmp_path: Path) -> Path:
    # Every word is unique, so no chunk repeats another's text (repeats reuse
    # an earlier extraction instead of running their own).
    text = "\n\n".join(f"Paragraph {i}. " + " ".join(f"w{i}x{j}" for j in range(300)) for i in range(8))
    path = tmp_path / ("0123456789abcdef0123456789abcdef_" + "Nephrology handbook.txt")
    path.write_text(text)
    return path


def _ingest(path, graph, **kwargs):
    kwargs.setdefault("extractor", NamingExtractor())
    kwargs.setdefault("definition_source", _NoDefinitions())
    kwargs.setdefault("embedder", FakeEmbedder())
    kwargs.setdefault("summarizer", FakeSummarizer())
    return ingest_document(path=path, doc_type="textbook", graph=graph, **kwargs)


class _NoDefinitions:
    def lookup(self, normalized_name, entity_type):
        return None


def test_every_chunk_gets_an_embedding(multi_chunk_file):
    graph = FakeGraph()

    result = _ingest(multi_chunk_file, graph)

    assert result.chunk_count > 1
    writes = graph.matching("SET c.embedding = vecf32($embedding)")
    assert len(writes) == result.chunk_count
    assert result.chunks_embedded == result.chunk_count


def test_failed_embedding_is_counted_not_fatal(multi_chunk_file):
    graph = FakeGraph()

    result = _ingest(multi_chunk_file, graph, embedder=FakeEmbedder(fail_texts_containing="Paragraph 0."))

    assert result.chunks_embedded == result.chunk_count - 1


def test_summary_is_stored_with_clean_name_and_key_terms(multi_chunk_file):
    graph = FakeGraph()
    summarizer = FakeSummarizer("Covers kidney care.")

    _ingest(multi_chunk_file, graph, summarizer=summarizer)

    (name, excerpt, key_terms), = summarizer.calls
    assert name == "Nephrology handbook.txt"
    assert excerpt.startswith("Paragraph 0.")
    assert key_terms[:2] == ["Term 0", "Term 1"]
    (_, params), = graph.matching("SET d.summary = $summary")
    assert params["summary"] == "Covers kidney care."


def test_ingest_succeeds_when_summary_step_raises(multi_chunk_file):
    graph = FakeGraph()

    result = _ingest(multi_chunk_file, graph, summarizer=ExplodingSummarizer())

    assert result.chunk_count > 1
    assert not graph.matching("SET d.summary")


def test_chunk_events_cover_every_chunk(multi_chunk_file):
    graph = FakeGraph()
    events: list[tuple[str, int, int]] = []
    lock = threading.Lock()

    def on_chunk_event(event, index, total):
        with lock:
            events.append((event, index, total))

    result = _ingest(multi_chunk_file, graph, on_chunk_event=on_chunk_event)

    assert events[0] == ("chunk_count", 0, result.chunk_count)
    for name in ("embedding", "extracting", "writing", "done"):
        assert sorted(i for e, i, _ in events if e == name) == list(range(result.chunk_count))
    done_order = [i for e, i, _ in events if e == "done"]
    assert done_order == sorted(done_order)  # written in chunk order


def test_cancel_before_summary_skips_it_and_removes_the_document(multi_chunk_file):
    graph = FakeGraph()
    summarizer = FakeSummarizer()

    def on_stage(stage):
        assert stage == "summarizing"
        raise IngestionCancelled()

    with pytest.raises(IngestionCancelled):
        _ingest(multi_chunk_file, graph, summarizer=summarizer, on_stage=on_stage)

    assert summarizer.calls == []
    assert graph.matching("MATCH (d:Document {id: $doc_id}) DETACH DELETE d")
