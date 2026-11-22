from pathlib import Path

import pytest

from jivaka.ingestion.embedder import Embedder
from jivaka.ingestion.extraction.base import EntityExtractor
from jivaka.ingestion.linking.stub_dictionary import StubDictionarySource
from jivaka.ingestion.models import Chunk, ChunkExtraction
from jivaka.ingestion.pipeline import IngestionCancelled, ingest_document
from jivaka.ingestion.summarizer import DocumentSummarizer


class FakeGraph:
    """Captures query calls instead of hitting a real FalkorDB instance."""

    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    def query(self, cypher, params=None):
        self.calls.append((cypher, params or {}))


class NoOpExtractor(EntityExtractor):
    """Extracts nothing - keeps these tests focused on pipeline control flow
    (cancellation, status marking) rather than extraction content."""

    def extract(self, chunk: Chunk) -> ChunkExtraction:
        return ChunkExtraction(chunk_id=chunk.id)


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
    def __init__(self, fail_on_call: int = 0):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def embed(self, texts):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("embedding model unreachable")
        return [[0.1, 0.2, 0.3] for _ in texts]


class FailingExtractor(EntityExtractor):
    def extract(self, chunk: Chunk) -> ChunkExtraction:
        raise RuntimeError("boom")


@pytest.fixture
def multi_chunk_file(tmp_path: Path) -> Path:
    # Comfortably over TextbookChunker's default max_chunk_chars so this
    # reliably produces multiple chunks.
    text = "\n\n".join(f"Paragraph {i}. " + ("word " * 40) for i in range(20))
    path = tmp_path / "doc.txt"
    path.write_text(text)
    return path


def _status_writes(graph: FakeGraph) -> list[tuple[str, dict]]:
    return [(c, p) for c, p in graph.calls if "SET d.status = $status" in c]


def test_ingest_document_marks_complete_when_not_cancelled(multi_chunk_file):
    graph = FakeGraph()

    result = ingest_document(
        path=multi_chunk_file,
        doc_type="textbook",
        graph=graph,
        extractor=NoOpExtractor(),
        definition_source=StubDictionarySource(), embedder=FakeEmbedder(),
        summarizer=FakeSummarizer(),
        is_cancelled=lambda: False,
    )

    assert result.chunk_count >= 2
    statuses = _status_writes(graph)
    assert len(statuses) == 1
    assert statuses[0][1]["status"] == "complete"


def test_ingest_document_cancels_before_next_chunk_keeps_completed_work(multi_chunk_file):
    graph = FakeGraph()
    call_count = {"n": 0}

    def is_cancelled() -> bool:
        call_count["n"] += 1
        return call_count["n"] > 1  # let the first chunk-boundary check pass, cancel on the second

    with pytest.raises(IngestionCancelled) as exc_info:
        ingest_document(
            path=multi_chunk_file,
            doc_type="textbook",
            graph=graph,
            extractor=NoOpExtractor(),
            definition_source=StubDictionarySource(), embedder=FakeEmbedder(),
        summarizer=FakeSummarizer(),
            is_cancelled=is_cancelled,
        )

    assert exc_info.value.document_id  # a Document was already written before cancelling

    chunk_writes = [c for c, _ in graph.calls if "MERGE (c:Chunk" in c]
    assert len(chunk_writes) == 1  # only the first chunk was actually processed before cancelling

    # Cancellation doesn't mark the document itself - the caller (routes.py)
    # deletes the whole partial subgraph instead of leaving a status behind.
    assert _status_writes(graph) == []


def test_ingest_document_cancelled_before_any_chunk_has_no_chunk_writes(multi_chunk_file):
    graph = FakeGraph()

    with pytest.raises(IngestionCancelled) as exc_info:
        ingest_document(
            path=multi_chunk_file,
            doc_type="textbook",
            graph=graph,
            extractor=NoOpExtractor(),
            definition_source=StubDictionarySource(), embedder=FakeEmbedder(),
        summarizer=FakeSummarizer(),
            is_cancelled=lambda: True,  # cancel immediately, before chunk 1 starts
        )

    assert exc_info.value.document_id
    chunk_writes = [c for c, _ in graph.calls if "MERGE (c:Chunk" in c]
    assert chunk_writes == []


def test_ingest_document_marks_failed_status_on_unexpected_error(multi_chunk_file):
    graph = FakeGraph()

    with pytest.raises(RuntimeError):
        ingest_document(
            path=multi_chunk_file,
            doc_type="textbook",
            graph=graph,
            extractor=FailingExtractor(),
            definition_source=StubDictionarySource(), embedder=FakeEmbedder(),
        summarizer=FakeSummarizer(),
        )

    statuses = _status_writes(graph)
    assert len(statuses) == 1
    assert statuses[0][1]["status"] == "failed"


def test_ingest_document_without_is_cancelled_callback_runs_normally(multi_chunk_file):
    graph = FakeGraph()

    result = ingest_document(
        path=multi_chunk_file,
        doc_type="textbook",
        graph=graph,
        extractor=NoOpExtractor(),
        definition_source=StubDictionarySource(), embedder=FakeEmbedder(),
        summarizer=FakeSummarizer(),
    )

    assert result.chunk_count >= 2
    assert _status_writes(graph)[0][1]["status"] == "complete"


def _summary_writes(graph: FakeGraph) -> list[tuple[str, dict]]:
    return [(c, p) for c, p in graph.calls if "SET d.summary = $summary" in c]


def test_ingest_document_stores_summary_with_clean_name_and_key_terms(tmp_path):
    path = tmp_path / ("a" * 32 + "_Kidney Guideline.txt")
    path.write_text("Kidney donation guidance.\n\n" + "word " * 50)
    graph = FakeGraph()
    summarizer = FakeSummarizer("Covers living kidney donation.")

    class OneEntityExtractor(EntityExtractor):
        def extract(self, chunk):
            from jivaka.ingestion.models import Entity

            return ChunkExtraction(
                chunk_id=chunk.id,
                entities=[
                    Entity(doc_id=chunk.doc_id, chunk_id=chunk.id, name="Hypertension",
                           normalized_name="hypertension", entity_type="diagnosis")
                ],
            )

    ingest_document(
        path=path, doc_type="textbook", graph=graph, extractor=OneEntityExtractor(),
        definition_source=StubDictionarySource(), embedder=FakeEmbedder(), summarizer=summarizer,
    )

    name, excerpt, key_terms = summarizer.calls[0]
    assert name == "Kidney Guideline.txt"  # uuid prefix stripped
    assert "Kidney donation guidance." in excerpt
    assert key_terms == ["Hypertension"]
    writes = _summary_writes(graph)
    assert len(writes) == 1 and writes[0][1]["summary"] == "Covers living kidney donation."


def test_ingest_document_succeeds_when_summary_step_raises(multi_chunk_file):
    graph = FakeGraph()

    result = ingest_document(
        path=multi_chunk_file, doc_type="textbook", graph=graph, extractor=NoOpExtractor(),
        definition_source=StubDictionarySource(), embedder=FakeEmbedder(), summarizer=ExplodingSummarizer(),
    )

    assert result.chunk_count >= 2
    assert _summary_writes(graph) == []
    assert _status_writes(graph)[0][1]["status"] == "complete"


def test_ingest_document_skips_summary_write_when_none_returned(multi_chunk_file):
    graph = FakeGraph()

    ingest_document(
        path=multi_chunk_file, doc_type="textbook", graph=graph, extractor=NoOpExtractor(),
        definition_source=StubDictionarySource(), embedder=FakeEmbedder(), summarizer=FakeSummarizer(result=None),
    )

    assert _summary_writes(graph) == []
    assert _status_writes(graph)[0][1]["status"] == "complete"


def test_cancel_requested_just_before_summary_skips_it(multi_chunk_file):
    graph = FakeGraph()
    summarizer = FakeSummarizer()
    state = {"chunks_started": 0}
    total = {"n": None}

    def on_progress(event, i, n):
        if event == "chunk_count":
            total["n"] = n
        if event == "extracting":
            state["chunks_started"] = i

    def is_cancelled():
        # False through every chunk boundary, True at the pre-summary check
        return state["chunks_started"] == total["n"] and state.get("done", False)

    def on_progress_wrapped(event, i, n):
        on_progress(event, i, n)
        if event == "chunk_done" and i == n:
            state["done"] = True

    with pytest.raises(IngestionCancelled):
        ingest_document(
            path=multi_chunk_file, doc_type="textbook", graph=graph, extractor=NoOpExtractor(),
            definition_source=StubDictionarySource(), embedder=FakeEmbedder(), summarizer=summarizer,
            on_progress=on_progress_wrapped, is_cancelled=is_cancelled,
        )

    assert summarizer.calls == []


def test_pause_gate_called_at_each_chunk_boundary_and_before_summary(multi_chunk_file):
    graph = FakeGraph()
    gate_calls = {"n": 0}

    result = ingest_document(
        path=multi_chunk_file, doc_type="textbook", graph=graph, extractor=NoOpExtractor(),
        definition_source=StubDictionarySource(), embedder=FakeEmbedder(), summarizer=FakeSummarizer(),
        pause_gate=lambda: gate_calls.__setitem__("n", gate_calls["n"] + 1),
    )

    assert gate_calls["n"] == result.chunk_count + 1


def _embedding_writes(graph: FakeGraph) -> list[tuple[str, dict]]:
    return [(c, p) for c, p in graph.calls if "SET c.embedding = vecf32(" in c]


def test_every_chunk_gets_an_embedding(multi_chunk_file):
    graph = FakeGraph()

    result = ingest_document(
        path=multi_chunk_file, doc_type="textbook", graph=graph, extractor=NoOpExtractor(),
        definition_source=StubDictionarySource(), summarizer=FakeSummarizer(), embedder=FakeEmbedder(),
    )

    assert result.chunks_embedded == result.chunk_count
    assert len(_embedding_writes(graph)) == result.chunk_count
    assert _embedding_writes(graph)[0][1]["embedding"] == [0.1, 0.2, 0.3]


def test_failed_embedding_is_counted_not_fatal(multi_chunk_file):
    graph = FakeGraph()

    result = ingest_document(
        path=multi_chunk_file, doc_type="textbook", graph=graph, extractor=NoOpExtractor(),
        definition_source=StubDictionarySource(), summarizer=FakeSummarizer(),
        embedder=FakeEmbedder(fail_on_call=1),
    )

    assert result.chunks_embedded == result.chunk_count - 1
    assert _status_writes(graph)[-1][1]["status"] == "complete"
