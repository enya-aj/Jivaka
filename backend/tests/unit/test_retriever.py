import pytest
from fastapi.testclient import TestClient

from jivaka.ingestion.embedder import Embedder
from jivaka.retrieval.retriever import Retriever, question_terms


class FakeResult:
    def __init__(self, rows):
        self.result_set = rows


class ScriptedGraph:
    """Returns canned rows per query kind, keyed on a distinctive fragment
    of each Retriever query, and records params for assertions."""

    def __init__(self, vector=(), entity=(), chunks=(), entities=(), relations=(), vector_error=None):
        self.responses = {
            "db.idx.vector.queryNodes": list(vector),
            "e.normalized_name IN $terms": list(entity),
            "[:HAS_CHUNK]->(c:Chunk) WHERE c.id IN $ids": list(chunks),
            "OPTIONAL MATCH (e)-[:DEFINED_AS]": list(entities),
            "[r:RELATED_TO]": list(relations),
        }
        self.vector_error = vector_error
        self.params: dict[str, dict] = {}

    def query(self, cypher, params=None):
        for key, rows in self.responses.items():
            if key in cypher:
                self.params[key] = params or {}
                if key == "db.idx.vector.queryNodes" and self.vector_error:
                    raise Exception(self.vector_error)
                return FakeResult(rows)
        raise AssertionError(f"unexpected query: {cypher}")


class FakeEmbedder(Embedder):
    def __init__(self, fail=False):
        self.fail = fail

    def embed(self, texts):
        if self.fail:
            raise RuntimeError("ollama down")
        return [[0.1, 0.2] for _ in texts]


def _chunk_row(cid, doc="d1", filename="0123456789abcdef0123456789abcdef_harrison.pdf", page=3):
    return [cid, doc, f"text of {cid}", 1, page, filename, "textbook"]


def test_question_terms_builds_ngrams_and_drops_stopword_unigrams():
    terms = question_terms("What is the treatment for Community-Acquired Pneumonia?")

    assert "community-acquired pneumonia" in terms
    assert "pneumonia" in terms
    assert "treatment" in terms
    assert "what" not in terms and "the" not in terms
    # stopwords survive inside multi-word terms
    assert "treatment for community-acquired pneumonia" in terms


def test_fuses_vector_and_entity_hits_and_expands_graph():
    graph = ScriptedGraph(
        # cosine distances: c1 closest
        vector=[["c1", 0.10], ["c2", 0.30], ["c3", 0.40]],
        entity=[["c3", 2], ["c4", 1]],
        chunks=[_chunk_row("c1"), _chunk_row("c2"), _chunk_row("c3"), _chunk_row("c4", page=None)],
        entities=[
            ["c3", "e1", "pneumonia", "diagnosis", "pneumonia", "lung infection", "stub", "D011014"],
            ["c3", "e2", "amoxicillin", "treatment", None, None, None, None],
        ],
        relations=[["amoxicillin", "treats", "pneumonia"]],
    )

    result = Retriever(graph, embedder=FakeEmbedder()).retrieve("pneumonia treatment", k=3)

    ids = [c.chunk_id for c in result.chunks]
    # c3 is found by both signals, so it outranks chunks found by one
    assert ids[0] == "c3"
    assert ids == ["c3", "c1", "c2"]
    assert [c.rank for c in result.chunks] == [1, 2, 3]

    top = result.chunks[0]
    assert top.signals == ["vector", "entity"]
    assert top.vector_similarity == pytest.approx(0.60)
    assert top.entity_hits == 2
    assert top.document_name == "harrison.pdf"  # upload uuid prefix stripped
    assert top.entities[0].definition.definition_text == "lung infection"
    assert top.entities[1].definition is None

    assert result.relations[0].relation_type == "treats"
    assert graph.params["[r:RELATED_TO]"]["ids"] == ["e1", "e2"]
    assert result.warnings == []


def test_doc_filter_is_passed_through_and_overfetches_vectors():
    graph = ScriptedGraph(vector=[["c1", 0.2]], chunks=[_chunk_row("c1")])

    Retriever(graph, embedder=FakeEmbedder()).retrieve("fever", doc_ids=["d1"], k=4)

    assert graph.params["db.idx.vector.queryNodes"]["doc_ids"] == ["d1"]
    assert graph.params["db.idx.vector.queryNodes"]["candidates"] == 20
    assert graph.params["e.normalized_name IN $terms"]["doc_ids"] == ["d1"]


def test_empty_doc_selection_returns_nothing_without_querying():
    graph = ScriptedGraph()

    result = Retriever(graph, embedder=FakeEmbedder()).retrieve("fever", doc_ids=[])

    assert result.chunks == []
    assert graph.params == {}


def test_falls_back_to_entity_search_when_embedding_fails():
    graph = ScriptedGraph(entity=[["c4", 1]], chunks=[_chunk_row("c4")])

    result = Retriever(graph, embedder=FakeEmbedder(fail=True)).retrieve("fever")

    assert [c.chunk_id for c in result.chunks] == ["c4"]
    assert result.chunks[0].signals == ["entity"]
    assert result.chunks[0].vector_similarity is None
    assert "embedding failed" in result.warnings[0]


def test_missing_vector_index_becomes_a_warning():
    graph = ScriptedGraph(entity=[["c4", 1]], chunks=[_chunk_row("c4")], vector_error="no such index")

    result = Retriever(graph, embedder=FakeEmbedder()).retrieve("fever")

    assert [c.chunk_id for c in result.chunks] == ["c4"]
    assert "embed-backfill" in result.warnings[0]


def test_retrieve_endpoint_rejects_empty_question():
    from jivaka.main import app

    response = TestClient(app).post("/retrieve", json={"question": ""})

    assert response.status_code == 422


def test_retrieve_endpoint_returns_retrieval_result(monkeypatch):
    from jivaka.api import routes
    from jivaka.main import app

    graph = ScriptedGraph(vector=[["c1", 0.25]], chunks=[_chunk_row("c1")])
    monkeypatch.setattr(routes, "get_graph", lambda: graph)
    monkeypatch.setattr(
        routes, "Retriever", lambda g: Retriever(g, embedder=FakeEmbedder())
    )

    response = TestClient(app).post("/retrieve", json={"question": "fever", "k": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["chunks"][0]["chunk_id"] == "c1"
    assert body["chunks"][0]["vector_similarity"] == pytest.approx(0.75)
