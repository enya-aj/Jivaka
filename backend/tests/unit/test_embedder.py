import json

import httpx
import pytest

from jivaka.db.schema import ensure_schema
from jivaka.ingestion.embedder import OllamaEmbedder
from jivaka.ingestion.extraction.llm_client import OllamaClient


def _client_with(handler) -> OllamaClient:
    client = OllamaClient(host="http://ollama.test", model="bge-m3")
    client._client = httpx.Client(base_url="http://ollama.test", transport=httpx.MockTransport(handler))
    return client


def test_ollama_client_embed_posts_batch_and_returns_vectors():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]})

    vectors = _client_with(handler).embed(["a", "b"])

    assert seen["path"] == "/api/embed"
    assert seen["body"] == {"model": "bge-m3", "input": ["a", "b"]}
    assert vectors == [[1.0, 0.0], [0.0, 1.0]]


def test_ollama_client_embed_pulls_missing_model_then_retries():
    paths = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/api/embed" and paths.count("/api/embed") == 1:
            return httpx.Response(404, json={"error": "model not found"})
        if request.url.path == "/api/pull":
            return httpx.Response(200, json={"status": "success"})
        return httpx.Response(200, json={"embeddings": [[0.5, 0.5]]})

    assert _client_with(handler).embed(["a"]) == [[0.5, 0.5]]
    assert paths == ["/api/embed", "/api/pull", "/api/embed"]


def test_embedder_rejects_wrong_dimension_with_actionable_message():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2, 0.3]]})

    embedder = OllamaEmbedder(client=_client_with(handler), dimension=1024)

    with pytest.raises(ValueError, match="EMBEDDING_DIMENSION"):
        embedder.embed_one("fever")


def test_embedder_skips_call_for_empty_input():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not call Ollama")

    assert OllamaEmbedder(client=_client_with(handler), dimension=2).embed([]) == []


class RecordingGraph:
    def __init__(self, fail_with: str = ""):
        self.calls: list[str] = []
        self.fail_with = fail_with

    def query(self, cypher, params=None):
        self.calls.append(cypher)
        if self.fail_with:
            raise Exception(self.fail_with)


def test_ensure_schema_creates_cosine_vector_index_on_chunk_embedding():
    graph = RecordingGraph()

    ensure_schema(graph)

    vector = [c for c in graph.calls if "VECTOR INDEX" in c]
    assert len(vector) == 1
    assert "(c:Chunk) ON (c.embedding)" in vector[0]
    assert "dimension: 1024" in vector[0]
    assert "similarityFunction: 'cosine'" in vector[0]


def test_ensure_schema_tolerates_existing_indexes():
    ensure_schema(RecordingGraph(fail_with="Attribute 'embedding' is already indexed"))
