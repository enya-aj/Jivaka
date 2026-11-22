from jivaka.db.graph_reader import get_document, list_documents


class FakeNode:
    def __init__(self, properties):
        self.properties = properties


class FakeResult:
    def __init__(self, result_set):
        self.result_set = result_set


class FakeGraph:
    """Captures query calls and returns a canned result set."""

    def __init__(self, result_set):
        self._result_set = result_set
        self.calls: list[tuple[str, dict]] = []

    def query(self, cypher, params=None):
        self.calls.append((cypher, params or {}))
        return FakeResult(self._result_set)


def test_list_documents_returns_node_properties_in_order():
    docs = [
        {"id": "doc-1", "filename": "a.txt", "ingested_at": "2026-01-02T00:00:00Z"},
        {"id": "doc-2", "filename": "b.txt", "ingested_at": "2026-01-01T00:00:00Z"},
    ]
    graph = FakeGraph(result_set=[[FakeNode(d)] for d in docs])

    result = list_documents(graph, limit=10)

    assert [d["id"] for d in result] == ["doc-1", "doc-2"]
    assert [d["display_name"] for d in result] == ["a.txt", "b.txt"]
    cypher, params = graph.calls[0]
    assert "ORDER BY d.ingested_at DESC" in cypher
    assert params == {"limit": 10}


def test_list_documents_default_limit():
    graph = FakeGraph(result_set=[])

    result = list_documents(graph)

    assert result == []
    _, params = graph.calls[0]
    assert params["limit"] == 50


def test_get_document_returns_properties_when_found():
    doc = {"id": "doc-1", "filename": "abc123_report.pdf", "status": "complete"}
    graph = FakeGraph(result_set=[[FakeNode(doc)]])

    result = get_document(graph, "doc-1")

    assert result == doc
    cypher, params = graph.calls[0]
    assert "MATCH (d:Document {id: $doc_id})" in cypher
    assert params == {"doc_id": "doc-1"}


def test_get_document_returns_none_when_not_found():
    graph = FakeGraph(result_set=[])

    assert get_document(graph, "does-not-exist") is None


def test_list_documents_display_name_strips_upload_prefix_but_keeps_stored_filename():
    stored = "f80e0b2664ba474da25043b779e3d04c_Exec-Summary 2017.pdf"
    graph = FakeGraph(result_set=[[FakeNode({"id": "d", "filename": stored})]])

    [doc] = list_documents(graph)

    assert doc["display_name"] == "Exec-Summary 2017.pdf"
    assert doc["filename"] == stored  # untouched - delete locates the file by it
