import threading

from fastapi.testclient import TestClient

from jivaka.api import routes
from jivaka.api.jobs import get_job
from jivaka.ingestion.models import Document, IngestionResult
from jivaka.main import app


def _result(filename: str) -> IngestionResult:
    return IngestionResult(
        document=Document(filename=filename, doc_type="textbook", source_hash="h"),
        chunk_count=3,
        entity_count=0,
        relation_count=0,
        definitions_matched=0,
        definitions_missing=0,
        ocr_pages_used=0,
        elapsed_seconds=0.1,
    )


def _upload(client: TestClient, name: str = "notes.txt") -> str:
    response = client.post(
        "/ingest", files={"file": (name, b"some text", "text/plain")}, data={"doc_type": "textbook"}
    )
    assert response.status_code == 200
    return response.json()["job_id"]


def test_ingest_job_reports_document_and_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "get_settings", lambda: type("S", (), {"upload_dir": str(tmp_path)})())
    monkeypatch.setattr(routes, "get_graph", lambda: None)
    seen = {}

    def fake_ingest(path, doc_type, graph, on_progress, on_document, **kwargs):
        result = _result(path.name)
        on_document(result.document.id)
        seen["after_document"] = get_job(job_ids[0]).to_dict()
        on_progress(0, 3)
        on_progress(2, 3)
        seen["after_progress"] = get_job(job_ids[0]).to_dict()
        on_progress(3, 3)
        return result

    job_ids = []
    original_create = routes.job_registry.create_job

    def tracking_create(**kwargs):
        job = original_create(**kwargs)
        job_ids.append(job.id)
        return job

    monkeypatch.setattr(routes.job_registry, "create_job", tracking_create)
    monkeypatch.setattr(routes, "ingest_document", fake_ingest)
    client = TestClient(app)

    job_id = _upload(client)

    assert seen["after_document"]["status"] == "running"
    assert seen["after_document"]["filename"] == "notes.txt"
    assert seen["after_document"]["doc_id"]
    assert seen["after_progress"]["progress"] == "chunk 2/3"
    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "succeeded"
    assert job["doc_id"] == job["result"]["document"]["id"]
    assert job_id in [j["id"] for j in client.get("/jobs").json()]


def test_cancel_stops_a_running_ingest(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "get_graph", lambda: None)
    started = threading.Event()
    release = threading.Event()

    def fake_ingest(path, doc_type, graph, on_progress, on_document, **kwargs):
        on_document("doc-1")
        started.set()
        release.wait(5)
        on_progress(1, 100)  # raises IngestionCancelled once cancel is requested
        raise AssertionError("should have been cancelled")

    monkeypatch.setattr(routes, "ingest_document", fake_ingest)
    client = TestClient(app)
    job = routes.job_registry.create_job(filename="Thesaurus.txt", doc_type="textbook")
    upload = tmp_path / "upload.txt"
    upload.write_text("x")

    worker = threading.Thread(target=routes._run_ingest_job, args=(job.id, upload, "textbook"))
    worker.start()
    assert started.wait(5)

    response = client.post(f"/jobs/{job.id}/cancel")
    assert response.json()["cancel_requested"] is True
    release.set()
    worker.join(5)

    final = client.get(f"/jobs/{job.id}").json()
    assert final["status"] == "cancelled"
    assert final["doc_id"] is None
    assert not upload.exists()


def test_cancel_unknown_job_is_404():
    assert TestClient(app).post("/jobs/nope/cancel").status_code == 404


def test_documents_carry_a_status(monkeypatch):
    monkeypatch.setattr(routes, "get_graph", lambda: None)
    monkeypatch.setattr(
        routes,
        "list_documents",
        lambda graph, limit: [
            {"id": "a", "ingestion_complete": True},
            {"id": "b", "ingestion_complete": False},
            {"id": "c"},
        ],
    )

    docs = TestClient(app).get("/documents").json()

    assert [d["status"] for d in docs] == ["done", "incomplete", "done"]


def test_ingest_rejects_unsupported_file_type(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "get_settings", lambda: type("S", (), {"upload_dir": str(tmp_path)})())
    client = TestClient(app)

    response = client.post(
        "/ingest", files={"file": ("slides.pptx", b"x", "application/octet-stream")}, data={"doc_type": "textbook"}
    )

    assert response.status_code == 400
    assert "Unsupported file type '.pptx'" in response.json()["detail"]
    assert list(tmp_path.iterdir()) == []


class _FakeDeleteGraph:
    def __init__(self, filename="doc.pdf"):
        self.filename = filename
        self.queries = []

    def query(self, cypher, params=None):
        self.queries.append(cypher)
        rows = [] if self.filename is None else [[self.filename, None]]
        return type("R", (), {"result_set": rows if "RETURN d.filename" in cypher else []})()


def _upload_dir(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "get_settings", lambda: type("S", (), {"upload_dir": str(tmp_path)})())


def test_delete_removes_a_document_and_its_upload(monkeypatch, tmp_path):
    _upload_dir(monkeypatch, tmp_path)
    (tmp_path / "abc_doc.pdf").write_bytes(b"x")
    (tmp_path / "other.pdf").write_bytes(b"x")
    graph = _FakeDeleteGraph(filename="abc_doc.pdf")
    monkeypatch.setattr(routes, "get_graph", lambda: graph)

    response = TestClient(app).delete("/documents/doc-1")

    assert response.status_code == 200
    assert any("DETACH DELETE d" in q for q in graph.queries)
    assert [p.name for p in tmp_path.iterdir()] == ["other.pdf"]


def test_delete_refuses_missing_and_running_documents(monkeypatch, tmp_path):
    _upload_dir(monkeypatch, tmp_path)
    client = TestClient(app)
    graph = _FakeDeleteGraph(filename=None)
    monkeypatch.setattr(routes, "get_graph", lambda: graph)
    assert client.delete("/documents/doc-1").status_code == 404
    assert not any("DETACH DELETE" in q for q in graph.queries)

    job = routes.job_registry.create_job(filename="big.pdf", doc_type="textbook")
    routes.job_registry.update_job(job.id, status=routes.job_registry.JobStatus.running, doc_id="doc-running")
    graph = _FakeDeleteGraph()
    monkeypatch.setattr(routes, "get_graph", lambda: graph)
    response = client.delete("/documents/doc-running")
    assert response.status_code == 409
    assert "Cancel" in response.json()["detail"]
    assert not any("DETACH DELETE" in q for q in graph.queries)
    routes.job_registry.update_job(job.id, status=routes.job_registry.JobStatus.cancelled)


def test_dismiss_removes_finished_jobs_only():
    client = TestClient(app)
    registry = routes.job_registry
    cancelled = registry.create_job(filename="a.txt", doc_type="textbook")
    registry.update_job(cancelled.id, status=registry.JobStatus.cancelled)
    running = registry.create_job(filename="b.txt", doc_type="textbook")
    registry.update_job(running.id, status=registry.JobStatus.running)

    assert client.delete(f"/jobs/{cancelled.id}").status_code == 200
    assert registry.get_job(cancelled.id) is None
    assert client.delete(f"/jobs/{running.id}").status_code == 409
    assert registry.get_job(running.id) is not None
    assert client.delete("/jobs/nope").status_code == 404
    registry.update_job(running.id, status=registry.JobStatus.cancelled)


def test_models_endpoint_reports_each_doc_type(monkeypatch):
    from jivaka.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "ingest_llm_provider", "openrouter")
    monkeypatch.setattr(settings, "openrouter_model", "vendor/free-model:free")
    monkeypatch.setattr(settings, "openrouter_for_patient_records", False)
    monkeypatch.setattr(settings, "ollama_model", "llama3")

    body = TestClient(app).get("/models").json()

    assert body["ingest"]["textbook"] == {"provider": "openrouter", "model": "vendor/free-model:free"}
    assert body["ingest"]["patient_record"] == {"provider": "ollama", "model": "llama3"}
    assert body["chat"] == {"provider": "ollama", "model": "llama3"}


def _as(user):
    from jivaka.auth import deps

    app.dependency_overrides[deps.current_user] = lambda: user


def test_near_duplicate_waits_then_ingests_on_confirm(monkeypatch, tmp_path):
    from jivaka.auth.store import User
    from jivaka.ingestion.pipeline import NearDuplicateFound

    monkeypatch.setattr(routes, "get_settings", lambda: type("S", (), {"upload_dir": str(tmp_path)})())
    monkeypatch.setattr(routes, "get_graph", lambda: None)
    calls = []

    def fake_ingest(path, doc_type, graph, on_progress, on_document, uploaded_by, allow_near_duplicate, **_):
        calls.append((uploaded_by, allow_near_duplicate))
        if not allow_near_duplicate:
            raise NearDuplicateFound([{"id": "old", "filename": "book.pdf", "similarity": 0.95}])
        return _result(path.name)

    monkeypatch.setattr(routes, "ingest_document", fake_ingest)
    doctor = User(email="doc@gmail.com", name="Dr Doc", role="doctor")
    other = User(email="other@gmail.com", name="Other", role="doctor")
    client = TestClient(app)
    try:
        _as(doctor)
        job_id = _upload(client, "book-2nd-edition.txt")
        job = client.get(f"/jobs/{job_id}").json()
        assert job["status"] == "needs_confirmation"
        assert job["similar"][0]["id"] == "old"
        assert job["uploaded_by"] == "doc@gmail.com"
        assert len(list(tmp_path.iterdir())) == 1  # upload kept while waiting

        _as(other)
        assert client.post(f"/jobs/{job_id}/confirm").status_code == 403

        _as(doctor)
        assert client.post(f"/jobs/{job_id}/confirm").status_code == 200
        assert client.get(f"/jobs/{job_id}").json()["status"] == "succeeded"
        assert calls == [(("doc@gmail.com", "Dr Doc"), False), (("doc@gmail.com", "Dr Doc"), True)]
        assert client.post(f"/jobs/{job_id}/confirm").status_code == 409
    finally:
        app.dependency_overrides.clear()


def test_cancelling_a_held_upload_deletes_it(monkeypatch, tmp_path):
    upload = tmp_path / "held.txt"
    upload.write_text("x")
    job = routes.job_registry.create_job(filename="held.txt", doc_type="textbook", path=str(upload))
    routes.job_registry.update_job(job.id, status=routes.job_registry.JobStatus.needs_confirmation)

    assert TestClient(app).post(f"/jobs/{job.id}/cancel").json()["status"] == "cancelled"
    assert not upload.exists()


def test_doctors_delete_only_their_own_documents(monkeypatch, tmp_path):
    from jivaka.auth.store import User

    _upload_dir(monkeypatch, tmp_path)

    class OwnedGraph(_FakeDeleteGraph):
        def __init__(self, owner):
            super().__init__("abc_doc.pdf")
            self.owner = owner

        def query(self, cypher, params=None):
            self.queries.append(cypher)
            rows = [[self.filename, self.owner]] if "RETURN d.filename" in cypher else []
            return type("R", (), {"result_set": rows})()

    client = TestClient(app)
    try:
        _as(User(email="doc@gmail.com", name="", role="doctor"))
        monkeypatch.setattr(routes, "get_graph", lambda: OwnedGraph("other@gmail.com"))
        assert client.delete("/documents/doc-1").status_code == 403
        # Documents from before sign-in belong to the admin.
        monkeypatch.setattr(routes, "get_graph", lambda: OwnedGraph(None))
        assert client.delete("/documents/doc-1").status_code == 403
        monkeypatch.setattr(routes, "get_graph", lambda: OwnedGraph("doc@gmail.com"))
        assert client.delete("/documents/doc-1").status_code == 200
    finally:
        app.dependency_overrides.clear()


def test_pause_parks_the_ingest_until_resumed(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "get_graph", lambda: None)
    started = threading.Event()
    release = threading.Event()
    passed_boundary = threading.Event()

    def fake_ingest(path, doc_type, graph, on_progress, on_document, on_chunk_event, **_):
        on_document("doc-1")
        on_chunk_event("chunk_count", 0, 3)
        on_chunk_event("extracting", 0, 0)
        started.set()
        release.wait(5)
        on_chunk_event("done", 0, 0)
        on_progress(1, 3)  # chunk boundary: blocks here while paused
        passed_boundary.set()
        return _result(path.name)

    monkeypatch.setattr(routes, "ingest_document", fake_ingest)
    client = TestClient(app)
    job = routes.job_registry.create_job(filename="book.txt", doc_type="textbook")
    upload = tmp_path / "upload.txt"
    upload.write_text("x")

    worker = threading.Thread(target=routes._run_ingest_job, args=(job.id, upload, "textbook"))
    worker.start()
    assert started.wait(5)
    running = client.get(f"/jobs/{job.id}").json()
    assert running["chunk_window"][0] == {"index": 0, "state": "in_progress", "stage": "extracting entities"}

    assert client.post(f"/jobs/{job.id}/pause").json()["pause_requested"] is True
    release.set()
    for _ in range(50):
        if client.get(f"/jobs/{job.id}").json()["status"] == "paused":
            break
        threading.Event().wait(0.1)
    paused = client.get(f"/jobs/{job.id}").json()
    assert paused["status"] == "paused"
    assert paused["chunks_done"] == 1
    assert not passed_boundary.is_set()

    client.post(f"/jobs/{job.id}/resume")
    worker.join(5)
    assert passed_boundary.is_set()
    assert client.get(f"/jobs/{job.id}").json()["status"] == "succeeded"


def test_cancel_ends_a_paused_ingest(monkeypatch, tmp_path):
    monkeypatch.setattr(routes, "get_graph", lambda: None)
    paused_now = threading.Event()

    def fake_ingest(path, doc_type, graph, on_progress, on_document, **_):
        routes.job_registry.request_pause(job.id)
        paused_now.set()
        on_document("doc-1")  # parks, then raises IngestionCancelled
        raise AssertionError("should have been cancelled")

    monkeypatch.setattr(routes, "ingest_document", fake_ingest)
    client = TestClient(app)
    job = routes.job_registry.create_job(filename="book.txt", doc_type="textbook")
    upload = tmp_path / "upload.txt"
    upload.write_text("x")

    worker = threading.Thread(target=routes._run_ingest_job, args=(job.id, upload, "textbook"))
    worker.start()
    assert paused_now.wait(5)
    for _ in range(50):
        if client.get(f"/jobs/{job.id}").json()["status"] == "paused":
            break
        threading.Event().wait(0.1)
    client.post(f"/jobs/{job.id}/cancel")
    worker.join(5)
    assert client.get(f"/jobs/{job.id}").json()["status"] == "cancelled"
