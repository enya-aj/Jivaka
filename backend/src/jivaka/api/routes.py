import shutil
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Query, UploadFile

from jivaka.api import jobs as job_registry
from jivaka.auth.deps import current_user, ingest_user
from jivaka.auth.store import User
from jivaka.config import get_settings
from jivaka.db.falkor_client import get_graph
from jivaka.db.graph_reader import get_document_graph, list_documents
from jivaka.ingestion.extraction.llm_client import describe_extraction_model
from jivaka.ingestion.graph_writer import GraphWriter
from jivaka.ingestion.intake import SUPPORTED_EXTENSIONS
from jivaka.ingestion.models import DocType, is_patient_doc
from jivaka.ingestion.pipeline import IngestionCancelled, NearDuplicateFound, ingest_document
from jivaka.transcripts.summary import stored_summary, summarize_document

router = APIRouter()


def _may_see(user: User, doc_type: object) -> bool:
    """Students never see patient records, not even their filenames."""
    return user.can_see_patient_records or not is_patient_doc(doc_type)


@router.post("/ingest")
async def ingest_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    doc_type: DocType = Form(...),
    user: User = Depends(ingest_user),
) -> dict:
    """Saves the upload and kicks off ingestion as a background job rather
    than blocking the request - ingestion can take minutes (LLM calls per
    chunk), so poll GET /jobs/{job_id} for status/progress/result instead of
    waiting on this response."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix or '(none)'}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"{uuid4().hex}_{file.filename}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    job = job_registry.create_job(
        filename=file.filename or dest.name,
        doc_type=doc_type,
        model=describe_extraction_model(doc_type),
        uploaded_by=user.email,
        uploaded_by_name=user.name,
        path=str(dest),
    )
    background_tasks.add_task(_run_ingest_job, job.id, dest, doc_type)
    return {"job_id": job.id, "status": job.status}


def _may_manage(user: User, owner_email: str) -> bool:
    """Doctors manage their own uploads; admins manage everyone's. Documents
    from before sign-in count as the admin's."""
    return user.is_admin or (bool(owner_email) and owner_email == user.email)


def _run_ingest_job(job_id: str, path: Path, doc_type: DocType, allow_near_duplicate: bool = False) -> None:
    # Runs in FastAPI's threadpool (BackgroundTasks runs sync callables off
    # the event loop), so the blocking ingest_document call here doesn't
    # stall other requests.
    job = job_registry.get_job(job_id)
    if job is None:
        return
    if job.cancel_requested:
        path.unlink(missing_ok=True)
        job_registry.update_job(job_id, status=job_registry.JobStatus.cancelled, progress="")
        return
    job_registry.update_job(job_id, status=job_registry.JobStatus.running, progress="reading file")

    def check_cancel() -> None:
        # Between chunks: park here while paused, then stop if cancelled.
        job_registry.wait_while_paused(job_id)
        if job.cancel_requested:
            raise IngestionCancelled()

    def on_document(doc_id: str) -> None:
        job_registry.update_job(job_id, doc_id=doc_id, progress="splitting into chunks")
        check_cancel()

    def on_progress(done: int, total: int) -> None:
        job_registry.update_job(job_id, progress=f"chunk {done}/{total}")
        check_cancel()

    def on_chunk_event(event: str, index: int, total: int) -> None:
        job_registry.record_chunk_event(job_id, event, index, total)

    def on_stage(stage: str) -> None:
        job_registry.update_job(job_id, progress=stage)
        check_cancel()

    try:
        graph = get_graph()
        result = ingest_document(
            path=path,
            doc_type=doc_type,
            graph=graph,
            on_progress=on_progress,
            on_document=on_document,
            uploaded_by=(job.uploaded_by, job.uploaded_by_name),
            allow_near_duplicate=allow_near_duplicate,
            on_chunk_event=on_chunk_event,
            on_stage=on_stage,
        )
        if result.duplicate:
            # Already ingested from an identical file, so this copy isn't needed.
            path.unlink(missing_ok=True)
        if doc_type == "patient_transcript":
            _summarize_after_ingest(job_id, graph, result.document.id)
        job_registry.update_job(
            job_id, status=job_registry.JobStatus.succeeded, result=result, doc_id=result.document.id
        )
    except IngestionCancelled:
        path.unlink(missing_ok=True)
        job_registry.update_job(job_id, status=job_registry.JobStatus.cancelled, doc_id=None)
    except NearDuplicateFound as exc:
        # Keep the upload until the uploader decides.
        job_registry.update_job(
            job_id, status=job_registry.JobStatus.needs_confirmation, similar=exc.matches, progress=""
        )
    except Exception as exc:
        job_registry.update_job(job_id, status=job_registry.JobStatus.failed, error=str(exc))


def _summarize_after_ingest(job_id: str, graph, doc_id: str) -> None:
    """Writes a new transcript's SOAP summary. A failed summary doesn't fail
    the ingest: the transcript is in the graph, and the summary can be
    retried from the ingest page."""
    rows = graph.query(
        "MATCH (d:Document {id: $id}) RETURN d.summary_status", params={"id": doc_id}
    ).result_set
    if rows and rows[0][0] == "done":
        return  # a duplicate upload of a transcript that already has one
    job_registry.update_job(job_id, progress="writing summary")
    try:
        summarize_document(graph, doc_id)
    except Exception:  # noqa: BLE001 - recorded on the document by summarize_document
        pass


@router.get("/documents/{doc_id}/summary")
async def get_summary_endpoint(doc_id: str, user: User = Depends(current_user)) -> dict:
    rows = get_graph().query(
        "MATCH (d:Document {id: $id}) RETURN d.doc_type, d.summary_status, d.summary, d.summary_error",
        params={"id": doc_id},
    ).result_set
    if not rows or not _may_see(user, rows[0][0]):
        raise HTTPException(status_code=404, detail="Document not found")
    doc_type, status, summary, error = rows[0]
    if doc_type != "patient_transcript":
        raise HTTPException(status_code=400, detail="Only patient conversation transcripts have a summary.")
    return {
        "status": status or "none",
        "summary": stored_summary({"summary": summary}),
        "error": error or "",
    }


@router.post("/documents/{doc_id}/summary")
async def regenerate_summary_endpoint(
    doc_id: str, background_tasks: BackgroundTasks, _: User = Depends(ingest_user)
) -> dict:
    """Writes the transcript's summary again (for example after a failure,
    or after switching OLLAMA_MODEL)."""
    graph = get_graph()
    rows = graph.query(
        "MATCH (d:Document {id: $id}) RETURN d.doc_type, d.summary_status", params={"id": doc_id}
    ).result_set
    if not rows:
        raise HTTPException(status_code=404, detail="Document not found")
    if rows[0][0] != "patient_transcript":
        raise HTTPException(status_code=400, detail="Only patient conversation transcripts have a summary.")
    if rows[0][1] == "running":
        raise HTTPException(status_code=409, detail="A summary is already being written.")
    graph.query("MATCH (d:Document {id: $id}) SET d.summary_status = 'running'", params={"id": doc_id})
    background_tasks.add_task(_summarize_quietly, doc_id)
    return {"status": "running"}


def _summarize_quietly(doc_id: str) -> None:
    try:
        summarize_document(get_graph(), doc_id)
    except Exception:  # noqa: BLE001 - recorded on the document
        pass


@router.get("/models")
async def models_endpoint(_: User = Depends(current_user)) -> dict:
    """Which LLM ingestion uses for each document type, and which one chat
    uses, for the status bar on the ingest page."""
    settings = get_settings()
    return {
        "ingest": {doc_type: describe_extraction_model(doc_type) for doc_type in ("textbook", "patient_record", "patient_transcript")},
        "chat": {"provider": "ollama", "model": settings.ollama_model},
    }


@router.get("/jobs")
async def list_jobs_endpoint(user: User = Depends(current_user)) -> list[dict]:
    """Running ingests plus ones that finished in the last day, newest first."""
    return [job.to_dict() for job in job_registry.list_jobs() if _may_see(user, job.doc_type)]


@router.get("/jobs/{job_id}")
async def get_job_endpoint(job_id: str, user: User = Depends(current_user)) -> dict:
    job = job_registry.get_job(job_id)
    if job is None or not _may_see(user, job.doc_type):
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()


@router.post("/jobs/{job_id}/cancel")
async def cancel_job_endpoint(job_id: str, user: User = Depends(ingest_user)) -> dict:
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not _may_manage(user, job.uploaded_by):
        raise HTTPException(status_code=403, detail="Only the uploader or an admin can cancel this ingest.")
    if job.status == job_registry.JobStatus.needs_confirmation:
        _discard_upload(job)
        job_registry.update_job(job_id, status=job_registry.JobStatus.cancelled)
        return job.to_dict()
    job_registry.request_cancel(job_id)
    return job.to_dict()


@router.post("/jobs/{job_id}/confirm")
async def confirm_job_endpoint(
    job_id: str, background_tasks: BackgroundTasks, user: User = Depends(ingest_user)
) -> dict:
    """Ingests an upload that was held back as very similar to an existing
    document, after the uploader chose "ingest anyway"."""
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not _may_manage(user, job.uploaded_by):
        raise HTTPException(status_code=403, detail="Only the uploader or an admin can decide this.")
    if job.status != job_registry.JobStatus.needs_confirmation or not job.path:
        raise HTTPException(status_code=409, detail="This upload isn't waiting for a decision.")
    job_registry.update_job(job_id, status=job_registry.JobStatus.queued, similar=[], progress="")
    background_tasks.add_task(_run_ingest_job, job.id, Path(job.path), job.doc_type, True)
    return job.to_dict()


def _discard_upload(job: job_registry.Job) -> None:
    if job.path:
        Path(job.path).unlink(missing_ok=True)


@router.post("/jobs/{job_id}/pause")
async def pause_job_endpoint(job_id: str, user: User = Depends(ingest_user)) -> dict:
    """Pauses an ingest after the chunks already being extracted are
    written. Paused ingests still end if the backend restarts."""
    _managed_job(job_id, user)
    return job_registry.request_pause(job_id).to_dict()


@router.post("/jobs/{job_id}/resume")
async def resume_job_endpoint(job_id: str, user: User = Depends(ingest_user)) -> dict:
    _managed_job(job_id, user)
    return job_registry.request_resume(job_id).to_dict()


def _managed_job(job_id: str, user: User) -> job_registry.Job:
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not _may_manage(user, job.uploaded_by):
        raise HTTPException(status_code=403, detail="Only the uploader or an admin can pause or resume this ingest.")
    return job


@router.delete("/jobs/{job_id}")
async def dismiss_job_endpoint(job_id: str, user: User = Depends(ingest_user)) -> dict:
    """Removes a cancelled, failed or finished job from Recent documents.
    Its document, if any, is untouched."""
    existing = job_registry.get_job(job_id)
    if existing is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if not _may_manage(user, existing.uploaded_by):
        raise HTTPException(status_code=403, detail="Only the uploader or an admin can remove this.")
    job = job_registry.dismiss_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job.status == job_registry.JobStatus.needs_confirmation:
        _discard_upload(job)
    if job.status in job_registry.ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail="This ingest is still running. Cancel it first.")
    return {"dismissed": job_id}


@router.get("/documents")
async def list_documents_endpoint(limit: int = 50, user: User = Depends(current_user)) -> list[dict]:
    graph = get_graph()
    docs = [d for d in list_documents(graph, limit=limit) if _may_see(user, d.get("doc_type"))]
    for doc in docs:
        # ingestion_complete is false while a run is in progress or after one
        # was interrupted; documents older than that flag don't carry it.
        doc["status"] = "incomplete" if doc.get("ingestion_complete") is False else "done"
    return docs


@router.delete("/documents/{doc_id}")
async def delete_document_endpoint(doc_id: str, user: User = Depends(ingest_user)) -> dict:
    """Deletes a document (finished or interrupted) with its chunks and
    entities, plus its uploaded file. Shared Definition nodes stay. A
    document an ingest is still writing can't be deleted; cancel it instead."""
    if any(job.doc_id == doc_id for job in job_registry.list_jobs() if job.status in job_registry.ACTIVE_STATUSES):
        raise HTTPException(status_code=409, detail="This document is still being ingested. Cancel the ingest instead.")
    graph = get_graph()
    rows = graph.query(
        "MATCH (d:Document {id: $id}) RETURN d.filename, d.ingested_by", params={"id": doc_id}
    ).result_set
    if not rows:
        raise HTTPException(status_code=404, detail="Document not found")
    if not _may_manage(user, rows[0][1] or ""):
        raise HTTPException(status_code=403, detail="Only the uploader or an admin can delete this document.")
    GraphWriter(graph).delete_document(doc_id)
    filename = rows[0][0]
    if filename:
        # Only a bare name inside the upload folder, never a path elsewhere.
        (Path(get_settings().upload_dir) / Path(filename).name).unlink(missing_ok=True)
    return {"deleted": doc_id}


# The page draws at most this many chunks of a document. Reading a whole
# large document (e.g. a 67k-chunk thesaurus) times out in FalkorDB, and the
# browser's force layout couldn't draw it anyway.
GRAPH_VIEW_MAX_CHUNKS = 100


@router.get("/documents/{doc_id}/graph")
async def get_graph_endpoint(
    doc_id: str,
    max_chunks: int = Query(GRAPH_VIEW_MAX_CHUNKS, ge=1, le=1000),
    user: User = Depends(current_user),
) -> dict:
    graph = get_graph()
    dump = get_document_graph(graph, doc_id, max_chunks=max_chunks)
    if dump is None or not _may_see(user, dump.get("document", {}).get("doc_type")):
        raise HTTPException(status_code=404, detail="Document not found")
    return dump
