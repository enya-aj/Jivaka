import shutil
from pathlib import Path
from uuid import uuid4

from typing import Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from jivaka.api import jobs as job_registry
from jivaka.config import get_settings
from jivaka.db.falkor_client import get_graph
from jivaka.db.graph_reader import get_document, get_document_graph, list_documents
from jivaka.ingestion.graph_writer import GraphWriter
from jivaka.ingestion.models import DocType
from jivaka.ingestion.pipeline import IngestionCancelled, ingest_document
from jivaka.retrieval.models import RetrievalResult
from jivaka.retrieval.retriever import Retriever

router = APIRouter()


@router.post("/ingest")
async def ingest_endpoint(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    doc_type: DocType = Form(...),
) -> dict:
    """Saves the upload and kicks off ingestion as a background job rather
    than blocking the request - ingestion can take minutes (LLM calls per
    chunk), so poll GET /jobs/{job_id} for status/progress/result instead of
    waiting on this response."""
    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    dest = upload_dir / f"{uuid4().hex}_{file.filename}"
    with dest.open("wb") as f:
        shutil.copyfileobj(file.file, f)

    job = job_registry.create_job()
    background_tasks.add_task(_run_ingest_job, job.id, dest, doc_type)
    return {"job_id": job.id, "status": job.status}


def _run_ingest_job(job_id: str, path: Path, doc_type: DocType) -> None:
    # Runs in FastAPI's threadpool (BackgroundTasks runs sync callables off
    # the event loop), so the blocking ingest_document call here doesn't
    # stall other requests.
    job_registry.update_job(job_id, status=job_registry.JobStatus.running)

    def on_progress(event: str, chunk_index: int, total_chunks: int) -> None:
        job_registry.record_progress(job_id, event, chunk_index, total_chunks)

    def is_cancelled() -> bool:
        return job_registry.is_cancel_requested(job_id)

    def pause_gate() -> None:
        job_registry.wait_while_paused(job_id)

    try:
        graph = get_graph()
        result = ingest_document(
            path=path,
            doc_type=doc_type,
            graph=graph,
            on_progress=on_progress,
            is_cancelled=is_cancelled,
            pause_gate=pause_gate,
        )
        job_registry.update_job(job_id, status=job_registry.JobStatus.succeeded, result=result)
    except IngestionCancelled as exc:
        if exc.document_id:
            GraphWriter(get_graph()).delete_document_subgraph(exc.document_id)
        job_registry.update_job(job_id, status=job_registry.JobStatus.cancelled)
    except Exception as exc:
        job_registry.update_job(job_id, status=job_registry.JobStatus.failed, error=str(exc))


@router.post("/jobs/{job_id}/cancel")
async def cancel_job_endpoint(job_id: str) -> dict:
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    updated = job_registry.request_cancel(job_id)
    if updated is None:
        raise HTTPException(
            status_code=409, detail=f"Job is already {job.status.value} and can't be cancelled"
        )
    return {"id": updated.id, "status": updated.status, "cancel_requested": updated.cancel_requested}


@router.post("/jobs/{job_id}/pause")
async def pause_job_endpoint(job_id: str) -> dict:
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    updated = job_registry.request_pause(job_id)
    if updated is None:
        raise HTTPException(status_code=409, detail=f"Job is {job.status.value} and can't be paused")
    return {"id": updated.id, "status": updated.status, "pause_requested": updated.pause_requested}


@router.post("/jobs/{job_id}/resume")
async def resume_job_endpoint(job_id: str) -> dict:
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    updated = job_registry.request_resume(job_id)
    if updated is None:
        raise HTTPException(status_code=409, detail=f"Job is {job.status.value} and isn't paused")
    return {"id": updated.id, "status": updated.status, "pause_requested": updated.pause_requested}


@router.get("/jobs/{job_id}")
async def get_job_endpoint(job_id: str) -> dict:
    job = job_registry.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "id": job.id,
        "status": job.status,
        "current_stage": job.current_stage,
        "total_chunks": job.total_chunks,
        "chunk_states": job.chunk_states,
        "eta_seconds": job.eta_seconds,
        "pause_requested": job.pause_requested,
        "result": job.result,
        "error": job.error,
    }


@router.get("/documents")
async def list_documents_endpoint(limit: int = 50) -> list[dict]:
    graph = get_graph()
    return list_documents(graph, limit=limit)


@router.get("/documents/{doc_id}/graph")
async def get_graph_endpoint(doc_id: str) -> dict:
    graph = get_graph()
    dump = get_document_graph(graph, doc_id)
    if dump is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return dump


@router.delete("/documents/{doc_id}")
async def delete_document_endpoint(doc_id: str) -> dict:
    graph = get_graph()
    document = get_document(graph, doc_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found")

    GraphWriter(graph).delete_document_subgraph(doc_id)

    # filename is the on-disk name as saved by /ingest (uuid-prefixed), so
    # this is the same path without needing a separate lookup table.
    settings = get_settings()
    upload_path = Path(settings.upload_dir) / document["filename"]
    upload_path.unlink(missing_ok=True)

    return {"deleted": True, "id": doc_id}


class RetrieveRequest(BaseModel):
    question: str = Field(..., min_length=1)
    # None = search every document; a list (even empty) limits the search.
    doc_ids: Optional[list[str]] = None
    k: Optional[int] = Field(None, ge=1, le=50)


@router.post("/retrieve")
def retrieve_endpoint(request: RetrieveRequest) -> RetrievalResult:
    """Retrieval only, no answer generation - for inspecting and tuning
    what the chat step will be given. A plain (non-async) def on purpose:
    the embedding call and graph queries block, so FastAPI runs this in its
    threadpool instead of on the event loop."""
    retriever = Retriever(get_graph())
    return retriever.retrieve(request.question, doc_ids=request.doc_ids, k=request.k)
