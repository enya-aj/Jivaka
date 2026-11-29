import enum
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from jivaka.ingestion.models import IngestionResult


class JobStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"
    # Very similar to a document already ingested: waits for the uploader
    # to choose "ingest anyway" (POST /jobs/{id}/confirm) or cancel.
    needs_confirmation = "needs_confirmation"
    # Parked at a chunk boundary until resumed (or cancelled). Still active.
    paused = "paused"


ACTIVE_STATUSES = (JobStatus.queued, JobStatus.running, JobStatus.paused)
PAUSABLE_STATUSES = (JobStatus.queued, JobStatus.running)

# How many finished and upcoming chunks around the ones in progress are sent
# to the page. A whole per-chunk list would be tens of thousands of entries
# for a large document.
CHUNK_WINDOW_DONE = 5
CHUNK_WINDOW_PENDING = 5

# Per-chunk stage -> label shown next to a chunk that is in progress.
STAGE_LABELS = {
    "embedding": "embedding for search",
    "extracting": "extracting entities",
    "writing": "writing to graph",
}


@dataclass
class Job:
    id: str
    filename: str = ""
    doc_type: str = ""
    # The LLM extracting this document, as {"provider", "model"}, fixed when
    # the job is created (settings only change on a backend restart).
    model: Optional[dict] = None
    status: JobStatus = JobStatus.queued
    progress: str = ""
    # Set once the pipeline has written the Document node, so the page can
    # match this job to its (still incomplete) row in GET /documents.
    doc_id: Optional[str] = None
    cancel_requested: bool = False
    # Set by Pause until the pipeline parks at its next chunk boundary,
    # which is when status becomes "paused".
    pause_requested: bool = False
    # Structured progress for the per-chunk checklist. chunk_states holds
    # "pending" / "in_progress" / "done" by chunk order; chunk_stages the
    # current stage of each chunk in progress (several run at once).
    total_chunks: Optional[int] = None
    chunk_states: list[str] = field(default_factory=list)
    chunk_stages: dict[int, str] = field(default_factory=dict)
    chunks_done: int = 0
    # Chunks finished by this run (not reused from an interrupted one) and
    # when the first of them started, for the time estimate.
    chunks_done_this_run: int = 0
    first_chunk_started_at: Optional[float] = None
    result: Optional[IngestionResult] = None
    error: Optional[str] = None
    # Who uploaded the file (Google email and name).
    uploaded_by: str = ""
    uploaded_by_name: str = ""
    # The saved upload, kept while waiting for confirmation.
    path: Optional[str] = None
    # Near-duplicate documents found, for needs_confirmation.
    similar: list = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "doc_type": self.doc_type,
            "model": self.model,
            "status": self.status,
            "progress": self.progress,
            "doc_id": self.doc_id,
            "cancel_requested": self.cancel_requested,
            "pause_requested": self.pause_requested,
            "total_chunks": self.total_chunks,
            "chunks_done": self.chunks_done,
            "chunk_window": self._chunk_window(),
            "eta_seconds": self._eta_seconds(),
            "result": self.result,
            "error": self.error,
            "uploaded_by": self.uploaded_by,
            "uploaded_by_name": self.uploaded_by_name,
            "similar": self.similar,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    def _chunk_window(self) -> list[dict]:
        """The chunks in progress, plus a few finished ones before and
        pending ones after, as [{index, state, stage}] (index 0-based)."""
        states = self.chunk_states
        if not states:
            return []
        active = sorted(self.chunk_stages)
        if active:
            low, high = active[0], active[-1]
        else:
            # Nothing running: centre on the first chunk not yet done.
            low = high = next((i for i, state in enumerate(states) if state != "done"), len(states) - 1)
        indexes = set(active)
        before = [i for i in range(low - 1, -1, -1) if states[i] == "done"][:CHUNK_WINDOW_DONE]
        after = [i for i in range(high + 1, len(states)) if states[i] == "pending"][:CHUNK_WINDOW_PENDING]
        indexes.update(before, after)
        if not active and states[low] != "done":
            indexes.add(low)
        return [
            {"index": i, "state": states[i], "stage": STAGE_LABELS.get(self.chunk_stages.get(i, ""))}
            for i in sorted(indexes)
        ]

    def _eta_seconds(self) -> Optional[float]:
        """Remaining time at this run's average pace so far, or None until a
        chunk has finished."""
        if not self.total_chunks or not self.chunks_done_this_run or self.first_chunk_started_at is None:
            return None
        elapsed = max(time.time() - self.first_chunk_started_at, 0.0)
        remaining = self.total_chunks - self.chunks_done
        return max(elapsed / self.chunks_done_this_run * remaining, 0.0)


# In-memory only: fine for the single backend instance this stack runs today,
# but a restart loses job history (and kills running ingests, whose documents
# then show up as "interrupted") and a second replica wouldn't see it.
_jobs: dict[str, Job] = {}
_lock = threading.Lock()

# Finished jobs are dropped from the listing after this long; the documents
# themselves stay in the graph.
FINISHED_JOB_TTL_SECONDS = 24 * 3600


def create_job(
    filename: str = "",
    doc_type: str = "",
    model: Optional[dict] = None,
    uploaded_by: str = "",
    uploaded_by_name: str = "",
    path: Optional[str] = None,
) -> Job:
    job = Job(
        id=str(uuid.uuid4()),
        filename=filename,
        doc_type=doc_type,
        model=model,
        uploaded_by=uploaded_by,
        uploaded_by_name=uploaded_by_name,
        path=path,
    )
    with _lock:
        _jobs[job.id] = job
    return job


def get_job(job_id: str) -> Optional[Job]:
    return _jobs.get(job_id)


def update_job(job_id: str, **fields) -> None:
    job = _jobs.get(job_id)
    if job is None:
        return
    for key, value in fields.items():
        setattr(job, key, value)
    job.updated_at = time.time()


def record_chunk_event(job_id: str, event: str, index: int = 0, total: int = 0) -> None:
    """Updates a job's per-chunk progress from the pipeline's on_chunk_event
    callback, which extraction worker threads call too, hence the lock.

    Events: "chunk_count" (total known; index unused), "resumed" (chunk
    reused from an interrupted run), "embedding" / "extracting" / "writing"
    (chunk in progress at that stage) and "done". index is the 0-based
    chunk order."""
    job = _jobs.get(job_id)
    if job is None:
        return
    with _lock:
        if event == "chunk_count":
            job.total_chunks = total
            job.chunk_states = ["pending"] * total
            job.chunk_stages = {}
            job.chunks_done = 0
            job.chunks_done_this_run = 0
            job.first_chunk_started_at = None
        elif 0 <= index < len(job.chunk_states):
            if event in ("resumed", "done"):
                if job.chunk_states[index] != "done":
                    job.chunks_done += 1
                    if event == "done":
                        job.chunks_done_this_run += 1
                job.chunk_states[index] = "done"
                job.chunk_stages.pop(index, None)
            elif event in STAGE_LABELS:
                if job.first_chunk_started_at is None:
                    job.first_chunk_started_at = time.time()
                job.chunk_states[index] = "in_progress"
                job.chunk_stages[index] = event
        job.updated_at = time.time()


def list_jobs(now: Optional[float] = None) -> list[Job]:
    """Active jobs plus jobs that finished within the TTL, newest first."""
    now = time.time() if now is None else now
    with _lock:
        for job_id in [
            j.id
            for j in _jobs.values()
            if j.status not in ACTIVE_STATUSES and now - j.updated_at > FINISHED_JOB_TTL_SECONDS
        ]:
            expired = _jobs.pop(job_id)
            if expired.status == JobStatus.needs_confirmation and expired.path:
                # Nobody chose; drop the upload that was waiting.
                Path(expired.path).unlink(missing_ok=True)
        jobs = list(_jobs.values())
    return sorted(jobs, key=lambda j: j.created_at, reverse=True)


def request_cancel(job_id: str) -> Optional[Job]:
    """Asks a queued/running job to stop. The ingest checks the flag between
    chunks, so it stops after the chunk it is on and removes what it wrote."""
    job = _jobs.get(job_id)
    if job is None:
        return None
    if job.status in ACTIVE_STATUSES:
        update_job(job_id, cancel_requested=True)
    return job


def request_pause(job_id: str) -> Optional[Job]:
    """Asks a queued/running job to pause. Extractions already running
    finish and are written, then the ingest parks until resumed. Returns
    None if there is no such job; a job that can't pause is returned
    unchanged."""
    job = _jobs.get(job_id)
    if job is None:
        return None
    if job.status in PAUSABLE_STATUSES and not job.cancel_requested:
        update_job(job_id, pause_requested=True)
    return job


def request_resume(job_id: str) -> Optional[Job]:
    """Lifts a pause, whether requested or already in effect."""
    job = _jobs.get(job_id)
    if job is None:
        return None
    if job.pause_requested or job.status == JobStatus.paused:
        update_job(job_id, pause_requested=False)
    return job


def wait_while_paused(job_id: str, poll_seconds: float = 0.5) -> None:
    """Called by the ingest between chunks. Returns at once unless a pause
    was requested; otherwise marks the job paused and blocks until it is
    resumed or cancelled. A paused ingest lives in memory only, so a backend
    restart ends it like a running one (re-upload the file to continue)."""
    job = _jobs.get(job_id)
    if job is None or not job.pause_requested:
        return
    update_job(job_id, status=JobStatus.paused)
    while job.pause_requested and not job.cancel_requested:
        time.sleep(poll_seconds)
    update_job(job_id, status=JobStatus.running, pause_requested=False)


def dismiss_job(job_id: str) -> Optional[Job]:
    """Removes a finished (succeeded, failed or cancelled) job from the
    listing. Returns the job, or None if there is no such job. Active jobs
    are left in place and returned unchanged; cancel them first."""
    with _lock:
        job = _jobs.get(job_id)
        if job is not None and job.status not in ACTIVE_STATUSES:
            del _jobs[job_id]
    return job
