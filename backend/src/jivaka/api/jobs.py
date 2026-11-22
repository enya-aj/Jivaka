import enum
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from jivaka.ingestion.models import IngestionResult


class JobStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"
    paused = "paused"


# A paused job is parked at a chunk boundary and can still be cancelled.
CANCELLABLE_STATUSES = (JobStatus.queued, JobStatus.running, JobStatus.paused)
PAUSABLE_STATUSES = (JobStatus.queued, JobStatus.running)


# event -> human-readable stage label, for the "embedding"/"extracting"/"linking"/"writing"
# per-chunk events. "loading"/"chunking" are document-level phases (before any
# chunk exists) and are handled separately in record_progress.
_STAGE_LABELS = {
    "loading": "loading document",
    "chunking": "chunking",
    "embedding": "embedding for search",
    "extracting": "extracting entities",
    "linking": "linking definitions",
    "writing": "writing to graph",
    "summarizing": "writing summary",
}


@dataclass
class Job:
    id: str
    status: JobStatus = JobStatus.queued
    total_chunks: Optional[int] = None
    # "pending" | "in_progress" | "done", index = chunk order (0-based)
    chunk_states: list[str] = field(default_factory=list)
    current_stage: Optional[str] = None
    # completed chunks' durations in seconds, used to estimate eta_seconds
    chunk_durations: list[float] = field(default_factory=list)
    eta_seconds: Optional[float] = None
    cancel_requested: bool = False
    pause_requested: bool = False
    result: Optional[IngestionResult] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    _chunk_started_at: Optional[float] = field(default=None, repr=False)
    # Set = free to run. Cleared while a pause is requested, so the pipeline
    # thread parked in wait_while_paused wakes the instant it's resumed.
    _resume: threading.Event = field(default_factory=threading.Event, repr=False)

    def __post_init__(self) -> None:
        self._resume.set()


# In-memory only: fine for the single backend instance this stack runs today,
# but a restart loses job history and a second replica wouldn't see it.
_jobs: dict[str, Job] = {}


def create_job() -> Job:
    job = Job(id=str(uuid.uuid4()))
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


def request_cancel(job_id: str) -> Optional[Job]:
    """Flags a job for cooperative cancellation - the pipeline checks this
    at chunk boundaries (see pipeline.py's is_cancelled callback) rather
    than being interrupted mid-call. Returns the job, or None if it doesn't
    exist or isn't in a cancellable state (caller decides what that means)."""
    job = _jobs.get(job_id)
    if job is None or job.status not in CANCELLABLE_STATUSES:
        return None
    job.cancel_requested = True
    job._resume.set()  # wake a paused job so it can notice the cancel
    job.updated_at = time.time()
    return job


def request_pause(job_id: str) -> Optional[Job]:
    """Asks a job to pause at its next chunk boundary (an in-flight chunk
    always finishes first). status flips to "paused" only once the pipeline
    thread actually parks - until then pause_requested is what the UI shows
    as "pausing". Idempotent. None if unknown or not pausable."""
    job = _jobs.get(job_id)
    if job is None:
        return None
    if job.status == JobStatus.paused or job.pause_requested:
        return job
    if job.status not in PAUSABLE_STATUSES:
        return None
    job.pause_requested = True
    job._resume.clear()
    job.updated_at = time.time()
    return job


def request_resume(job_id: str) -> Optional[Job]:
    """Lifts a pause (requested or in effect). None if unknown or the job
    isn't paused/pausing."""
    job = _jobs.get(job_id)
    if job is None or not (job.pause_requested or job.status == JobStatus.paused):
        return None
    job.pause_requested = False
    if job.status == JobStatus.paused:
        job.status = JobStatus.running
    job._resume.set()
    job.updated_at = time.time()
    return job


def wait_while_paused(job_id: str) -> None:
    """Called by the pipeline at chunk boundaries. Returns immediately unless
    a pause was requested; otherwise parks this thread (marking the job
    "paused") until resumed or cancelled. Parked threads keep all in-memory
    state, which is also why a paused job doesn't survive a backend restart."""
    job = _jobs.get(job_id)
    if job is None or not job.pause_requested:
        return
    job.status = JobStatus.paused
    job.updated_at = time.time()
    while job.pause_requested and not job.cancel_requested:
        job._resume.wait(timeout=0.5)
    if job.status == JobStatus.paused:
        job.status = JobStatus.running
    job.pause_requested = False
    job.updated_at = time.time()


def is_cancel_requested(job_id: str) -> bool:
    job = _jobs.get(job_id)
    return bool(job and job.cancel_requested)


def record_progress(job_id: str, event: str, chunk_index: int, total_chunks: int) -> None:
    """State machine driving Job's structured progress fields, fed by
    pipeline.py's on_progress callback. Kept here (not inline where it's
    called from) so it's unit-testable without any network/pipeline
    involvement."""
    job = _jobs.get(job_id)
    if job is None:
        return

    if event == "chunk_count":
        job.total_chunks = total_chunks
        job.chunk_states = ["pending"] * total_chunks
    elif event in ("loading", "chunking", "summarizing"):
        job.current_stage = _STAGE_LABELS[event]
    elif event in ("embedding", "extracting", "linking", "writing"):
        idx = chunk_index - 1
        if job.chunk_states and 0 <= idx < len(job.chunk_states):
            if job.chunk_states[idx] != "in_progress":
                job.chunk_states[idx] = "in_progress"
                job._chunk_started_at = time.time()
        job.current_stage = _STAGE_LABELS[event]
    elif event == "chunk_done":
        idx = chunk_index - 1
        if job.chunk_states and 0 <= idx < len(job.chunk_states):
            job.chunk_states[idx] = "done"
        if job._chunk_started_at is not None:
            job.chunk_durations.append(time.time() - job._chunk_started_at)
            job._chunk_started_at = None
        remaining = total_chunks - chunk_index
        if job.chunk_durations and remaining > 0:
            average = sum(job.chunk_durations) / len(job.chunk_durations)
            job.eta_seconds = average * remaining
        else:
            job.eta_seconds = 0.0

    job.updated_at = time.time()
