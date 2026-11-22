import jivaka.api.jobs as jobs_module
from jivaka.api.jobs import (
    JobStatus,
    create_job,
    get_job,
    is_cancel_requested,
    record_progress,
    request_cancel,
    request_pause,
    request_resume,
    update_job,
    wait_while_paused,
)
import threading
import time


def test_create_job_starts_queued_and_is_retrievable():
    job = create_job()

    assert job.status == JobStatus.queued
    assert get_job(job.id) is job


def test_update_job_sets_fields_and_bumps_updated_at():
    job = create_job()
    original_updated_at = job.updated_at

    update_job(job.id, status=JobStatus.running, current_stage="extracting entities")

    assert job.status == JobStatus.running
    assert job.current_stage == "extracting entities"
    assert job.updated_at >= original_updated_at


def test_update_unknown_job_is_a_noop():
    update_job("does-not-exist", status=JobStatus.failed)  # must not raise

    assert get_job("does-not-exist") is None


def test_get_job_unknown_returns_none():
    assert get_job("nope-nope-nope") is None


def test_record_progress_chunk_count_initializes_chunk_states():
    job = create_job()

    record_progress(job.id, "chunk_count", 0, 3)

    assert job.total_chunks == 3
    assert job.chunk_states == ["pending", "pending", "pending"]


def test_record_progress_loading_and_chunking_set_stage_only():
    job = create_job()

    record_progress(job.id, "loading", 0, 0)
    assert job.current_stage == "loading document"
    assert job.total_chunks is None

    record_progress(job.id, "chunking", 0, 0)
    assert job.current_stage == "chunking"


def test_record_progress_extracting_marks_in_progress_and_sets_stage():
    job = create_job()
    record_progress(job.id, "chunk_count", 0, 2)

    record_progress(job.id, "extracting", 1, 2)

    assert job.chunk_states == ["in_progress", "pending"]
    assert job.current_stage == "extracting entities"


def test_record_progress_linking_and_writing_update_stage_without_resetting_chunk_start():
    job = create_job()
    record_progress(job.id, "chunk_count", 0, 1)
    record_progress(job.id, "extracting", 1, 1)
    started_at = job._chunk_started_at

    record_progress(job.id, "linking", 1, 1)
    assert job.current_stage == "linking definitions"
    assert job.chunk_states == ["in_progress"]
    assert job._chunk_started_at == started_at  # not reset on later stage calls for the same chunk

    record_progress(job.id, "writing", 1, 1)
    assert job.current_stage == "writing to graph"
    assert job._chunk_started_at == started_at


def test_record_progress_chunk_done_marks_done_records_duration_and_eta(monkeypatch):
    job = create_job()
    record_progress(job.id, "chunk_count", 0, 2)

    # extracting: [_chunk_started_at, updated_at] then chunk_done: [duration calc, updated_at]
    times = iter([100.0, 100.0, 105.0, 105.0])
    monkeypatch.setattr(jobs_module.time, "time", lambda: next(times))

    record_progress(job.id, "extracting", 1, 2)
    record_progress(job.id, "chunk_done", 1, 2)

    assert job.chunk_states == ["done", "pending"]
    assert job.chunk_durations == [5.0]
    assert job.eta_seconds == 5.0  # avg(5.0) * 1 remaining chunk
    assert job._chunk_started_at is None  # reset after being consumed


def test_record_progress_eta_uses_running_average_of_completed_chunks(monkeypatch):
    job = create_job()
    record_progress(job.id, "chunk_count", 0, 3)

    # chunk 1: started 0, done at 10 (duration 10) - two time.time() calls each side
    # chunk 2: started 10, done at 20 (duration 10)
    times = iter([0.0, 0.0, 10.0, 10.0, 10.0, 10.0, 20.0, 20.0])
    monkeypatch.setattr(jobs_module.time, "time", lambda: next(times))

    record_progress(job.id, "extracting", 1, 3)
    record_progress(job.id, "chunk_done", 1, 3)
    record_progress(job.id, "extracting", 2, 3)
    record_progress(job.id, "chunk_done", 2, 3)

    assert job.chunk_durations == [10.0, 10.0]
    assert job.eta_seconds == 10.0  # avg(10,10) * 1 remaining chunk (chunk 3)


def test_record_progress_last_chunk_done_gives_zero_eta(monkeypatch):
    job = create_job()
    record_progress(job.id, "chunk_count", 0, 1)

    times = iter([0.0, 0.0, 5.0, 5.0])
    monkeypatch.setattr(jobs_module.time, "time", lambda: next(times))

    record_progress(job.id, "extracting", 1, 1)
    record_progress(job.id, "chunk_done", 1, 1)

    assert job.chunk_states == ["done"]
    assert job.eta_seconds == 0.0


def test_record_progress_on_unknown_job_is_a_noop():
    record_progress("does-not-exist", "chunk_count", 0, 5)  # must not raise
    assert get_job("does-not-exist") is None


def test_request_cancel_on_running_job_sets_flag():
    job = create_job()
    update_job(job.id, status=JobStatus.running)

    result = request_cancel(job.id)

    assert result is job
    assert job.cancel_requested is True
    assert is_cancel_requested(job.id) is True


def test_request_cancel_on_queued_job_is_allowed():
    job = create_job()  # starts queued

    result = request_cancel(job.id)

    assert result is job
    assert job.cancel_requested is True


def test_request_cancel_on_terminal_job_is_rejected():
    job = create_job()
    update_job(job.id, status=JobStatus.succeeded)

    result = request_cancel(job.id)

    assert result is None
    assert job.cancel_requested is False
    assert is_cancel_requested(job.id) is False


def test_request_cancel_on_unknown_job_returns_none():
    assert request_cancel("does-not-exist") is None


def test_is_cancel_requested_defaults_false():
    job = create_job()
    assert is_cancel_requested(job.id) is False


def test_is_cancel_requested_unknown_job_returns_false():
    assert is_cancel_requested("does-not-exist") is False


def test_record_progress_summarizing_sets_stage_only():
    job = create_job()
    record_progress(job.id, "summarizing", 0, 3)
    assert job.current_stage == "writing summary"


def test_request_pause_marks_requested_but_not_yet_paused():
    job = create_job()
    update_job(job.id, status=JobStatus.running)

    assert request_pause(job.id) is job
    assert job.pause_requested is True
    assert job.status == JobStatus.running  # only flips once the pipeline actually parks


def test_request_pause_is_idempotent_and_rejects_terminal_jobs():
    job = create_job()
    update_job(job.id, status=JobStatus.running)
    request_pause(job.id)
    assert request_pause(job.id) is job

    done = create_job()
    update_job(done.id, status=JobStatus.succeeded)
    assert request_pause(done.id) is None
    assert request_pause("does-not-exist") is None


def test_wait_while_paused_returns_immediately_when_no_pause_requested():
    job = create_job()
    update_job(job.id, status=JobStatus.running)
    wait_while_paused(job.id)  # must not block
    assert job.status == JobStatus.running


def test_wait_while_paused_parks_then_resumes():
    job = create_job()
    update_job(job.id, status=JobStatus.running)
    request_pause(job.id)

    finished = threading.Event()
    threading.Thread(target=lambda: (wait_while_paused(job.id), finished.set()), daemon=True).start()

    deadline = time.time() + 2
    while job.status != JobStatus.paused and time.time() < deadline:
        time.sleep(0.01)
    assert job.status == JobStatus.paused
    assert not finished.is_set()  # genuinely parked

    assert request_resume(job.id) is job
    assert finished.wait(timeout=2)
    assert job.status == JobStatus.running
    assert job.pause_requested is False


def test_cancel_wakes_a_paused_job():
    job = create_job()
    update_job(job.id, status=JobStatus.running)
    request_pause(job.id)

    finished = threading.Event()
    threading.Thread(target=lambda: (wait_while_paused(job.id), finished.set()), daemon=True).start()
    deadline = time.time() + 2
    while job.status != JobStatus.paused and time.time() < deadline:
        time.sleep(0.01)

    assert request_cancel(job.id) is job  # paused jobs are cancellable
    assert finished.wait(timeout=2)
    assert job.cancel_requested is True


def test_request_resume_rejects_jobs_that_are_not_paused():
    job = create_job()
    update_job(job.id, status=JobStatus.running)
    assert request_resume(job.id) is None
    assert request_resume("does-not-exist") is None
