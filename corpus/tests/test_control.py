import os
from pathlib import Path

from jivaka_corpus_fetch import control


def test_pause_flag_file_requests_pause(tmp_path: Path):
    flag = tmp_path / ".pause-requested"
    pauser = control.PauseController(flag_path=flag)
    assert pauser.should_pause() is False

    flag.touch()
    pauser._last_flag_check = 0.0  # skip the poll throttle
    assert pauser.should_pause() is True

    pauser.clear_flag()
    assert not flag.exists()


def test_first_signal_pauses_second_aborts(tmp_path: Path):
    pauser = control.PauseController(flag_path=tmp_path / "flag")
    pauser._on_signal(2, None)
    assert pauser.should_pause() is True
    try:
        pauser._on_signal(2, None)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("second signal should abort")


def test_state_round_trip(tmp_path: Path):
    path = tmp_path / "state.json"
    assert control.load_state(path) is None

    filters = {"category": "corpus", "license_class": None, "names": None, "limit": 5}
    control.save_state(filters, "mesh-desc-2026", path)
    state = control.load_state(path)
    assert state["filters"] == filters
    assert state["paused_on"] == "mesh-desc-2026"

    control.clear_state(path)
    assert control.load_state(path) is None


def test_active_run_pid_detects_live_and_stale(tmp_path: Path):
    path = tmp_path / "run.pid"
    assert control.active_run_pid(path) is None

    control.write_pid(path)
    assert control.active_run_pid(path) == os.getpid()

    path.write_text("999999999")
    assert control.active_run_pid(path) is None
    assert not path.exists()
