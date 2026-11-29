"""Pause/resume plumbing for `fetch.py run`.

A run can be paused three ways, all of which end the same way - the
current file's `.part` is kept, the manifest is saved, and the run's
filters are written to STATE_PATH so `fetch.py resume` can pick up:
  - Ctrl+C once (a second Ctrl+C aborts immediately)
  - SIGTERM (e.g. `kill <pid>`)
  - `fetch.py pause` from another shell, which drops PAUSE_FLAG_PATH
"""

import json
import os
import signal
import time
from pathlib import Path
from typing import Any, Optional

from jivaka_corpus_fetch.models import utcnow_iso

CORPUS_ROOT = Path(__file__).resolve().parent.parent
PAUSE_FLAG_PATH = CORPUS_ROOT / ".pause-requested"
STATE_PATH = CORPUS_ROOT / ".fetch-state.json"
PID_PATH = CORPUS_ROOT / ".fetch-run.pid"

FLAG_POLL_SECONDS = 0.5


class PauseController:
    """Answers "should the run pause now?" - cheap enough to call per chunk."""

    def __init__(self, flag_path: Path = PAUSE_FLAG_PATH) -> None:
        self.flag_path = flag_path
        self.requested = False
        self._last_flag_check = 0.0

    def install_signal_handlers(self) -> None:
        signal.signal(signal.SIGINT, self._on_signal)
        signal.signal(signal.SIGTERM, self._on_signal)

    def _on_signal(self, signum, frame) -> None:
        if self.requested:
            # Second Ctrl+C: the user wants out now, not after the next chunk.
            raise KeyboardInterrupt
        self.requested = True

    def should_pause(self) -> bool:
        if not self.requested:
            now = time.monotonic()
            if now - self._last_flag_check >= FLAG_POLL_SECONDS:
                self._last_flag_check = now
                self.requested = self.flag_path.exists()
        return self.requested

    def clear_flag(self) -> None:
        self.flag_path.unlink(missing_ok=True)


def save_state(filters: dict[str, Any], paused_on: Optional[str], path: Path = STATE_PATH) -> None:
    path.write_text(
        json.dumps({"filters": filters, "paused_on": paused_on, "paused_at": utcnow_iso()}, indent=2),
        encoding="utf-8",
    )


def load_state(path: Path = STATE_PATH) -> Optional[dict[str, Any]]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def clear_state(path: Path = STATE_PATH) -> None:
    path.unlink(missing_ok=True)


def write_pid(path: Path = PID_PATH) -> None:
    path.write_text(str(os.getpid()), encoding="utf-8")


def clear_pid(path: Path = PID_PATH) -> None:
    path.unlink(missing_ok=True)


def active_run_pid(path: Path = PID_PATH) -> Optional[int]:
    """PID of a live `fetch.py run`, or None (also cleans up a stale pid file)."""
    if not path.exists():
        return None
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return pid
    except (ValueError, ProcessLookupError):
        path.unlink(missing_ok=True)
        return None
    except PermissionError:
        return pid
