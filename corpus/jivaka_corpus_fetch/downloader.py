import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

import httpx

from jivaka_corpus_fetch.models import ManifestRow, SourceEntry
from jivaka_corpus_fetch.verify import VerificationError, verify_content

ARCHIVE_ROOT = Path(__file__).resolve().parent.parent / "archive"

RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = [2, 4, 8]
HEAD_SNIFF_BYTES = 2048


def sha256_of_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def already_verified(entry: SourceEntry, existing_row: Optional[ManifestRow]) -> bool:
    """True if the manifest already has an OK row for this entry and the
    file on disk still matches its recorded hash - lets re-runs skip work
    without needing a --force flag."""
    if existing_row is None or existing_row.status != "OK" or not entry.dest:
        return False
    dest_path = ARCHIVE_ROOT / entry.dest
    if not dest_path.exists():
        return False
    return sha256_of_file(dest_path) == existing_row.sha256_12


def skip_row(entry: SourceEntry) -> ManifestRow:
    """For fetchable=false entries - this is the only code path they ever
    reach; they are never passed to fetch_one, so no login/CAPTCHA
    automation is structurally possible."""
    reason_lower = (entry.skip_reason or "").lower()
    if "dead" in reason_lower or "404" in reason_lower:
        status = "SKIP-DEAD"
    elif "cloudflare" in reason_lower or "blocked" in reason_lower or "unreachable" in reason_lower:
        status = "SKIP-BLOCKED"
    else:
        status = "SKIP-GATED"
    return ManifestRow(
        status=status,
        path="-",
        url=entry.url,
        category=entry.category,
        license_class=entry.license_class,
        name=entry.name,
        notes=entry.skip_reason or "",
    )


class DownloadPaused(Exception):
    """Raised by fetch_one when should_pause() fires mid-download. The
    `.part` file and its `.part.json` sidecar are left on disk so the next
    run continues from that byte offset."""


def _never_pause() -> bool:
    return False


def _partial_paths(dest_path: Path) -> tuple[Path, Path]:
    part_path = dest_path.with_name(dest_path.name + ".part")
    return part_path, part_path.with_name(part_path.name + ".json")


def _discard_partial(part_path: Path, meta_path: Path) -> None:
    part_path.unlink(missing_ok=True)
    meta_path.unlink(missing_ok=True)


def _resume_offset(entry: SourceEntry, part_path: Path, meta_path: Path) -> tuple[int, dict]:
    """Bytes already on disk for this entry, plus the validators recorded
    when they were downloaded. A partial left over from a different URL
    (registry edited since) is thrown away rather than appended to."""
    if not part_path.exists() or not meta_path.exists():
        _discard_partial(part_path, meta_path)
        return 0, {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        meta = {}
    if meta.get("url") != entry.url:
        _discard_partial(part_path, meta_path)
        return 0, {}
    return part_path.stat().st_size, meta


def _read_head(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read(HEAD_SNIFF_BYTES)


def _sleep_unless_paused(seconds: float, should_pause: Callable[[], bool]) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if should_pause():
            raise DownloadPaused
        time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))


def fetch_one(
    entry: SourceEntry,
    client: httpx.Client,
    should_pause: Callable[[], bool] = _never_pause,
) -> ManifestRow:
    """Downloads one source entry, verifying content before accepting it.
    Never raises for download problems - always returns a ManifestRow so a
    single bad source can't abort a run over the rest of the registry. The
    one exception is DownloadPaused, which the caller asked for.

    Interrupted downloads resume with an HTTP Range request (guarded by
    If-Range, so a file that changed upstream is re-fetched from zero).
    Servers that ignore Range just send the whole file again."""
    dest_path = ARCHIVE_ROOT / entry.dest
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path, meta_path = _partial_paths(dest_path)

    last_error: Optional[Exception] = None
    for attempt in range(RETRY_ATTEMPTS):
        if should_pause():
            raise DownloadPaused
        offset, meta = _resume_offset(entry, part_path, meta_path)
        # identity encoding keeps Range offsets equal to bytes on disk.
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
            validator = meta.get("etag") or meta.get("last_modified")
            if validator:
                headers["If-Range"] = validator
        try:
            with client.stream("GET", entry.url, headers=headers, follow_redirects=True) as response:
                if offset and response.status_code == 416:
                    _discard_partial(part_path, meta_path)
                response.raise_for_status()
                content_type = response.headers.get("content-type", "-")
                http_status = str(response.status_code)

                resuming = (
                    offset > 0
                    and response.status_code == 206
                    and response.headers.get("content-range", "").startswith(f"bytes {offset}-")
                )
                if response.status_code == 206 and not resuming:
                    _discard_partial(part_path, meta_path)
                    raise httpx.HTTPError(f"unexpected partial response: {response.headers.get('content-range')}")
                if resuming:
                    content_type = meta.get("content_type", content_type)
                    http_status = meta.get("http_status", http_status)
                else:
                    meta_path.write_text(
                        json.dumps(
                            {
                                "url": entry.url,
                                "etag": response.headers.get("etag"),
                                "last_modified": response.headers.get("last-modified"),
                                "content_type": content_type,
                                "http_status": http_status,
                            }
                        ),
                        encoding="utf-8",
                    )

                total_bytes = offset if resuming else 0
                head_bytes = _read_head(part_path) if resuming else b""
                with open(part_path, "ab" if resuming else "wb") as f:
                    for chunk in response.iter_bytes():
                        if len(head_bytes) < HEAD_SNIFF_BYTES:
                            head_bytes += chunk[: HEAD_SNIFF_BYTES - len(head_bytes)]
                        f.write(chunk)
                        total_bytes += len(chunk)
                        if should_pause():
                            raise DownloadPaused

            verify_content(
                body_head=head_bytes,
                total_bytes=total_bytes,
                expected_extension=entry.expected_extension,
                min_bytes=entry.min_bytes,
            )

            part_path.replace(dest_path)
            meta_path.unlink(missing_ok=True)
            sha = sha256_of_file(dest_path)
            return ManifestRow(
                status="OK",
                bytes=total_bytes,
                sha256_12=sha,
                path=entry.dest,
                url=entry.url,
                category=entry.category,
                license_class=entry.license_class,
                name=entry.name,
                http_status=http_status,
                content_type=content_type,
            )

        except VerificationError as exc:
            _discard_partial(part_path, meta_path)
            return ManifestRow(
                status=exc.status,
                path="-",
                url=entry.url,
                category=entry.category,
                license_class=entry.license_class,
                name=entry.name,
                notes=exc.reason,
            )
        except (httpx.HTTPError, OSError) as exc:
            # Keep whatever arrived - the retry resumes from it.
            last_error = exc
            if attempt < RETRY_ATTEMPTS - 1:
                _sleep_unless_paused(RETRY_BACKOFF_SECONDS[attempt], should_pause)
                continue

    return ManifestRow(
        status="FAIL",
        path="-",
        url=entry.url,
        category=entry.category,
        license_class=entry.license_class,
        name=entry.name,
        notes=f"failed after {RETRY_ATTEMPTS} attempts: {last_error}",
    )
