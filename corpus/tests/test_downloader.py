from pathlib import Path

import httpx
import pytest

from jivaka_corpus_fetch import downloader
from jivaka_corpus_fetch.models import ManifestRow, SourceEntry


@pytest.fixture(autouse=True)
def isolated_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(downloader, "ARCHIVE_ROOT", tmp_path)
    yield tmp_path


def _entry(**overrides) -> SourceEntry:
    defaults = dict(
        name="test-source",
        category="vocabulary",
        license_class="green",
        url="https://example.org/file.xml",
        dest="green/vocabulary/test/raw/file.xml",
        expected_content_type=["application/xml"],
        expected_extension=".xml",
        min_bytes=10,
        fetchable=True,
    )
    defaults.update(overrides)
    return SourceEntry(**defaults)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fetch_one_success():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"<?xml version='1.0'?><root>ok</root>", headers={"content-type": "application/xml"})

    row = downloader.fetch_one(_entry(), _client(handler))

    assert row.status == "OK"
    assert row.bytes > 0
    assert (downloader.ARCHIVE_ROOT / "green/vocabulary/test/raw/file.xml").exists()


def test_fetch_one_soft_404_caught():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=b"<html><body>404 not found</body></html>", headers={"content-type": "text/xml"}
        )

    row = downloader.fetch_one(_entry(min_bytes=1), _client(handler))

    assert row.status == "FAIL-HTML"
    assert not (downloader.ARCHIVE_ROOT / "green/vocabulary/test/raw/file.xml").exists()


def test_fetch_one_retries_then_succeeds():
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] < 2:
            return httpx.Response(500)
        return httpx.Response(200, content=b"<?xml version='1.0'?><root>ok</root>")

    row = downloader.fetch_one(_entry(), _client(handler))

    assert row.status == "OK"
    assert attempts["count"] == 2


def test_fetch_one_exhausts_retries_and_fails():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500)

    row = downloader.fetch_one(_entry(), _client(handler))

    assert row.status == "FAIL"


def test_skip_row_never_touches_network():
    entry = _entry(fetchable=False, dest=None, skip_reason="registration required: UTS account")
    row = downloader.skip_row(entry)
    assert row.status == "SKIP-GATED"

    entry2 = _entry(fetchable=False, dest=None, skip_reason="confirmed Cloudflare-blocked")
    assert downloader.skip_row(entry2).status == "SKIP-BLOCKED"

    entry3 = _entry(fetchable=False, dest=None, skip_reason="confirmed dead (404)")
    assert downloader.skip_row(entry3).status == "SKIP-DEAD"


def test_already_verified_skips_rehash_mismatch_triggers_refetch(tmp_path: Path):
    entry = _entry()
    dest_path = downloader.ARCHIVE_ROOT / entry.dest
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(b"some content")
    real_hash = downloader.sha256_of_file(dest_path)

    good_row = ManifestRow(
        status="OK",
        bytes=12,
        sha256_12=real_hash,
        path=entry.dest,
        url=entry.url,
        category=entry.category,
        license_class=entry.license_class,
        name=entry.name,
    )
    assert downloader.already_verified(entry, good_row) is True

    stale_row = good_row.model_copy(update={"sha256_12": "0000deadbeef"})
    assert downloader.already_verified(entry, stale_row) is False

    assert downloader.already_verified(entry, None) is False


XML_BODY = b"<?xml version='1.0'?><root>" + b"x" * 5000 + b"</root>"


def _range_server(body: bytes, etag: str = '"v1"', requests: list | None = None):
    """Mock server that honours Range + If-Range like a real static host."""

    def handler(request: httpx.Request) -> httpx.Response:
        if requests is not None:
            requests.append(request)
        range_header = request.headers.get("range")
        if_range = request.headers.get("if-range")
        if range_header and (if_range is None or if_range == etag):
            start = int(range_header.removeprefix("bytes=").rstrip("-"))
            return httpx.Response(
                206,
                content=body[start:],
                headers={"content-range": f"bytes {start}-{len(body) - 1}/{len(body)}", "etag": etag},
            )
        return httpx.Response(200, content=body, headers={"etag": etag, "content-type": "application/xml"})

    return handler


def _pause_after(n_checks: int):
    calls = {"n": 0}

    def should_pause() -> bool:
        calls["n"] += 1
        return calls["n"] > n_checks

    return should_pause


def _stream_in_chunks(handler, chunk_size: int = 1000):
    """Wraps a handler so the body arrives in several chunks, giving pause a chance to fire."""

    def chunked(request: httpx.Request) -> httpx.Response:
        response = handler(request)
        body = response.content
        return httpx.Response(
            response.status_code,
            headers=response.headers,
            stream=httpx.ByteStream(b"") if not body else _ChunkStream(body, chunk_size),
        )

    return chunked


class _ChunkStream(httpx.SyncByteStream):
    def __init__(self, body: bytes, size: int) -> None:
        self.body, self.size = body, size

    def __iter__(self):
        for i in range(0, len(self.body), self.size):
            yield self.body[i : i + self.size]


def test_pause_keeps_partial_and_resume_appends_with_range():
    entry = _entry()
    requests: list[httpx.Request] = []
    handler = _stream_in_chunks(_range_server(XML_BODY, requests=requests))

    # 1 check before the request, then 3 chunks written before pausing.
    with pytest.raises(downloader.DownloadPaused):
        downloader.fetch_one(entry, _client(handler), should_pause=_pause_after(3))

    dest = downloader.ARCHIVE_ROOT / entry.dest
    part = dest.with_name(dest.name + ".part")
    assert not dest.exists()
    assert part.stat().st_size == 3000

    row = downloader.fetch_one(entry, _client(handler))

    assert row.status == "OK"
    assert dest.read_bytes() == XML_BODY
    assert row.bytes == len(XML_BODY)
    assert requests[-1].headers["range"] == "bytes=3000-"
    assert not part.exists()
    assert not part.with_name(part.name + ".json").exists()


def test_resume_restarts_from_zero_when_file_changed_upstream():
    entry = _entry()
    with pytest.raises(downloader.DownloadPaused):
        downloader.fetch_one(
            entry, _client(_stream_in_chunks(_range_server(XML_BODY, etag='"v1"'))), should_pause=_pause_after(3)
        )

    new_body = XML_BODY.replace(b"x", b"y")
    row = downloader.fetch_one(entry, _client(_range_server(new_body, etag='"v2"')))

    assert row.status == "OK"
    assert (downloader.ARCHIVE_ROOT / entry.dest).read_bytes() == new_body


def test_resume_restarts_from_zero_when_server_ignores_range():
    entry = _entry()
    with pytest.raises(downloader.DownloadPaused):
        downloader.fetch_one(entry, _client(_stream_in_chunks(_range_server(XML_BODY))), should_pause=_pause_after(3))

    def no_range(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=XML_BODY)

    row = downloader.fetch_one(entry, _client(no_range))

    assert row.status == "OK"
    assert (downloader.ARCHIVE_ROOT / entry.dest).read_bytes() == XML_BODY


def test_partial_from_a_different_url_is_discarded():
    entry = _entry()
    with pytest.raises(downloader.DownloadPaused):
        downloader.fetch_one(entry, _client(_stream_in_chunks(_range_server(XML_BODY))), should_pause=_pause_after(3))

    requests: list[httpx.Request] = []
    moved = _entry(url="https://example.org/moved.xml")
    row = downloader.fetch_one(moved, _client(_range_server(XML_BODY, requests=requests)))

    assert row.status == "OK"
    assert "range" not in requests[0].headers


def test_pause_before_request_touches_no_network():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("should not be called")

    with pytest.raises(downloader.DownloadPaused):
        downloader.fetch_one(_entry(), _client(handler), should_pause=lambda: True)
