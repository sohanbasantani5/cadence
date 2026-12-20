"""Parallel Range downloader: assembly, fallback, retry, resume, cancel, partial detection.

Uses a real local HTTP server (not an httpx mock transport) so the tests exercise the same
streaming and redirect path as Hugging Face downloads.
"""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cadence.core import downloader, models
from cadence.core.downloader import (
    DownloadCancelled,
    DownloadError,
    DownloadTelemetry,
    ParallelDownloader,
    SpeedMeter,
    format_download_status,
    make_client,
)

BODY = bytes(range(256)) * 41 + b"tail"  # 10,500 bytes -> 11 blocks at BLOCK=1000


class _Handler(BaseHTTPRequestHandler):
    """/hf/* redirects to /cdn/* (like Hugging Face -> signed CDN); /cdn/* serves Range."""

    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:  # keep test output clean
        pass

    def do_GET(self) -> None:  # noqa: N802
        srv = self.server.fake  # type: ignore[attr-defined]
        if self.path.startswith("/hf/"):
            self.send_response(302)
            self.send_header("Location", "/cdn/model.onnx")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path.startswith("/missing/"):
            return self._send(404, b"nope")
        header = self.headers.get("Range", "")
        with srv.lock:
            srv.requests.append(header)
            is_probe = header == "bytes=0-0"
            if not is_probe and srv.fail_first > 0:
                srv.fail_first -= 1
                return self._send(503, b"busy")
            if not is_probe and srv.expire_once:
                srv.expire_once = False
                return self._send(403, b"expired")
            srv.active += 1
            srv.max_active = max(srv.max_active, srv.active)
        try:
            if srv.on_request:
                srv.on_request()
            time.sleep(srv.delay)
            if not header or not srv.ranges:
                return self._send(200, srv.body)
            first, last = header.split("=")[1].split("-")
            start, end = int(first), min(int(last), len(srv.body) - 1)
            self._send(206, srv.body[start : end + 1], f"bytes {start}-{end}/{len(srv.body)}")
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client cancelled mid-transfer
        finally:
            with srv.lock:
                srv.active -= 1

    def _send(self, status: int, payload: bytes, content_range: str = "") -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        if content_range:
            self.send_header("Content-Range", content_range)
        self.end_headers()
        self.wfile.write(payload)


class _QuietServer(ThreadingHTTPServer):
    """Client-side cancels reset sockets on purpose; don't print those tracebacks."""

    def handle_error(self, request, client_address) -> None:  # noqa: D401
        pass


class FakeServer:
    """Local Range-capable server with failure injection and a request log."""

    def __init__(self, body: bytes = BODY, *, ranges: bool = True, fail_first: int = 0, delay: float = 0.0) -> None:
        self.body = body
        self.ranges = ranges
        self.fail_first = fail_first
        self.delay = delay
        self.requests: list[str] = []
        self.expire_once = False
        self.on_request = None
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self._httpd = _QuietServer(("127.0.0.1", 0), _Handler)
        self._httpd.daemon_threads = True
        self._httpd.fake = self  # type: ignore[attr-defined]
        self.base = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self.url = f"{self.base}/hf/model.onnx"
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def block_requests(self) -> set[str]:
        return {r for r in self.requests if r and r != "bytes=0-0"}


class DownloaderBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        for target, value in (("BLOCK", 1000), ("BUFFER", 300)):
            patcher = patch.object(downloader, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        backoff = patch.object(downloader, "_backoff", lambda attempt: 0.0)
        backoff.start()
        self.addCleanup(backoff.stop)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def make_server(self, **kwargs) -> FakeServer:
        server = FakeServer(**kwargs)
        self.addCleanup(server.close)
        return server

    def run_download(self, server: FakeServer, *, cancel=None, progress=None, force=False) -> None:
        client = make_client()
        try:
            ParallelDownloader(client, cancel=cancel, progress=progress, force=force, workers=6).run(
                [(server.url, self.dir / "model.onnx")]
            )
        finally:
            client.close()


class TestParallelDownload(DownloaderBase):
    def test_blocks_are_fetched_in_parallel_and_reassembled_exactly(self) -> None:
        server = self.make_server(delay=0.03)
        ticks: list[tuple[int, int]] = []
        self.run_download(server, progress=lambda d, t, e: ticks.append((d, t)))
        self.assertEqual((self.dir / "model.onnx").read_bytes(), BODY)
        self.assertGreater(server.max_active, 1, "blocks must download concurrently")
        self.assertEqual(len(server.block_requests()), 11)
        self.assertEqual(ticks[-1], (len(BODY), len(BODY)))
        self.assertEqual(list(self.dir.glob("*.part*")), [], "temp files removed after success")

    def test_server_without_range_support_falls_back_to_single_stream(self) -> None:
        server = self.make_server(ranges=False)
        self.run_download(server)
        self.assertEqual((self.dir / "model.onnx").read_bytes(), BODY)
        self.assertEqual(server.max_active, 1)

    def test_transient_5xx_is_retried_with_backoff(self) -> None:
        server = self.make_server(fail_first=4)
        self.run_download(server)
        self.assertEqual((self.dir / "model.onnx").read_bytes(), BODY)

    def test_expired_cdn_link_is_re_resolved(self) -> None:
        server = self.make_server()
        server.expire_once = True
        self.run_download(server)
        self.assertEqual((self.dir / "model.onnx").read_bytes(), BODY)

    def test_missing_file_fails_fast_without_leaving_files(self) -> None:
        server = self.make_server()
        client = make_client()
        with self.assertRaisesRegex(DownloadError, "404"):
            ParallelDownloader(client).run([(f"{server.base}/missing/model.onnx", self.dir / "model.onnx")])
        client.close()
        self.assertFalse((self.dir / "model.onnx").exists())

    def test_persistent_failure_keeps_progress_for_resume(self) -> None:
        server = self.make_server(fail_first=10_000)
        with self.assertRaises(DownloadError):
            self.run_download(server)
        self.assertTrue((self.dir / "model.onnx.part").exists(), "partial kept so a retry can resume")
        self.assertFalse((self.dir / "model.onnx").exists(), "never installed while incomplete")


class TestResumeAndSkip(DownloaderBase):
    def test_resume_only_fetches_missing_blocks(self) -> None:
        data = bytearray(len(BODY))
        done = [0, 1, 2, 3, 4]
        for i in done:
            data[i * 1000 : (i + 1) * 1000] = BODY[i * 1000 : (i + 1) * 1000]
        (self.dir / "model.onnx.part").write_bytes(bytes(data))
        (self.dir / "model.onnx.part.json").write_text(
            json.dumps({"size": len(BODY), "block": 1000, "done": done}), encoding="utf-8"
        )
        server = self.make_server()
        self.run_download(server)
        self.assertEqual(len(server.block_requests()), 6, server.block_requests())
        self.assertNotIn("bytes=0-999", server.block_requests())
        self.assertEqual((self.dir / "model.onnx").read_bytes(), BODY)

    def test_stale_meta_for_a_different_file_is_ignored(self) -> None:
        (self.dir / "model.onnx.part").write_bytes(b"\0" * 77)
        (self.dir / "model.onnx.part.json").write_text(
            json.dumps({"size": 77, "block": 1000, "done": [0]}), encoding="utf-8"
        )
        self.run_download(self.make_server())
        self.assertEqual((self.dir / "model.onnx").read_bytes(), BODY)

    def test_complete_file_is_skipped_unless_forced(self) -> None:
        (self.dir / "model.onnx").write_bytes(BODY)
        server = self.make_server()
        self.run_download(server)
        self.assertEqual(server.block_requests(), set(), "size probe only, no body download")
        server = self.make_server()
        self.run_download(server, force=True)
        self.assertEqual(len(server.block_requests()), 11)

    def test_force_redownload_replaces_old_file_atomically(self) -> None:
        (self.dir / "model.onnx").write_bytes(b"OLD" * 10)
        self.run_download(self.make_server(), force=True)
        self.assertEqual((self.dir / "model.onnx").read_bytes(), BODY)


class TestCancel(DownloaderBase):
    def test_cancel_stops_workers_and_removes_partial_files(self) -> None:
        flag = {"cancel": False}
        server = self.make_server(delay=0.05)
        server.on_request = lambda: flag.update(cancel=True)
        started = time.monotonic()
        with self.assertRaises(DownloadCancelled):
            self.run_download(server, cancel=lambda: flag["cancel"])
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(list(self.dir.glob("*.part*")), [])
        self.assertFalse((self.dir / "model.onnx").exists())
        time.sleep(0.2)
        self.assertEqual(
            [t.name for t in threading.enumerate() if t.name.startswith("CadenceDL")], [], "no leaked workers"
        )

    def test_cancel_before_start_downloads_nothing(self) -> None:
        server = self.make_server()
        with self.assertRaises(DownloadCancelled):
            self.run_download(server, cancel=lambda: True)
        self.assertEqual(server.block_requests(), set())


class TestModelFolderState(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.spec = models.MODEL_REGISTRY["canary_180m"]

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _fill(self, folder: Path, size: int = 200) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for name in self.spec.required_files:
            (folder / name).write_bytes(b"x" * size)

    def test_complete_folder_is_valid(self) -> None:
        folder = self.root / "canary_180m"
        self._fill(folder)
        self.assertTrue(models._files_complete(folder, self.spec.required_files))

    def test_partial_and_corrupt_folders_are_not_installed(self) -> None:
        folder = self.root / "canary_180m"
        self._fill(folder)
        (folder / "encoder-model.int8.onnx.part").write_bytes(b"y" * 10)
        self.assertFalse(models._files_complete(folder, self.spec.required_files), ".part beside model")
        (folder / "encoder-model.int8.onnx.part").unlink()
        (folder / "encoder-model.int8.onnx").write_bytes(b"HTTP 403")  # error page saved as a model
        self.assertFalse(models._files_complete(folder, self.spec.required_files), "tiny corrupt file")
        (folder / "encoder-model.int8.onnx").write_bytes(b"")
        self.assertFalse(models._files_complete(folder, self.spec.required_files), "empty file")

    def test_browser_part_files_elsewhere_do_not_hide_a_model(self) -> None:
        other = self.root / "Downloads"
        self._fill(other)
        (other / "movie.mp4.part").write_bytes(b"z")
        self.assertTrue(models._files_complete(other, self.spec.required_files, strict=False))

    def test_cleanup_removes_only_incomplete_downloads(self) -> None:
        good = self.root / "canary_180m"
        self._fill(good)
        bad = self.root / "parakeet_v3"
        bad.mkdir()
        (bad / "config.json").write_bytes(b"x" * 100)
        (bad / "encoder-model.int8.onnx.tmp").write_bytes(b"x" * 500)
        stray = self.root / "my_own_model"
        stray.mkdir()
        (stray / "keep.onnx").write_bytes(b"x" * 100)
        (stray / "half.onnx.part").write_bytes(b"x")
        user_file = self.root / "notes.txt"
        user_file.write_text("keep me")

        removed = models.cleanup_incomplete_models(self.root)

        self.assertIn(bad, removed)
        self.assertFalse(bad.exists())
        self.assertTrue((good / "config.json").exists(), "complete model untouched")
        self.assertTrue((stray / "keep.onnx").exists(), "unrelated folders only lose .part files")
        self.assertFalse((stray / "half.onnx.part").exists())
        self.assertTrue(user_file.exists())


class TestTelemetry(unittest.TestCase):
    def test_status_line_format(self) -> None:
        mb = 1024 * 1024
        text = format_download_status("Parakeet", 281 * mb, 670 * mb, 38.5 * mb, 10.2)
        self.assertEqual(text, "Downloading Parakeet: 41% • 281 / 670 MB • 38.5 MB/s • ETA 10s")

    def test_unknown_speed_shows_placeholder_eta(self) -> None:
        self.assertTrue(format_download_status("M", 0, 100 * 1024 * 1024, 0.0, 0.0).endswith("ETA --"))

    def test_speed_meter_uses_rolling_window(self) -> None:
        clock = iter([0.0, 1.0, 2.0, 10.0, 11.0])
        meter = SpeedMeter(window=3.0, clock=lambda: next(clock))
        meter.update(0)
        meter.update(1000)
        self.assertAlmostEqual(meter.update(2000), 1000.0)
        meter.update(2000)  # a long stall pushes old samples out of the window
        self.assertAlmostEqual(meter.update(7000), 5000.0)

    def test_telemetry_reports_eta(self) -> None:
        clock = iter([0.0, 2.0])
        tel = DownloadTelemetry("M", SpeedMeter(clock=lambda: next(clock)))
        tel.update(0, 10 * 1024 * 1024)
        text = tel.update(2 * 1024 * 1024, 10 * 1024 * 1024)
        self.assertIn("1.0 MB/s", text)
        self.assertIn("ETA 8s", text)


if __name__ == "__main__":
    unittest.main()
