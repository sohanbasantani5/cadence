"""Parallel multi-connection HTTP Range downloader with atomic resume, retry and cancel.

Pure Python on ``httpx`` (already a dependency): no extra packages, nothing heavy for
PyInstaller. Each file is split into 8 MiB blocks that a pool of worker threads fetches
concurrently over one shared keep-alive connection pool, writing 1 MiB buffers straight
into a preallocated ``<name>.part`` file.

* Resume: finished blocks are recorded in ``<name>.part.json`` (written atomically), so a
  retry after a network drop or app restart re-fetches only the missing blocks.
* Atomic finish: the ``.part`` file is renamed over the destination only when every byte
  is present, so a half-written model can never look "downloaded".
* No Range support: the file falls back to one plain streamed request.
* Cancel: stops every worker within one buffer and removes the temp files.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import httpx

BUFFER = 1024 * 1024  # 1 MiB read/write buffer
BLOCK = 8 * 1024 * 1024  # bytes fetched per Range request
WORKERS = 10  # parallel connections
MAX_ATTEMPTS = 5
PART_SUFFIX = ".part"
META_SUFFIX = ".part.json"
LEGACY_SUFFIX = ".tmp"  # temp files from the old single-stream downloader
_EXPIRED = (401, 403, 410)  # presigned CDN URL expired -> re-resolve and retry

ProgressFn = Callable[[int, int, float], None]  # downloaded, total, eta_seconds


class DownloadCancelled(Exception):
    """The caller asked to stop; temp files are removed."""


class DownloadError(Exception):
    """A file could not be downloaded; temp files are kept so a retry can resume."""


class _Transient(Exception):
    """Retryable failure (network drop, 429/5xx, short read)."""


class _Expired(Exception):
    """The resolved CDN URL was rejected and must be re-resolved."""


# ----------------------------------------------------------------------
# Telemetry helpers (used by the UI too)
# ----------------------------------------------------------------------


class SpeedMeter:
    """Rolling-window throughput estimate (bytes/second over the last few seconds)."""

    def __init__(self, window: float = 3.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._window = window
        self._clock = clock
        self._samples: deque[tuple[float, int]] = deque()

    def update(self, total_bytes: int) -> float:
        now = self._clock()
        self._samples.append((now, total_bytes))
        while len(self._samples) > 2 and now - self._samples[0][0] > self._window:
            self._samples.popleft()
        t0, b0 = self._samples[0]
        dt = now - t0
        return max(0.0, (total_bytes - b0) / dt) if dt > 0 else 0.0


class DownloadTelemetry:
    """Turns raw ``(downloaded, total)`` ticks into speed, ETA and a status line."""

    def __init__(self, name: str, meter: SpeedMeter | None = None) -> None:
        self.name = name
        self._meter = meter or SpeedMeter()
        self.speed = 0.0
        self.eta = 0.0

    def update(self, downloaded: int, total: int) -> str:
        self.speed = self._meter.update(downloaded)
        self.eta = (total - downloaded) / self.speed if (self.speed > 0 and total) else 0.0
        return format_download_status(self.name, downloaded, total, self.speed, self.eta)


def format_download_status(name: str, downloaded: int, total: int, speed: float, eta: float) -> str:
    """``Downloading <name>: 42% • 281 / 670 MB • 38.5 MB/s • ETA 10s``."""
    mb = 1024 * 1024
    eta_text = f"{int(eta + 0.5)}s" if (speed > 0 and total) else "--"
    if total:
        pct = min(100, int(downloaded * 100 / total))
        size = f"{pct}% • {downloaded / mb:.0f} / {total / mb:.0f} MB"
    else:
        size = f"{downloaded / mb:.0f} MB"
    return f"Downloading {name}: {size} • {speed / mb:.1f} MB/s • ETA {eta_text}"


class _Progress:
    """Thread-safe byte counter that throttles the callback to ~10 updates/second."""

    def __init__(self, total: int, initial: int, callback: ProgressFn | None) -> None:
        self.total = total
        self.done = initial
        self._callback = callback
        self._lock = threading.Lock()
        self._meter = SpeedMeter()
        self._last_emit = 0.0

    def add(self, count: int, *, force: bool = False) -> None:
        with self._lock:
            self.done += count
            now = time.monotonic()
            if self._callback is None or (not force and now - self._last_emit < 0.1):
                return
            self._last_emit = now
            speed = self._meter.update(self.done)
            eta = (self.total - self.done) / speed if speed > 0 and self.total else 0.0
            done, total = self.done, self.total
        self._callback(done, total, eta)


# ----------------------------------------------------------------------
# Per-file state
# ----------------------------------------------------------------------


@dataclass
class _Job:
    url: str
    dest: Path
    final_url: str = ""
    total: int = 0
    ranged: bool = False
    skip: bool = False
    done_blocks: set[int] = field(default_factory=set)
    remaining: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)
    refresh_lock: threading.Lock = field(default_factory=threading.Lock)

    @property
    def part(self) -> Path:
        return Path(str(self.dest) + PART_SUFFIX)

    @property
    def meta(self) -> Path:
        return Path(str(self.dest) + META_SUFFIX)

    @property
    def block_count(self) -> int:
        return max(1, -(-self.total // BLOCK)) if self.total else 1

    def block_range(self, index: int) -> tuple[int, int]:
        start = index * BLOCK
        return start, min(self.total, start + BLOCK) - 1


def make_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """Persistent keep-alive client sized for the worker pool."""
    return httpx.Client(
        timeout=httpx.Timeout(30.0, connect=15.0),
        follow_redirects=True,
        limits=httpx.Limits(max_connections=WORKERS * 2, max_keepalive_connections=WORKERS * 2),
        # Raw bytes only: Range offsets are meaningless on a gzip-encoded body.
        headers={"Accept-Encoding": "identity", "User-Agent": "Cadence/2"},
        transport=transport,
    )


def cleanup_partials(directory: Path) -> None:
    """Delete this folder's unfinished ``.part`` / ``.part.json`` / legacy ``.tmp`` files."""
    try:
        for pattern in ("*" + META_SUFFIX, "*" + PART_SUFFIX, "*" + LEGACY_SUFFIX, "*" + META_SUFFIX + ".new"):
            for stale in directory.glob(pattern):
                stale.unlink(missing_ok=True)
    except OSError:
        pass


def _backoff(attempt: int) -> float:
    return min(8.0, 0.5 * (2 ** (attempt - 1)))


# ----------------------------------------------------------------------
# Downloader
# ----------------------------------------------------------------------


class ParallelDownloader:
    """Download several files at once; every file is itself fetched in parallel blocks."""

    def __init__(
        self,
        client: httpx.Client,
        *,
        progress: ProgressFn | None = None,
        cancel: Callable[[], bool] | None = None,
        workers: int = WORKERS,
        force: bool = False,
    ) -> None:
        self.client = client
        self._progress_cb = progress
        self._cancel = cancel or (lambda: False)
        self._workers = max(1, workers)
        self._force = force
        self._stop = threading.Event()

    # ---- public --------------------------------------------------------

    def run(self, files: Sequence[tuple[str, Path]]) -> None:
        """Download ``(url, destination)`` pairs. Raises DownloadCancelled / DownloadError."""
        jobs = [_Job(url=url, dest=Path(dest)) for url, dest in files]
        for job in jobs:
            job.dest.parent.mkdir(parents=True, exist_ok=True)
            Path(str(job.dest) + LEGACY_SUFFIX).unlink(missing_ok=True)
        try:
            self._probe_all(jobs)
            self._check_stop()
            progress = self._plan(jobs)
            self._transfer(jobs, progress)
        except DownloadCancelled:
            self._abort(jobs)
            raise
        progress.add(0, force=True)

    # ---- phases --------------------------------------------------------

    def _abort(self, jobs: Sequence[_Job]) -> None:
        for job in jobs:
            job.part.unlink(missing_ok=True)
            job.meta.unlink(missing_ok=True)

    def _check_stop(self) -> None:
        if self._stop.is_set() or self._cancel():
            self._stop.set()
            raise DownloadCancelled()

    def _probe_all(self, jobs: list[_Job]) -> None:
        with ThreadPoolExecutor(max_workers=max(1, len(jobs)), thread_name_prefix="CadenceProbe") as pool:
            self._wait([pool.submit(self._probe, job) for job in jobs])

    def _probe(self, job: _Job) -> None:
        """Resolve redirects and learn size + Range support with a 1-byte ranged GET."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._check_stop()
            try:
                self._probe_once(job)
                return
            except _Transient as exc:
                if attempt == MAX_ATTEMPTS:
                    raise DownloadError(f"{job.dest.name}: {exc}") from exc
                self._sleep(_backoff(attempt))

    def _probe_once(self, job: _Job) -> None:
        try:
            with self.client.stream("GET", job.url, headers={"Range": "bytes=0-0"}) as resp:
                if resp.status_code == 404:
                    raise DownloadError(f"{job.dest.name}: not found (HTTP 404)")
                if resp.status_code >= 400:
                    raise _Transient(f"HTTP {resp.status_code}")
                job.final_url = str(resp.url)
                if resp.status_code == 206:
                    total = resp.headers.get("content-range", "").rsplit("/", 1)[-1]
                    job.total = int(total) if total.isdigit() else 0
                    job.ranged = job.total > 0
                else:
                    job.total = int(resp.headers.get("content-length") or 0)
                    job.ranged = False
        except httpx.HTTPError as exc:
            raise _Transient(str(exc) or type(exc).__name__) from exc

    def _plan(self, jobs: list[_Job]) -> _Progress:
        """Decide skip / resume / fresh for each file and size the progress counter."""
        total = done = 0
        for job in jobs:
            total += job.total
            if not self._force and job.total and job.dest.is_file() and job.dest.stat().st_size == job.total:
                job.skip = True
                done += job.total
                continue
            if job.ranged:
                done += self._prepare_ranged(job)
            else:
                job.part.unlink(missing_ok=True)
                job.meta.unlink(missing_ok=True)
        progress = _Progress(total, done, self._progress_cb)
        progress.add(0, force=True)
        return progress

    def _prepare_ranged(self, job: _Job) -> int:
        """Reuse a matching ``.part``/``.part.json`` pair, else preallocate a fresh one."""
        job.done_blocks = set()
        try:
            meta = json.loads(job.meta.read_text(encoding="utf-8"))
            if (
                meta.get("size") == job.total
                and meta.get("block") == BLOCK
                and job.part.is_file()
                and job.part.stat().st_size == job.total
            ):
                job.done_blocks = {int(i) for i in meta.get("done", []) if 0 <= int(i) < job.block_count}
        except (OSError, ValueError, TypeError):
            job.done_blocks = set()
        if not job.done_blocks:
            with job.part.open("wb") as fh:
                fh.truncate(job.total)
            self._write_meta(job)
        job.remaining = job.block_count - len(job.done_blocks)
        return sum(job.block_range(i)[1] - job.block_range(i)[0] + 1 for i in job.done_blocks)

    def _transfer(self, jobs: list[_Job], progress: _Progress) -> None:
        tasks: list[Callable[[], None]] = []
        for job in sorted(jobs, key=lambda j: j.total, reverse=True):  # long poles first
            if job.skip:
                continue
            if job.ranged:
                tasks += [
                    (lambda j=job, i=i: self._fetch_block(j, i, progress))
                    for i in range(job.block_count)
                    if i not in job.done_blocks
                ]
                if job.remaining == 0:
                    self._finalize(job)
            else:
                tasks.append(lambda j=job: self._fetch_whole(j, progress))
        if not tasks:
            return
        pool = ThreadPoolExecutor(max_workers=self._workers, thread_name_prefix="CadenceDL")
        try:
            self._wait([pool.submit(task) for task in tasks])
        finally:
            self._stop.set()  # release any worker still waiting on a retry back-off
            pool.shutdown(wait=True, cancel_futures=True)

    def _wait(self, futures: list) -> None:
        """Block until every future ends; surface the first error and honour cancel."""
        pending = set(futures)
        error: BaseException | None = None
        cancelled = False
        while pending:
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            if not self._stop.is_set() and self._cancel():
                cancelled = True
                self._stop.set()
                self._close_connections()
            for fut in done:
                exc = fut.exception()
                if exc is not None and not isinstance(exc, DownloadCancelled) and error is None:
                    error = exc
                    self._stop.set()
                    self._close_connections()
        if cancelled or (error is None and self._cancel()):
            raise DownloadCancelled()
        if error is not None:
            raise error

    def _close_connections(self) -> None:
        """Abort in-flight streams immediately instead of waiting out a read timeout."""
        try:
            self.client.close()
        except Exception:  # noqa: BLE001 - best effort
            pass

    def _sleep(self, seconds: float) -> None:
        self._stop.wait(seconds)
        self._check_stop()

    # ---- workers -------------------------------------------------------

    def _fetch_block(self, job: _Job, index: int, progress: _Progress) -> None:
        start, end = job.block_range(index)
        pos = start
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._check_stop()
            try:
                headers = {"Range": f"bytes={pos}-{end}"}
                with self.client.stream("GET", job.final_url, headers=headers) as resp:
                    self._raise_for_status(job, resp)
                    if resp.status_code != 206:
                        raise _Transient("server ignored the Range request")
                    with job.part.open("r+b") as fh:
                        fh.seek(pos)
                        for chunk in resp.iter_raw(BUFFER):
                            self._check_stop()
                            chunk = chunk[: end + 1 - pos]
                            fh.write(chunk)
                            pos += len(chunk)
                            progress.add(len(chunk))
                if pos <= end:
                    raise _Transient("connection closed early")
                self._block_done(job, index)
                return
            except _Expired:
                self._refresh_url(job)
            except (_Transient, httpx.HTTPError, OSError) as exc:
                if self._stop.is_set():
                    raise DownloadCancelled() from exc
                if attempt == MAX_ATTEMPTS:
                    raise DownloadError(f"{job.dest.name}: {exc or type(exc).__name__}") from exc
                self._sleep(_backoff(attempt))
        raise DownloadError(f"{job.dest.name}: gave up after {MAX_ATTEMPTS} attempts")

    def _fetch_whole(self, job: _Job, progress: _Progress) -> None:
        """Single plain stream for servers without Range support (restarts on failure)."""
        credited = 0
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self._check_stop()
            progress.add(-credited)
            credited = 0
            try:
                with self.client.stream("GET", job.final_url or job.url) as resp:
                    self._raise_for_status(job, resp)
                    with job.part.open("wb") as fh:
                        for chunk in resp.iter_raw(BUFFER):
                            self._check_stop()
                            fh.write(chunk)
                            credited += len(chunk)
                            progress.add(len(chunk))
                if job.total and credited != job.total:
                    raise _Transient("connection closed early")
                self._finalize(job)
                return
            except _Expired:
                self._refresh_url(job)
            except (_Transient, httpx.HTTPError, OSError) as exc:
                if self._stop.is_set():
                    raise DownloadCancelled() from exc
                if attempt == MAX_ATTEMPTS:
                    raise DownloadError(f"{job.dest.name}: {exc or type(exc).__name__}") from exc
                self._sleep(_backoff(attempt))
        raise DownloadError(f"{job.dest.name}: gave up after {MAX_ATTEMPTS} attempts")

    @staticmethod
    def _raise_for_status(job: _Job, resp: httpx.Response) -> None:
        if resp.status_code in _EXPIRED:
            raise _Expired()
        if resp.status_code == 404:
            raise DownloadError(f"{job.dest.name}: not found (HTTP 404)")
        if resp.status_code >= 400:
            raise _Transient(f"HTTP {resp.status_code}")  # 429 / 5xx -> back off and retry

    def _refresh_url(self, job: _Job) -> None:
        """Presigned CDN links expire; resolve the original URL again."""
        with job.refresh_lock:
            self._check_stop()
            try:
                self._probe_once(job)
            except _Transient as exc:
                raise DownloadError(f"{job.dest.name}: {exc}") from exc

    # ---- bookkeeping -----------------------------------------------------

    def _write_meta(self, job: _Job) -> None:
        payload = {"size": job.total, "block": BLOCK, "done": sorted(job.done_blocks)}
        tmp = Path(str(job.meta) + ".new")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        os.replace(tmp, job.meta)

    def _block_done(self, job: _Job, index: int) -> None:
        with job.lock:
            job.done_blocks.add(index)
            job.remaining -= 1
            self._write_meta(job)
            finished = job.remaining == 0
        if finished:
            self._finalize(job)

    def _finalize(self, job: _Job) -> None:
        """Verify the size, then atomically replace the destination with the finished file."""
        size = job.part.stat().st_size if job.part.is_file() else -1
        if job.total and size != job.total:
            raise DownloadError(f"{job.dest.name}: size mismatch ({size} of {job.total} bytes)")
        os.replace(job.part, job.dest)
        job.meta.unlink(missing_ok=True)
