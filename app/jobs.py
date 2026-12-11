"""Background jobs: one song composed at a time, a short queue, results kept for a while.

The box has 512 MB and a tenth of a CPU, so one worker thread runs one job at a time. A
cleanup thread deletes finished jobs older than the TTL. Jobs live in memory and in
`work_dir/<id>`; old job directories are deleted at start, since jobs do not survive a
restart.

The visitor's API key travels only on the inputs object handed to `run`, which clears it
when composing ends; job records and statuses never hold it, and log lines redact anything
shaped like an Anthropic key.
"""

import copy
import gc
import logging
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.errors import InputError

log = logging.getLogger(__name__)

CLEANUP_EVERY_S = 300.0
CLEANUP_GRACE_S = 120.0
GENERIC_ERROR = "Something went wrong while composing. Please try again."
_JOIN_TIMEOUT_S = 5.0
_JOB_ID = re.compile(r"[0-9a-f]{32}")  # uuid4().hex
_KEY_SHAPE = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")
_LOGGED_MESSAGE_CHARS = 300

# run(inputs, out_dir, progress(stage, fraction)) -> JSON-friendly result
Run = Callable[[Any, Path, Callable[[str, float], None]], dict]


class QueueFull(Exception):
    """Every slot (the running job and the waiting ones) is taken."""


class JobExpired(Exception):
    """No such job: the id is unknown or the job was finished more than ttl_s ago."""

    def __init__(self, job_id: str = ""):
        super().__init__("expired")
        self.job_id = job_id


def _loggable(exc: BaseException) -> str:
    """`Type: message`, with anything shaped like an Anthropic key redacted, cut short."""
    message = _KEY_SHAPE.sub("sk-ant-***", str(exc))[:_LOGGED_MESSAGE_CHARS]
    return f"{type(exc).__name__}: {message}"


@dataclass
class _Job:
    id: str
    dir: Path
    state: str = "queued"  # queued -> running -> done | failed
    stage: str | None = None
    progress: float = 0.0
    error: str | None = None
    result: dict | None = None
    finished_at: float | None = None


class JobManager:
    """Runs `run` for each submitted job on one worker thread, in submission order.

    At most `max_queue` jobs wait behind the running one; `submit` raises QueueFull beyond
    that. A finished job (done or failed) expires `ttl_s` seconds after it ends: `status`
    and `path` raise JobExpired. The cleanup thread (every `cleanup_every_s`) deletes its
    record and directory `grace_s` later, so a file whose path was handed out just before
    the expiry is still there to be served. Queued and running jobs never expire.
    """

    def __init__(self, work_dir: Path, run: Run, max_queue: int = 3, ttl_s: float = 3600,
                 *, clock: Callable[[], float] = time.monotonic,
                 cleanup_every_s: float = CLEANUP_EVERY_S, grace_s: float = CLEANUP_GRACE_S):
        self.work_dir = Path(work_dir)
        self._run = run
        self._max_queue = max_queue
        self._ttl_s = ttl_s
        self._grace_s = grace_s
        self._clock = clock
        self._cleanup_every_s = cleanup_every_s
        self._jobs: dict[str, _Job] = {}
        self._waiting: list[str] = []  # queued job ids, oldest first
        self._lock = threading.Lock()
        self._queue: queue.Queue = queue.Queue()
        self._stop = threading.Event()

        self.work_dir.mkdir(parents=True, exist_ok=True)
        for child in self.work_dir.iterdir():  # jobs from before a restart; nothing else
            if child.is_dir() and _JOB_ID.fullmatch(child.name):
                shutil.rmtree(child, ignore_errors=True)
        self._threads = [threading.Thread(target=self._work, name="jobs-worker", daemon=True),
                         threading.Thread(target=self._clean, name="jobs-cleanup", daemon=True)]
        for thread in self._threads:
            thread.start()

    # -- public API --

    def submit(self, inputs: Any) -> str:
        """Queue a job for `inputs` and return its id. Raises QueueFull if there is no room and
        RuntimeError after shutdown()."""
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("the job manager is shut down")
            if self._active_count() > self._max_queue:
                raise QueueFull("The composer is busy; please try again in a few minutes.")
            job_id = uuid.uuid4().hex
            job = _Job(job_id, self.work_dir / job_id)
            job.dir.mkdir(parents=True)
            self._jobs[job_id] = job
            self._waiting.append(job_id)
            self._queue.put((job_id, inputs))
        return job_id

    def active(self) -> int:
        """How many jobs are queued or running."""
        with self._lock:
            return self._active_count()

    def status(self, job_id: str) -> dict[str, Any]:
        """{"id", "state", "stage", "progress", "error", "result", "position"}.

        `position` is how many jobs are ahead of a queued one (the running one included), and
        None once it runs. Raises JobExpired for an unknown or expired id."""
        with self._lock:
            job = self._live(job_id)
            position = (self._waiting.index(job_id) + self._running_count()
                        if job.state == "queued" else None)
            return {"id": job.id, "state": job.state, "stage": job.stage,
                    "progress": job.progress, "error": job.error,
                    "result": copy.deepcopy(job.result), "position": position}

    def path(self, job_id: str, name: str) -> Path:
        """Where the job's file `name` (relative, e.g. "stems/bass.flac") is, whether it exists
        or not. Raises JobExpired for an unknown or expired id and ValueError for a name that
        leaves the job's directory."""
        with self._lock:
            root = self._live(job_id).dir
        candidate = (root / name).resolve()
        if not candidate.is_relative_to(root.resolve()) or candidate == root.resolve():
            raise ValueError("invalid file name")
        return root / name

    def cleanup(self) -> None:
        """Delete the records and directories of jobs expired more than grace_s ago."""
        with self._lock:
            expired = [job for job in self._jobs.values()
                       if self._expired(job, after_s=self._ttl_s + self._grace_s)]
            for job in expired:
                del self._jobs[job.id]
        for job in expired:
            shutil.rmtree(job.dir, ignore_errors=True)

    def shutdown(self) -> None:
        """Stop both threads (the running job, if any, is waited for up to 5 s); later submits
        raise RuntimeError."""
        with self._lock:
            self._stop.set()
            self._queue.put(None)
        for thread in self._threads:
            thread.join(_JOIN_TIMEOUT_S)

    # -- internals (callers hold the lock) --

    def _expired(self, job: _Job, after_s: float | None = None) -> bool:
        """Whether the job finished at least `after_s` (default ttl_s) seconds ago."""
        after_s = self._ttl_s if after_s is None else after_s
        return job.finished_at is not None and self._clock() - job.finished_at >= after_s

    def _live(self, job_id: str) -> _Job:
        job = self._jobs.get(job_id)
        if job is None or self._expired(job):
            raise JobExpired(job_id)
        return job

    def _active_count(self) -> int:
        return sum(job.state in ("queued", "running") for job in self._jobs.values())

    def _running_count(self) -> int:
        return sum(job.state == "running" for job in self._jobs.values())

    # -- threads --

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            if item is None or self._stop.is_set():
                return
            job_id, inputs = item
            del item
            self._execute(job_id, inputs)
            del inputs
            gc.collect()  # a render leaves large arrays behind; give the memory back now

    def _execute(self, job_id: str, inputs: Any) -> None:
        with self._lock:
            job = self._jobs[job_id]
            self._waiting.remove(job_id)
            job.state = "running"

        def progress(stage: str, fraction: float) -> None:
            with self._lock:
                job.stage, job.progress = stage, float(fraction)

        try:
            result = self._run(inputs, job.dir, progress)
        except InputError as exc:
            self._finish(job, error=str(exc))
        except BaseException as exc:  # pylint: disable=broad-exception-caught  # worker must live
            with self._lock:
                stage = job.stage
            log.error("job %s failed at stage %s: %s\n%s", job_id, stage, _loggable(exc),
                      "".join(traceback.format_tb(exc.__traceback__)).rstrip())
            self._finish(job, error=GENERIC_ERROR)
            if isinstance(exc, KeyboardInterrupt) and self._stop.is_set():
                raise
        else:
            self._finish(job, result=result)

    def _finish(self, job: _Job, result: dict | None = None, error: str | None = None) -> None:
        with self._lock:
            job.state = "failed" if error else "done"
            job.result, job.error = result, error
            if not error:
                job.stage, job.progress = "done", 1.0
            job.finished_at = self._clock()

    def _clean(self) -> None:
        while not self._stop.wait(self._cleanup_every_s):
            try:
                self.cleanup()
            except Exception:  # pylint: disable=broad-exception-caught  # keep cleaning later
                log.exception("job cleanup failed")
