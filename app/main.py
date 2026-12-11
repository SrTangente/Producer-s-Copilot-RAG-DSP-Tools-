"""Producer's Copilot HTTP API and web page.

A visitor posts what they want (`POST /compose`); the song is composed and rendered as a
background job (`app.jobs`), polled at `GET /jobs/{id}` and downloaded from
`/jobs/{id}/files/...` and `/jobs/{id}/stems/...`. `POST /analyze` measures a mix. The
knowledge base and the job manager are built when the server starts (the lifespan), not at
import, and one analysis or composition runs at a time.

The visitor's Anthropic key is checked for its shape, handed to the job and nothing else:
it is never logged, stored or echoed, and log records are scrubbed of anything shaped like
one.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import anyio
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .composer.genres import GENRES
from .jobs import JobExpired, JobManager, QueueFull
from .knowledge import KnowledgeBase
from .pipeline import ComposeInputs, run_pipeline
from .render.quality import current_quality
from .render.renderer import encode_mp3
from .tools import AudioLoadError, analyze_audio

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("copilot")

STATIC_DIR = Path(__file__).parent / "static"
DEMOS_INDEX = STATIC_DIR / "demos" / "index.json"
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "60"))  # /analyze and the reference
ALLOWED_EXTENSIONS = {".wav", ".flac", ".aif", ".aiff", ".ogg", ".mp3", ".m4a"}
MELODY_MAX_MB = 5
MELODY_EXTENSIONS = {".webm", ".ogg", ".wav", ".m4a", ".mp3"}
IMAGE_MAX_MB = 8
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
COMPOSE_RATE_LIMIT_PER_HOUR = int(os.environ.get("COMPOSE_RATE_LIMIT_PER_HOUR", "10"))
MIN_DURATION_S, DEFAULT_DURATION_S, MAX_DURATION_S = 60, 90, 180
MAX_TEXT_CHARS = 500
BAD_KEY = "That doesn't look like an Anthropic API key."
_KEY = re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}")  # the whole field must match
_KEY_ANYWHERE = re.compile(r"sk-ant-[A-Za-z0-9_\-]+")
_REDACTED_KEY = "sk-ant-***"
_SEED_LIMIT = 2 ** 32
# name served -> (key in the job result's "files", media type)
JOB_FILES = {"track.wav": ("mix_wav", "audio/wav"), "track.mp3": ("mix_mp3", "audio/mpeg"),
             "premaster.mp3": ("premaster", "audio/mpeg"),
             "score.json": ("score", "application/json"),
             "report.json": ("report", "application/json")}

# run(inputs, out_dir, progress) -> the job's result, like run_pipeline with its kb bound
ComposeRun = Callable[[ComposeInputs, Path, Callable[[str, float], None]], dict]


def _default_data_dir() -> Path:
    # Hugging Face Spaces mounts persistent storage at /data when enabled
    if os.environ.get("DATA_DIR"):
        return Path(os.environ["DATA_DIR"])
    if Path("/data").is_dir() and os.access("/data", os.W_OK):
        return Path("/data")
    return Path(__file__).resolve().parents[1] / "data"


# --- key redaction in logs --------------------------------------------------------------


def _redact(record: logging.LogRecord) -> None:
    """Replace anything shaped like an Anthropic key in the record's message (with its args
    filled in), its traceback text and its stack text."""
    try:
        message = record.getMessage()
    except Exception:  # pylint: disable=broad-exception-caught  # a broken record stays as is
        return
    clean = _KEY_ANYWHERE.sub(_REDACTED_KEY, message)
    if clean != message:
        record.msg, record.args = clean, None
    if record.exc_info and not record.exc_text:
        record.exc_text = logging.Formatter().formatException(record.exc_info)
    if record.exc_text:
        record.exc_text = _KEY_ANYWHERE.sub(_REDACTED_KEY, record.exc_text)
    if record.stack_info:
        record.stack_info = _KEY_ANYWHERE.sub(_REDACTED_KEY, record.stack_info)


class KeyRedactor(logging.Filter):
    """Scrubs Anthropic keys from every record it sees; never drops one."""

    def filter(self, record: logging.LogRecord) -> bool:
        _redact(record)
        return True


def install_key_redaction() -> None:
    """Put a KeyRedactor on the root and uvicorn loggers and on their handlers, and scrub
    every record as it is created: a logger's own filter does not see the records its
    children propagate to it, so the record factory covers loggers like `app.jobs`."""
    factory = logging.getLogRecordFactory()
    if not getattr(factory, "redacts_keys", False):
        def redacting_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
            record = factory(*args, **kwargs)
            _redact(record)
            return record

        redacting_factory.redacts_keys = True  # type: ignore[attr-defined]
        logging.setLogRecordFactory(redacting_factory)
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        for target in (logger, *logger.handlers):
            if not any(isinstance(f, KeyRedactor) for f in target.filters):
                target.addFilter(KeyRedactor())


# --- helpers ----------------------------------------------------------------------------


class RateLimiter:
    """Sliding-window limit per key (client IP), in memory."""

    def __init__(self, limit: int, window_s: float = 3600):
        self.limit, self.window = limit, window_s
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > self.window:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            return True

    def refund(self, key: str) -> None:
        """Take back the latest hit of `key`: its request was not accepted after all."""
        with self._lock:
            hits = self._hits.get(key)
            if hits:
                hits.pop()


class _KeyedLocks:
    """One lock per key (a job id), forgotten once no one holds or waits for it."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, list] = {}  # key -> [lock, holders and waiters]

    @contextmanager
    def hold(self, key: str) -> Iterator[None]:
        with self._lock:
            entry = self._entries.setdefault(key, [threading.Lock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                yield
        finally:
            with self._lock:
                entry[1] -= 1
                if not entry[1]:
                    del self._entries[key]


@dataclass(repr=False)
class _Submission:
    """A compose job: the inputs and the folder holding its uploads (deleted when it ends)."""

    inputs: ComposeInputs
    upload_dir: Path


class _OpenedFileResponse(FileResponse):
    """A FileResponse over a file the route has already opened, so a job deleted by the
    cleanup thread between the route and the body is still sent whole (POSIX keeps an open
    file's data). Range requests work as in FileResponse; the file is closed at the end."""

    def __init__(self, handle: BinaryIO, media_type: str):
        self._handle = handle
        super().__init__(handle.name, media_type=media_type,
                         stat_result=os.fstat(handle.fileno()))

    @asynccontextmanager
    async def _open_file(self):  # Starlette opens self.path here; reuse the open handle
        yield anyio.wrap_file(self._handle)

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._handle.close()


def open_job_file(path: Path, media_type: str) -> FileResponse:
    """A response for a job's file, opened now; 404 "expired" if it is gone."""
    try:
        handle = open(path, "rb")
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        raise HTTPException(404, "expired") from None
    return _OpenedFileResponse(handle, media_type)


def _copy_limited(upload: UploadFile, dst: BinaryIO, max_mb: int, label: str) -> None:
    size = 0
    while chunk := upload.file.read(1 << 20):
        size += len(chunk)
        if size > max_mb * 1024 * 1024:
            raise HTTPException(413, f"{label} larger than {max_mb} MB")
        dst.write(chunk)


def _looks_like_image(path: Path) -> bool:
    """PNG, JPEG or WebP, by their first bytes."""
    with path.open("rb") as f:
        head = f.read(12)
    return (head.startswith(b"\x89PNG\r\n\x1a\n") or head.startswith(b"\xff\xd8\xff")
            or (head[:4] == b"RIFF" and head[8:12] == b"WEBP"))


def _save_upload(upload: UploadFile | None, dest_dir: Path, field: str,
                 extensions: set[str], max_mb: int) -> Path | None:
    """Save the upload as `<field><suffix>` in dest_dir; None if nothing was sent.
    415 for a type outside `extensions`, 413 past `max_mb`."""
    if upload is None or not upload.filename:
        return None
    suffix = Path(upload.filename).suffix.lower()
    if suffix not in extensions:
        raise HTTPException(415, f"Unsupported {field} file type '{suffix or '?'}'. "
                                 f"Use one of: {', '.join(sorted(extensions))}")
    path = dest_dir / f"{field}{suffix}"
    with path.open("wb") as out:
        _copy_limited(upload, out, max_mb, f"The {field} file is")
    if field == "image" and not _looks_like_image(path):
        raise HTTPException(415, "The image must be a PNG, JPEG or WebP file")
    return path


def _client_ip(request: Request) -> str:
    return request.headers.get("x-forwarded-for", "").split(",")[0].strip() or (
        request.client.host if request.client else "unknown")


# --- the app ----------------------------------------------------------------------------


def create_app(*, run: ComposeRun | None = None, data_dir: Path | None = None) -> FastAPI:
    """The API. Jobs compose with `run_pipeline` and the knowledge base unless `run` is
    given (tests); jobs and uploads live under `data_dir` (default: DATA_DIR, /data when
    writable, else ./data)."""
    data_dir = Path(data_dir) if data_dir is not None else _default_data_dir()
    uploads_root = data_dir / "uploads"
    # One analysis or composition at a time keeps memory bounded; others wait their turn
    analysis_slot = threading.BoundedSemaphore(1)
    limiter = RateLimiter(COMPOSE_RATE_LIMIT_PER_HOUR)
    encode_locks = _KeyedLocks()

    def compose(inputs: ComposeInputs, out_dir: Path, progress: Callable[[str, float], None]) -> dict:
        if run is not None:
            return run(inputs, out_dir, progress)
        return run_pipeline(inputs, out_dir, progress, kb=api.state.kb)

    def run_job(submission: _Submission, out_dir: Path,
                progress: Callable[[str, float], None]) -> dict:
        try:
            with analysis_slot:
                return compose(submission.inputs, out_dir, progress)
        finally:
            submission.inputs.api_key = None
            shutil.rmtree(submission.upload_dir, ignore_errors=True)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        install_key_redaction()
        shutil.rmtree(uploads_root, ignore_errors=True)  # from jobs that died with a restart
        uploads_root.mkdir(parents=True)
        api.state.kb = KnowledgeBase() if run is None else None
        api.state.jobs = JobManager(data_dir / "jobs", run_job)
        try:
            yield
        finally:
            api.state.jobs.shutdown()

    api = FastAPI(title="Producer's Copilot API", version="2.0.0", lifespan=lifespan,
                  description="Compose an original song from a description, a reference "
                              "track, a hummed melody or an image.")
    api.state.analysis_slot = analysis_slot

    @api.exception_handler(JobExpired)
    async def job_expired(_request: Request, _exc: JobExpired):
        return JSONResponse({"detail": "expired"}, status_code=404)

    @api.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError):
        # FastAPI's default body repeats each bad value; a key typed in the wrong field must not be
        errors = [{k: v for k, v in error.items() if k != "input"} for error in exc.errors()]
        return JSONResponse({"detail": jsonable_encoder(errors)}, status_code=422)

    # --- helpers -------------------------------------------------------------------------

    def analyze_upload(upload: UploadFile) -> dict:
        suffix = Path(upload.filename or "").suffix.lower()
        if suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(415, f"Unsupported file type '{suffix or '?'}'. "
                                     f"Use one of: {', '.join(sorted(ALLOWED_EXTENSIONS))}")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            try:
                _copy_limited(upload, tmp, MAX_UPLOAD_MB, "File")
            except HTTPException:
                tmp.close()
                os.unlink(tmp.name)
                raise
            path = tmp.name
        try:
            with analysis_slot:
                try:
                    return analyze_audio(path)
                finally:
                    gc.collect()
        except AudioLoadError as exc:
            raise HTTPException(422, str(exc)) from exc
        finally:
            os.unlink(path)

    def jobs() -> JobManager:
        return api.state.jobs

    def done_files(job_id: str) -> dict:
        """The files of a finished job; JobExpired (404) or 409 "not ready" otherwise."""
        status = jobs().status(job_id)
        if status["state"] != "done":
            raise HTTPException(409, "not ready")
        return status["result"]["files"]

    def job_path(job_id: str, name: str) -> Path:
        try:
            return jobs().path(job_id, name)
        except ValueError:
            raise HTTPException(404, "Not Found") from None

    def as_mp3(job_id: str, name: str) -> Path:
        """The job's file `name` as MP3 next to it, encoded the first time it is asked for.
        A per-job lock keeps two requests from encoding the same file at once."""
        src = job_path(job_id, name)
        dst = src.with_suffix(".mp3")
        with encode_locks.hold(job_id):
            if not dst.is_file():
                if not src.is_file():
                    raise HTTPException(404, "expired")
                partial = dst.with_name(f".{dst.stem}.partial.mp3")
                try:
                    encode_mp3(src, partial)
                    os.replace(partial, dst)
                finally:
                    partial.unlink(missing_ok=True)
        return dst

    # --- routes --------------------------------------------------------------------------

    @api.get("/health")
    def health():
        return {"status": "ok", "queue": jobs().active(), "quality": current_quality().name,
                "claude": "per-request key"}

    @api.get("/genres")
    def genres():
        return [{"id": g.id, "name": g.name, "bpm_range": list(g.bpm_range),
                 "lufs_target": g.lufs_target} for g in GENRES.values()]

    @api.get("/demos")
    def demos():
        try:
            return json.loads(DEMOS_INDEX.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return []

    @api.post("/analyze")
    def analyze(file: UploadFile = File(...)):
        """Analyze an uploaded audio file and return DSP metrics."""
        return analyze_upload(file)

    @api.post("/compose", status_code=202)
    def compose_song(request: Request,
                     text: str = Form("", max_length=MAX_TEXT_CHARS),
                     duration: int = Form(DEFAULT_DURATION_S, ge=MIN_DURATION_S, le=MAX_DURATION_S),
                     seed: int | None = Form(None),
                     reference: UploadFile | None = File(None),
                     melody: UploadFile | None = File(None),
                     image: UploadFile | None = File(None),
                     anthropic_key: str = Form("")):
        """Queue a song. 202 {"job_id"}; poll GET /jobs/{job_id}."""
        api_key = anthropic_key.strip() or None
        if api_key is not None and not _KEY.fullmatch(api_key):
            raise HTTPException(422, BAD_KEY)
        client = _client_ip(request)
        if not limiter.allow(client):
            raise HTTPException(429, f"Limit of {COMPOSE_RATE_LIMIT_PER_HOUR} songs an hour "
                                     "reached; please try again later.")
        upload_dir = Path(tempfile.mkdtemp(dir=uploads_root))
        try:
            inputs = ComposeInputs(
                text=text, duration_s=duration,
                seed=seed if seed is not None else secrets.randbelow(_SEED_LIMIT),
                reference=_save_upload(reference, upload_dir, "reference", ALLOWED_EXTENSIONS,
                                       MAX_UPLOAD_MB),
                melody=_save_upload(melody, upload_dir, "melody", MELODY_EXTENSIONS, MELODY_MAX_MB),
                image=_save_upload(image, upload_dir, "image", IMAGE_EXTENSIONS, IMAGE_MAX_MB),
                api_key=api_key)
            try:
                job_id = jobs().submit(_Submission(inputs, upload_dir))
            except QueueFull as exc:
                raise HTTPException(503, str(exc)) from None
        except BaseException:
            limiter.refund(client)
            shutil.rmtree(upload_dir, ignore_errors=True)
            raise
        log.info("job %s queued (reference=%s, melody=%s, image=%s, claude=%s)", job_id,
                 inputs.reference is not None, inputs.melody is not None,
                 inputs.image is not None, api_key is not None)
        return {"job_id": job_id}

    @api.get("/jobs/{job_id}")
    def job_status(job_id: str):
        return jobs().status(job_id)

    @api.get("/jobs/{job_id}/files/{name}")
    def job_file(job_id: str, name: str):
        if name not in JOB_FILES:
            raise HTTPException(404, "Not Found")
        key, media_type = JOB_FILES[name]
        files = done_files(job_id)
        path = as_mp3(job_id, files[key]) if name == "premaster.mp3" else job_path(job_id, files[key])
        return open_job_file(path, media_type)

    @api.get("/jobs/{job_id}/stems/{track_id}.mp3")
    def job_stem(job_id: str, track_id: str):
        stem = done_files(job_id)["stems"].get(track_id)
        if stem is None:
            raise HTTPException(404, "Unknown track")
        return open_job_file(as_mp3(job_id, stem), "audio/mpeg")

    # --- web page ------------------------------------------------------------------------

    api.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @api.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return api


app = create_app()
