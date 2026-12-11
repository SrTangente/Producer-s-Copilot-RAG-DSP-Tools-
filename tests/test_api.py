"""HTTP API: compose jobs, their files and stems, demos, health, analysis and key hygiene."""

import io
import json
import logging
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app import main
from app.main import create_app
from app.pipeline import ComposeInputs
from tests.conftest import SR, drum_loop

KEY = "sk-ant-api03-" + "A1b2C3d4E5f6G7h8I9j0" * 2
PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 64
JPEG = b"\xff\xd8\xff\xe0" + b"\0" * 64
WEBP = b"RIFF\x40\0\0\0WEBPVP8 " + b"\0" * 64


def wav_bytes(y, sr=SR):
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV")
    return buf.getvalue()


@pytest.fixture(scope="module")
def loop_wav():
    return wav_bytes(drum_loop(seconds=6))


class FakeRun:
    """Stands in for run_pipeline: writes the files the pipeline writes, at once.

    It records the inputs it was given, whether the shared analysis slot was held while it
    ran, and the contents of the uploads it was given. `release` (set by default) lets a test hold it."""

    def __init__(self, fail=False, log_key=False):
        self.fail = fail
        self.log_key = log_key  # log the key, the way a chatty SDK error might
        self.calls: list[dict] = []
        self.release = threading.Event()
        self.release.set()
        self.started = threading.Event()
        self.slot = None  # the app's analysis semaphore, set by the fixture

    def __call__(self, inputs: ComposeInputs, out_dir: Path, progress):
        uploads = {name: getattr(inputs, name) for name in ("reference", "melody", "image")}
        self.calls.append({"inputs": inputs, "api_key": inputs.api_key,
                           "slot_free": self.slot.acquire(blocking=False),
                           "uploads": {k: p.read_bytes() for k, p in uploads.items() if p}})
        if self.calls[-1]["slot_free"]:
            self.slot.release()
        if self.log_key:
            logging.getLogger("anthropic").warning("request failed for key %s", inputs.api_key)
            logging.getLogger("app.pipeline").error(f"Claude said: bad key {inputs.api_key}")  # pylint: disable=logging-fstring-interpolation
        self.started.set()
        progress("composing", 0.1)
        assert self.release.wait(10)
        if self.fail:
            raise RuntimeError("render blew up")
        (out_dir / "stems").mkdir()
        tone = 0.1 * np.sin(2 * np.pi * 220 * np.arange(SR // 4) / SR).astype(np.float32)
        sf.write(out_dir / "stems" / "kick.flac", tone, SR, subtype="PCM_16")
        sf.write(out_dir / "premaster.flac", np.stack([tone, tone], 1), SR, subtype="PCM_16")
        sf.write(out_dir / "mix.wav", np.stack([tone, tone], 1), SR, subtype="PCM_16")
        (out_dir / "mix.mp3").write_bytes(b"ID3 fake mp3")
        report = {"master": {}, "stems": [{"id": "kick", "role": "kick", "preset": "kick_808"}]}
        for name, data in (("score.json", {"bpm": 90}), ("report.json", report),
                           ("brief.json", {"genre": "lofi"})):
            (out_dir / name).write_text(json.dumps(data), encoding="utf-8")
        files = {"mix_wav": "mix.wav", "mix_mp3": "mix.mp3", "premaster": "premaster.flac",
                 "stems": {"kick": "stems/kick.flac"}, "score": "score.json",
                 "report": "report.json", "brief": "brief.json"}
        return {"brief": {"genre": "lofi"}, "plan_engine": "procedural", "notes": [],
                "files": files, "report": report, "timings": {"total": 0.0}}


@pytest.fixture
def fake_run():
    return FakeRun()


@pytest.fixture
def make_client(tmp_path):
    clients = []

    def make(run):
        app = create_app(run=run, data_dir=tmp_path / "data")
        run.slot = app.state.analysis_slot
        client = TestClient(app).__enter__()
        clients.append(client)
        return client

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def client(make_client, fake_run):
    return make_client(fake_run)


@pytest.fixture
def client_limit_1(monkeypatch, make_client, fake_run):
    monkeypatch.setattr(main, "COMPOSE_RATE_LIMIT_PER_HOUR", 1)
    return make_client(fake_run)


def poll(client, job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = client.get(f"/jobs/{job_id}").json()
        if status["state"] in ("done", "failed"):
            return status
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")


@pytest.fixture
def done_job(client):
    job_id = client.post("/compose", data={"text": "lofi"}).json()["job_id"]
    assert poll(client, job_id)["state"] == "done"
    return job_id


def uploads_left(tmp_path):
    root = tmp_path / "data" / "uploads"
    return sorted(p.name for p in root.rglob("*")) if root.exists() else []


# -- compose lifecycle --------------------------------------------------------------------


def test_compose_lifecycle(client, fake_run):
    r = client.post("/compose", data={"text": "lofi", "duration": "60", "seed": "7"})
    assert r.status_code == 202
    jid = r.json()["job_id"]
    st = poll(client, jid)
    assert st["state"] == "done"
    inputs = fake_run.calls[0]["inputs"]
    assert (inputs.text, inputs.duration_s, inputs.seed) == ("lofi", 60, 7)
    assert (inputs.reference, inputs.melody, inputs.image, inputs.api_key) == (None,) * 4
    mp3 = client.get(f"/jobs/{jid}/files/track.mp3")
    assert mp3.status_code == 200 and mp3.headers["content-type"] == "audio/mpeg"
    assert mp3.content == b"ID3 fake mp3"
    first_stem = st["result"]["report"]["stems"][0]["id"]
    stem = client.get(f"/jobs/{jid}/stems/{first_stem}.mp3")
    assert stem.status_code == 200 and stem.headers["content-type"] == "audio/mpeg"
    assert len(stem.content) > 100


def test_defaults_duration_and_random_seed(client, fake_run):
    for _ in range(2):
        poll(client, client.post("/compose", data={}).json()["job_id"])
    first, second = (call["inputs"] for call in fake_run.calls)
    assert first.duration_s == second.duration_s == 90
    assert first.text == ""
    assert isinstance(first.seed, int) and first.seed != second.seed


def test_every_job_file(client, done_job):
    expected = {"track.wav": "audio/wav", "track.mp3": "audio/mpeg",
                "premaster.mp3": "audio/mpeg", "score.json": "application/json",
                "report.json": "application/json"}
    for name, media_type in expected.items():
        r = client.get(f"/jobs/{done_job}/files/{name}")
        assert r.status_code == 200, name
        assert r.headers["content-type"].split(";")[0] == media_type, name
    assert client.get(f"/jobs/{done_job}/files/score.json").json() == {"bpm": 90}
    wav = client.get(f"/jobs/{done_job}/files/track.wav")
    assert sf.info(io.BytesIO(wav.content)).samplerate == SR
    ranged = client.get(f"/jobs/{done_job}/files/track.wav", headers={"Range": "bytes=0-3"})
    assert ranged.status_code == 206 and ranged.content == b"RIFF"


def test_premaster_and_stems_are_encoded_once(client, done_job, monkeypatch):
    calls = []
    real = main.encode_mp3

    def counting(src, dst, *args, **kwargs):
        calls.append(Path(src).name)
        time.sleep(0.2)  # long enough for the second request to arrive while encoding
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(main, "encode_mp3", counting)
    for url in (f"/jobs/{done_job}/files/premaster.mp3", f"/jobs/{done_job}/stems/kick.mp3"):
        results = []
        threads = [threading.Thread(target=lambda u=url: results.append(client.get(u)))
                   for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert [r.status_code for r in results] == [200, 200]
        assert results[0].content == results[1].content
        assert client.get(url).status_code == 200  # served from the cached file
    assert calls == ["premaster.flac", "kick.flac"]


def test_unknown_stem_and_file_names(client, done_job):
    assert client.get(f"/jobs/{done_job}/stems/snare.mp3").status_code == 404
    assert client.get(f"/jobs/{done_job}/files/brief.json").status_code == 404
    assert client.get(f"/jobs/{done_job}/files/mix.wav").status_code == 404


def test_not_ready_is_409(make_client):
    run = FakeRun()
    run.release.clear()
    client = make_client(run)
    jid = client.post("/compose", data={}).json()["job_id"]
    assert run.started.wait(5)
    status = client.get(f"/jobs/{jid}").json()
    assert status["state"] == "running" and status["stage"] == "composing"
    for url in (f"/jobs/{jid}/files/track.mp3", f"/jobs/{jid}/stems/kick.mp3"):
        r = client.get(url)
        assert r.status_code == 409 and r.json() == {"detail": "not ready"}
    run.release.set()
    assert poll(client, jid)["state"] == "done"


def test_failed_job_files_are_409(make_client, tmp_path):
    client = make_client(FakeRun(fail=True))
    jid = client.post("/compose", data={}).json()["job_id"]
    status = poll(client, jid)
    assert status["state"] == "failed" and "render blew up" not in json.dumps(status)
    r = client.get(f"/jobs/{jid}/files/track.wav")
    assert r.status_code == 409 and r.json() == {"detail": "not ready"}
    assert uploads_left(tmp_path) == []


def test_expired_job(client):
    for url in ("/jobs/does-not-exist", "/jobs/does-not-exist/files/track.mp3",
                "/jobs/does-not-exist/stems/kick.mp3"):
        r = client.get(url)
        assert r.status_code == 404 and r.json() == {"detail": "expired"}, url


def test_file_gone_before_it_is_opened_is_expired(client, done_job, tmp_path):
    (tmp_path / "data" / "jobs" / done_job / "mix.wav").unlink()
    r = client.get(f"/jobs/{done_job}/files/track.wav")
    assert r.status_code == 404 and r.json() == {"detail": "expired"}


def test_path_traversal(client, done_job):
    assert client.get(f"/jobs/{done_job}/files/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert client.get(f"/jobs/{done_job}/files/../../etc/passwd").status_code == 404
    assert client.get(f"/jobs/{done_job}/stems/..%2Fscore.mp3").status_code == 404
    assert client.get(f"/jobs/{done_job}/stems/..%2F..%2F..%2Fetc%2Fpasswd.mp3").status_code == 404
    r = client.get("/jobs/..%2F..%2Fetc/files/track.wav")
    assert r.status_code == 404


# -- inputs ------------------------------------------------------------------------------


def test_bad_inputs(client):
    assert client.post("/compose", data={"duration": "500"}).status_code == 422
    assert client.post("/compose", files={"image": ("x.gif", b"GIF89a", "image/gif")}).status_code == 415


@pytest.mark.parametrize("data", [{"duration": "59"}, {"duration": "181"}, {"duration": "abc"},
                                  {"seed": "x"}, {"text": "a" * 501}])
def test_invalid_fields_are_422(client, data):
    assert client.post("/compose", data=data).status_code == 422


def test_uploads_reach_the_job_and_are_deleted(client, fake_run, tmp_path, loop_wav):
    files = {"reference": ("ref.WAV", loop_wav, "audio/wav"),
             "melody": ("hum.webm", b"\x1aE\xdf\xa3webm", "audio/webm"),
             "image": ("cover.webp", WEBP, "image/webp")}
    jid = client.post("/compose", data={"text": "x"}, files=files).json()["job_id"]
    assert poll(client, jid)["state"] == "done"
    call = fake_run.calls[0]
    assert call["uploads"] == {"reference": loop_wav, "melody": b"\x1aE\xdf\xa3webm",
                               "image": WEBP}
    assert call["inputs"].reference.suffix == ".wav"
    assert uploads_left(tmp_path) == []


@pytest.mark.parametrize("field,name,data", [
    ("reference", "song.txt", b"abc"), ("reference", "song.webm", b"abc"),
    ("melody", "hum.flac", b"abc"), ("image", "x.gif", b"GIF89a"),
    ("image", "x.png", b"GIF89a not a png"), ("image", "x.bmp", PNG),
    ("reference", "song.wav", b"not audio at all"), ("melody", "hum.webm", PNG),
    ("reference", "song.mp3", b"\xff\x00 not a frame sync")],
    ids=["txt-reference", "webm-reference", "flac-melody", "gif", "gif-named-png", "bmp",
         "text-named-wav", "png-named-webm", "no-frame-sync"])
def test_wrong_formats_are_415(client, tmp_path, field, name, data):
    r = client.post("/compose", files={field: (name, data, "application/octet-stream")})
    assert r.status_code == 415
    assert uploads_left(tmp_path) == []


@pytest.mark.parametrize("field,name,data", [
    ("reference", "a.wav", b"RIFF\x24\0\0\0WAVEfmt "), ("reference", "a.flac", b"fLaC\0\0\0\x22"),
    ("reference", "a.aiff", b"FORM\0\0\0\x24AIFFCOMM"), ("reference", "a.ogg", b"OggS\0\x02"),
    ("reference", "a.mp3", b"ID3\x04\0\0"), ("reference", "a.mp3", b"\xff\xfb\x90\x64"),
    ("reference", "a.m4a", b"\0\0\0\x20ftypM4A "), ("melody", "a.webm", b"\x1aE\xdf\xa3\x9f"),
    ("melody", "a.ogg", b"OggS\0\x02"), ("melody", "a.m4a", b"\0\0\0\x1cftypmp42")],
    ids=["wav", "flac", "aiff", "ogg", "id3", "frame-sync", "m4a", "webm", "ogg-melody", "m4a-melody"])
def test_audio_formats(client, field, name, data):
    assert client.post("/compose", files={field: (name, data, "audio/x")}).status_code == 202


@pytest.mark.parametrize("name,data", [("a.png", PNG), ("a.jpg", JPEG), ("a.jpeg", JPEG),
                                       ("a.webp", WEBP)], ids=["png", "jpg", "jpeg", "webp"])
def test_image_formats(client, name, data):
    assert client.post("/compose", files={"image": (name, data, "image/x")}).status_code == 202


@pytest.mark.parametrize("field,name,limit_mb", [("melody", "hum.wav", 5), ("image", "a.png", 8)])
def test_too_large_uploads_are_413(client, tmp_path, field, name, limit_mb):
    data = PNG + b"\0" * (limit_mb * 1024 * 1024)
    r = client.post("/compose", files={field: (name, data, "application/octet-stream")})
    assert r.status_code == 413
    assert uploads_left(tmp_path) == []


def test_too_large_reference_is_413(client, tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_MB", 1)
    data = b"\0" * (1024 * 1024 + 1)
    r = client.post("/compose", files={"reference": ("a.wav", data, "audio/wav")})
    assert r.status_code == 413
    assert uploads_left(tmp_path) == []


def test_empty_file_fields_count_as_absent(client, fake_run):
    jid = client.post("/compose", files={"image": ("", b"", "application/octet-stream")}).json()
    assert poll(client, jid["job_id"])["state"] == "done"
    assert fake_run.calls[0]["inputs"].image is None


def test_queue_full_is_503_and_cleans_up(make_client, tmp_path):
    run = FakeRun()
    run.release.clear()
    client = make_client(run)
    accepted = [client.post("/compose", data={}, files={"image": ("a.png", PNG, "image/png")})
                for _ in range(4)]  # one running, three waiting
    assert [r.status_code for r in accepted] == [202] * 4
    full = client.post("/compose", data={}, files={"image": ("a.png", PNG, "image/png")})
    assert full.status_code == 503
    assert client.get("/health").json()["queue"] == 4
    run.release.set()
    for r in accepted:
        poll(client, r.json()["job_id"])
    assert uploads_left(tmp_path) == []


# -- the visitor's key -------------------------------------------------------------------


def test_key_never_logged(make_client, caplog):
    caplog.set_level(logging.DEBUG)
    leaky = FakeRun(log_key=True)
    client = make_client(leaky)
    jid = client.post("/compose", data={"anthropic_key": KEY}).json()["job_id"]
    assert poll(client, jid)["state"] == "done"
    assert leaky.calls[0]["api_key"] == KEY  # it reached the job, and the job logged it
    assert KEY not in caplog.text and "sk-ant-***" in caplog.text


@pytest.mark.parametrize("key", ["sk-ant-leak-1", "not-a-key-but-a-secret-12345", "sk-ant-" + "a" * 19,
                                 "sk-ant-" + "a" * 30 + "!"])
def test_malformed_key_is_422_without_echo(client, key, fake_run):
    r = client.post("/compose", data={"anthropic_key": key, "text": "lofi"})
    assert r.status_code == 422
    assert r.json() == {"detail": "That doesn't look like an Anthropic API key."}
    assert key not in r.text
    assert fake_run.calls == []


def test_validation_errors_do_not_echo_inputs(client):
    r = client.post("/compose", data={"seed": KEY, "anthropic_key": KEY})
    assert r.status_code == 422 and KEY not in r.text


def test_key_reaches_the_job_and_nothing_else(client, fake_run, caplog):
    caplog.set_level(logging.DEBUG)
    jid = client.post("/compose", data={"anthropic_key": f" {KEY}\n"}).json()["job_id"]
    status = poll(client, jid)
    assert fake_run.calls[0]["api_key"] == KEY
    assert fake_run.calls[0]["inputs"].api_key is None  # cleared when the job ended
    assert KEY not in json.dumps(status) and KEY not in caplog.text


def test_empty_key_means_no_claude(client, fake_run):
    poll(client, client.post("/compose", data={"anthropic_key": "  "}).json()["job_id"])
    assert fake_run.calls[0]["api_key"] is None


def test_redaction_filter_on_root_and_uvicorn_loggers(client, caplog):
    caplog.set_level(logging.DEBUG)
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access", "app.pipeline"):
        logger = logging.getLogger(name)
        logger.warning("calling with %s", KEY)
        logger.warning(f"inline {KEY} in the message")  # pylint: disable=logging-fstring-interpolation
        logger.warning("in an exception: %s", RuntimeError(f"bad key {KEY}"))
    try:
        raise ValueError(f"traceback with {KEY}")
    except ValueError:
        logging.getLogger("app.jobs").exception("failed")
    assert KEY not in caplog.text and "sk-ant-***" in caplog.text
    assert all(KEY not in r.getMessage() for r in caplog.records)


def test_the_redaction_filter_itself(client):
    for name in ("", "uvicorn", "uvicorn.error", "uvicorn.access"):
        assert any(isinstance(f, main.KeyRedactor) for f in logging.getLogger(name).filters)
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "key %s and %r", (KEY, [KEY]), None)
    assert main.KeyRedactor().filter(record) is True
    assert record.getMessage() == "key sk-ant-*** and ['sk-ant-***']"
    plain = logging.LogRecord("x", logging.INFO, __file__, 1, "job %s queued", ("abc",), None)
    main.KeyRedactor().filter(plain)
    assert (plain.msg, plain.args) == ("job %s queued", ("abc",))  # untouched without a key


# -- rate limit --------------------------------------------------------------------------


def test_rate_limit(client_limit_1):
    client_limit_1.post("/compose", data={})
    assert client_limit_1.post("/compose", data={}).status_code == 429


def test_rate_limit_counts_only_accepted_jobs(client_limit_1):
    other_ip = {"CF-Connecting-IP": "203.0.113.9"}
    assert client_limit_1.post("/compose", data={"duration": "500"}).status_code == 422
    assert client_limit_1.post("/compose", data={"anthropic_key": "nope"}).status_code == 422
    bad_image = {"image": ("x.gif", b"GIF89a", "image/gif")}
    assert client_limit_1.post("/compose", files=bad_image).status_code == 415
    assert client_limit_1.post("/compose", data={}).status_code == 202
    assert client_limit_1.post("/compose", data={}).status_code == 429
    assert client_limit_1.post("/compose", data={}, headers=other_ip).status_code == 202


def test_spoofed_leftmost_forwarded_for_is_still_limited(client_limit_1):
    for spoof in ("1.1.1.1", "2.2.2.2"):  # Render's proxy appends the real address on the right
        r = client_limit_1.post("/compose", data={},
                                headers={"X-Forwarded-For": f"{spoof}, 198.51.100.7"})
    assert r.status_code == 429


@pytest.mark.parametrize("headers,expected", [
    ({"True-Client-IP": "203.0.113.1", "CF-Connecting-IP": "203.0.113.2",
      "X-Forwarded-For": "203.0.113.3"}, "203.0.113.1"),
    ({"CF-Connecting-IP": "2001:db8::1", "X-Forwarded-For": "203.0.113.3"}, "2001:db8::1"),
    ({"X-Forwarded-For": "10.0.0.1, 203.0.113.3 "}, "203.0.113.3"),
    ({"X-Forwarded-For": "203.0.113.3, not-an-ip"}, "testclient"),
    ({"True-Client-IP": "<script>"}, "testclient"),
    ({}, "testclient")])
def test_client_ip_sources(headers, expected):
    from starlette.requests import Request  # pylint: disable=import-outside-toplevel

    scope = {"type": "http", "client": ("testclient", 123),
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()]}
    assert main.client_ip(Request(scope)) == expected


def test_rate_limiter_forgets_idle_keys_and_caps_its_map():
    limiter = main.RateLimiter(2, window_s=60, max_keys=3)
    limiter.allow("a")
    limiter.refund("a")
    assert limiter.keys() == 0  # an emptied deque is dropped
    for key in "bcde":
        assert limiter.allow(key)
    assert limiter.keys() == 3  # the oldest key ("b") was evicted
    assert limiter.allow("b")  # ...so it starts afresh


def test_rate_limiter_drops_expired_keys():
    now = [0.0]
    limiter = main.RateLimiter(1, window_s=10, clock=lambda: now[0])
    for key in ("1.1.1.1", "2.2.2.2", "3.3.3.3"):
        limiter.allow(key)
    now[0] = 11
    assert limiter.allow("4.4.4.4")
    assert limiter.keys() == 1  # the others' hits all left the window
    assert limiter.allow("1.1.1.1")


def test_global_compose_cap(monkeypatch, make_client, fake_run):
    monkeypatch.setattr(main, "COMPOSE_GLOBAL_LIMIT_PER_HOUR", 2)
    client = make_client(fake_run)
    codes = [client.post("/compose", data={}, headers={"CF-Connecting-IP": f"203.0.113.{i}"}
                         ).status_code for i in range(3)]
    assert codes == [202, 202, 429]


def test_global_cap_counts_only_accepted_jobs(monkeypatch, make_client, fake_run):
    monkeypatch.setattr(main, "COMPOSE_GLOBAL_LIMIT_PER_HOUR", 1)
    client = make_client(fake_run)
    bad_image = {"image": ("x.gif", b"GIF89a", "image/gif")}
    assert client.post("/compose", files=bad_image).status_code == 415
    assert client.post("/compose", data={}).status_code == 202


def test_analyze_rate_limit(monkeypatch, make_client, fake_run, loop_wav):
    monkeypatch.setattr(main, "ANALYZE_RATE_LIMIT_PER_HOUR", 1)
    client = make_client(fake_run)
    upload = {"file": ("mix.wav", loop_wav, "audio/wav")}
    assert client.post("/analyze", files=upload).status_code == 200
    assert client.post("/analyze", files=upload).status_code == 429
    assert client.post("/compose", data={}).status_code == 202


def test_analyze_is_busy_while_a_song_renders(monkeypatch, make_client, fake_run, loop_wav):
    monkeypatch.setattr(main, "ANALYZE_WAIT_S", 0.05)
    monkeypatch.setattr(main, "ANALYZE_RATE_LIMIT_PER_HOUR", 1)
    client = make_client(fake_run)
    slot = client.app.state.analysis_slot
    assert slot.acquire(timeout=1)
    try:
        r = client.post("/analyze", files={"file": ("mix.wav", loop_wav, "audio/wav")})
        assert r.status_code == 503 and r.json() == {"detail": "busy"}
        assert client.get("/health").status_code == 200
    finally:
        slot.release()
    r = client.post("/analyze", files={"file": ("mix.wav", loop_wav, "audio/wav")})
    assert r.status_code == 200  # the busy attempt was not counted against the visitor


# -- request size ------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/compose", "/analyze"])
def test_declared_body_over_the_cap_is_413_unread(make_client, fake_run, path):
    client = make_client(fake_run)
    cap = main.BODY_LIMITS[path]
    r = client.post(path, content=b"x", headers={"content-length": str(cap + 1),
                                                 "content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    assert fake_run.calls == []


@pytest.mark.parametrize("path", ["/compose", "/analyze"])
def test_streamed_body_over_the_cap_is_413(monkeypatch, make_client, fake_run, tmp_path, path):
    monkeypatch.setitem(main.BODY_LIMITS, path, 256 * 1024)
    client = make_client(fake_run)
    sent = []

    def chunks():  # no Content-Length: sent chunked
        yield b"--b\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n"
        for _ in range(16):
            sent.append(1)
            yield b"\0" * 64 * 1024

    r = client.post(path, content=chunks(),
                    headers={"content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
    assert fake_run.calls == [] and uploads_left(tmp_path) == []


def test_bodies_under_the_cap_pass(monkeypatch, make_client, fake_run):
    monkeypatch.setitem(main.BODY_LIMITS, "/compose", 64 * 1024)
    client = make_client(fake_run)
    assert client.post("/compose", data={"text": "lofi"}).status_code == 202
    big = {"image": ("a.png", PNG + b"\0" * 128 * 1024, "image/png")}
    assert client.post("/compose", files=big).status_code == 413


def test_rate_limit_does_not_apply_to_other_routes(client_limit_1, loop_wav):
    client_limit_1.post("/compose", data={})
    assert client_limit_1.get("/health").status_code == 200
    for _ in range(2):
        r = client_limit_1.post("/analyze", files={"file": ("mix.wav", loop_wav, "audio/wav")})
        assert r.status_code == 200


# -- the rest of the routes --------------------------------------------------------------


def test_health(client, monkeypatch):
    assert client.get("/health").json() == {"status": "ok", "queue": 0, "quality": "full",
                                            "claude": "per-request key"}
    monkeypatch.setenv("RENDER_QUALITY", "lite")
    assert client.get("/health").json()["quality"] == "lite"


def test_index(client):
    page = client.get("/")
    assert page.status_code == 200 and "<html" in page.text


def test_genres(client):
    genres = client.get("/genres").json()
    assert {g["id"] for g in genres} == {"lofi", "house", "synthwave", "ambient", "trap", "dnb"}
    lofi = next(g for g in genres if g["id"] == "lofi")
    assert set(lofi) == {"id", "name", "bpm_range", "lufs_target"}
    low, high = lofi["bpm_range"]
    assert low < high and isinstance(lofi["lufs_target"], float)


def test_demos(client, monkeypatch, tmp_path):
    monkeypatch.setattr(main, "DEMOS_INDEX", tmp_path / "missing" / "index.json")
    assert client.get("/demos").json() == []
    index = tmp_path / "index.json"
    demos = [{"id": "synthwave", "title": "Night drive", "mp3": "/static/demos/synthwave.mp3"}]
    index.write_text(json.dumps(demos), encoding="utf-8")
    monkeypatch.setattr(main, "DEMOS_INDEX", index)
    assert client.get("/demos").json() == demos


def test_analyze(client, loop_wav):
    r = client.post("/analyze", files={"file": ("mix.wav", loop_wav, "audio/wav")})
    assert r.status_code == 200
    assert r.json()["bpm"] == pytest.approx(120, abs=3)


def test_analyze_rejects_bad_uploads(client):
    assert client.post("/analyze", files={"file": ("notes.txt", b"abc", "text/plain")}).status_code == 415
    assert client.post("/analyze", files={"file": ("fake.wav", b"garbage", "audio/wav")}).status_code == 422


def test_compose_runs_inside_the_analysis_slot(client, fake_run):
    poll(client, client.post("/compose", data={}).json()["job_id"])
    assert fake_run.calls[0]["slot_free"] is False


def test_old_routes_are_gone(client):
    assert client.get("/targets").status_code == 404
    assert client.post("/tips").status_code in (404, 405)
    assert client.get("/references").status_code == 404


# -- lifespan ----------------------------------------------------------------------------


def test_lifespan_builds_the_knowledge_base_and_the_job_manager(monkeypatch, tmp_path):
    events = []

    class FakeKB:
        def __init__(self):
            events.append("kb")

    class RecordingJobManager(main.JobManager):
        def __init__(self, work_dir, run, *args, **kwargs):
            events.append(("jobs", Path(work_dir)))
            super().__init__(work_dir, run, *args, **kwargs)

        def shutdown(self):
            events.append("shutdown")
            super().shutdown()

    def fake_pipeline(inputs, out_dir, progress, *, kb):
        events.append(("pipeline", type(kb).__name__, inputs.text))
        return {"files": {}}

    monkeypatch.setattr(main, "KnowledgeBase", FakeKB)
    monkeypatch.setattr(main, "JobManager", RecordingJobManager)
    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
    stale = tmp_path / "uploads" / "tmpold"
    stale.mkdir(parents=True)
    app = create_app(data_dir=tmp_path)
    assert events == []  # nothing is built at import or create_app time
    with TestClient(app) as client:
        assert events == ["kb", ("jobs", tmp_path / "jobs")]
        assert not stale.exists()  # uploads left by a previous run
        poll(client, client.post("/compose", data={"text": "hi"}).json()["job_id"])
        assert ("pipeline", "FakeKB", "hi") in events
    assert events[-1] == "shutdown"


def test_data_dir_defaults_to_the_env(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "d"))
    with TestClient(create_app(run=FakeRun())) as client:
        assert client.get("/health").status_code == 200
    assert (tmp_path / "d" / "jobs").is_dir()
