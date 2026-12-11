"""JobManager: one worker, a bounded queue, expiry and key hygiene."""

import functools
import json
import logging
import threading
import time

import pytest

from app.errors import InputError
from app.jobs import GENERIC_ERROR, JobExpired, JobManager, QueueFull
from app.pipeline import ComposeInputs, run_pipeline
from tests.conftest import FailingProducer, FastFakeRenderer

KEY = "sk-ant-xyz"


def inputs(api_key=None, text="lofi"):
    return ComposeInputs(text, 60, 1, None, None, None, api_key)


def instant_run(job_inputs, out_dir, progress):
    progress("composing", 0.5)
    job_inputs.api_key = None
    (out_dir / "result.txt").write_text("ok")
    return {"plan_engine": "procedural", "files": {"result": "result.txt"}}


class Blocker:
    """A run that reports progress, then waits until released."""

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()

    def __call__(self, job_inputs, out_dir, progress):
        progress("composing", 0.3)
        self.started.set()
        assert self.release.wait(10)
        return {"text": job_inputs.text}


def wait_done(jm, job_id, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        status = jm.status(job_id)
        if status["state"] in ("done", "failed"):
            return status
        time.sleep(0.01)
    raise AssertionError(f"job {job_id} did not finish")


class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def managers():
    started = []

    def make(*args, **kwargs):
        jm = JobManager(*args, **kwargs)
        started.append(jm)
        return jm

    yield make
    for jm in started:
        jm.shutdown()


def test_queue_full_and_expiry(tmp_path, managers):
    blocking_run = Blocker()
    jm = managers(tmp_path, run=blocking_run, max_queue=1, ttl_s=0)
    jm.submit(inputs())
    jm.submit(inputs())
    with pytest.raises(QueueFull):
        jm.submit(inputs())
    with pytest.raises(JobExpired):
        jm.status("nope")
    blocking_run.release.set()


def test_key_not_in_status(tmp_path, managers, caplog):
    caplog.set_level(logging.DEBUG)
    jm = managers(tmp_path, run=instant_run)
    jid = jm.submit(inputs(api_key=KEY))
    status = wait_done(jm, jid)
    assert status["state"] == "done" and status["result"]["plan_engine"] == "procedural"
    assert KEY not in json.dumps(status) and KEY not in repr(inputs(api_key=KEY))
    assert KEY not in caplog.text


def test_status_while_queued_running_and_done(tmp_path, managers):
    first = Blocker()
    jm = managers(tmp_path, run=first, max_queue=3)
    a = jm.submit(inputs(text="a"))
    rest = [jm.submit(inputs(text=t)) for t in "bc"]
    assert first.started.wait(5)
    running = jm.status(a)
    assert running["state"] == "running" and running["position"] is None
    assert (running["stage"], running["progress"]) == ("composing", 0.3)
    assert [jm.status(j)["position"] for j in rest] == [1, 2]
    assert all(jm.status(j)["state"] == "queued" for j in rest)
    assert set(jm.status(a)) == {"id", "state", "stage", "progress", "error", "result",
                                 "position"}
    assert jm.active() == 3  # the running job and the two waiting ones
    first.release.set()
    done = [wait_done(jm, j) for j in [a] + rest]
    assert jm.active() == 0
    assert [d["result"]["text"] for d in done] == ["a", "b", "c"]
    assert all(d["state"] == "done" and d["progress"] == 1.0 and d["stage"] == "done"
               and d["position"] is None and d["error"] is None for d in done)


def test_a_freed_slot_takes_a_new_job(tmp_path, managers):
    jm = managers(tmp_path, run=instant_run, max_queue=0)
    for _ in range(3):
        wait_done(jm, jm.submit(inputs()))


def test_failure_hides_the_key_and_the_traceback(tmp_path, managers, caplog):
    caplog.set_level(logging.DEBUG)

    def leaky_run(job_inputs, out_dir, progress):
        progress("mixing", 0.75)
        raise RuntimeError(f"exploded with {job_inputs.api_key} " + "x" * 1000)

    jm = managers(tmp_path, run=leaky_run)
    status = wait_done(jm, jm.submit(inputs(api_key=KEY)))
    assert status["state"] == "failed" and status["result"] is None
    assert status["error"] == GENERIC_ERROR
    assert KEY not in json.dumps(status) and "Traceback" not in json.dumps(status)
    # R43: logged server-side with the stage and the message, the key redacted, cut short
    assert KEY not in caplog.text
    record = next(r.getMessage() for r in caplog.records if "failed" in r.getMessage())
    assert "at stage mixing" in record and "RuntimeError: exploded with sk-ant-*** xxx" in record
    assert "x" * 300 not in record


def test_input_errors_reach_the_user(tmp_path, managers):
    def bad_reference(job_inputs, out_dir, progress):
        raise InputError("Could not read the reference file")

    jm = managers(tmp_path, run=bad_reference)
    status = wait_done(jm, jm.submit(inputs()))
    assert (status["state"], status["error"]) == ("failed", "Could not read the reference file")


def test_claude_failure_through_the_queue(tmp_path, managers, kb, caplog):  # Review Focus 3
    caplog.set_level(logging.DEBUG)

    run = functools.partial(run_pipeline, kb=kb, producer_factory=lambda key: FailingProducer(),
                            renderer=FastFakeRenderer())
    jm = managers(tmp_path / "work", run=run)
    jid = jm.submit(inputs(api_key=KEY, text="house"))
    status = wait_done(jm, jid)
    assert status["state"] == "done" and status["result"]["plan_engine"] == "procedural"
    assert any("Claude unavailable" in n for n in status["result"]["notes"])
    assert jm.path(jid, status["result"]["files"]["mix_wav"]).is_file()
    assert KEY not in json.dumps(status) and KEY not in caplog.text
    for path in (tmp_path / "work").rglob("*"):
        assert path.is_dir() or KEY.encode() not in path.read_bytes()


def test_finished_jobs_expire(tmp_path, managers):  # Review Focus 4
    clock = FakeClock()
    jm = managers(tmp_path, run=instant_run, ttl_s=60, clock=clock)
    jid = jm.submit(inputs())
    assert wait_done(jm, jid)["state"] == "done"
    job_dir = jm.path(jid, "result.txt").parent
    clock.now += 59
    jm.cleanup()
    assert jm.status(jid)["state"] == "done" and job_dir.is_dir()
    clock.now += 2
    with pytest.raises(JobExpired):
        jm.status(jid)  # expired even before the cleanup runs
    with pytest.raises(JobExpired):
        jm.path(jid, "result.txt")
    jm.cleanup()
    # its files stay for the grace period, so a download that began just before is served
    assert job_dir.is_dir()
    clock.now += 118  # 179 s after it finished
    jm.cleanup()
    assert job_dir.is_dir()
    clock.now += 1  # ttl (60 s) + grace (120 s)
    jm.cleanup()
    assert not job_dir.exists()
    with pytest.raises(JobExpired):
        jm.status(jid)


def test_queued_and_running_jobs_never_expire(tmp_path, managers):
    clock, blocker = FakeClock(), Blocker()
    jm = managers(tmp_path, run=blocker, ttl_s=0, clock=clock)
    a, b = jm.submit(inputs()), jm.submit(inputs())
    assert blocker.started.wait(5)
    clock.now += 10_000
    jm.cleanup()
    assert jm.status(a)["state"] == "running" and jm.status(b)["state"] == "queued"
    blocker.release.set()


def test_the_cleanup_thread_removes_old_jobs(tmp_path, managers):
    ran = threading.Event()

    def run(job_inputs, out_dir, progress):
        ran.set()
        return instant_run(job_inputs, out_dir, progress)

    jm = managers(tmp_path, run=run, ttl_s=0, grace_s=0, cleanup_every_s=0.02)
    jid = jm.submit(inputs())
    job_dir = tmp_path / jid
    assert ran.wait(5)
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and job_dir.exists():
        time.sleep(0.01)
    assert not job_dir.exists()
    with pytest.raises(JobExpired):
        jm.status(jid)


def test_old_job_dirs_are_cleared_at_start(tmp_path, managers):
    stale = tmp_path / ("0123456789abcdef" * 2) / "mix.wav"
    stale.parent.mkdir()
    stale.write_bytes(b"x")
    (tmp_path / "keep-me").mkdir()
    (tmp_path / "notes.txt").write_text("not a job")
    managers(tmp_path, run=instant_run)
    assert not stale.parent.exists()
    assert (tmp_path / "keep-me").is_dir() and (tmp_path / "notes.txt").is_file()


def test_path_stays_inside_the_job(tmp_path, managers):
    jm = managers(tmp_path, run=instant_run)
    jid = jm.submit(inputs())
    wait_done(jm, jid)
    assert jm.path(jid, "result.txt") == tmp_path / jid / "result.txt"
    assert jm.path(jid, "stems/bass.flac") == tmp_path / jid / "stems" / "bass.flac"
    for bad in ("../x", "/etc/passwd", "stems/../../x"):
        with pytest.raises(ValueError):
            jm.path(jid, bad)
    with pytest.raises(JobExpired):
        jm.path("nope", "result.txt")


def test_shutdown_stops_the_threads(tmp_path):
    before = set(threading.enumerate())
    jm = JobManager(tmp_path, run=instant_run)
    threads = [t for t in threading.enumerate() if t not in before]
    assert len(threads) == 2 and all(t.daemon for t in threads)
    jm.shutdown()
    assert all(not t.is_alive() for t in threads)


def test_a_base_exception_fails_the_job_and_the_worker_lives_on(tmp_path, managers, caplog):
    calls = []

    def exiting_run(job_inputs, out_dir, progress):
        calls.append(1)
        if len(calls) == 1:
            raise SystemExit(3)
        return {"ok": True}

    jm = managers(tmp_path, run=exiting_run)
    first = wait_done(jm, jm.submit(inputs()))
    assert (first["state"], first["error"]) == ("failed", GENERIC_ERROR)
    second = wait_done(jm, jm.submit(inputs()))
    assert second["state"] == "done" and second["result"] == {"ok": True}
    assert "SystemExit" in caplog.text


def test_a_failed_job_keeps_its_last_stage(tmp_path, managers):
    def failing_render(job_inputs, out_dir, progress):
        progress("rendering:bass", 0.42)
        raise ValueError("the score is empty: nothing to render")

    jm = managers(tmp_path, run=failing_render)
    status = wait_done(jm, jm.submit(inputs()))
    assert (status["state"], status["stage"], status["progress"]) == (
        "failed", "rendering:bass", 0.42)


def test_submit_after_shutdown_is_refused(tmp_path):
    jm = JobManager(tmp_path, run=instant_run)
    jm.shutdown()
    with pytest.raises(RuntimeError):
        jm.submit(inputs())


def test_job_expired_reads_cleanly(tmp_path, managers):
    jm = managers(tmp_path, run=instant_run)
    with pytest.raises(JobExpired) as info:
        jm.status("nope")
    assert str(info.value) == "expired"


def test_the_job_queue_does_not_load_the_dsp():
    import subprocess  # pylint: disable=import-outside-toplevel
    import sys  # pylint: disable=import-outside-toplevel

    code = "import sys, app.jobs; print('app.render.renderer' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                         text=True).stdout
    assert out.strip() == "False"
