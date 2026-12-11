"""JobManager: one worker, a bounded queue, expiry and key hygiene."""

import functools
import json
import logging
import threading
import time

import pytest

from app.composer.agent import LLMError
from app.jobs import JobExpired, JobManager, QueueFull
from app.pipeline import ComposeInputs, InputError, run_pipeline
from tests.conftest import FastFakeRenderer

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
    first.release.set()
    done = [wait_done(jm, j) for j in [a] + rest]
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
        raise RuntimeError(f"exploded with {job_inputs.api_key}")

    jm = managers(tmp_path, run=leaky_run)
    status = wait_done(jm, jm.submit(inputs(api_key=KEY)))
    assert status["state"] == "failed" and status["result"] is None
    assert status["error"] == "Something went wrong while composing. Please try again."
    assert KEY not in json.dumps(status) and "Traceback" not in json.dumps(status)
    assert KEY not in caplog.text
    assert "RuntimeError" in caplog.text  # still logged server-side, without the message


def test_input_errors_reach_the_user(tmp_path, managers):
    def bad_reference(job_inputs, out_dir, progress):
        raise InputError("Could not read the reference file")

    jm = managers(tmp_path, run=bad_reference)
    status = wait_done(jm, jm.submit(inputs()))
    assert (status["state"], status["error"]) == ("failed", "Could not read the reference file")


def test_claude_failure_through_the_queue(tmp_path, managers, kb, caplog):  # Review Focus 3
    caplog.set_level(logging.DEBUG)

    class FailingProducer:
        def interpret(self, *_args, **_kwargs):
            raise LLMError("Claude request failed: authentication")

        def produce(self, *_args, **_kwargs):
            raise LLMError("Claude request failed: authentication")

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
    jm.cleanup()
    assert not job_dir.exists()
    with pytest.raises(JobExpired):
        jm.path(jid, "result.txt")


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
    jm = managers(tmp_path, run=instant_run, ttl_s=0, cleanup_every_s=0.02)
    jid = jm.submit(inputs())
    job_dir = tmp_path / jid
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and (not job_dir.exists()
                                           or not (job_dir / "result.txt").exists()):
        time.sleep(0.005)
    while time.monotonic() < deadline and job_dir.exists():
        time.sleep(0.01)
    assert not job_dir.exists()
    with pytest.raises(JobExpired):
        jm.status(jid)


def test_work_dir_is_cleared_at_start(tmp_path, managers):
    stale = tmp_path / "old-job" / "mix.wav"
    stale.parent.mkdir()
    stale.write_bytes(b"x")
    managers(tmp_path, run=instant_run)
    assert tmp_path.is_dir() and not stale.parent.exists()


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
