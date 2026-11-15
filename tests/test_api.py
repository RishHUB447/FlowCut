"""API contract tests. The pipeline itself is stubbed so these run in milliseconds."""
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import flowcut.api.jobs as jobs_mod
from flowcut.api.jobs import JobManager



def _sample() -> Path | None:
    """Any real clip in samples/ (the repo ships different demo footage over time)."""
    root = Path(__file__).resolve().parents[1] / "samples"
    found = sorted(root.glob("*.mp4")) if root.is_dir() else []
    return found[0] if found else None


SAMPLE = _sample()
needs_sample = pytest.mark.skipif(SAMPLE is None, reason="no sample video in samples/")



@pytest.fixture()
def client(tmp_path, monkeypatch):
    import flowcut.api.app as app_mod

    def fake_execute(job, manager):
        manager.log(job, "stubbed pipeline")
        job.cuts = [{"index": 0, "start": 1.0, "end": 5.0, "duration": 4.0,
                     "mood": "hype", "role": "hook", "why": "stub", "text": "hello"}]
        job.summary = {"duration": 4.0, "provider": "offline",
                       "render": {"resolution": "1920x1080", "music": True}}
        job.output = str(tmp_path / f"{job.id}.mp4")
        Path(job.output).write_bytes(b"\x00" * 16)

    monkeypatch.setattr(jobs_mod, "_execute", fake_execute)
    manager = JobManager(tmp_path, autostart=True)
    monkeypatch.setattr(app_mod, "manager", manager)
    with TestClient(app_mod.app) as c:
        yield c


def wait_for(client, job_id, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        data = client.get(f"/api/jobs/{job_id}").json()
        if data["status"] in ("done", "error", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} never finished")


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert "director" in body and "whisper_model" in body


def test_options(client):
    body = client.get("/api/options").json()
    assert "horizontal" in [f["value"] for f in body["formats"]]
    assert "auto" in body["providers"]


def test_index_serves_the_ui(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "FlowCut" in res.text


def test_create_requires_a_source(client):
    res = client.post("/api/jobs", data={"target": "45"})
    assert res.status_code == 400


def test_create_rejects_missing_path(client):
    res = client.post("/api/jobs", data={"source": "C:/nope/missing.mp4"})
    assert res.status_code == 404


def test_create_rejects_bad_target(client):
    res = client.post("/api/jobs", data={"source": str(SAMPLE), "target": "500"})
    assert res.status_code == 400


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample video not present")
def test_job_lifecycle(client):
    res = client.post("/api/jobs", data={"source": str(SAMPLE), "target": "40",
                                        "format": "vertical", "provider": "offline"})
    assert res.status_code == 202
    job = res.json()
    assert job["status"] in ("queued", "running")
    assert "source" not in job, "local paths must not leak to clients"

    done = wait_for(client, job["id"])
    assert done["status"] == "done", done.get("error")
    assert len(done["cuts"]) == 1

    listing = client.get("/api/jobs").json()
    assert any(j["id"] == job["id"] for j in listing)

    video = client.get(f"/api/jobs/{job['id']}/video")
    assert video.status_code == 200
    assert video.headers["content-type"].startswith("video/mp4")


def test_create_rejects_an_unknown_director(client):
    res = client.post("/api/jobs", data={"source": str(SAMPLE), "provider": "gpt-magic"})
    assert res.status_code == 400


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample video not present")
def test_repeat_reruns_the_same_source_and_options(client):
    first = client.post("/api/jobs", data={"source": str(SAMPLE), "target": "30",
                                          "format": "vertical", "provider": "offline"}).json()
    assert wait_for(client, first["id"])["status"] == "done"

    again = client.post(f"/api/jobs/{first['id']}/repeat")
    assert again.status_code == 202
    copy = again.json()
    assert copy["id"] != first["id"]
    assert copy["options"] == first["options"]
    assert wait_for(client, copy["id"])["status"] == "done"


@needs_sample
def test_delete_removes_a_finished_job(client):
    job = client.post("/api/jobs", data={"source": str(SAMPLE), "provider": "offline"}).json()
    wait_for(client, job["id"])
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 200
    assert client.get(f"/api/jobs/{job['id']}").status_code == 404


@needs_sample
def test_cancel_stops_a_running_job(tmp_path, monkeypatch):
    import threading
    import flowcut.api.app as app_mod

    started = threading.Event()

    def slow_execute(job, manager):
        started.set()
        deadline = time.time() + 5
        while time.time() < deadline:
            if job.cancel_requested:
                raise jobs_mod.Cancelled("cancelled")
            time.sleep(0.02)

    monkeypatch.setattr(jobs_mod, "_execute", slow_execute)
    manager = JobManager(tmp_path, autostart=True)
    monkeypatch.setattr(app_mod, "manager", manager)
    with TestClient(app_mod.app) as c:
        job = c.post("/api/jobs", data={"source": str(SAMPLE), "provider": "offline"}).json()
        assert started.wait(5)
        assert c.post(f"/api/jobs/{job['id']}/cancel").status_code == 202
        assert wait_for(c, job["id"])["status"] == "cancelled"
        assert c.post(f"/api/jobs/{job['id']}/cancel").status_code == 409
        # a cancelled job must still be deletable, like any other finished job
        assert c.delete(f"/api/jobs/{job['id']}").status_code == 200


def test_a_job_interrupted_by_a_restart_says_so(tmp_path):
    # the index keeps a "running" row when the server dies mid-job; the next start
    # must explain it instead of showing an error with no message
    row = {"name": "podcast.mp4", "stage": "transcribing speech", "pct": 40,
           "created": 1.0, "finished": None, "error": None, "options": {},
           "cuts": [], "summary": None}
    (tmp_path / "jobs.json").write_text(json.dumps([
        dict(row, id="abc123", status="running"),
        dict(row, id="def456", status="error"),   # a restart already marked it failed
    ]), encoding="utf-8")
    manager = JobManager(tmp_path, autostart=False)
    for job_id in ("abc123", "def456"):
        job = manager.get(job_id)
        assert job.status == "error", job_id
        assert "interrupted" in job.error, job_id
        assert job.finished is not None, job_id


def test_unknown_job_is_404(client):
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.get("/api/jobs/doesnotexist/video").status_code == 404
