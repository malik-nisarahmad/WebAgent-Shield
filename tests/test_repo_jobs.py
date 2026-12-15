import sqlite3
import threading

import pytest

from webagent_shield.repos import jobs as jobs_module
from webagent_shield.repos.jobs import INTERRUPTED, RepoJobs
from webagent_shield.repos.source import RepoError

URL = "https://github.com/o/r"


def fake_runner(target, budget, progress):
    progress("scoring", 3, 4)
    return {"name": target, "verdict": "clean", "budget": budget}


def test_job_runs_to_done_with_report(tmp_path):
    jobs = RepoJobs(tmp_path / "s.db", runner=fake_runner)
    job = jobs.submit(URL + ".git", 99999)
    assert job["status"] in ("queued", "running", "done") and job["budget"] == 5000
    done = jobs.wait(job["id"])
    assert done["status"] == "done" and done["report"]["verdict"] == "clean"
    assert done["target"] == URL and done["report"]["budget"] == 5000


def test_bad_address_is_refused_before_queueing(tmp_path):
    jobs = RepoJobs(tmp_path / "s.db", runner=fake_runner)
    for target in ("C:/Windows", "../secrets.zip", "http://github.com/o/r", "https://evil.example/o/r"):
        with pytest.raises(RepoError):
            jobs.submit(target)
    with sqlite3.connect(tmp_path / "s.db") as db:
        assert db.execute("SELECT COUNT(*) FROM repo_scans").fetchone()[0] == 0


def test_errors_are_saved_with_a_safe_message(tmp_path):
    def failing(target, budget, progress):
        raise RepoError("The repository was not found")

    jobs = RepoJobs(tmp_path / "s.db", runner=failing)
    job = jobs.wait(jobs.submit(URL)["id"])
    assert (job["status"], job["error"]) == ("error", "The repository was not found")

    def crashing(target, budget, progress):
        raise KeyError("secret internal detail")

    jobs = RepoJobs(tmp_path / "t.db", runner=crashing)
    job = jobs.wait(jobs.submit(URL)["id"])
    assert job["status"] == "error" and "secret" not in job["error"]


def test_one_scan_at_a_time(tmp_path):
    started, release, running = threading.Event(), threading.Event(), []

    def slow(target, budget, progress):
        running.append(target)
        started.set()
        release.wait(5)
        return {"verdict": "clean"}

    jobs = RepoJobs(tmp_path / "s.db", runner=slow)
    first = jobs.submit(URL)
    second = jobs.submit("https://github.com/o/other")
    assert started.wait(5)
    assert jobs.get(first["id"])["status"] == "running"
    waiting = jobs.get(second["id"])
    assert waiting["status"] == "queued" and waiting["queue_position"] == 1 and len(running) == 1
    release.set()
    assert jobs.wait(second["id"])["status"] == "done"


def test_restart_marks_unfinished_jobs_as_errors(tmp_path, monkeypatch):
    release = threading.Event()
    jobs = RepoJobs(tmp_path / "s.db", runner=lambda t, b, p: release.wait(5) and {})
    job = jobs.submit(URL)
    restarted = RepoJobs(tmp_path / "s.db", runner=fake_runner)
    assert (restarted.get(job["id"])["status"], restarted.get(job["id"])["error"]) == ("error", INTERRUPTED)
    release.set()


def test_api_round_trip_and_validation(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from webagent_shield import api

    monkeypatch.setattr(api, "_repo_jobs", RepoJobs(tmp_path / "s.db", runner=fake_runner))
    client = TestClient(api.app)
    created = client.post("/v1/repo-scans", json={"url": URL, "budget": 300})
    assert created.status_code == 200 and created.json()["budget"] == 300
    api._repo_jobs.wait(created.json()["id"])
    fetched = client.get(f"/v1/repo-scans/{created.json()['id']}")
    assert fetched.status_code == 200 and fetched.json()["report"]["verdict"] == "clean"
    assert client.post("/v1/repo-scans", json={"url": "C:/Users"}).status_code == 422
    assert "github.com" in client.post("/v1/repo-scans", json={"url": "https://x.example/a/b"}).json()["detail"]
    assert client.post("/v1/repo-scans", json={"url": URL, "budget": 10}).status_code == 422
    assert client.get("/v1/repo-scans/not-a-uuid").status_code == 404
    assert client.get("/v1/repo-scans/00000000-0000-0000-0000-000000000000").status_code == 404


def test_default_runner_uses_only_github(monkeypatch):
    with pytest.raises(RepoError):
        jobs_module.github_runner("C:/Windows", 100, lambda *a: None)
