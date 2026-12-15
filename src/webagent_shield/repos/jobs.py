"""Background repository scans for the API: one at a time, kept in SQLite.

A repository scan takes from seconds to several minutes, so the API queues it and
returns an id at once; the client polls for progress and the report. One worker
thread runs the jobs in order, so two scans never compete for the CPU-bound model.
Jobs survive an API restart as rows; a job that was queued or running when the
process stopped is marked as an error, never left "running" forever.

Only GitHub addresses are accepted here: the API must not read the server's own
folders or zip files on behalf of a web user.
"""
import json
import logging
import queue
import sqlite3
import threading
import time
import uuid
from pathlib import Path

from .scan import DEFAULT_BUDGET, github_token, scan_repo
from .source import RepoError, download_github, parse_github_url, read_zip

DB_PATH = Path("artifacts/repo_scans.db")
MIN_BUDGET, MAX_BUDGET = 100, 5000
INTERRUPTED = "The scan stopped because the server restarted; start it again"
FIELDS = ("id", "target", "budget", "status", "stage", "done", "total", "error", "report",
          "created", "started", "finished")


def github_runner(target: str, budget: int, progress) -> dict:
    """Download one GitHub repository and scan it."""
    ref = parse_github_url(target)
    progress("downloading", 0, 0)
    source = read_zip(download_github(ref, github_token()), name=ref.label)
    return scan_repo(source, budget, progress)


class RepoJobs:
    def __init__(self, db_path: Path = DB_PATH, runner=github_runner):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.runner = runner
        self.lock = threading.Lock()
        self.pending: queue.Queue[str] = queue.Queue()
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS repo_scans (
                id TEXT PRIMARY KEY, target TEXT NOT NULL, budget INTEGER NOT NULL, status TEXT NOT NULL,
                stage TEXT, done INTEGER DEFAULT 0, total INTEGER DEFAULT 0, error TEXT, report TEXT,
                created REAL NOT NULL, started REAL, finished REAL)""")
            db.execute("UPDATE repo_scans SET status='error', error=?, finished=? "
                       "WHERE status IN ('queued', 'running')", (INTERRUPTED, time.time()))
        self.worker = threading.Thread(target=self._work, name="repo-scans", daemon=True)
        self.worker.start()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=30)

    def _update(self, job_id: str, **values) -> None:
        columns = ", ".join(f"{name}=?" for name in values)
        with self.lock, self._connect() as db:
            db.execute(f"UPDATE repo_scans SET {columns} WHERE id=?", (*values.values(), job_id))

    def submit(self, target: str, budget: int = DEFAULT_BUDGET) -> dict:
        """Queue a scan of a GitHub repository; a bad address raises RepoError at once."""
        ref = parse_github_url(target)
        budget = max(MIN_BUDGET, min(MAX_BUDGET, int(budget)))
        job_id = str(uuid.uuid4())
        with self.lock, self._connect() as db:
            db.execute("INSERT INTO repo_scans (id, target, budget, status, created) VALUES (?, ?, ?, 'queued', ?)",
                       (job_id, f"https://github.com/{ref.owner}/{ref.repo}" + (f"/tree/{ref.ref}" if ref.ref else ""),
                        budget, time.time()))
        self.pending.put(job_id)
        return self.get(job_id)

    def get(self, job_id: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(f"SELECT {', '.join(FIELDS)} FROM repo_scans WHERE id=?", (job_id,)).fetchone()
        if row is None:
            return None
        job = dict(zip(FIELDS, row))
        job["report"] = json.loads(job["report"]) if job["report"] else None
        if job["status"] == "queued":
            job["queue_position"] = self._position(job_id)
        return job

    def _position(self, job_id: str) -> int:
        with self._connect() as db:
            created = db.execute("SELECT created FROM repo_scans WHERE id=?", (job_id,)).fetchone()[0]
            return db.execute("SELECT COUNT(*) FROM repo_scans WHERE status IN ('queued', 'running') "
                              "AND created < ?", (created,)).fetchone()[0]

    def wait(self, job_id: str, timeout: float = 30) -> dict | None:
        """Block until the job has finished (for tests and scripts)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.get(job_id)
            if job and job["status"] in ("done", "error"):
                return job
            time.sleep(0.05)
        return self.get(job_id)

    def _work(self) -> None:
        while True:
            job_id = self.pending.get()
            job = self.get(job_id)
            if job is None or job["status"] != "queued":
                continue
            self._update(job_id, status="running", stage="starting", started=time.time())

            def progress(stage: str, done: int = 0, total: int = 0, job_id=job_id) -> None:
                self._update(job_id, stage=stage, done=int(done), total=int(total))

            try:
                report = self.runner(job["target"], job["budget"], progress)
            except RepoError as error:
                self._update(job_id, status="error", error=str(error), finished=time.time())
            except Exception as error:  # never leave a job "running"; details stay in the server log
                logging.getLogger(__name__).exception("repository scan %s failed", job_id)
                self._update(job_id, status="error", error=f"The scan failed ({type(error).__name__})",
                             finished=time.time())
            else:
                self._update(job_id, status="done", stage="done", report=json.dumps(report, ensure_ascii=False),
                             finished=time.time())
