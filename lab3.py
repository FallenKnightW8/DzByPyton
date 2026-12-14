from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sqlite3
import tempfile
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

QUEUED = "queued"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"
TIMED_OUT = "timed_out"
REJECTED = "rejected"
FINAL_STATUSES = {SUCCEEDED, FAILED, CANCELLED, TIMED_OUT, REJECTED}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class Submission:
    submission_id: str
    student_id: str
    assignment_id: str
    text: str
    code: str
    content_hash: str
    created_at: str


@dataclass(frozen=True)
class AnalysisJob:
    job_id: str
    submission_id: str
    submission_hash: str
    analyzer_id: str
    config_hash: str
    status: str
    attempt_no: int
    idempotency_key: str
    timeout_s: float
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error_code: str | None = None


@dataclass(frozen=True)
class AnalysisReport:
    report_id: str
    job_id: str
    submission_id: str
    analyzer_id: str
    analyzer_version: str
    config_hash: str
    score: float | None
    payload: str
    created_at: str


class ConflictError(Exception):
    pass


class StateError(Exception):
    pass


class QueueFullError(Exception):
    pass


class JobCancelledError(Exception):
    pass


class AdapterError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class TransientAdapterError(AdapterError):
    pass


class PermanentAdapterError(AdapterError):
    pass


class Repository(Protocol):
    def add_submission(self, submission: Submission) -> None: ...
    def get_submission(self, submission_id: str) -> Submission | None: ...
    def create_job(self, job: AnalysisJob) -> None: ...
    def get_job(self, job_id: str) -> AnalysisJob | None: ...
    def find_job_by_key(self, key: str) -> AnalysisJob | None: ...
    def list_jobs(self) -> list[AnalysisJob]: ...
    def update_job(self, job_id: str, status: str, **fields: Any) -> None: ...
    def save_success(self, job_id: str, report: AnalysisReport) -> None: ...
    def get_report_by_job(self, job_id: str) -> AnalysisReport | None: ...
    def next_attempt(self, submission_hash: str, analyzer_id: str, config_hash: str) -> int: ...
    def history(self, job_id: str) -> list[dict[str, Any]]: ...
    def close(self) -> None: ...


class InMemoryRepository:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.submissions: dict[str, Submission] = {}
        self.jobs: dict[str, AnalysisJob] = {}
        self.reports: dict[str, AnalysisReport] = {}
        self.events: list[dict[str, Any]] = []

    def add_submission(self, submission: Submission) -> None:
        with self.lock:
            self.submissions[submission.submission_id] = submission

    def get_submission(self, submission_id: str) -> Submission | None:
        with self.lock:
            return self.submissions.get(submission_id)

    def create_job(self, job: AnalysisJob) -> None:
        with self.lock:
            if job.job_id in self.jobs:
                raise ConflictError("job_id already exists")
            if any(item.idempotency_key == job.idempotency_key for item in self.jobs.values()):
                raise ConflictError("idempotency key already exists")
            self.jobs[job.job_id] = job
            self._event(job.job_id, job.status)

    def get_job(self, job_id: str) -> AnalysisJob | None:
        with self.lock:
            return self.jobs.get(job_id)

    def find_job_by_key(self, key: str) -> AnalysisJob | None:
        with self.lock:
            for job in self.jobs.values():
                if job.idempotency_key == key:
                    return job
            return None

    def list_jobs(self) -> list[AnalysisJob]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda item: item.created_at)

    def update_job(self, job_id: str, status: str, **fields: Any) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise StateError("unknown job")
            if job.status in FINAL_STATUSES and status != job.status:
                raise StateError(f"invalid transition {job.status} -> {status}")
            self.jobs[job_id] = replace(job, status=status, **fields)
            self._event(job_id, status)

    def _insert_report(self, report: AnalysisReport) -> None:
        self.reports[report.job_id] = report

    def save_success(self, job_id: str, report: AnalysisReport) -> None:
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise StateError("unknown job")
            if job.status != RUNNING:
                raise StateError("job is not running")
            if job_id in self.reports:
                raise StateError("report already exists")
            self._insert_report(report)
            self.jobs[job_id] = replace(job, status=SUCCEEDED, finished_at=report.created_at)
            self._event(job_id, SUCCEEDED)

    def get_report_by_job(self, job_id: str) -> AnalysisReport | None:
        with self.lock:
            return self.reports.get(job_id)

    def next_attempt(self, submission_hash: str, analyzer_id: str, config_hash: str) -> int:
        with self.lock:
            attempts = [
                job.attempt_no
                for job in self.jobs.values()
                if job.submission_hash == submission_hash
                and job.analyzer_id == analyzer_id
                and job.config_hash == config_hash
            ]
            return max(attempts, default=0) + 1

    def history(self, job_id: str) -> list[dict[str, Any]]:
        with self.lock:
            return [dict(item) for item in self.events if item["job_id"] == job_id]

    def _event(self, job_id: str, status: str) -> None:
        self.events.append({"job_id": job_id, "status": status, "at": now_iso()})

    def close(self) -> None:
        return None


SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    submission_id TEXT PRIMARY KEY,
    student_id TEXT NOT NULL,
    assignment_id TEXT NOT NULL,
    text TEXT NOT NULL,
    code TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    submission_id TEXT NOT NULL,
    submission_hash TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt_no INTEGER NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    timeout_s REAL NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    error_code TEXT
);
CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL UNIQUE,
    submission_id TEXT NOT NULL,
    analyzer_id TEXT NOT NULL,
    analyzer_version TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    score REAL,
    payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS job_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    status TEXT NOT NULL,
    at TEXT NOT NULL
);
"""


def _job_from_row(row: sqlite3.Row) -> AnalysisJob:
    return AnalysisJob(
        job_id=row["job_id"],
        submission_id=row["submission_id"],
        submission_hash=row["submission_hash"],
        analyzer_id=row["analyzer_id"],
        config_hash=row["config_hash"],
        status=row["status"],
        attempt_no=row["attempt_no"],
        idempotency_key=row["idempotency_key"],
        timeout_s=row["timeout_s"],
        created_at=row["created_at"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        error_code=row["error_code"],
    )


def _submission_from_row(row: sqlite3.Row) -> Submission:
    return Submission(
        submission_id=row["submission_id"],
        student_id=row["student_id"],
        assignment_id=row["assignment_id"],
        text=row["text"],
        code=row["code"],
        content_hash=row["content_hash"],
        created_at=row["created_at"],
    )


def _report_from_row(row: sqlite3.Row) -> AnalysisReport:
    return AnalysisReport(
        report_id=row["report_id"],
        job_id=row["job_id"],
        submission_id=row["submission_id"],
        analyzer_id=row["analyzer_id"],
        analyzer_version=row["analyzer_version"],
        config_hash=row["config_hash"],
        score=row["score"],
        payload=row["payload"],
        created_at=row["created_at"],
    )


class SQLiteRepository:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        self.lock = threading.RLock()
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def add_submission(self, submission: Submission) -> None:
        with self.lock, self.connection:
            self.connection.execute(
                "INSERT INTO submissions VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    submission.submission_id,
                    submission.student_id,
                    submission.assignment_id,
                    submission.text,
                    submission.code,
                    submission.content_hash,
                    submission.created_at,
                ),
            )

    def get_submission(self, submission_id: str) -> Submission | None:
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM submissions WHERE submission_id = ?", (submission_id,)
            ).fetchone()
        return None if row is None else _submission_from_row(row)

    def create_job(self, job: AnalysisJob) -> None:
        try:
            with self.lock, self.connection:
                self.connection.execute(
                    "INSERT INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        job.job_id,
                        job.submission_id,
                        job.submission_hash,
                        job.analyzer_id,
                        job.config_hash,
                        job.status,
                        job.attempt_no,
                        job.idempotency_key,
                        job.timeout_s,
                        job.created_at,
                        job.started_at,
                        job.finished_at,
                        job.error_code,
                    ),
                )
                self.connection.execute(
                    "INSERT INTO job_events (job_id, status, at) VALUES (?, ?, ?)",
                    (job.job_id, job.status, now_iso()),
                )
        except sqlite3.IntegrityError as exc:
            raise ConflictError(str(exc)) from None

    def get_job(self, job_id: str) -> AnalysisJob | None:
        with self.lock:
            row = self.connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return None if row is None else _job_from_row(row)

    def find_job_by_key(self, key: str) -> AnalysisJob | None:
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM jobs WHERE idempotency_key = ?", (key,)
            ).fetchone()
        return None if row is None else _job_from_row(row)

    def list_jobs(self) -> list[AnalysisJob]:
        with self.lock:
            rows = self.connection.execute("SELECT * FROM jobs ORDER BY created_at, job_id").fetchall()
        return [_job_from_row(row) for row in rows]

    def update_job(self, job_id: str, status: str, **fields: Any) -> None:
        with self.lock, self.connection:
            row = self.connection.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if row is None:
                raise StateError("unknown job")
            current = _job_from_row(row)
            if current.status in FINAL_STATUSES and status != current.status:
                raise StateError(f"invalid transition {current.status} -> {status}")
            self.connection.execute(
                "UPDATE jobs SET status = ?, started_at = ?, finished_at = ?, error_code = ? WHERE job_id = ?",
                (
                    status,
                    fields.get("started_at", current.started_at),
                    fields.get("finished_at", current.finished_at),
                    fields.get("error_code", current.error_code),
                    job_id,
                ),
            )
            self.connection.execute(
                "INSERT INTO job_events (job_id, status, at) VALUES (?, ?, ?)",
                (job_id, status, now_iso()),
            )

    def save_success(self, job_id: str, report: AnalysisReport) -> None:
        with self.lock, self.connection:
            cursor = self.connection.execute(
                "UPDATE jobs SET status = ?, finished_at = ?, error_code = NULL WHERE job_id = ? AND status = ?",
                (SUCCEEDED, report.created_at, job_id, RUNNING),
            )
            if cursor.rowcount != 1:
                raise StateError("job is not running")
            self.connection.execute(
                "INSERT INTO reports VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    report.report_id,
                    report.job_id,
                    report.submission_id,
                    report.analyzer_id,
                    report.analyzer_version,
                    report.config_hash,
                    report.score,
                    report.payload,
                    report.created_at,
                ),
            )
            self.connection.execute(
                "INSERT INTO job_events (job_id, status, at) VALUES (?, ?, ?)",
                (job_id, SUCCEEDED, report.created_at),
            )

    def get_report_by_job(self, job_id: str) -> AnalysisReport | None:
        with self.lock:
            row = self.connection.execute(
                "SELECT * FROM reports WHERE job_id = ?", (job_id,)
            ).fetchone()
        return None if row is None else _report_from_row(row)

    def next_attempt(self, submission_hash: str, analyzer_id: str, config_hash: str) -> int:
        with self.lock:
            row = self.connection.execute(
                "SELECT MAX(attempt_no) AS value FROM jobs WHERE submission_hash = ? AND analyzer_id = ? AND config_hash = ?",
                (submission_hash, analyzer_id, config_hash),
            ).fetchone()
        return int(row["value"] or 0) + 1

    def history(self, job_id: str) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.connection.execute(
                "SELECT job_id, status, at FROM job_events WHERE job_id = ? ORDER BY id", (job_id,)
            ).fetchall()
        return [dict(row) for row in rows]

    def close(self) -> None:
        with self.lock:
            self.connection.close()


class AnalyzerAdapter(Protocol):
    analyzer_id: str
    version: str

    def analyze(self, submission: Submission, cancel_event: threading.Event) -> dict[str, Any]: ...


class LengthAdapter:
    analyzer_id = "length"
    version = "1.0"

    def analyze(self, submission: Submission, cancel_event: threading.Event) -> dict[str, Any]:
        if cancel_event.is_set():
            raise JobCancelledError("cancelled before start")
        text_lines = sum(1 for line in submission.text.splitlines() if line.strip())
        code_lines = sum(1 for line in submission.code.splitlines() if line.strip())
        return {
            "score": None,
            "text_lines": text_lines,
            "code_lines": code_lines,
            "summary": f"text={text_lines}, code={code_lines}",
        }


class SlowAdapter:
    def __init__(
        self,
        analyzer_id: str = "slow",
        delay: float = 0.2,
        error: str | None = None,
        version: str = "1.0",
    ) -> None:
        self.analyzer_id = analyzer_id
        self.version = version
        self.delay = delay
        self.error = error

    def analyze(self, submission: Submission, cancel_event: threading.Event) -> dict[str, Any]:
        deadline = time.monotonic() + self.delay
        while time.monotonic() < deadline:
            if cancel_event.is_set():
                raise JobCancelledError("cancelled")
            time.sleep(0.005)
        if self.error == "transient":
            raise TransientAdapterError("analyzer_unavailable", "analyzer temporarily unavailable")
        if self.error == "permanent":
            raise PermanentAdapterError("invalid_input", "unsupported submission")
        if self.error == "crash":
            raise RuntimeError("adapter crashed")
        return {"score": 0.5, "summary": "slow adapter finished"}


def score_analyzer(analyzer_id: str, version: str) -> Any:
    class ScoreAdapter:
        def analyze(self, submission: Submission, cancel_event: threading.Event) -> dict[str, Any]:
            if cancel_event.is_set():
                raise JobCancelledError("cancelled")
            score = round(len(submission.code) / 200, 4)
            return {"score": score, "summary": "score adapter finished"}

    ScoreAdapter.analyzer_id = analyzer_id
    ScoreAdapter.version = version
    return ScoreAdapter()


class AnalysisService:
    def __init__(self, repository: Repository, adapters: dict[str, AnalyzerAdapter]) -> None:
        self.repository = repository
        self.adapters = adapters

    def submit(self, student_id: str, assignment_id: str, code: str, text: str = "") -> Submission:
        submission_id = f"sub_{uuid.uuid4().hex[:12]}"
        submission = Submission(
            submission_id=submission_id,
            student_id=student_id,
            assignment_id=assignment_id,
            text=text,
            code=code,
            content_hash=hashlib.sha256(f"{student_id}|{assignment_id}|{code}".encode("utf-8")).hexdigest(),
            created_at=now_iso(),
        )
        self.repository.add_submission(submission)
        return submission

    def request_analysis(
        self,
        submission_id: str,
        analyzer_id: str,
        config: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout_s: float = 30.0,
    ) -> AnalysisJob:
        submission = self.repository.get_submission(submission_id)
        if submission is None:
            raise StateError("unknown submission")
        config_hash = canonical_hash(config or {})
        key = idempotency_key or f"auto-{uuid.uuid4().hex}"
        existing = self.repository.find_job_by_key(key)
        if existing is not None:
            if (
                existing.submission_hash == submission.content_hash
                and existing.analyzer_id == analyzer_id
                and existing.config_hash == config_hash
            ):
                return existing
            raise ConflictError("idempotency key reused with different payload")
        attempt = self.repository.next_attempt(submission.content_hash, analyzer_id, config_hash)
        job = AnalysisJob(
            job_id=f"job_{uuid.uuid4().hex[:12]}",
            submission_id=submission_id,
            submission_hash=submission.content_hash,
            analyzer_id=analyzer_id,
            config_hash=config_hash,
            status=QUEUED,
            attempt_no=attempt,
            idempotency_key=key,
            timeout_s=timeout_s,
            created_at=now_iso(),
        )
        self.repository.create_job(job)
        return job


class AnalysisExecutor:
    def __init__(
        self,
        repository: Repository,
        adapters: dict[str, AnalyzerAdapter],
        concurrency_limit: int = 3,
        queue_limit: int = 20,
    ) -> None:
        self.repository = repository
        self.adapters = adapters
        self.concurrency_limit = concurrency_limit
        self.queue: asyncio.Queue[AnalysisJob] = asyncio.Queue(maxsize=queue_limit)
        self.workers: list[asyncio.Task[Any]] = []
        self.tasks: dict[str, asyncio.Task[Any]] = {}
        self.cancel_events: dict[str, threading.Event] = {}
        self.cancel_requested: set[str] = set()
        self.rejected: list[str] = []

    async def start(self) -> None:
        if self.workers:
            return
        for _ in range(self.concurrency_limit):
            self.workers.append(asyncio.create_task(self._worker()))

    async def enqueue(self, job: AnalysisJob) -> None:
        if job.status != QUEUED:
            return
        try:
            self.queue.put_nowait(job)
        except asyncio.QueueFull:
            self.rejected.append(job.job_id)
            self._finish(job.job_id, REJECTED, "queue_full")
            raise QueueFullError(f"queue is full, job {job.job_id} rejected") from None

    def cancel(self, job_id: str) -> AnalysisJob:
        job = self.repository.get_job(job_id)
        if job is None:
            raise StateError("unknown job")
        if job.status == QUEUED:
            self.cancel_requested.add(job_id)
            self._finish(job_id, CANCELLED, "cancelled")
            updated = self.repository.get_job(job_id)
            if updated is None:
                raise StateError("job disappeared")
            return updated
        if job.status == RUNNING:
            event = self.cancel_events.get(job_id)
            if event is not None:
                event.set()
            task = self.tasks.get(job_id)
            if task is not None:
                task.cancel()
            return job
        raise StateError("job already finished")

    async def join(self) -> None:
        await self.queue.join()
        if self.tasks:
            await asyncio.gather(*list(self.tasks.values()), return_exceptions=True)

    async def stop(self) -> None:
        if not self.workers:
            await self.start()
        await self.join()
        for worker in self.workers:
            worker.cancel()
        if self.workers:
            await asyncio.gather(*self.workers, return_exceptions=True)
        self.workers.clear()

    def _finish(self, job_id: str, status: str, error_code: str | None = None) -> None:
        current = self.repository.get_job(job_id)
        if current is None or current.status not in {QUEUED, RUNNING}:
            return
        self.repository.update_job(job_id, status, finished_at=now_iso(), error_code=error_code)

    async def _worker(self) -> None:
        while True:
            job = await self.queue.get()
            try:
                current = self.repository.get_job(job.job_id)
                if current is None or current.status != QUEUED:
                    continue
                if job.job_id in self.cancel_requested:
                    continue
                task = asyncio.create_task(self._execute(job))
                self.tasks[job.job_id] = task
                task.add_done_callback(lambda finished, jid=job.job_id: self.tasks.pop(jid, None))
                await asyncio.wait({task})
            finally:
                self.queue.task_done()

    def _build_report(self, job: AnalysisJob, payload: dict[str, Any]) -> AnalysisReport:
        adapter = self.adapters[job.analyzer_id]
        score = payload.get("score")
        return AnalysisReport(
            report_id=f"rep_{uuid.uuid4().hex[:12]}",
            job_id=job.job_id,
            submission_id=job.submission_id,
            analyzer_id=job.analyzer_id,
            analyzer_version=adapter.version,
            config_hash=job.config_hash,
            score=None if score is None else float(score),
            payload=json.dumps(payload, ensure_ascii=False, sort_keys=True),
            created_at=now_iso(),
        )

    async def _execute(self, job: AnalysisJob) -> None:
        self.repository.update_job(job.job_id, RUNNING, started_at=now_iso())
        cancel_event = threading.Event()
        self.cancel_events[job.job_id] = cancel_event
        adapter = self.adapters.get(job.analyzer_id)
        try:
            if adapter is None:
                raise PermanentAdapterError("unknown_analyzer", "analyzer is not configured")
            submission = self.repository.get_submission(job.submission_id)
            if submission is None:
                raise PermanentAdapterError("invalid_input", "submission is missing")
            payload = await asyncio.wait_for(
                asyncio.to_thread(adapter.analyze, submission, cancel_event),
                timeout=job.timeout_s,
            )
        except asyncio.TimeoutError:
            cancel_event.set()
            self._finish(job.job_id, TIMED_OUT, "timeout")
        except asyncio.CancelledError:
            cancel_event.set()
            self._finish(job.job_id, CANCELLED, "cancelled")
            raise
        except JobCancelledError:
            self._finish(job.job_id, CANCELLED, "cancelled")
        except TransientAdapterError as exc:
            self._finish(job.job_id, FAILED, exc.code)
        except PermanentAdapterError as exc:
            self._finish(job.job_id, FAILED, exc.code)
        except Exception:
            self._finish(job.job_id, FAILED, "adapter_error")
        else:
            try:
                self.repository.save_success(job.job_id, self._build_report(job, payload))
            except Exception:
                self._finish(job.job_id, FAILED, "save_failed")
        finally:
            self.cancel_events.pop(job.job_id, None)


def _cpu_workload(rounds: int) -> int:
    total = 0
    for value in range(rounds):
        total += value * value % 7
    return total


def _delay_work(delay: float) -> float:
    time.sleep(delay)
    return delay


def benchmark_execution_modes() -> dict[str, Any]:
    delay = 0.08
    jobs = 6
    started = time.perf_counter()
    for _ in range(jobs):
        _delay_work(delay)
    sequential = time.perf_counter() - started
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(_delay_work, [delay] * jobs))
    threaded = time.perf_counter() - started
    cpu_jobs = 6
    rounds = 250000
    started = time.perf_counter()
    for _ in range(cpu_jobs):
        _cpu_workload(rounds)
    cpu_sequential = time.perf_counter() - started
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(_cpu_workload, [rounds] * cpu_jobs))
    cpu_processes = time.perf_counter() - started
    return {
        "delaying_source_jobs": jobs,
        "sequential_s": round(sequential, 4),
        "threads_s": round(threaded, 4),
        "cpu_jobs": cpu_jobs,
        "cpu_sequential_s": round(cpu_sequential, 4),
        "processes_s": round(cpu_processes, 4),
    }


def _new_adapters() -> dict[str, AnalyzerAdapter]:
    return {
        "length": LengthAdapter(),
        "quick": SlowAdapter("quick", delay=0.03),
        "slow": SlowAdapter("slow", delay=0.5),
        "hang": SlowAdapter("hang", delay=3.0),
        "transient": SlowAdapter("transient", delay=0.01, error="transient"),
        "permanent": SlowAdapter("permanent", delay=0.01, error="permanent"),
        "crash": SlowAdapter("crash", delay=0.01, error="crash"),
    }


def _status_summary(repository: Repository) -> dict[str, int]:
    summary: dict[str, int] = {}
    for job in repository.list_jobs():
        summary[job.status] = summary.get(job.status, 0) + 1
    return summary


def repository_contract_tests(factory: Any, target: str | Path | None) -> list[dict[str, Any]]:
    repository = InMemoryRepository() if target is None else factory(target)
    results: list[dict[str, Any]] = []

    def add(name: str, passed: bool, details: Any = None) -> None:
        results.append({"name": name, "passed": bool(passed), "details": details})

    try:
        submission = Submission(
            submission_id=f"contract-sub-{uuid.uuid4().hex[:6]}",
            student_id="contract-student",
            assignment_id="hw-contract",
            text="text",
            code="def solve():\n    return 1\n",
            content_hash="hash-contract",
            created_at=now_iso(),
        )
        repository.add_submission(submission)
        add("submission roundtrip", repository.get_submission(submission.submission_id) == submission)
        job = AnalysisJob(
            job_id=f"contract-job-{uuid.uuid4().hex[:6]}",
            submission_id=submission.submission_id,
            submission_hash=submission.content_hash,
            analyzer_id="length",
            config_hash="config",
            status=QUEUED,
            attempt_no=1,
            idempotency_key=f"contract-key-{uuid.uuid4().hex[:6]}",
            timeout_s=5.0,
            created_at=now_iso(),
        )
        repository.create_job(job)
        add("job roundtrip", repository.get_job(job.job_id) == job)
        add("idempotency lookup", repository.find_job_by_key(job.idempotency_key) == job)
        repository.update_job(job.job_id, RUNNING, started_at=now_iso())
        report = AnalysisReport(
            report_id=f"contract-report-{uuid.uuid4().hex[:6]}",
            job_id=job.job_id,
            submission_id=submission.submission_id,
            analyzer_id="length",
            analyzer_version="1.0",
            config_hash="config",
            score=None,
            payload="{}",
            created_at=now_iso(),
        )
        repository.save_success(job.job_id, report)
        add("atomic report", repository.get_report_by_job(job.job_id) == report)
        add("succeeded status", repository.get_job(job.job_id).status == SUCCEEDED)
        duplicate_rejected = False
        try:
            repository.save_success(job.job_id, report)
        except Exception:
            duplicate_rejected = True
        add("single report", duplicate_rejected and repository.get_report_by_job(job.job_id) == report)
        add("attempt numbering", repository.next_attempt(submission.content_hash, "length", "config") == 2)
        add("history available", len(repository.history(job.job_id)) >= 3)
    finally:
        repository.close()
    return results


def run_demo() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, condition: bool, details: Any = None) -> None:
        checks.append({"name": name, "passed": bool(condition), "details": details})

    directory = tempfile.mkdtemp(prefix="lab3_")
    db_path = Path(directory) / "state.sqlite3"
    repository = SQLiteRepository(db_path)
    adapters = _new_adapters()
    service = AnalysisService(repository, adapters)
    submissions = [
        service.submit(f"student-{index}", "hw-01", f"def solve(x):\n    return x + {index}\n")
        for index in range(20)
    ]

    async def scenario() -> dict[str, Any]:
        result: dict[str, Any] = {}
        prefill_executor = AnalysisExecutor(repository, adapters, concurrency_limit=3, queue_limit=4)
        prefilled: list[str] = []
        rejected = 0
        for index, submission in enumerate(submissions):
            job = service.request_analysis(submission.submission_id, "quick", {"run": "prefill"}, f"prefill-{index}")
            try:
                await prefill_executor.enqueue(job)
                prefilled.append(job.job_id)
            except QueueFullError:
                rejected += 1
        await prefill_executor.start()
        await prefill_executor.stop()
        result["prefill"] = {"queued": len(prefilled), "rejected": rejected}

        started = time.perf_counter()
        batch_executor = AnalysisExecutor(repository, adapters, concurrency_limit=3, queue_limit=40)
        await batch_executor.start()
        batch_jobs: list[str] = []
        for index, submission in enumerate(submissions):
            job = service.request_analysis(submission.submission_id, "quick", {"run": "batch"}, f"batch-{index}")
            await batch_executor.enqueue(job)
            batch_jobs.append(job.job_id)
        await batch_executor.stop()
        result["batch"] = {
            "jobs": len(batch_jobs),
            "wall_s": round(time.perf_counter() - started, 4),
            "statuses": _status_summary(repository),
        }

        timed = service.request_analysis(
            submissions[0].submission_id, "hang", {"run": "timeout"}, "timeout-key", timeout_s=0.1
        )
        timeout_executor = AnalysisExecutor(repository, adapters, concurrency_limit=1, queue_limit=2)
        await timeout_executor.start()
        await timeout_executor.enqueue(timed)
        await timeout_executor.stop()
        result["timeout"] = repository.get_job(timed.job_id).status

        cancel_job = service.request_analysis(
            submissions[1].submission_id, "hang", {"run": "cancel"}, "cancel-key", timeout_s=5
        )
        cancel_executor = AnalysisExecutor(repository, adapters, concurrency_limit=1, queue_limit=2)
        await cancel_executor.start()
        await cancel_executor.enqueue(cancel_job)
        await asyncio.sleep(0.05)
        cancel_executor.cancel(cancel_job.job_id)
        await cancel_executor.stop()
        result["cancel_running"] = repository.get_job(cancel_job.job_id).status

        early_job = service.request_analysis(
            submissions[2].submission_id, "quick", {"run": "early"}, "cancel-early"
        )
        early_executor = AnalysisExecutor(repository, adapters, concurrency_limit=1, queue_limit=2)
        await early_executor.enqueue(early_job)
        early_executor.cancel(early_job.job_id)
        await early_executor.start()
        await early_executor.stop()
        early_state = repository.get_job(early_job.job_id)
        result["cancel_before_start"] = {"status": early_state.status, "started_at": early_state.started_at}

        failed_job = service.request_analysis(
            submissions[3].submission_id, "transient", {"run": "fail"}, "fail-key"
        )
        fail_executor = AnalysisExecutor(repository, adapters, concurrency_limit=1, queue_limit=2)
        await fail_executor.start()
        await fail_executor.enqueue(failed_job)
        await fail_executor.stop()
        result["failed"] = {
            "status": repository.get_job(failed_job.job_id).status,
            "error": repository.get_job(failed_job.job_id).error_code,
        }

        same = service.request_analysis(
            submissions[4].submission_id, "length", {"criteria": ["a"]}, "idem-key"
        )
        same_again = service.request_analysis(
            submissions[4].submission_id, "length", {"criteria": ["a"]}, "idem-key"
        )
        conflict = False
        try:
            service.request_analysis(
                submissions[4].submission_id, "length", {"criteria": ["b"]}, "idem-key"
            )
        except ConflictError:
            conflict = True
        retry = service.request_analysis(
            submissions[3].submission_id, "transient", {"run": "fail"}, "fail-key-retry"
        )
        result["idempotency"] = {
            "same_job": same.job_id == same_again.job_id,
            "conflict": conflict,
            "attempt_after_failure": retry.attempt_no,
        }

        idem_executor = AnalysisExecutor(repository, adapters, concurrency_limit=1, queue_limit=2)
        await idem_executor.start()
        await idem_executor.enqueue(same_again)
        await idem_executor.enqueue(retry)
        await idem_executor.stop()
        result["reports_for_same_job"] = int(repository.get_report_by_job(same.job_id) is not None)
        return result

    scenario_result = asyncio.run(scenario())

    job_count_before = len(repository.list_jobs())
    report_job = next(
        (job for job in repository.list_jobs() if job.analyzer_id == "length" and job.status == SUCCEEDED),
        None,
    )
    repository.close()
    reopened = SQLiteRepository(db_path)
    job_count_after = len(reopened.list_jobs())
    persisted_report = reopened.get_report_by_job(report_job.job_id) if report_job else None
    scenario_result["restart"] = {
        "jobs_before": job_count_before,
        "jobs_after": job_count_after,
        "report_visible": persisted_report is not None,
        "history_events": len(reopened.history(report_job.job_id)) if report_job else 0,
    }

    class FailingRepository(InMemoryRepository):
        def _insert_report(self, report: AnalysisReport) -> None:
            raise RuntimeError("simulated storage failure")

    async def rollback_case() -> dict[str, Any]:
        memory = FailingRepository()
        memory_adapters = {"length": LengthAdapter()}
        memory_service = AnalysisService(memory, memory_adapters)
        submission = memory_service.submit("rollback-student", "hw-01", "def solve(x):\n    return x\n")
        job = memory_service.request_analysis(submission.submission_id, "length", {}, "rollback-key")
        executor = AnalysisExecutor(memory, memory_adapters, concurrency_limit=1, queue_limit=1)
        await executor.start()
        await executor.enqueue(job)
        await executor.stop()
        state = memory.get_job(job.job_id)
        return {
            "status": state.status,
            "error": state.error_code,
            "report_present": memory.get_report_by_job(job.job_id) is not None,
        }

    rollback_result = asyncio.run(rollback_case())
    scenario_result["rollback"] = rollback_result
    contract_results = repository_contract_tests(lambda path: SQLiteRepository(path), None) + repository_contract_tests(
        lambda path: SQLiteRepository(path), Path(directory) / "contract.sqlite3"
    )
    scenario_result["contract_tests"] = contract_results

    check("queue rejects overflow", scenario_result["prefill"]["rejected"] > 0, scenario_result["prefill"])
    check("batch processed", scenario_result["batch"]["statuses"].get(SUCCEEDED, 0) >= 20)
    check("timeout", scenario_result["timeout"] == TIMED_OUT)
    check("cancel while running", scenario_result["cancel_running"] == CANCELLED)
    check(
        "cancel before start",
        scenario_result["cancel_before_start"]["status"] == CANCELLED
        and scenario_result["cancel_before_start"]["started_at"] is None,
    )
    check("failed error code", scenario_result["failed"]["status"] == FAILED, scenario_result["failed"])
    check("idempotency same job", scenario_result["idempotency"]["same_job"])
    check("idempotency conflict", scenario_result["idempotency"]["conflict"])
    check("attempt after failure", scenario_result["idempotency"]["attempt_after_failure"] == 2)
    check("single report", scenario_result["reports_for_same_job"] == 1)
    check("restart persistence", job_count_before == job_count_after and scenario_result["restart"]["report_visible"])
    check(
        "save rollback",
        rollback_result["status"] == FAILED
        and rollback_result["error"] == "save_failed"
        and rollback_result["report_present"] is False,
        rollback_result,
    )
    check("repository contract tests", all(item["passed"] for item in contract_results), contract_results)

    benchmark = benchmark_execution_modes()
    reopened.close()
    return {
        "scenario": scenario_result,
        "benchmark": benchmark,
        "checks": checks,
        "all_passed": all(item["passed"] for item in checks),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lab3")
    parser.add_argument("--db", default="lab3_state.sqlite3")
    subparsers = parser.add_subparsers(dest="command")
    submit = subparsers.add_parser("submit")
    submit.add_argument("--student", required=True)
    submit.add_argument("--assignment", required=True)
    submit.add_argument("--code", default="")
    submit.add_argument("--code-file")
    submit.add_argument("--text", default="")
    analyze = subparsers.add_parser("analyze")
    analyze.add_argument("--submission", action="append", default=[])
    analyze.add_argument("--jobs-file")
    analyze.add_argument("--analyzer", default="length")
    analyze.add_argument("--config", default="{}")
    analyze.add_argument("--key")
    analyze.add_argument("--concurrency", type=int, default=3)
    analyze.add_argument("--queue-limit", type=int, default=20)
    analyze.add_argument("--timeout", type=float, default=30.0)
    status = subparsers.add_parser("status")
    status.add_argument("job_id")
    report = subparsers.add_parser("report")
    report.add_argument("job_id")
    subparsers.add_parser("demo")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command is None or args.command == "demo":
        result = run_demo()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["all_passed"] else 1
    repository = SQLiteRepository(args.db)
    adapters = _new_adapters()
    service = AnalysisService(repository, adapters)
    if args.command == "submit":
        code = args.code
        if args.code_file:
            code = Path(args.code_file).read_text(encoding="utf-8")
        submission = service.submit(args.student, args.assignment, code, args.text)
        print(json.dumps({"submission_id": submission.submission_id, "content_hash": submission.content_hash}, ensure_ascii=False))
        repository.close()
        return 0
    if args.command == "status":
        job = repository.get_job(args.job_id)
        if job is None:
            print(json.dumps({"error": "not found"}, ensure_ascii=False))
            repository.close()
            return 1
        print(json.dumps({"job": job.__dict__, "history": repository.history(job.job_id)}, ensure_ascii=False, indent=2))
        repository.close()
        return 0
    if args.command == "report":
        report_item = repository.get_report_by_job(args.job_id)
        if report_item is None:
            print(json.dumps({"error": "report not found"}, ensure_ascii=False))
            repository.close()
            return 1
        print(json.dumps(report_item.__dict__, ensure_ascii=False, indent=2))
        repository.close()
        return 0
    config = json.loads(args.config)
    specs: list[dict[str, Any]] = []
    if args.jobs_file:
        specs = json.loads(Path(args.jobs_file).read_text(encoding="utf-8"))
    else:
        for index, submission_id in enumerate(args.submission):
            key = args.key if args.key and len(args.submission) == 1 else f"{args.key or 'cli'}-{index}-{uuid.uuid4().hex[:6]}"
            specs.append(
                {
                    "submission_id": submission_id,
                    "analyzer_id": args.analyzer,
                    "config": config,
                    "idempotency_key": key,
                    "timeout_s": args.timeout,
                }
            )
    created: list[str] = []

    async def run_batch() -> None:
        executor = AnalysisExecutor(
            repository, adapters, concurrency_limit=args.concurrency, queue_limit=args.queue_limit
        )
        await executor.start()
        for spec in specs:
            job = service.request_analysis(
                spec["submission_id"],
                spec.get("analyzer_id", "length"),
                spec.get("config", {}),
                spec.get("idempotency_key"),
                spec.get("timeout_s", args.timeout),
            )
            try:
                await executor.enqueue(job)
            except QueueFullError:
                pass
            created.append(job.job_id)
        await executor.stop()

    asyncio.run(run_batch())
    output = []
    for job_id in created:
        job = repository.get_job(job_id)
        if job is not None:
            output.append({"job_id": job.job_id, "status": job.status, "error_code": job.error_code})
    print(json.dumps({"jobs": output}, ensure_ascii=False, indent=2))
    repository.close()
    return 0 if all(item["status"] in {SUCCEEDED, CANCELLED, TIMED_OUT, FAILED, REJECTED} for item in output) else 1


if __name__ == "__main__":
    raise SystemExit(main())
