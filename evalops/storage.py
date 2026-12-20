import json
import sqlite3
from typing import List, Optional
from evalops.config import get_settings
from evalops.models import EvalTask, EvalRun, Regression, HumanFeedback

class SQLiteStorage:
    """
    Handles SQLite CRUD operations for evaluation tasks, runs, regressions,
    and feedback using raw sqlite3 queries.
    """

    def __init__(self):
        self.settings = get_settings()
        self.db_path = self.settings.db_path

    def _get_connection(self) -> sqlite3.Connection:
        """Helper to get a database connection."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create database tables if they do not exist."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # 1. tasks table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    input_prompt TEXT NOT NULL,
                    expected_output TEXT NOT NULL,
                    tags TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    extra TEXT NOT NULL DEFAULT '{}'
                )
            """)
            # 2. eval_runs table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS eval_runs (
                    id TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    output TEXT NOT NULL,
                    score REAL NOT NULL,
                    latency_ms REAL NOT NULL,
                    tokens_used INTEGER NOT NULL,
                    run_at TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'ok',
                    error TEXT NOT NULL DEFAULT '',
                    error_kind TEXT NOT NULL DEFAULT '',
                    prompt_version TEXT NOT NULL DEFAULT '',
                    judge_model TEXT NOT NULL DEFAULT '',
                    judge_json TEXT NOT NULL DEFAULT '{}',
                    checks_json TEXT NOT NULL DEFAULT '[]',
                    task_hash TEXT NOT NULL DEFAULT '',
                    is_baseline INTEGER NOT NULL DEFAULT 0
                )
            """)
            # 3. regressions table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS regressions (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    baseline_score REAL NOT NULL,
                    current_score REAL NOT NULL,
                    delta REAL NOT NULL,
                    is_regression INTEGER NOT NULL,
                    detected_at TEXT NOT NULL,
                    baseline_run_id TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT ''
                )
            """)
            # 4. human_feedback table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS human_feedback (
                    id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    rating INTEGER NOT NULL,
                    notes TEXT NOT NULL,
                    submitted_at TEXT NOT NULL
                )
            """)
            # Migrate databases created by older versions (adds missing columns, keeps data).
            self._add_missing_columns(cursor, "tasks", {"extra": "TEXT NOT NULL DEFAULT '{}'"})
            self._add_missing_columns(cursor, "eval_runs", {
                "status": "TEXT NOT NULL DEFAULT 'ok'",
                "error": "TEXT NOT NULL DEFAULT ''",
                "error_kind": "TEXT NOT NULL DEFAULT ''",
                "prompt_version": "TEXT NOT NULL DEFAULT ''",
                "judge_model": "TEXT NOT NULL DEFAULT ''",
                "judge_json": "TEXT NOT NULL DEFAULT '{}'",
                "checks_json": "TEXT NOT NULL DEFAULT '[]'",
                "task_hash": "TEXT NOT NULL DEFAULT ''",
                "is_baseline": "INTEGER NOT NULL DEFAULT 0",
            })
            self._add_missing_columns(cursor, "regressions", {
                "baseline_run_id": "TEXT NOT NULL DEFAULT ''",
                "reason": "TEXT NOT NULL DEFAULT ''",
            })
            conn.commit()

    @staticmethod
    def _add_missing_columns(cursor, table: str, columns: dict) -> None:
        existing = {row[1] for row in cursor.execute(f"PRAGMA table_info({table})").fetchall()}
        for name, ddl in columns.items():
            if name not in existing:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")

    # ------------------------------------------------------------------ row mappers
    @staticmethod
    def _row_to_task(row) -> EvalTask:
        extra = json.loads(row["extra"] or "{}")
        return EvalTask(
            id=row["id"], name=row["name"], input_prompt=row["input_prompt"],
            expected_output=row["expected_output"], tags=json.loads(row["tags"]),
            created_at=row["created_at"], checks=extra.get("checks", []),
            expects_refusal=extra.get("expects_refusal"),
            verdict=extra.get("verdict", "judge+checks"),
        )

    @staticmethod
    def _row_to_run(row) -> EvalRun:
        return EvalRun(
            id=row["id"], task_id=row["task_id"], model=row["model"], output=row["output"],
            score=row["score"], latency_ms=row["latency_ms"], tokens_used=row["tokens_used"],
            run_at=row["run_at"], run_id=row["run_id"], status=row["status"], error=row["error"],
            error_kind=row["error_kind"], prompt_version=row["prompt_version"],
            judge_model=row["judge_model"], judge=json.loads(row["judge_json"] or "{}"),
            checks=json.loads(row["checks_json"] or "[]"), task_hash=row["task_hash"],
            is_baseline=bool(row["is_baseline"]),
        )

    @staticmethod
    def _row_to_regression(row) -> Regression:
        return Regression(
            id=row["id"], run_id=row["run_id"], task_id=row["task_id"],
            baseline_score=row["baseline_score"], current_score=row["current_score"],
            delta=row["delta"], is_regression=(row["is_regression"] == 1),
            detected_at=row["detected_at"], baseline_run_id=row["baseline_run_id"],
            reason=row["reason"],
        )

    def save_task(self, task: EvalTask) -> str:
        """
        Create or update a Golden Dataset task.
        """
        tags_json = json.dumps(task.tags)
        extra_json = json.dumps({"checks": task.checks, "expects_refusal": task.expects_refusal, "verdict": task.verdict})
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO tasks (id, name, input_prompt, expected_output, tags, created_at, extra)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name=excluded.name,
                    input_prompt=excluded.input_prompt,
                    expected_output=excluded.expected_output,
                    tags=excluded.tags,
                    extra=excluded.extra
            """, (task.id, task.name, task.input_prompt, task.expected_output, tags_json, task.created_at, extra_json))
            conn.commit()
        return task.id

    def get_tasks(self, tags: Optional[List[str]] = None) -> List[EvalTask]:
        """
        Retrieve tasks, optionally filtered by tags.
        """
        with self._get_connection() as conn:
            rows = conn.execute("SELECT * FROM tasks").fetchall()
        tasks = [self._row_to_task(r) for r in rows]
        if tags:
            tasks = [t for t in tasks if any(tag in t.tags for tag in tags)]
        return tasks

    def save_run(self, run: EvalRun) -> str:
        """
        Save or update an evaluation run (upsert).
        """
        with self._get_connection() as conn:
            conn.execute("""
                INSERT INTO eval_runs (id, task_id, model, output, score, latency_ms, tokens_used, run_at, run_id,
                                       status, error, error_kind, prompt_version, judge_model, judge_json,
                                       checks_json, task_hash, is_baseline)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    output=excluded.output,
                    score=excluded.score,
                    latency_ms=excluded.latency_ms,
                    tokens_used=excluded.tokens_used,
                    run_id=excluded.run_id,
                    status=excluded.status,
                    error=excluded.error,
                    error_kind=excluded.error_kind,
                    prompt_version=excluded.prompt_version,
                    judge_model=excluded.judge_model,
                    judge_json=excluded.judge_json,
                    checks_json=excluded.checks_json,
                    task_hash=excluded.task_hash,
                    is_baseline=excluded.is_baseline
            """, (run.id, run.task_id, run.model, run.output, run.score, run.latency_ms, run.tokens_used,
                  run.run_at, run.run_id, run.status, run.error, run.error_kind, run.prompt_version,
                  run.judge_model, json.dumps(run.judge), json.dumps(run.checks), run.task_hash,
                  1 if run.is_baseline else 0))
            conn.commit()
        return run.id

    def get_runs(self, run_id: Optional[str] = None, task_id: Optional[str] = None) -> List[EvalRun]:
        """
        Retrieve evaluation runs, optionally filtered by run_id or task_id (oldest first).
        """
        query = "SELECT * FROM eval_runs WHERE 1=1"
        params = []
        if run_id:
            query += " AND run_id = ?"
            params.append(run_id)
        if task_id:
            query += " AND task_id = ?"
            params.append(task_id)
        query += " ORDER BY run_at ASC, rowid ASC"

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_run(r) for r in rows]

    def list_run_ids(self) -> List[str]:
        """Batch run IDs, newest first (by the latest run_at in each batch)."""
        with self._get_connection() as conn:
            rows = conn.execute(
                "SELECT run_id, MAX(run_at) AS last FROM eval_runs GROUP BY run_id ORDER BY last DESC"
            ).fetchall()
        return [r["run_id"] for r in rows]

    def set_baseline(self, run_id: str) -> int:
        """
        Mark one batch as THE baseline (clears the flag everywhere else).
        Returns the number of runs flagged.
        """
        with self._get_connection() as conn:
            conn.execute("UPDATE eval_runs SET is_baseline = 0")
            cur = conn.execute("UPDATE eval_runs SET is_baseline = 1 WHERE run_id = ?", (run_id,))
            conn.commit()
            return cur.rowcount

    def get_baseline_run_id(self) -> Optional[str]:
        """Batch ID currently flagged as the baseline, if any."""
        with self._get_connection() as conn:
            row = conn.execute("SELECT run_id FROM eval_runs WHERE is_baseline = 1 LIMIT 1").fetchone()
        return row["run_id"] if row else None

    def save_regression(self, r: Regression) -> str:
        """
        Save a regression entry.
        """
        is_regression_int = 1 if r.is_regression else 0
        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Re-running detection for the same run/task replaces the earlier record (no duplicates).
            cursor.execute("DELETE FROM regressions WHERE run_id = ? AND task_id = ?", (r.run_id, r.task_id))
            cursor.execute("""
                INSERT INTO regressions (id, run_id, task_id, baseline_score, current_score, delta, is_regression,
                                         detected_at, baseline_run_id, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (r.id, r.run_id, r.task_id, r.baseline_score, r.current_score, r.delta, is_regression_int,
                  r.detected_at, r.baseline_run_id, r.reason))
            conn.commit()
        return r.id

    def get_regressions(self, run_id: Optional[str] = None) -> List[Regression]:
        """
        Retrieve regressions, optionally filtered by run_id.
        """
        query = "SELECT * FROM regressions WHERE 1=1"
        params = []
        if run_id:
            query += " AND run_id = ?"
            params.append(run_id)

        with self._get_connection() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_regression(r) for r in rows]

    def delete_regressions(self, run_id: str) -> None:
        """Remove stored regressions of a batch (used before re-running detection)."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM regressions WHERE run_id = ?", (run_id,))
            conn.commit()

    def save_feedback(self, f: HumanFeedback) -> str:
        """
        Save human feedback.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO human_feedback (id, run_id, task_id, rating, notes, submitted_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (f.id, f.run_id, f.task_id, f.rating, f.notes, f.submitted_at))
            conn.commit()
        return f.id

    def get_baseline(self, task_id: str, exclude_run_id: Optional[str] = None) -> Optional[EvalRun]:
        """
        Return the baseline run for a task: the run of the batch explicitly flagged as baseline
        (see set_baseline). Only fully evaluated runs (status "ok") qualify, and the batch being
        evaluated can be excluded so a run is never compared with itself.
        Returns None when no baseline exists (callers must treat that as "unknown", not "no regression").
        """
        query = "SELECT * FROM eval_runs WHERE task_id = ? AND is_baseline = 1 AND status = 'ok'"
        params = [task_id]
        if exclude_run_id:
            query += " AND run_id != ?"
            params.append(exclude_run_id)
        query += " ORDER BY run_at DESC LIMIT 1"
        with self._get_connection() as conn:
            row = conn.execute(query, params).fetchone()
        return self._row_to_run(row) if row else None

    def get_feedback(self, run_id: Optional[str] = None, task_id: Optional[str] = None) -> List[HumanFeedback]:
        """Retrieve human feedback entries, optionally filtered by run_id or task_id."""
        query = "SELECT * FROM human_feedback WHERE 1=1"
        params = []
        if run_id:
            query += " AND run_id = ?"
            params.append(run_id)
        if task_id:
            query += " AND task_id = ?"
            params.append(task_id)
        query += " ORDER BY submitted_at DESC"

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(query, params)
            rows = cursor.fetchall()
            return [
                HumanFeedback(
                    id=row["id"],
                    run_id=row["run_id"],
                    task_id=row["task_id"],
                    rating=row["rating"],
                    notes=row["notes"],
                    submitted_at=row["submitted_at"]
                ) for row in rows
            ]

    def clear_runs(self) -> None:
        """Deletes all eval runs, regressions, and feedback records."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM eval_runs")
            cursor.execute("DELETE FROM regressions")
            cursor.execute("DELETE FROM human_feedback")
            conn.commit()
