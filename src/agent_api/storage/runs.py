"""Run history: every finished run is stored with its full trace for later inspection."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field, TypeAdapter

from agent_api.agent.events import ModelStep, RunStatus, ToolStep
from agent_api.llm.base import Usage

_steps = TypeAdapter(list[ModelStep | ToolStep])


class RunSummary(BaseModel):
    run_id: str
    question: str
    status: RunStatus
    answer: str
    provider: str
    usage: Usage
    duration_ms: int
    created_at: str


class StoredRun(RunSummary):
    error: str | None = None
    steps: list[ModelStep | ToolStep] = Field(default_factory=list)


class RunPage(BaseModel):
    items: list[RunSummary]
    total: int


class RunStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    question TEXT NOT NULL,
                    status TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    error TEXT,
                    provider TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    steps TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute("CREATE INDEX IF NOT EXISTS runs_owner ON runs (owner, created_at)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def save(self, owner: str, run: StoredRun) -> None:
        with closing(self._connect()) as db, db:
            db.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    run.run_id,
                    owner,
                    run.question,
                    run.status,
                    run.answer,
                    run.error,
                    run.provider,
                    run.usage.input_tokens,
                    run.usage.output_tokens,
                    run.duration_ms,
                    _steps.dump_json(run.steps).decode(),
                    run.created_at,
                ),
            )

    def get(self, owner: str, run_id: str) -> StoredRun | None:
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT * FROM runs WHERE owner = ? AND id = ?", (owner, run_id)
            ).fetchone()
        if row is None:
            return None
        return StoredRun.model_validate(
            {
                **_summary_fields(row),
                "error": row["error"],
                "steps": _steps.validate_json(row["steps"]),
            }
        )

    def list(self, owner: str, limit: int = 20, offset: int = 0) -> RunPage:
        with closing(self._connect()) as db:
            total = db.execute("SELECT count(*) FROM runs WHERE owner = ?", (owner,)).fetchone()[0]
            rows = db.execute(
                "SELECT * FROM runs WHERE owner = ? ORDER BY created_at DESC, rowid DESC "
                "LIMIT ? OFFSET ?",
                (owner, limit, offset),
            ).fetchall()
        return RunPage(
            items=[RunSummary.model_validate(_summary_fields(row)) for row in rows], total=total
        )


def _summary_fields(row: sqlite3.Row) -> dict[str, object]:
    return {
        "run_id": row["id"],
        "question": row["question"],
        "status": row["status"],
        "answer": row["answer"],
        "provider": row["provider"],
        "usage": Usage(input_tokens=row["input_tokens"], output_tokens=row["output_tokens"]),
        "duration_ms": row["duration_ms"],
        "created_at": row["created_at"],
    }


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds")
