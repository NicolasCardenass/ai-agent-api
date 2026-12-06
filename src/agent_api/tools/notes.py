"""Notes tool: lets the agent remember things between runs, stored in SQLite."""

import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import ClassVar, Literal, Self

from pydantic import BaseModel, Field, JsonValue, model_validator

from agent_api.tools.base import Tool, ToolError

MAX_NOTE_LENGTH = 2000
LIST_LIMIT = 20


class Note(BaseModel):
    id: int
    content: str
    created_at: str


class NoteStore:
    """A tiny SQLite repository. Each note belongs to an owner (e.g. an API key)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    owner TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            db.execute("CREATE INDEX IF NOT EXISTS notes_owner ON notes (owner, id)")

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        return db

    def add(self, owner: str, content: str) -> Note:
        created_at = datetime.now(UTC).isoformat(timespec="seconds")
        with closing(self._connect()) as db, db:
            cursor = db.execute(
                "INSERT INTO notes (owner, content, created_at) VALUES (?, ?, ?)",
                (owner, content, created_at),
            )
        assert cursor.lastrowid is not None  # noqa: S101 - set by every INSERT
        return Note(id=cursor.lastrowid, content=content, created_at=created_at)

    def list(self, owner: str, query: str | None = None, limit: int = LIST_LIMIT) -> list[Note]:
        sql = "SELECT id, content, created_at FROM notes WHERE owner = ?"
        params: list[str | int] = [owner]
        if query:
            # Escape LIKE wildcards so a search for "50%" matches literally.
            escaped = query.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            sql += " AND content LIKE ? ESCAPE '\\'"
            params.append(f"%{escaped}%")
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with closing(self._connect()) as db:
            return [Note(**dict(row)) for row in db.execute(sql, params)]

    def delete(self, owner: str, note_id: int) -> bool:
        with closing(self._connect()) as db, db:
            cursor = db.execute("DELETE FROM notes WHERE owner = ? AND id = ?", (owner, note_id))
        return cursor.rowcount > 0


class NotesArgs(BaseModel):
    action: Literal["add", "list", "search", "delete"] = Field(
        description="add a note, list recent notes, search notes by text, or delete a note by id"
    )
    content: str | None = Field(
        default=None, max_length=MAX_NOTE_LENGTH, description="Text of the note (for add)"
    )
    query: str | None = Field(default=None, description="Text to look for (for search)")
    note_id: int | None = Field(default=None, description="Id of the note (for delete)")

    @model_validator(mode="after")
    def check_required_fields(self) -> Self:
        required = {"add": "content", "search": "query", "delete": "note_id"}.get(self.action)
        if required and not getattr(self, required):
            raise ValueError(f"'{required}' is required for the {self.action!r} action")
        return self


class NotesTool(Tool[NotesArgs]):
    name: ClassVar[str] = "notes"
    description: ClassVar[str] = (
        "Save, list, search and delete the user's notes. Use it to remember facts, to-dos or "
        "preferences across conversations, and to look them up later."
    )
    args_model = NotesArgs

    def __init__(self, store: NoteStore, owner: str = "default") -> None:
        self.store = store
        self.owner = owner

    async def run(self, args: NotesArgs) -> JsonValue:
        # sqlite3 is blocking: run it in a worker thread to keep the event loop free.
        match args.action:
            case "add":
                note = await asyncio.to_thread(self.store.add, self.owner, args.content or "")
                return {"saved": note.model_dump()}
            case "list" | "search":
                notes = await asyncio.to_thread(self.store.list, self.owner, args.query)
                return {"notes": [note.model_dump() for note in notes], "count": len(notes)}
            case "delete":
                deleted = await asyncio.to_thread(self.store.delete, self.owner, args.note_id or 0)
                if not deleted:
                    raise ToolError(f"Note {args.note_id} not found")
                return {"deleted": args.note_id}
