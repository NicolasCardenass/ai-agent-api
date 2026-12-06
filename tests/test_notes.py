import asyncio
from pathlib import Path
from typing import Any

import pytest

from agent_api.tools import ToolRegistry, ToolResult
from agent_api.tools.notes import NotesTool, NoteStore


@pytest.fixture
def store(tmp_path: Path) -> NoteStore:
    return NoteStore(tmp_path / "nested" / "notes.db")


def call(registry: ToolRegistry, **arguments: object) -> ToolResult:
    return asyncio.run(registry.execute("notes", arguments))


def output(result: ToolResult) -> Any:
    assert result.ok, result.error
    return result.output


def test_add_list_search_and_delete(store: NoteStore) -> None:
    registry = ToolRegistry([NotesTool(store)])

    first = call(registry, action="add", content="Dentist on Friday at 10am")
    call(registry, action="add", content="Buy coffee beans")
    assert output(first)["saved"]["id"] == 1

    listed = output(call(registry, action="list"))
    assert listed["count"] == 2
    contents = [note["content"] for note in listed["notes"]]
    assert contents == ["Buy coffee beans", "Dentist on Friday at 10am"]  # newest first

    found = output(call(registry, action="search", query="dentist"))
    assert [note["id"] for note in found["notes"]] == [1]

    assert output(call(registry, action="delete", note_id=1)) == {"deleted": 1}
    assert output(call(registry, action="list"))["count"] == 1


def test_search_treats_wildcards_literally(store: NoteStore) -> None:
    store.add("default", "Discount of 50% on books")
    store.add("default", "50 pages left")
    assert [note.content for note in store.list("default", "50%")] == ["Discount of 50% on books"]
    assert store.list("default", "_") == []


def test_notes_are_private_to_their_owner(store: NoteStore) -> None:
    alice = ToolRegistry([NotesTool(store, owner="alice")])
    bob = ToolRegistry([NotesTool(store, owner="bob")])
    call(alice, action="add", content="Alice's secret")

    assert output(call(bob, action="list"))["count"] == 0
    assert call(bob, action="delete", note_id=1).error == "Note 1 not found"
    assert output(call(alice, action="list"))["count"] == 1


@pytest.mark.parametrize(
    ("arguments", "error"),
    [
        ({"action": "add"}, "'content' is required for the 'add' action"),
        ({"action": "search", "query": ""}, "'query' is required"),
        ({"action": "delete"}, "'note_id' is required"),
        ({"action": "rename"}, "Input should be 'add', 'list', 'search' or 'delete'"),
        ({"action": "add", "content": "x" * 2001}, "at most 2000 characters"),
    ],
)
def test_invalid_arguments(store: NoteStore, arguments: dict[str, object], error: str) -> None:
    result = asyncio.run(ToolRegistry([NotesTool(store)]).execute("notes", arguments))
    assert not result.ok
    assert error in (result.error or "")
