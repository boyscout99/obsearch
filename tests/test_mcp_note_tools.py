"""Unit tests for the MCP read_note / list_notes tools against a temp vault."""

import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from obsearch.core.vault import VaultService

from conftest import build_server, call_tool


@pytest.fixture
def mcp(tmp_path: Path):
    (tmp_path / "Projects").mkdir()
    (tmp_path / "Projects" / "Roadmap.md").write_text(
        "---\ntags: [projects]\n---\n# Roadmap\n\nMonthly plans with [[Milestones]].\n",
        encoding="utf-8",
    )
    (tmp_path / "Inbox.md").write_text("# Inbox\n", encoding="utf-8")
    (tmp_path.parent / "outside.md").write_text("# Outside\n", encoding="utf-8")

    return build_server(VaultService(tmp_path), tmp_path.parent / "index" / "manifest.json")


_call = call_tool


def test_read_note_returns_content_and_frontmatter(mcp):
    payload = json.loads(_call(mcp, "read_note", {"path": "Projects/Roadmap.md"}))

    assert payload["path"] == "Projects/Roadmap.md"
    assert payload["title"] == "Roadmap"
    assert payload["frontmatter"] == {"tags": ["projects"]}
    assert payload["wikilinks"] == ["Milestones"]
    assert "Monthly plans" in payload["content"]


@pytest.mark.parametrize("path", ["Nope.md", "../outside.md", "/etc/passwd"])
def test_read_note_missing_or_traversal_is_an_error(mcp, path):
    with pytest.raises(ToolError, match="Note not found"):
        _call(mcp, "read_note", {"path": path})


def test_list_notes_all(mcp):
    text = _call(mcp, "list_notes", {})

    assert text.startswith("2 notes")
    assert "Projects/Roadmap.md — Roadmap" in text
    assert "Inbox.md — Inbox" in text


def test_list_notes_folder_filter(mcp):
    text = _call(mcp, "list_notes", {"folder": "Projects"})

    assert text.startswith("1 notes")
    assert "Inbox.md" not in text


def test_list_notes_empty_folder(mcp):
    text = _call(mcp, "list_notes", {"folder": "Nowhere"})

    assert "No notes found" in text
