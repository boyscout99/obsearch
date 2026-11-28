"""Tests for the note_links MCP tool, including its privacy boundary."""

from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from obsearch.core.vault import VaultService
from obsearch.privacy import PrivacyEngine, PrivacyRules

from conftest import build_server, call_tool


def write_note(vault_dir: Path, name: str, body: str) -> None:
    path = vault_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def seed_vault(vault: Path) -> None:
    write_note(vault, "Roadmap.md", "---\ntags: [projects]\n---\n# Roadmap\n\nSee [[Milestones]].\n")
    write_note(vault, "Milestones.md", "# Milestones\n\nRainy day fund.\n")
    write_note(vault, "Taxes.md", "---\ntags: [projects]\n---\n# Taxes\n\nDeadlines.\n")


def make_server(tmp_path: Path, policy=None):
    vault_dir = tmp_path / "vault"
    return build_server(
        VaultService(vault_dir, policy=policy), tmp_path / "manifest.json"
    )


def test_note_links_shows_all_connection_kinds(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    mcp = make_server(tmp_path)

    text = call_tool(mcp, "note_links", {"path": "Roadmap.md"})
    assert "# Roadmap.md" in text
    assert "#projects" in text
    assert "Milestones.md" in text  # outlink
    assert "Taxes.md" in text  # connected via shared tag

    text = call_tool(mcp, "note_links", {"path": "Milestones.md"})
    assert "Roadmap.md" in text  # backlink


def test_note_links_missing_note_is_an_error(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    mcp = make_server(tmp_path)

    with pytest.raises(ToolError, match="Note not found"):
        call_tool(mcp, "note_links", {"path": "Nope.md"})


def test_private_note_is_indistinguishable_from_missing(tmp_path: Path):
    vault = tmp_path / "vault"
    seed_vault(vault)
    write_note(vault, "Secret.md", "---\nprivate: true\n---\n# Secret\n\n[[Roadmap]]\n")
    mcp = make_server(tmp_path, policy=PrivacyEngine(PrivacyRules(), profile="public"))

    with pytest.raises(ToolError, match="Note not found"):
        call_tool(mcp, "note_links", {"path": "Secret.md"})


def test_private_note_absent_from_public_link_lists(tmp_path: Path):
    """A public-profile graph is built from the filtered scan: a private
    note never appears in another note's backlinks/connected lists."""

    vault = tmp_path / "vault"
    seed_vault(vault)
    write_note(vault, "Secret.md", "---\nprivate: true\n---\n# Secret\n\n[[Roadmap]]\n")
    mcp = make_server(tmp_path, policy=PrivacyEngine(PrivacyRules(), profile="public"))

    text = call_tool(mcp, "note_links", {"path": "Roadmap.md"})
    assert "Secret" not in text


def test_newly_private_neighbour_dropped_without_reindex(tmp_path: Path):
    """Plan §7.9: link lists are re-validated at serve time, so a note that
    became private after the graph was built vanishes immediately."""

    vault = tmp_path / "vault"
    seed_vault(vault)
    mcp = make_server(tmp_path, policy=PrivacyEngine(PrivacyRules(), profile="public"))

    # First call builds the graph while Milestones.md is still public.
    text = call_tool(mcp, "note_links", {"path": "Roadmap.md"})
    assert "Milestones.md" in text

    # Milestones becomes private on disk; NO reindex happens.
    write_note(vault, "Milestones.md", "---\nprivate: true\n---\n# Milestones\n\nRainy day fund.\n")
    text = call_tool(mcp, "note_links", {"path": "Roadmap.md"})
    assert "Milestones.md" not in text


def test_full_profile_still_sees_private_notes(tmp_path: Path):
    vault = tmp_path / "vault"
    seed_vault(vault)
    write_note(vault, "Secret.md", "---\nprivate: true\n---\n# Secret\n\n[[Roadmap]]\n")
    mcp = make_server(tmp_path, policy=PrivacyEngine(PrivacyRules(), profile="full"))

    text = call_tool(mcp, "note_links", {"path": "Roadmap.md"})
    assert "Secret.md" in text  # backlink visible to the trusted profile


def test_note_links_resolves_a_mis_cased_path_like_read_note(tmp_path: Path):
    """The graph is keyed by the canonical path, so a caller spelling that
    the vault can still resolve must not fall through to an error.

    On a case-insensitive filesystem `roadmap.md` resolves to the real
    `Roadmap.md` and the tool answers; on a case-sensitive one the note
    genuinely does not exist and the tool reports it missing. What must never
    happen is a *third* outcome that tells the caller the note exists but is
    absent from the graph — that was an existence oracle for public notes.
    """

    seed_vault(tmp_path / "vault")
    mcp = make_server(tmp_path)

    try:
        text = call_tool(mcp, "note_links", {"path": "roadmap.md"})
    except ToolError as exc:
        assert "Note not found" in str(exc)
    else:
        assert "# Roadmap.md" in text
        assert "Milestones.md" in text
