"""Integration tests: the privacy boundary as seen through VaultService and MCP tools.

A public-profile server must make private notes indistinguishable from
nonexistent ones, and rules are re-evaluated on every request — a note that
just became private is unreachable immediately, with no reindex.
"""

import json
from pathlib import Path

import pytest
from mcp.server.mcpserver.exceptions import ToolError

from obsearch.core.vault import VaultService
from obsearch.privacy import PrivacyEngine, PrivacyRules

from conftest import build_server, call_tool

RULES = PrivacyRules(folders=["journal"], tags=["private"])


@pytest.fixture
def vault_dir(tmp_path: Path) -> Path:
    (tmp_path / "journal").mkdir()
    (tmp_path / "journal" / "2026-07-06.md").write_text(
        "# Daily\n\nFeelings.\n", encoding="utf-8"
    )
    (tmp_path / "Tagged.md").write_text(
        "---\ntags: [private]\n---\n# Tagged\n", encoding="utf-8"
    )
    (tmp_path / "Flagged.md").write_text(
        "---\nprivate: true\n---\n# Flagged\n", encoding="utf-8"
    )
    (tmp_path / "Public.md").write_text("# Public\n", encoding="utf-8")
    return tmp_path


def make_service(vault_dir: Path, profile: str) -> VaultService:
    return VaultService(vault_dir, policy=PrivacyEngine(RULES, profile=profile))


_call = call_tool


class TestVaultService:
    def test_public_profile_excludes_private_from_scan(self, vault_dir):
        docs = make_service(vault_dir, "public").scan_documents()
        assert [doc.relative_path for doc in docs] == ["Public.md"]

    def test_full_profile_sees_everything(self, vault_dir):
        docs = make_service(vault_dir, "full").scan_documents()
        assert len(docs) == 4

    @pytest.mark.parametrize(
        "path", ["journal/2026-07-06.md", "Tagged.md", "Flagged.md"]
    )
    def test_public_profile_load_returns_none(self, vault_dir, path):
        assert make_service(vault_dir, "public").load_document(path) is None

    @pytest.mark.parametrize(
        "path",
        [
            "JOURNAL/2026-07-06.md",
            "Journal/2026-07-06.md",
            "journal/2026-07-06.MD",
        ],
    )
    def test_case_variant_cannot_dodge_folder_rule(self, vault_dir, path):
        # Regression: on a case-insensitive filesystem `resolve()` finds the
        # real file for a mis-cased path but keeps the caller's casing, which
        # used to slip past the case-sensitive `journal` folder rule and leak
        # the private note. On a case-sensitive filesystem the mis-cased path
        # simply does not exist — either way it must be unreachable.
        assert make_service(vault_dir, "public").load_document(path) is None

    def test_no_policy_behaves_like_full(self, vault_dir):
        assert len(VaultService(vault_dir).scan_documents()) == 4


class TestMcpTools:
    @pytest.fixture
    def public_mcp(self, vault_dir, tmp_path):
        return build_server(
            make_service(vault_dir, "public"), tmp_path / "index" / "manifest.json"
        )

    def test_list_notes_omits_private(self, public_mcp):
        text = _call(public_mcp, "list_notes", {})
        assert text.startswith("1 notes")
        assert "Public.md" in text
        for hidden in ("journal", "Tagged.md", "Flagged.md"):
            assert hidden not in text

    @pytest.mark.parametrize(
        "path", ["journal/2026-07-06.md", "Tagged.md", "Flagged.md"]
    )
    def test_read_note_error_matches_missing_note(self, public_mcp, path):
        # Same error as a nonexistent path: no existence oracle.
        with pytest.raises(ToolError, match="Note not found"):
            _call(public_mcp, "read_note", {"path": path})

    def test_full_profile_server_reads_private_note(self, vault_dir, tmp_path):
        mcp = build_server(
            make_service(vault_dir, "full"), tmp_path / "full" / "manifest.json"
        )
        payload = json.loads(_call(mcp, "read_note", {"path": "Flagged.md"}))
        assert payload["title"] == "Flagged"

    def test_note_becoming_private_is_immediately_unreachable(self, vault_dir, public_mcp):
        # Reachable while public...
        payload = json.loads(_call(public_mcp, "read_note", {"path": "Public.md"}))
        assert payload["title"] == "Public"

        # ...then marked private on disk: the very next request must hide it,
        # with no reindex or restart (serve-time enforcement, decision §7.9).
        (vault_dir / "Public.md").write_text(
            "---\nprivate: true\n---\n# Public\n", encoding="utf-8"
        )
        with pytest.raises(ToolError, match="Note not found"):
            _call(public_mcp, "read_note", {"path": "Public.md"})
        assert "No notes found" in _call(public_mcp, "list_notes", {})
