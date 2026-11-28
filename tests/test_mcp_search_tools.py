"""MCP-level tests for search_vault / index_status / reindex_vault.

Covers the slice-3 done criteria: keyword queries answered, reindex picks up
edits, and private notes absent from public-profile results — including the
serve-time recheck when a note becomes private after indexing (decision §7.9).
"""

import json
from pathlib import Path

import pytest

from obsearch.core.vault import VaultService
from obsearch.privacy import PrivacyEngine, PrivacyRules

from conftest import build_server, call_tool

RULES = PrivacyRules(folders=["journal"], tags=["private"])


# Filler notes: BM25 Okapi IDF is ln((N-df+0.5)/(df+0.5)), so a term only
# scores > 0 when it appears in a minority of the corpus (N > 2*df).  Tiny
# fixture vaults need padding for hits to surface, exactly like real vaults.
FILLERS = {
    "Tea.md": "# Tea\n\nOolong steeping times and temperatures.\n",
    "Bread.md": "# Bread\n\nSourdough starter feeding schedule.\n",
    "Bikes.md": "# Bikes\n\nChain maintenance log.\n",
    "Garden.md": "# Garden\n\nTomato varieties for next season.\n",
}


@pytest.fixture
def vault_dir(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / "journal").mkdir(parents=True)
    (vault / "Recipes").mkdir()
    (vault / "Recipes" / "Espresso.md").write_text(
        "# Espresso\n\nDialing in espresso: 18g in, 36g out, 28 seconds.\n",
        encoding="utf-8",
    )
    (vault / "Gear.md").write_text(
        "# Gear\n\nThe espresso grinder needs new burrs.\n", encoding="utf-8"
    )
    (vault / "journal" / "Diary.md").write_text(
        "# Diary\n\nSecret espresso feelings.\n", encoding="utf-8"
    )
    for name, body in FILLERS.items():
        (vault / name).write_text(body, encoding="utf-8")
    return vault


def make_mcp(vault_dir: Path, tmp_path: Path, profile: str = "public"):
    vault = VaultService(vault_dir, policy=PrivacyEngine(RULES, profile=profile))
    return build_server(vault, tmp_path / profile / "manifest.json")


@pytest.fixture
def public_mcp(vault_dir, tmp_path):
    return make_mcp(vault_dir, tmp_path, "public")


def test_search_vault_finds_keyword_hits(public_mcp):
    text = call_tool(public_mcp, "search_vault", {"query": "espresso grinder burrs"})

    assert "Gear.md" in text
    assert "> " in text  # compact excerpt for top hits
    assert "Diary.md" not in text


def test_search_vault_no_results(public_mcp):
    assert call_tool(public_mcp, "search_vault", {"query": "zzzquux"}) == "No results found."


def test_search_vault_folder_filter(public_mcp):
    text = call_tool(
        public_mcp, "search_vault", {"query": "espresso", "folder": "Recipes"}
    )

    assert "Recipes/Espresso.md" in text
    assert "Gear.md" not in text


def test_search_vault_verbose_includes_source(public_mcp):
    text = call_tool(
        public_mcp, "search_vault", {"query": "espresso", "verbose": True}
    )

    assert "bm25" in text
    assert "score" in text


def test_private_notes_absent_from_public_results(vault_dir, tmp_path):
    public = make_mcp(vault_dir, tmp_path, "public")
    full = make_mcp(vault_dir, tmp_path, "full")

    assert "Diary.md" not in call_tool(public, "search_vault", {"query": "espresso"})
    assert "journal/Diary.md" in call_tool(full, "search_vault", {"query": "espresso"})


def test_note_becoming_private_disappears_without_reindex(vault_dir, public_mcp):
    # Indexed while public…
    assert "Gear.md" in call_tool(public_mcp, "search_vault", {"query": "espresso"})

    # …then flagged private on disk: the stale index still holds its chunks,
    # but the serve-time recheck must drop it from the very next search.
    (vault_dir / "Gear.md").write_text(
        "---\nprivate: true\n---\n# Gear\n\nThe espresso grinder needs new burrs.\n",
        encoding="utf-8",
    )
    assert "Gear.md" not in call_tool(public_mcp, "search_vault", {"query": "espresso"})

    # After reindex its chunks are gone from the index too.
    call_tool(public_mcp, "reindex_vault", {})
    status = json.loads(call_tool(public_mcp, "index_status", {}))
    assert status["file_count"] == 5  # journal and Gear.md now both excluded


def test_reindex_picks_up_edited_note(vault_dir, public_mcp):
    text = call_tool(public_mcp, "search_vault", {"query": "chemex pour-over"})
    assert text == "No results found."

    (vault_dir / "Gear.md").write_text(
        "# Gear\n\nNew chemex pour-over ritual.\n", encoding="utf-8"
    )
    report = json.loads(call_tool(public_mcp, "reindex_vault", {}))
    assert report["changed"] == 1

    text = call_tool(public_mcp, "search_vault", {"query": "chemex pour-over"})
    assert "Gear.md" in text


def test_reindex_progress_reports_a_finished_run(public_mcp):
    call_tool(public_mcp, "reindex_vault", {})

    progress = json.loads(call_tool(public_mcp, "reindex_progress", {}))

    assert progress["running"] is False
    assert progress["phase"] == "idle"
    assert progress["error"] is None


def test_index_status_fields(public_mcp):
    call_tool(public_mcp, "reindex_vault", {})
    status = json.loads(call_tool(public_mcp, "index_status", {}))

    assert status["vault_name"] == "vault"
    assert status["file_count"] == 6  # journal/Diary.md excluded by the public profile
    assert status["bm25_ready"] is True
    assert status["last_indexed_at"]
