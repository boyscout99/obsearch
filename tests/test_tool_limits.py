"""Bounds on the work a single MCP tool call can cause.

The server has no rate limiting and — on loopback — no authentication, so
"how expensive can one call be" is the whole of its DoS story. Each cap here
answers a specific unbounded cost: a query of arbitrary length, a fan-out that
follows a vault-wide tag to every note carrying it, and a rebuild that can be
stacked on itself until every anyio worker thread is occupied.

`list_notes`' own cap lives in test_security_boundary.py, next to the other
resource limits.
"""

from pathlib import Path

import pytest

import obsearch.server.mcp as mcp_module
from obsearch.core.graph import VaultGraph
from obsearch.core.vault import VaultService
from obsearch.index.manifest import ManifestStore
from obsearch.index.service import IndexService
from obsearch.retrieval.search import SearchService
from obsearch.server.mcp import MAX_QUERY_CHARS, create_mcp_server

from conftest import build_server, call_tool


@pytest.fixture
def vault_dir(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    vault.mkdir()
    return vault


def write_note(vault_dir: Path, name: str, body: str) -> None:
    (vault_dir / name).write_text(body, encoding="utf-8")


class TestQueryLength:
    @pytest.fixture
    def recording_server(self, vault_dir, tmp_path):
        """A server whose search service records the query it was handed."""

        seen: list[str] = []

        class RecordingSearch:
            def search(self, query, top_k=5, folder=None):
                seen.append(query)
                return []

        vault = VaultService(vault_dir)
        index = IndexService(vault, ManifestStore(tmp_path / "manifest.json"))
        return create_mcp_server(vault, index, RecordingSearch()), seen

    def test_an_oversized_query_is_truncated_before_retrieval(self, recording_server):
        mcp, seen = recording_server

        # 64 KB. Unbounded, this is embedded and BM25-tokenised in full, on
        # demand, as often as the caller cares to ask.
        call_tool(mcp, "search_vault", {"query": "x" * 64_000})

        assert len(seen[0]) == MAX_QUERY_CHARS

    def test_an_ordinary_query_passes_through_untouched(self, recording_server):
        mcp, seen = recording_server

        call_tool(mcp, "search_vault", {"query": "where did I write about rent"})

        assert seen[0] == "where did I write about rent"


class TestConnectionFanOut:
    """One shared tag connects a note to every other note carrying it."""

    @pytest.fixture
    def wide_vault(self, vault_dir: Path) -> Path:
        # A tag on every note — `#note` or `#daily` on a real vault — makes
        # every note a neighbour of every other.
        for n in range(30):
            write_note(
                vault_dir, f"Note{n:02d}.md", "---\ntags: [everything]\n---\n# N\n"
            )
        return vault_dir

    def test_connected_paths_respects_a_limit(self, wide_vault):
        graph = VaultGraph()
        graph.build(VaultService(wide_vault).scan_documents())

        assert len(graph.connected_paths("Note00.md")) == 29
        assert len(graph.connected_paths("Note00.md", limit=5)) == 5

    def test_the_limit_keeps_the_strongest_deterministically(self, wide_vault):
        # A shared-tag connection scores 1; a wikilink scores 2. The linked
        # note must survive a cap that drops most of the tag neighbours.
        write_note(
            wide_vault,
            "Note00.md",
            "---\ntags: [everything]\n---\n# N\n\nSee [[Note29]].\n",
        )
        graph = VaultGraph()
        graph.build(VaultService(wide_vault).scan_documents())

        first = graph.connected_paths("Note00.md", limit=3)
        second = graph.connected_paths("Note00.md", limit=3)

        assert first[0] == "Note29.md"
        # Ordering is total, not dict-insertion-dependent, so a cap keeps the
        # same notes on every call.
        assert first == second

    def test_note_links_caps_the_neighbours_it_revalidates(
        self, wide_vault, tmp_path, monkeypatch
    ):
        # Each listed neighbour costs a full load_document for the serve-time
        # privacy recheck, so the cap on the reply is also the cap on the work.
        monkeypatch.setattr(mcp_module, "MAX_CONNECTED_NOTES", 5)
        mcp = build_server(VaultService(wide_vault), tmp_path / "manifest.json")

        text = call_tool(mcp, "note_links", {"path": "Note00.md"})

        connected = text.split("Connected notes")[1]
        assert len([ln for ln in connected.splitlines() if ln.startswith("- Note")]) == 5
        # The reader is told the list was cut, so a capped view is not mistaken
        # for the whole picture.
        assert "capped" in connected

    def test_an_uncapped_list_carries_no_truncation_notice(self, vault_dir, tmp_path):
        write_note(vault_dir, "A.md", "---\ntags: [x]\n---\n# A\n")
        write_note(vault_dir, "B.md", "---\ntags: [x]\n---\n# B\n")
        mcp = build_server(VaultService(vault_dir), tmp_path / "manifest.json")

        text = call_tool(mcp, "note_links", {"path": "A.md"})

        assert "capped" not in text
        assert "B.md" in text


class TestReindexDebounce:
    @pytest.fixture
    def server_and_index(self, vault_dir, tmp_path):
        write_note(vault_dir, "Note.md", "# Note\n\nBody.\n")
        vault = VaultService(vault_dir)
        index = IndexService(vault, ManifestStore(tmp_path / "manifest.json"))
        return create_mcp_server(vault, index, SearchService(index, vault)), index

    def test_a_reindex_during_a_rebuild_reports_instead_of_queueing(
        self, server_and_index
    ):
        mcp, index = server_and_index
        # Stand in for a rebuild in flight. Racing two real ones would test the
        # scheduler; what matters here is the decision the tool makes.
        index._begin_progress()
        try:
            result = call_tool(mcp, "reindex_vault", {})
        finally:
            index._end_progress()

        assert "already running" in result

    def test_a_reindex_runs_normally_when_none_is_in_flight(self, server_and_index):
        mcp, _index = server_and_index

        result = call_tool(mcp, "reindex_vault", {})

        assert "already running" not in result
        assert '"files": 1' in result
