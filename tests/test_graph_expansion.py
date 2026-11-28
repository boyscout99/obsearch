"""Tests for graph-aware expansion inside the search pipeline."""

from pathlib import Path

from obsearch.core.vault import VaultService
from obsearch.index.manifest import ManifestStore
from obsearch.index.service import IndexService
from obsearch.privacy import PrivacyEngine, PrivacyRules
from obsearch.retrieval.search import SearchService

from fake_embeddings import FakeBackend


def write_note(vault_dir: Path, name: str, body: str) -> None:
    path = vault_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_search(tmp_path: Path, policy=None):
    # Keyword-only wiring: dense retrieval would sweep every note into the
    # candidate pool of a four-note vault, leaving graph expansion nothing
    # to add — BM25-only keeps neighbours out of the core pool.
    vault = VaultService(tmp_path / "vault", policy=policy)
    index = IndexService(vault, ManifestStore(tmp_path / "manifest.json"))
    return SearchService(index, vault), index


def seed_vault(vault: Path) -> None:
    write_note(vault, "Coffee.md", "# Coffee\n\nDialing in espresso extraction. See [[Milk]].\n")
    write_note(vault, "Milk.md", "# Milk\n\nSteaming and frothing technique.\n")
    write_note(vault, "Bread.md", "# Bread\n\nSourdough starter schedule.\n")


def test_connected_note_joins_results_via_graph(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    search, _ = make_search(tmp_path)

    # "espresso" appears only in Coffee.md; Milk.md joins through the wikilink.
    results = search.search("espresso", top_k=5)
    by_path = {r.source_path: r for r in results}
    assert "Coffee.md" in by_path
    assert "Milk.md" in by_path
    assert by_path["Milk.md"].retrieval_source == "graph"
    assert by_path["Milk.md"].graph_connector == "Coffee.md"
    # The direct hit must outrank the expansion.
    assert results[0].source_path == "Coffee.md"


def test_unconnected_notes_are_not_dragged_in(tmp_path: Path):
    seed_vault(tmp_path / "vault")
    search, _ = make_search(tmp_path)

    results = search.search("espresso", top_k=5)
    assert all(r.source_path != "Bread.md" for r in results)


def test_folder_filter_blocks_out_of_scope_neighbours(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "work/Coffee.md", "# Coffee\n\nespresso extraction, see [[Milk]]\n")
    write_note(vault, "home/Milk.md", "# Milk\n\nfrothing technique\n")
    # Filler keeps the corpus above two documents, where BM25's idf for a
    # term present in exactly half the corpus degenerates to zero.
    write_note(vault, "work/Bread.md", "# Bread\n\nsourdough schedule\n")
    search, _ = make_search(tmp_path)

    # Without the perimeter check, expansion would reintroduce home/Milk.md.
    results = search.search("espresso", top_k=5, folder="work")
    assert results
    assert all(r.source_path.startswith("work/") for r in results)


def test_newly_private_neighbour_is_not_expanded(tmp_path: Path):
    """Plan §7.9: expansion honours the note's *current* privacy state."""

    vault = tmp_path / "vault"
    seed_vault(vault)
    policy = PrivacyEngine(PrivacyRules(), profile="public")
    search, index = make_search(tmp_path, policy=policy)
    index.reindex()

    # Milk becomes private on disk with NO reindex: still in the graph and
    # the BM25 build, but serve-time revalidation must keep it out.
    write_note(
        vault, "Milk.md",
        "---\nprivate: true\n---\n# Milk\n\nSteaming and frothing technique.\n",
    )
    results = search.search("espresso", top_k=5)
    assert results
    assert all(r.source_path != "Milk.md" for r in results)
