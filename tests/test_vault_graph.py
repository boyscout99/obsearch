"""Tests for the in-memory vault graph (wikilinks, tags, backlinks)."""

from pathlib import Path

from obsearch.core.graph import VaultGraph
from obsearch.core.vault import VaultService


def write_note(vault_dir: Path, name: str, body: str) -> None:
    path = vault_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def build_graph(vault_dir: Path) -> VaultGraph:
    graph = VaultGraph()
    graph.build(VaultService(vault_dir).scan_documents())
    return graph


def test_wikilinks_resolve_to_outlinks_and_backlinks(tmp_path: Path):
    write_note(tmp_path, "Roadmap.md", "# Roadmap\n\nSee [[Milestones]].\n")
    write_note(tmp_path, "Projects/Milestones.md", "# Milestones\n\nRainy day fund.\n")
    graph = build_graph(tmp_path)

    links = graph.get_note_links("Roadmap.md")
    assert links is not None
    assert links.outlinks == ["Projects/Milestones.md"]

    target = graph.get_note_links("Projects/Milestones.md")
    assert target is not None
    assert target.backlinks == ["Roadmap.md"]


def test_unresolved_wikilink_is_ignored(tmp_path: Path):
    write_note(tmp_path, "Solo.md", "# Solo\n\nLinks to [[Nowhere]].\n")
    graph = build_graph(tmp_path)

    links = graph.get_note_links("Solo.md")
    assert links is not None
    assert links.outlinks == []
    assert links.connected == []


def test_shared_tags_connect_notes(tmp_path: Path):
    write_note(tmp_path, "A.md", "---\ntags: [project]\n---\n# A\n")
    write_note(tmp_path, "B.md", "# B\n\nInline #project tag here.\n")
    write_note(tmp_path, "C.md", "# C\n\nUnrelated.\n")
    graph = build_graph(tmp_path)

    assert graph.are_connected("A.md", "B.md")
    assert not graph.are_connected("A.md", "C.md")
    assert graph.connected_paths("A.md") == ["B.md"]


def test_link_connections_rank_above_tag_connections(tmp_path: Path):
    write_note(tmp_path, "Hub.md", "---\ntags: [shared]\n---\n# Hub\n\n[[Linked]]\n")
    write_note(tmp_path, "Linked.md", "# Linked\n")
    write_note(tmp_path, "Tagged.md", "---\ntags: [shared]\n---\n# Tagged\n")
    graph = build_graph(tmp_path)

    # Link edges score 2, a single shared tag scores 1.
    assert graph.connected_paths("Hub.md") == ["Linked.md", "Tagged.md"]


def test_html_markup_is_not_parsed_as_tags(tmp_path: Path):
    write_note(
        tmp_path,
        "Marked.md",
        '# Marked\n\n<mark style="background: #ADCCFFA6;">highlight</mark>\n',
    )
    graph = build_graph(tmp_path)

    links = graph.get_note_links("Marked.md")
    assert links is not None
    assert links.tags == []


def test_backlink_counts(tmp_path: Path):
    write_note(tmp_path, "Hub.md", "# Hub\n")
    write_note(tmp_path, "A.md", "# A\n\n[[Hub]]\n")
    write_note(tmp_path, "B.md", "# B\n\n[[Hub]]\n")
    graph = build_graph(tmp_path)

    assert graph.get_backlink_count("Hub.md") == 2
    assert graph.get_backlink_count("A.md") == 0
    assert graph.get_max_backlink_count() == 2


def test_unknown_path_returns_none_and_empty(tmp_path: Path):
    write_note(tmp_path, "A.md", "# A\n")
    graph = build_graph(tmp_path)

    assert graph.get_note_links("Missing.md") is None
    assert graph.connected_paths("Missing.md") == []
    assert not graph.are_connected("A.md", "Missing.md")


def test_empty_graph_is_not_ready():
    graph = VaultGraph()
    assert not graph.is_ready
    assert graph.get_max_backlink_count() == 1
