"""VaultService tests — scanning, single-note loading and path-traversal guard."""

from pathlib import Path

import pytest

from obsearch.core.vault import VaultService


@pytest.fixture
def vault_path(tmp_path: Path) -> Path:
    (tmp_path / "Projects").mkdir()
    (tmp_path / "Projects" / "Roadmap.md").write_text(
        "---\ntags: [projects]\n---\n# Roadmap\n\nMonthly plans with [[Milestones]].\n",
        encoding="utf-8",
    )
    (tmp_path / "Inbox.md").write_text("# Inbox\n", encoding="utf-8")
    (tmp_path / "Templates").mkdir()
    (tmp_path / "Templates" / "Daily.md").write_text("# Daily template\n", encoding="utf-8")
    (tmp_path / ".obsidian").mkdir()
    (tmp_path / ".obsidian" / "hidden.md").write_text("# Hidden\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("not markdown\n", encoding="utf-8")
    # A markdown file outside the vault root, reachable only via traversal.
    (tmp_path.parent / "outside.md").write_text("# Outside\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def vault(vault_path: Path) -> VaultService:
    return VaultService(vault_path, ignore_patterns=["Templates"])


def test_load_document_returns_parsed_note(vault: VaultService):
    doc = vault.load_document("Projects/Roadmap.md")

    assert doc is not None
    assert doc.relative_path == "Projects/Roadmap.md"
    assert doc.title == "Roadmap"
    assert doc.frontmatter == {"tags": ["projects"]}
    assert doc.wikilinks == ["Milestones"]
    assert "Monthly plans" in doc.raw_content


def test_load_document_missing_note_returns_none(vault: VaultService):
    assert vault.load_document("Projects/Nope.md") is None


@pytest.mark.parametrize(
    "path",
    [
        "../outside.md",
        "Projects/../../outside.md",
        "Projects/../../../etc/passwd",
        "/etc/passwd",
    ],
)
def test_load_document_rejects_traversal(vault: VaultService, path: str):
    assert vault.load_document(path) is None


def test_load_document_rejects_absolute_path_to_outside_file(
    vault: VaultService, vault_path: Path
):
    assert vault.load_document(str(vault_path.parent / "outside.md")) is None


def test_load_document_rejects_symlink_escape(vault: VaultService, vault_path: Path):
    (vault_path / "link.md").symlink_to(vault_path.parent / "outside.md")

    assert vault.load_document("link.md") is None


def test_load_document_rejects_hidden_ignored_and_non_markdown(vault: VaultService):
    assert vault.load_document(".obsidian/hidden.md") is None
    assert vault.load_document("Templates/Daily.md") is None
    assert vault.load_document("notes.txt") is None
    assert vault.load_document("") is None
    assert vault.load_document("Projects") is None


def test_load_document_allows_dot_segments_that_stay_inside(vault: VaultService):
    doc = vault.load_document("Projects/../Inbox.md")

    assert doc is not None
    assert doc.relative_path == "Inbox.md"


def test_scan_documents_still_skips_hidden_and_ignored(vault: VaultService):
    paths = [doc.relative_path for doc in vault.scan_documents()]

    assert paths == ["Inbox.md", "Projects/Roadmap.md"]


def test_scan_documents_missing_vault_raises():
    with pytest.raises(FileNotFoundError):
        VaultService(Path("/nonexistent/vault")).scan_documents()
