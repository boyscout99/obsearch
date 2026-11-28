"""Tests for the manifest store and the index service."""

from pathlib import Path

import pytest

from obsearch.core.vault import VaultService
from obsearch.index.manifest import ManifestStore
from obsearch.index.service import IndexService
from obsearch.privacy import PrivacyEngine, PrivacyRules


def make_index(vault_dir: Path, manifest_path: Path, policy=None) -> IndexService:
    return IndexService(VaultService(vault_dir, policy=policy), ManifestStore(manifest_path))


def write_note(vault_dir: Path, name: str, body: str) -> None:
    (vault_dir / name).write_text(body, encoding="utf-8")


def test_reindex_reports_and_persists(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    write_note(vault, "A.md", "# A\n\nAlpha content about espresso machines.\n")
    write_note(vault, "B.md", "# B\n\nBeta content.\n")
    manifest_path = tmp_path / "manifest.json"

    index = make_index(vault, manifest_path)
    report = index.reindex()
    assert report == {
        "files": 2, "chunks": 2, "added": 2, "changed": 0, "removed": 0,
        "embedded_files": 0, "semantic": False,
    }
    assert manifest_path.is_file()

    status = index.status()
    assert status["file_count"] == 2
    assert status["chunk_count"] == 2
    assert status["bm25_ready"] is True
    assert status["last_indexed_at"] is not None

    # Edit one note, delete another, add a third → diff shows up in the report.
    write_note(vault, "A.md", "# A\n\nRewritten alpha content.\n")
    (vault / "B.md").unlink()
    write_note(vault, "C.md", "# C\n\nGamma content.\n")

    report = make_index(vault, manifest_path).reindex()
    assert report == {
        "files": 2, "chunks": 2, "added": 1, "changed": 1, "removed": 1,
        "embedded_files": 0, "semantic": False,
    }


def test_status_reads_persisted_manifest_before_build(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    write_note(vault, "A.md", "# A\n\nContent.\n")
    manifest_path = tmp_path / "manifest.json"
    make_index(vault, manifest_path).reindex()

    # Fresh process: manifest status is available, BM25 not yet built.
    fresh = make_index(vault, manifest_path)
    status = fresh.status()
    assert status["file_count"] == 1
    assert status["bm25_ready"] is False


def test_search_chunks_finds_keyword(tmp_path: Path):
    vault = tmp_path / "vault"
    vault.mkdir()
    # BM25 IDF needs the term in a minority of the corpus (N > 2*df) to
    # score > 0, so pad the vault beyond the one matching note.
    write_note(vault, "Coffee.md", "# Coffee\n\nNotes about espresso extraction.\n")
    write_note(vault, "Tea.md", "# Tea\n\nOolong steeping times.\n")
    write_note(vault, "Bread.md", "# Bread\n\nSourdough starter schedule.\n")
    write_note(vault, "Bikes.md", "# Bikes\n\nChain maintenance log.\n")

    index = make_index(vault, tmp_path / "manifest.json")
    hits = index.search_chunks("espresso", n=5)  # ensure_ready builds lazily

    assert hits
    assert hits[0][0].source_path == "Coffee.md"
    assert all(chunk.source_path != "Tea.md" for chunk, _ in hits)


def test_public_profile_never_indexes_private_notes(tmp_path: Path):
    vault = tmp_path / "vault"
    (vault / "journal").mkdir(parents=True)
    write_note(vault, "journal/Secret.md", "# Secret\n\nespresso secrets\n")
    write_note(vault, "Public.md", "# Public\n\nespresso in public\n")
    write_note(vault, "Tea.md", "# Tea\n\nOolong steeping times.\n")
    write_note(vault, "Bread.md", "# Bread\n\nSourdough starter schedule.\n")

    policy = PrivacyEngine(PrivacyRules(folders=["journal"]), profile="public")
    index = make_index(vault, tmp_path / "manifest.json", policy=policy)
    report = index.reindex()

    assert report["files"] == 3
    hits = index.search_chunks("espresso", n=10)
    assert [chunk.source_path for chunk, _ in hits] == ["Public.md"]


def test_corrupt_manifest_starts_empty(tmp_path: Path):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{not json", encoding="utf-8")

    manifest = ManifestStore(manifest_path).load()
    assert manifest.files == {}
    assert manifest.status.file_count == 0


@pytest.mark.parametrize(
    "payload",
    [
        # Valid JSON, wrong shape — a truncated write, a hand edit, or a
        # manifest left behind by a different format version.
        '{"files": {"A.md": {"title": "A"}}}',  # record missing modified_at
        '{"files": {"A.md": {"modified_at": "not-a-date"}}}',
        '{"files": "not-a-mapping"}',
        '{"files": {}, "status": {"file_count": "many"}}',
        "[]",
    ],
)
def test_structurally_broken_manifest_degrades_to_empty(tmp_path: Path, payload: str):
    # The manifest is a rebuildable cache, so damage must trigger a fresh
    # index rather than raise out of every tool call the server serves.
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(payload, encoding="utf-8")

    manifest = ManifestStore(manifest_path).load()

    assert manifest.files == {}
    assert manifest.status.file_count == 0
