"""Security regression tests for the vault boundary and resource limits.

These cover the guarantees the README makes about a ``public`` profile — no
private note reaches the index, and nothing outside the vault root is ever
read — at the layer where they are actually enforced: ``scan_documents``.
``load_document`` is the serve-time recheck and has its own coverage in
``test_vault.py``; the scan is what fills the BM25 index, the vector store
and the graph, so a leak there is a leak at rest.
"""

from pathlib import Path

import pytest

from obsearch.core.vault import VaultService
from obsearch.privacy import PrivacyEngine, PrivacyRules

from conftest import build_server, call_tool

RULES = PrivacyRules(folders=["journal"], tags=["private"])


@pytest.fixture
def vault_dir(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    (vault / "journal").mkdir(parents=True)
    (vault / "journal" / "Diary.md").write_text("# Diary\n\nSecret.\n", encoding="utf-8")
    (vault / "Notes").mkdir()
    (vault / "Notes" / "Real.md").write_text("# Real\n\nPublic prose.\n", encoding="utf-8")
    (tmp_path / "outside.md").write_text("# Outside\n\nNot ours.\n", encoding="utf-8")
    return vault


def public_service(vault_dir: Path, **kwargs) -> VaultService:
    return VaultService(
        vault_dir, policy=PrivacyEngine(RULES, profile="public"), **kwargs
    )


class TestSymlinkContainment:
    """A symlink must be judged by where it points, not by what it is named."""

    def test_symlink_out_of_the_vault_is_not_scanned(self, vault_dir, tmp_path):
        (vault_dir / "Shortcut.md").symlink_to(tmp_path / "outside.md")

        paths = [doc.relative_path for doc in public_service(vault_dir).scan_documents()]

        assert paths == ["Notes/Real.md"]

    def test_symlink_cannot_launder_a_private_note_into_the_index(self, vault_dir):
        # The link's own path dodges the `journal` folder rule; its target
        # does not. Judging by the target is the whole point.
        (vault_dir / "Innocuous.md").symlink_to(vault_dir / "journal" / "Diary.md")

        docs = public_service(vault_dir).scan_documents()

        assert [doc.relative_path for doc in docs] == ["Notes/Real.md"]
        assert all("Secret" not in doc.content for doc in docs)

    def test_symlink_to_a_public_note_yields_one_document_at_its_real_path(
        self, vault_dir
    ):
        # A legitimate alias must not double the note in the index, and the
        # document it produces is named by the real file.
        (vault_dir / "Alias.md").symlink_to(vault_dir / "Notes" / "Real.md")

        paths = [doc.relative_path for doc in public_service(vault_dir).scan_documents()]

        assert paths == ["Notes/Real.md"]

    def test_dangling_symlink_is_skipped(self, vault_dir):
        (vault_dir / "Broken.md").symlink_to(vault_dir / "Gone.md")

        paths = [doc.relative_path for doc in public_service(vault_dir).scan_documents()]

        assert paths == ["Notes/Real.md"]

    def test_symlinked_note_reads_back_at_its_canonical_path(self, vault_dir):
        (vault_dir / "Alias.md").symlink_to(vault_dir / "Notes" / "Real.md")

        doc = public_service(vault_dir).load_document("Alias.md")

        assert doc is not None
        assert doc.relative_path == "Notes/Real.md"


def case_sensitive_filesystem(directory: Path) -> bool:
    """Probe whether *directory*'s filesystem distinguishes casing."""

    probe = directory / "CaseProbe.tmp"
    probe.write_text("", encoding="utf-8")
    try:
        return not (directory / "caseprobe.tmp").exists()
    finally:
        probe.unlink()


class TestCaseCanonicalisation:
    """`read_note` must return the note that was asked for, or nothing."""

    def test_exact_casing_wins_over_a_case_variant(self, vault_dir):
        # Only meaningful where both names can coexist — macOS and Windows
        # cannot create the pair at all.
        if not case_sensitive_filesystem(vault_dir):
            pytest.skip("case-insensitive filesystem: the two notes cannot coexist")
        (vault_dir / "notes").mkdir()
        (vault_dir / "notes" / "Real.md").write_text(
            "# Lowercase\n\nOther note.\n", encoding="utf-8"
        )
        service = public_service(vault_dir)

        # Repeated, because the bug this covers was a first-`os.scandir`-match
        # race: the old code could return either note, run to run.
        for _ in range(5):
            doc = service.load_document("Notes/Real.md")
            assert doc is not None
            assert doc.relative_path == "Notes/Real.md"
            assert "Public prose" in doc.content

    def test_an_ambiguous_case_variant_is_not_found(self, vault_dir):
        if not case_sensitive_filesystem(vault_dir):
            pytest.skip("case-insensitive filesystem: the two notes cannot coexist")
        (vault_dir / "notes").mkdir()
        (vault_dir / "notes" / "Real.md").write_text("# Lower\n", encoding="utf-8")

        # `NOTES` matches both directories and is neither. Guessing would mean
        # serving a note the caller did not name.
        assert public_service(vault_dir).load_document("NOTES/Real.md") is None


class TestResourceLimits:
    def test_oversized_note_is_truncated_not_dropped(self, vault_dir):
        (vault_dir / "Huge.md").write_text("# Huge\n" + "x" * 5000, encoding="utf-8")

        service = public_service(vault_dir, max_note_bytes=1000)
        doc = service.load_document("Huge.md")

        assert doc is not None
        assert len(doc.raw_content) < 5000
        assert "truncated" in doc.raw_content

    def test_note_at_the_limit_is_read_whole(self, vault_dir):
        body = "# Small\n\nbody\n"
        (vault_dir / "Small.md").write_text(body, encoding="utf-8")

        doc = public_service(vault_dir, max_note_bytes=len(body)).load_document(
            "Small.md"
        )

        assert doc is not None
        assert doc.raw_content == body

    def test_list_notes_caps_its_reply(self, vault_dir, tmp_path, monkeypatch):
        import obsearch.server.mcp as mcp_module

        monkeypatch.setattr(mcp_module, "MAX_LISTED_NOTES", 2)
        for n in range(5):
            (vault_dir / f"Note{n}.md").write_text(f"# Note {n}\n", encoding="utf-8")
        mcp = build_server(
            public_service(vault_dir), tmp_path / "index" / "manifest.json"
        )

        text = call_tool(mcp, "list_notes", {})

        # `2+` rather than the true total: the cap now stops the *scan*, so
        # the count of what lies beyond it is deliberately not paid for. The
        # caller still learns the reply was capped.
        header, *listed = text.splitlines()
        assert header.startswith("2+ notes (showing first 2")
        assert listed == ["Note0.md — Note 0", "Note1.md — Note 1"]

    def test_list_notes_stops_scanning_at_the_cap(self, vault_dir, tmp_path, monkeypatch):
        import obsearch.server.mcp as mcp_module

        monkeypatch.setattr(mcp_module, "MAX_LISTED_NOTES", 2)
        for n in range(20):
            (vault_dir / f"Note{n:02d}.md").write_text(f"# Note {n}\n", encoding="utf-8")
        service = public_service(vault_dir)
        read = []
        original = service._load_path

        def counting_load(path, relative):
            read.append(relative.as_posix())
            return original(path, relative)

        service._load_path = counting_load  # type: ignore[method-assign]
        mcp = build_server(service, tmp_path / "index" / "manifest.json")

        call_tool(mcp, "list_notes", {})

        # The cap bounds the work, not just the reply: one note past the cap
        # is read to learn there is a "more", and nothing beyond that. The old
        # behaviour read and parsed all 22.
        assert len(read) == 3
