"""Unit tests for the Markdown chunker."""

from datetime import UTC, datetime

from obsearch.core.chunking import MarkdownChunker
from obsearch.core.models import VaultDocument


def make_document(content: str, path: str = "Notes/Test.md") -> VaultDocument:
    return VaultDocument(
        relative_path=path,
        absolute_path=f"/vault/{path}",
        title="Test",
        content=content,
        raw_content=content,
        content_hash="abc123",
        modified_at=datetime(2026, 7, 1, tzinfo=UTC),
        frontmatter={"tags": ["topic"], "author": "me"},
        wikilinks=["Other"],
    )


def test_small_document_is_a_single_chunk():
    chunks = MarkdownChunker().chunk_document(make_document("# Heading\n\nShort body."))

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_index == 0
    assert chunk.content == "# Heading\n\nShort body."
    assert chunk.metadata["total_chunks"] == 1
    assert chunk.metadata["chunk_heading"] == "Heading"
    assert chunk.metadata["folder_path"] == "Notes"
    assert chunk.metadata["depth"] == 1
    assert chunk.metadata["tags"] == "topic"
    assert chunk.metadata["fm_author"] == "me"


def test_empty_document_yields_no_chunks():
    assert MarkdownChunker().chunk_document(make_document("")) == []


def test_large_document_splits_on_headings():
    section_a = "# Alpha\n\n" + ("alpha words " * 50)
    section_b = "## Beta\n\n" + ("beta words " * 50)
    doc = make_document(f"{section_a}\n\n{section_b}")
    # Budget small enough that the two sections cannot share a chunk, but
    # large enough that neither is split on its own (~610 chars each).
    chunks = MarkdownChunker(max_chunk_tokens=300).chunk_document(doc)

    assert len(chunks) == 2
    assert chunks[0].metadata["chunk_heading"] == "Alpha"
    assert chunks[1].metadata["chunk_heading"] == "Beta"
    assert all(c.metadata["total_chunks"] == 2 for c in chunks)


def test_chunk_ids_are_stable_and_unique():
    doc = make_document("# Heading\n\nShort body.")
    first = MarkdownChunker().chunk_document(doc)
    second = MarkdownChunker().chunk_document(doc)

    assert first[0].chunk_id == second[0].chunk_id

    changed = MarkdownChunker().chunk_document(
        VaultDocument(
            relative_path=doc.relative_path,
            absolute_path=doc.absolute_path,
            title=doc.title,
            content=doc.content,
            raw_content=doc.raw_content,
            content_hash="different",
            modified_at=doc.modified_at,
        )
    )
    assert changed[0].chunk_id != first[0].chunk_id
