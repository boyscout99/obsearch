"""Tests for the embedded ChromaDB vector store wrapper."""

from pathlib import Path

from obsearch.core.models import ChunkRecord
from obsearch.index.vectors import VectorIndex

from fake_embeddings import FakeBackend


def make_chunk(chunk_id: str, path: str, content: str) -> ChunkRecord:
    return ChunkRecord(
        chunk_id=chunk_id,
        source_path=path,
        title=Path(path).stem,
        content=content,
        chunk_index=0,
        content_hash=f"hash-{chunk_id}",
        metadata={"source_path": path, "title": Path(path).stem, "chunk_index": 0},
    )


def test_upsert_query_delete_roundtrip(tmp_path: Path):
    index = VectorIndex(tmp_path / "chroma", collection_name="vault_public")
    backend = FakeBackend()
    chunks = [
        make_chunk("c1", "Ocean.md", "waves and marine life"),
        make_chunk("c2", "Coffee.md", "espresso extraction notes"),
    ]
    index.upsert(chunks, backend.embed_texts([c.content for c in chunks]))
    assert index.count() == 2
    assert index.source_paths() == ["Coffee.md", "Ocean.md"]

    # A synonym query lands on the ocean chunk despite zero keyword overlap.
    hits = index.query(backend.embed_texts(["the sea"])[0], n=2)
    assert hits[0].source_path == "Ocean.md"
    assert hits[0].content == "waves and marine life"
    assert hits[0].distance < hits[1].distance

    index.delete_paths(["Ocean.md"])
    assert index.source_paths() == ["Coffee.md"]


def test_reset_drops_all_vectors(tmp_path: Path):
    index = VectorIndex(tmp_path / "chroma", collection_name="vault_full")
    backend = FakeBackend()
    chunk = make_chunk("c1", "A.md", "espresso")
    index.upsert([chunk], backend.embed_texts([chunk.content]))
    assert index.count() == 1

    index.reset()
    assert index.count() == 0
    # The store remains usable after a reset.
    index.upsert([chunk], backend.embed_texts([chunk.content]))
    assert index.count() == 1


def test_persistence_across_instances(tmp_path: Path):
    backend = FakeBackend()
    chunk = make_chunk("c1", "A.md", "ocean tide")
    VectorIndex(tmp_path / "chroma", "vault_public").upsert(
        [chunk], backend.embed_texts([chunk.content])
    )

    reopened = VectorIndex(tmp_path / "chroma", "vault_public")
    assert reopened.count() == 1
    hits = reopened.query(backend.embed_texts(["sea"])[0], n=1)
    assert hits[0].source_path == "A.md"


def test_empty_store_query_returns_nothing(tmp_path: Path):
    index = VectorIndex(tmp_path / "chroma", "vault_public")
    assert index.query([0.0, 0.0, 0.0, 0.0, 0.1], n=5) == []
    assert index.count() == 0
