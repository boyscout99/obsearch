"""Tests for incremental semantic indexing and the vector privacy boundary."""

from pathlib import Path

from obsearch.core.vault import VaultService
from obsearch.index.manifest import ManifestStore
from obsearch.index.service import IndexService
from obsearch.index.vectors import VectorIndex
from obsearch.privacy import PrivacyEngine, PrivacyRules

from fake_embeddings import FakeBackend


def write_note(vault_dir: Path, name: str, body: str) -> None:
    path = vault_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def make_semantic_index(
    tmp_path: Path, policy=None, backend: FakeBackend | None = None
) -> tuple[IndexService, VectorIndex, FakeBackend]:
    backend = backend or FakeBackend()
    vectors = VectorIndex(tmp_path / "chroma", collection_name="vault_public")
    index = IndexService(
        VaultService(tmp_path / "vault", policy=policy),
        ManifestStore(tmp_path / "manifest.json"),
        vectors=vectors,
        embedder=backend,
    )
    return index, vectors, backend


def test_first_reindex_embeds_everything(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso extraction\n")

    index, vectors, backend = make_semantic_index(tmp_path)
    report = index.reindex()

    assert report["semantic"] is True
    assert report["embedded_files"] == 2
    assert vectors.count() == 2
    # The recorded identity carries the chunk budget as well as the model.
    assert index.status()["embed_model"] == "fake:v1@6000"
    assert index.status()["semantic_ready"] is True


def test_incremental_reindex_embeds_only_changed_notes(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso extraction\n")

    index, vectors, backend = make_semantic_index(tmp_path)
    index.reindex()
    backend.calls.clear()

    # No changes → nothing re-embedded.
    report = index.reindex()
    assert report["embedded_files"] == 0
    assert backend.calls == []

    # Edit one note → only that note re-embedded.
    write_note(vault, "Ocean.md", "# Ocean\n\nnew tide observations\n")
    report = index.reindex()
    assert report["embedded_files"] == 1
    assert len(backend.embedded_texts) == 1
    assert "tide" in backend.embedded_texts[0]
    assert vectors.count() == 2


def test_deleted_note_vectors_are_removed(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso\n")

    index, vectors, _ = make_semantic_index(tmp_path)
    index.reindex()

    (vault / "Ocean.md").unlink()
    index.reindex()
    assert vectors.source_paths() == ["Coffee.md"]


def test_public_profile_vector_store_never_holds_private_chunks(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "journal/Secret.md", "# Secret\n\nprivate ocean thoughts\n")
    write_note(vault, "Public.md", "# Public\n\nespresso notes\n")

    policy = PrivacyEngine(PrivacyRules(folders=["journal"]), profile="public")
    index, vectors, _ = make_semantic_index(tmp_path, policy=policy)
    index.reindex()

    # Plan §5: no private vector may ever exist in the public store.
    assert vectors.source_paths() == ["Public.md"]


def test_note_becoming_private_loses_its_vectors_on_reindex(tmp_path: Path):
    """Plan §7.9 transition: reindex removes vectors of newly-private notes."""

    vault = tmp_path / "vault"
    write_note(vault, "Diary.md", "# Diary\n\nocean feelings\n")
    write_note(vault, "Public.md", "# Public\n\nespresso notes\n")

    policy = PrivacyEngine(PrivacyRules(), profile="public")
    index, vectors, _ = make_semantic_index(tmp_path, policy=policy)
    index.reindex()
    assert "Diary.md" in vectors.source_paths()

    write_note(vault, "Diary.md", "---\nprivate: true\n---\n# Diary\n\nocean feelings\n")
    index.reindex()
    assert vectors.source_paths() == ["Public.md"]


def test_model_change_triggers_full_reembed(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso\n")

    index, _, _ = make_semantic_index(tmp_path)
    index.reindex()

    # Same vault, new model id → everything re-embedded from scratch.
    new_backend = FakeBackend(model_id="fake:v2")
    index2, vectors2, _ = make_semantic_index(tmp_path, backend=new_backend)
    report = index2.reindex()
    assert report["embedded_files"] == 2
    assert len(new_backend.embedded_texts) == 2
    assert index2.status()["embed_model"] == "fake:v2@6000"
    assert vectors2.count() == 2


def test_unavailable_embedder_degrades_to_keyword_only(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso extraction\n")
    write_note(vault, "Tea.md", "# Tea\n\noolong steeping\n")
    write_note(vault, "Bread.md", "# Bread\n\nsourdough starter\n")
    write_note(vault, "Bikes.md", "# Bikes\n\nchain maintenance\n")

    backend = FakeBackend(available=False)
    index, vectors, _ = make_semantic_index(tmp_path, backend=backend)
    report = index.reindex()

    assert report["semantic"] is False
    assert report["embedded_files"] == 0
    assert vectors.count() == 0
    assert index.status()["semantic_ready"] is False
    # Keyword search still works.
    hits = index.search_chunks("espresso", n=5)
    assert hits and hits[0][0].source_path == "Coffee.md"
    # Dense search degrades silently.
    assert index.search_dense("sea", n=5) == []


def test_report_warns_when_the_backend_is_unavailable(tmp_path: Path):
    """A run that wrote no vectors must not read as a plain success.

    This is the defect that hid an empty vector store for weeks: the report
    carried real file and chunk counts and nothing else.
    """

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")

    index, _vectors, _ = make_semantic_index(tmp_path, backend=FakeBackend(available=False))
    report = index.reindex()

    assert report["semantic"] is False
    assert "unavailable" in report["warning"]


def test_successful_report_carries_no_warning(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")

    index, _vectors, _ = make_semantic_index(tmp_path)

    assert "warning" not in index.reindex()


def test_status_reports_an_empty_embedding_backlog(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso\n")

    index, _vectors, _ = make_semantic_index(tmp_path)
    index.reindex()

    status = index.status()
    assert status["embeddable_count"] == 2
    assert status["missing_count"] == 0


def test_status_backlog_counts_notes_with_no_vectors(tmp_path: Path):
    """One call, on any profile, that says the vector store is empty."""

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso\n")

    index, _vectors, _ = make_semantic_index(tmp_path, backend=FakeBackend(available=False))
    index.reindex()

    status = index.status()
    assert status["embeddable_count"] == 2
    assert status["missing_count"] == 2


def test_backlog_and_embed_queue_ignore_notes_that_chunk_to_nothing(tmp_path: Path):
    """An empty note can never enter the store, so it must not be counted.

    Counting it parks the backlog at a small non-zero number for good, and
    re-queues it for embedding on every single run.
    """

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")
    write_note(vault, "Empty.md", "")

    index, _vectors, backend = make_semantic_index(tmp_path)
    index.reindex()

    assert index.status()["embeddable_count"] == 1
    assert index.status()["missing_count"] == 0

    # Nothing changed: a second run must embed nothing at all.
    backend.calls.clear()
    assert index.reindex()["embedded_files"] == 0
    assert backend.calls == []


def test_embedder_recovery_backfills_missing_vectors(tmp_path: Path):
    """A run without embeddings leaves gaps; the next available run fills them."""

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves\n")

    backend = FakeBackend(available=False)
    index, vectors, _ = make_semantic_index(tmp_path, backend=backend)
    index.reindex()
    assert vectors.count() == 0

    backend.available = True
    report = index.reindex()
    # The note is unchanged since the manifest, but its vectors are missing —
    # drift repair must embed it anyway.
    assert report["embedded_files"] == 1
    assert vectors.count() == 1


def test_chunks_respect_the_backend_input_window(tmp_path: Path):
    """No chunk may exceed the embedder's window.

    Embedders truncate silently past their input window, so an oversized
    chunk would be indexed by its opening text alone — the rest of the note
    becomes unreachable by semantic search with no error anywhere.
    """

    vault = tmp_path / "vault"
    # ~12k characters of prose across several sections: far past a 512-token
    # window, comfortably inside the old 6000-token default.
    body = "\n\n".join(
        f"## Section {i}\n\n" + ("lorem ipsum dolor sit amet " * 40) for i in range(12)
    )
    write_note(vault, "Long.md", f"# Long note\n\n{body}\n")

    backend = FakeBackend(max_input_tokens=512)
    index, _, _ = make_semantic_index(tmp_path, backend=backend)
    index.reindex()

    assert len(backend.embedded_texts) > 1, "long note should have been split"
    # 512 tokens at the chunker's conservative 3 chars/token estimate.
    assert max(len(text) for text in backend.embedded_texts) <= 512 * 3


def test_chunk_budget_change_triggers_full_reembed(tmp_path: Path):
    """A different window invalidates stored vectors, like a model swap."""

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")

    index, _, _ = make_semantic_index(tmp_path, backend=FakeBackend(max_input_tokens=6000))
    index.reindex()

    # Same model id, smaller window → the stored chunks are the wrong shape.
    narrow = FakeBackend(max_input_tokens=512)
    index2, vectors2, _ = make_semantic_index(tmp_path, backend=narrow)
    report = index2.reindex()

    assert report["embedded_files"] == 1
    assert len(narrow.embedded_texts) == 1
    assert index2.status()["embed_model"] == "fake:v1@512"
    assert vectors2.count() == 1


def test_query_embedding_goes_through_the_backend_query_path(tmp_path: Path):
    """Index time embeds passages; search time must embed a *query*."""

    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")

    class InstructBackend(FakeBackend):
        def query_text(self, text):
            return f"Instruct: find it\nQuery: {text}"

    backend = InstructBackend()
    index, _vectors, _ = make_semantic_index(tmp_path, backend=backend)
    index.reindex()
    # Everything embedded so far was passage text, raw.
    assert all(not t.startswith("Instruct:") for t in backend.embedded_texts)
    backend.calls.clear()

    index.search_dense("sea", n=5)
    assert backend.embedded_texts == ["Instruct: find it\nQuery: sea"]


def test_reindex_reports_embedding_progress(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso extraction\n")
    index, _vectors, _backend = make_semantic_index(tmp_path)

    ticks: list[tuple[int, int]] = []
    index.reindex(progress=lambda done, total: ticks.append((done, total)))

    # An initial 0/N frame so the bar appears before the first slow call,
    # then one tick per note.
    assert ticks == [(0, 2), (1, 2), (2, 2)]


def test_progress_ticks_even_when_a_note_fails_to_embed(tmp_path: Path):
    vault = tmp_path / "vault"
    write_note(vault, "Ocean.md", "# Ocean\n\nwaves and marine life\n")
    write_note(vault, "Coffee.md", "# Coffee\n\nespresso extraction\n")

    class ExplodingBackend(FakeBackend):
        def embed_texts(self, texts):
            raise RuntimeError("backend down")

    index, _vectors, _backend = make_semantic_index(tmp_path, backend=ExplodingBackend())

    ticks: list[tuple[int, int]] = []
    index.reindex(progress=lambda done, total: ticks.append((done, total)))

    # A stalled bar is worse than a failed one: skipped notes still tick.
    assert ticks[-1] == (2, 2)
