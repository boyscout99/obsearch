"""Tests for the embedding cache and backend availability rules."""

import sys
from pathlib import Path

from obsearch.index.embeddings import (
    QWEN3_QUERY_INSTRUCTION,
    CachedEmbedder,
    FastEmbedBackend,
    OllamaBackend,
)

from fake_embeddings import FakeBackend


def test_cached_embedder_serves_repeats_without_backend_call(tmp_path: Path):
    backend = FakeBackend()
    embedder = CachedEmbedder(backend, db_path=tmp_path / "cache.sqlite3")

    first = embedder.embed_texts(["the sea", "espresso shots"])
    assert len(backend.calls) == 1

    second = embedder.embed_texts(["the sea", "espresso shots"])
    assert second == first
    assert len(backend.calls) == 1  # served entirely from the LRU


def test_disk_cache_survives_process_restart(tmp_path: Path):
    db = tmp_path / "cache.sqlite3"
    CachedEmbedder(FakeBackend(), db_path=db).embed_texts(["ocean waves"])

    # Fresh embedder (new LRU) over the same DB: backend never called.
    backend = FakeBackend()
    vectors = CachedEmbedder(backend, db_path=db).embed_texts(["ocean waves"])
    assert backend.calls == []
    assert vectors == FakeBackend().embed_texts(["ocean waves"])


def test_cache_is_keyed_by_model_id(tmp_path: Path):
    db = tmp_path / "cache.sqlite3"
    CachedEmbedder(FakeBackend(model_id="fake:v1"), db_path=db).embed_texts(["sea"])

    other = FakeBackend(model_id="fake:v2")
    CachedEmbedder(other, db_path=db).embed_texts(["sea"])
    assert len(other.calls) == 1  # different model → cache miss


def test_partial_cache_hit_only_embeds_misses(tmp_path: Path):
    db = tmp_path / "cache.sqlite3"
    CachedEmbedder(FakeBackend(), db_path=db).embed_texts(["sea"])

    backend = FakeBackend()
    embedder = CachedEmbedder(backend, db_path=db)
    vectors = embedder.embed_texts(["sea", "espresso"])
    assert backend.embedded_texts == ["espresso"]
    assert len(vectors) == 2


def test_instruct_model_wraps_queries_only(tmp_path: Path):
    """qwen3-embedding is asymmetric: the instruction belongs on the query."""

    backend = OllamaBackend("http://localhost:11434", "qwen3-embedding:4b")

    query = "why can't I concentrate again after an interruption"
    wrapped = backend.query_text(query)
    assert wrapped == f"Instruct: {QWEN3_QUERY_INSTRUCTION}\nQuery: {query}"
    # Passages keep going in raw. Prefixing both sides would put queries and
    # documents back into the same region and undo the separation entirely.


def test_symmetric_models_are_left_alone(tmp_path: Path):
    """A prefix on a symmetric encoder is noise, so it must not be added."""

    assert OllamaBackend("http://localhost:11434", "nomic-embed-text").query_text("sea") == "sea"
    fastembed = FastEmbedBackend("BAAI/bge-small-en-v1.5", cache_dir=tmp_path)
    assert fastembed.query_text("sea") == "sea"


class InstructBackend(FakeBackend):
    """Stands in for an asymmetric model without needing one on disk."""

    def query_text(self, text):
        return f"Instruct: task\nQuery: {text}"


def test_cached_embedder_delegates_the_query_transform(tmp_path: Path):
    backend = InstructBackend()
    embedder = CachedEmbedder(backend, db_path=tmp_path / "cache.sqlite3")

    embedder.embed_texts([embedder.query_text("sea")])
    assert backend.embedded_texts == ["Instruct: task\nQuery: sea"]

    # A passage of the same words is a different cache key, not a hit: the
    # wrapped form is what gets hashed, so the two can never collide.
    embedder.embed_texts(["sea"])
    assert backend.embedded_texts == ["Instruct: task\nQuery: sea", "sea"]


def test_fastembed_unavailable_until_marker_exists(tmp_path: Path):
    backend = FastEmbedBackend("some/model", cache_dir=tmp_path, allow_download=False)
    assert backend.is_available() is False

    # The server path must fail loudly rather than download (plan §7.10).
    try:
        backend.embed_texts(["text"])
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "obsearch index" in str(exc)

    # The marker the CLI index run writes flips availability without any
    # network or fastembed import.
    (tmp_path / ".ready--some-model").touch()
    assert backend.is_available() is True


def test_fastembed_allow_download_is_available_upfront(tmp_path: Path):
    backend = FastEmbedBackend("some/model", cache_dir=tmp_path, allow_download=True)
    assert backend.is_available() is True


class TestReadyMarkerIsAHintNotAGate:
    """The marker is forgeable by anything that can write to the cache dir.

    Its old job — deciding whether a `serve` process may go to the network —
    now belongs to fastembed's `local_files_only`, which removes the download
    path entirely. What is left is a status hint, and a hint that names files
    can at least check they are there.
    """

    def test_a_marker_naming_missing_files_reports_unavailable(self, tmp_path: Path):
        (tmp_path / ".ready--some-model").write_text(
            '{"model": "some/model", "files": {"model.onnx": 1234}}', encoding="utf-8"
        )
        backend = FastEmbedBackend("some/model", cache_dir=tmp_path)

        assert backend.is_available() is False

    def test_a_marker_naming_a_truncated_file_reports_unavailable(self, tmp_path: Path):
        # An interrupted download leaves a short file behind — the accident
        # this catches far more often than an attacker does.
        (tmp_path / "model.onnx").write_bytes(b"xx")
        (tmp_path / ".ready--some-model").write_text(
            '{"model": "some/model", "files": {"model.onnx": 1234}}', encoding="utf-8"
        )

        assert FastEmbedBackend("some/model", cache_dir=tmp_path).is_available() is False

    def test_a_marker_whose_files_all_check_out_reports_available(self, tmp_path: Path):
        (tmp_path / "model.onnx").write_bytes(b"1234")
        (tmp_path / ".ready--some-model").write_text(
            '{"model": "some/model", "files": {"model.onnx": 4}}', encoding="utf-8"
        )

        assert FastEmbedBackend("some/model", cache_dir=tmp_path).is_available() is True

    def test_a_corrupt_marker_reports_unavailable(self, tmp_path: Path):
        (tmp_path / ".ready--some-model").write_text("{not json", encoding="utf-8")

        assert FastEmbedBackend("some/model", cache_dir=tmp_path).is_available() is False

    def test_a_forged_marker_cannot_cause_a_download(self, tmp_path: Path, monkeypatch):
        # The invariant that actually matters: whatever the marker says, a
        # server-path load is constructed with local_files_only=True, so
        # fastembed has no route to the network to take.
        (tmp_path / ".ready--some-model").touch()
        captured: dict = {}

        class FakeTextEmbedding:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def embed(self, texts):
                return []

        module = type(sys)("fastembed")
        module.TextEmbedding = FakeTextEmbedding
        monkeypatch.setitem(sys.modules, "fastembed", module)

        FastEmbedBackend("some/model", cache_dir=tmp_path).embed_texts(["text"])

        assert captured["local_files_only"] is True

    def test_the_index_command_may_still_download(self, tmp_path: Path, monkeypatch):
        captured: dict = {}

        class FakeTextEmbedding:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def embed(self, texts):
                return []

        module = type(sys)("fastembed")
        module.TextEmbedding = FakeTextEmbedding
        monkeypatch.setitem(sys.modules, "fastembed", module)

        FastEmbedBackend(
            "some/model", cache_dir=tmp_path, allow_download=True
        ).embed_texts(["text"])

        assert captured["local_files_only"] is False
