"""Embedding backends for semantic search.

Two backends behind one protocol: fastembed (bundled ONNX model, zero-setup
default) and Ollama (local-first upgrade path). ``CachedEmbedder`` wraps
either with an in-process LRU plus an on-disk SQLite cache — the Redis
replacement from the platform (plan §4).

Model downloads are only permitted when ``allow_download=True`` (the
``index`` CLI command). The MCP server never downloads (plan decision
§7.10): if the model is not already cached on disk, the backend reports
itself unavailable and search degrades to keyword-only.
"""

import json
import logging
import re
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Sequence
from hashlib import sha256
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

_LRU_MAX_ENTRIES = 512

# Input windows of the fastembed models we ship a default for. fastembed
# truncates silently at the tokenizer's ``model_max_length`` — anything past
# it is dropped from the vector with no error — so the chunker must be told
# the real limit rather than guessing (see MarkdownChunker).
_FASTEMBED_WINDOWS = {
    "sentence-transformers/all-MiniLM-L6-v2": 512,
    "BAAI/bge-small-en-v1.5": 512,
    "BAAI/bge-base-en-v1.5": 512,
    "nomic-ai/nomic-embed-text-v1.5": 8192,
    "jinaai/jina-embeddings-v2-base-en": 8192,
}

# Assumed window for a fastembed model we have no entry for. 512 is the
# BERT-family default and the safe guess: too low only costs chunk
# granularity, too high silently truncates.
DEFAULT_FASTEMBED_WINDOW = 512

# Instruct-tuned embedding models are trained *asymmetrically*: the query
# side carries a task instruction and the document side carries none.
# Embedding a question as though it were a passage throws away separation
# the model was trained to provide — measurably so here, where the right
# passage and a lexical decoy scored 0.40 against 0.37.
#
# The prefix has to be added by us: Ollama applies no instruct template of
# its own (`ollama show qwen3-embedding:4b --template` returns the generic
# qwen3 *chat* template), so nothing upstream will do it.
QWEN3_QUERY_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)

# Matched on the model name because the asymmetry is a property of how the
# model was trained, not of the backend serving it.
_INSTRUCT_MODEL_MARKERS = ("qwen3-embedding",)


def wants_query_instruction(model: str) -> bool:
    """Return whether *model* expects an instruction on the query side.

    Args:
        model: Backend-specific model name (an Ollama tag, a fastembed ID).
    """

    lowered = model.lower()
    return any(marker in lowered for marker in _INSTRUCT_MODEL_MARKERS)


def instruct_query_prompt(query: str, instruction: str = QWEN3_QUERY_INSTRUCTION) -> str:
    """Return *query* in the instruct format qwen3-embedding was trained on.

    Args:
        query: Raw user query text.
        instruction: Task description the model conditions on.
    """

    return f"Instruct: {instruction}\nQuery: {query}"


class EmbeddingBackend(Protocol):
    """Anything that can turn texts into vectors."""

    @property
    def model_id(self) -> str:
        """Stable identifier stored in the manifest to detect model changes."""
        ...

    @property
    def max_input_tokens(self) -> int:
        """Longest input the model embeds without truncating it."""
        ...

    def is_available(self) -> bool:
        """Return whether embedding can proceed right now, without downloads."""
        ...

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed texts, returning vectors aligned with the input order."""
        ...

    def query_text(self, text: str) -> str:
        """Return what to embed when *text* is a search query, not a passage.

        Symmetric models return it unchanged; instruct-tuned ones wrap it.
        Keeping this separate from ``embed_texts`` means the transform is
        visible to the cache, so a query and a passage with the same words
        never collide on one cache key.
        """
        ...


def _model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name)


class FastEmbedBackend:
    """ONNX embeddings via fastembed — no torch, no GPU, no server.

    The model is loaded lazily on first use. A ready-marker file written
    after the first successful load lets server processes know the model is
    on disk without importing fastembed or touching the network.
    """

    def __init__(self, model: str, cache_dir: Path, allow_download: bool = False) -> None:
        """Initialize the backend.

        Args:
            model: fastembed model name (e.g. ``sentence-transformers/all-MiniLM-L6-v2``).
            cache_dir: Persistent model cache directory (shared across uvx envs).
            allow_download: Permit a first-run model download. Only the
                ``index`` CLI command sets this; the MCP server never does.
        """

        self._model = model
        self._cache_dir = cache_dir
        self._allow_download = allow_download
        self._embedder = None
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return f"fastembed:{self._model}"

    @property
    def max_input_tokens(self) -> int:
        return _FASTEMBED_WINDOWS.get(self._model, DEFAULT_FASTEMBED_WINDOW)

    def query_text(self, text: str) -> str:
        # The bundled fastembed models are symmetric encoders: a query and a
        # passage go through the same path, so there is nothing to add.
        return text

    def _marker_path(self) -> Path:
        return self._cache_dir / f".ready--{_model_slug(self._model)}"

    def is_available(self) -> bool:
        """Report whether embedding can proceed without touching the network.

        A *hint*, and deliberately no longer the thing that prevents a
        download. The marker used to be a zero-byte file, so anything that
        could ``touch`` a path in the cache directory could make a ``serve``
        process try to fetch a model from inside an MCP request — breaking the
        documented "the server never downloads" invariant. That guarantee now
        comes from ``local_files_only`` in :meth:`embed_texts`, which makes the
        download structurally impossible rather than merely discouraged; this
        stays as the cheap answer for ``index_status``, and is strengthened to
        verify the files it names.
        """

        return self._allow_download or self._read_marker() is not None

    def _read_marker(self) -> dict | None:
        """Return the parsed ready-marker, or ``None`` if it is not credible.

        Returns ``{}`` for the zero-byte marker written by earlier versions:
        an existing install should not lose semantic search on upgrade, and an
        empty marker is no weaker than it ever was now that it gates nothing.
        """

        try:
            raw = self._marker_path().read_text(encoding="utf-8")
        except OSError:
            return None
        if not raw.strip():
            return {}  # legacy marker
        try:
            marker = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(marker, dict):
            return None
        files = marker.get("files")
        if isinstance(files, dict) and not self._files_present(files):
            logger.warning(
                "[EMBED] Cached model files for %s are missing or the wrong "
                "size — treating the model as unavailable",
                self._model,
            )
            return None
        return marker

    def _files_present(self, files: dict) -> bool:
        """Return whether every recorded file still exists at its recorded size."""

        for name, size in files.items():
            try:
                if (self._cache_dir / name).stat().st_size != size:
                    return False
            except OSError:
                return False
        return True

    def _write_marker(self, embedder) -> None:
        """Record what a successful load found on disk, for later verification.

        Best-effort: the marker is an optimisation for status reporting, so a
        failure to write one must never fail an embed. The model directory is
        read off the loaded fastembed object because the cache layout does not
        mirror the model name — ``sentence-transformers/all-MiniLM-L6-v2``
        lands in ``models--qdrant--all-MiniLM-L6-v2-onnx`` — so any path
        derived from the name we were given would simply be wrong.
        """

        marker: dict = {"model": self._model}
        try:
            model_dir = getattr(getattr(embedder, "model", None), "_model_dir", None)
            if model_dir is not None:
                marker["files"] = {
                    str(f.relative_to(self._cache_dir)): f.stat().st_size
                    for f in sorted(Path(model_dir).rglob("*"))
                    if f.is_file() and not f.is_symlink()
                }
            self._marker_path().write_text(json.dumps(marker), encoding="utf-8")
        except Exception:
            logger.debug("[EMBED] Could not write the ready marker", exc_info=True)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        with self._lock:
            if self._embedder is None:
                if not self.is_available():
                    raise RuntimeError(
                        f"Embedding model {self._model!r} is not downloaded yet. "
                        "Run `obsearch index` once to fetch it."
                    )
                logger.info("[EMBED] Loading fastembed model %s…", self._model)
                from fastembed import TextEmbedding

                self._cache_dir.mkdir(parents=True, exist_ok=True)
                self._embedder = TextEmbedding(
                    model_name=self._model,
                    cache_dir=str(self._cache_dir),
                    # The structural half of "the server never downloads": with
                    # this set, fastembed loads from the cache or raises. No
                    # forged marker, stale check or race can turn an MCP
                    # request into a model fetch, because there is no code path
                    # left that fetches.
                    local_files_only=not self._allow_download,
                )
                self._write_marker(self._embedder)
                logger.info("[EMBED] fastembed model ready")
            embedder = self._embedder
        return [vector.tolist() for vector in embedder.embed(list(texts))]


class OllamaBackend:
    """Embeddings via a local Ollama server (no Redis — caching is ours)."""

    def __init__(
        self,
        base_url: str,
        model: str,
        num_ctx: int = 8192,
        timeout_seconds: float = 300.0,
    ) -> None:
        """Initialize the backend.

        Args:
            base_url: Base URL of the Ollama service.
            model: Embedding model name (must already be pulled in Ollama).
            num_ctx: Context window passed to Ollama; must cover the largest
                chunk (the Ollama default of 2048 truncates long notes).
            timeout_seconds: Per-request timeout.
        """

        import httpx

        self._model = model
        self._num_ctx = num_ctx
        self._client = httpx.Client(base_url=base_url, timeout=timeout_seconds)

    @property
    def model_id(self) -> str:
        return f"ollama:{self._model}"

    @property
    def max_input_tokens(self) -> int:
        # Ollama truncates at num_ctx, so the configured window *is* the
        # limit regardless of what the model could otherwise accept.
        return self._num_ctx

    def query_text(self, text: str) -> str:
        if wants_query_instruction(self._model):
            return instruct_query_prompt(text)
        return text

    def is_available(self) -> bool:
        try:
            return self._client.get("/api/version", timeout=2.0).is_success
        except Exception:
            return False

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._client.post(
            "/api/embed",
            json={
                "model": self._model,
                "input": list(texts),
                "options": {"num_ctx": self._num_ctx},
            },
        )
        if not response.is_success:
            logger.error(
                "[EMBED] Ollama returned %d for model=%s: %s",
                response.status_code,
                self._model,
                response.text[:500],
            )
        response.raise_for_status()
        return [list(v) for v in response.json().get("embeddings", [])]


class CachedEmbedder:
    """LRU + SQLite cache in front of an :class:`EmbeddingBackend`.

    The disk cache lives inside the per-vault, per-profile index directory:
    a ``public``-profile process therefore never opens a cache file that
    holds vectors of private chunks (same isolation argument as the vector
    store itself, plan §5).
    """

    def __init__(self, backend: EmbeddingBackend, db_path: Path | None = None) -> None:
        """Initialize the cache.

        Args:
            backend: The real embedding backend.
            db_path: SQLite file for the persistent cache; ``None`` disables
                the disk layer (tests, ephemeral runs).
        """

        self._backend = backend
        self._db_path = db_path
        self._lru: OrderedDict[str, list[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._db: sqlite3.Connection | None = None

    @property
    def model_id(self) -> str:
        return self._backend.model_id

    @property
    def max_input_tokens(self) -> int:
        return self._backend.max_input_tokens

    def is_available(self) -> bool:
        return self._backend.is_available()

    def query_text(self, text: str) -> str:
        # Delegated, then embedded through embed_texts() like anything else:
        # the wrapped form is what gets hashed, so switching the instruction
        # on or off is simply a cache miss rather than a stale vector.
        return self._backend.query_text(text)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        texts = list(texts)
        keys = [self._key(text) for text in texts]
        results: list[list[float] | None] = [self._lookup(k) for k in keys]

        miss_indices = [i for i, vector in enumerate(results) if vector is None]
        if miss_indices:
            vectors = self._backend.embed_texts([texts[i] for i in miss_indices])
            if len(vectors) != len(miss_indices):
                raise RuntimeError(
                    f"Embedding backend returned {len(vectors)} vectors "
                    f"for {len(miss_indices)} texts"
                )
            for i, vector in zip(miss_indices, vectors):
                results[i] = vector
                self._store(keys[i], vector)
        return [vector for vector in results if vector is not None]

    def _key(self, text: str) -> str:
        return sha256(f"{self._backend.model_id}::{text}".encode()).hexdigest()

    def _connection(self) -> sqlite3.Connection | None:
        if self._db_path is None:
            return None
        if self._db is None:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self._db_path, check_same_thread=False)
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector TEXT NOT NULL)"
            )
            self._db.commit()
        return self._db

    def _lookup(self, key: str) -> list[float] | None:
        with self._lock:
            if key in self._lru:
                self._lru.move_to_end(key)
                return self._lru[key]
            db = self._connection()
            if db is None:
                return None
            row = db.execute("SELECT vector FROM embeddings WHERE key = ?", (key,)).fetchone()
            if row is None:
                return None
            vector = json.loads(row[0])
            self._remember(key, vector)
            return vector

    def _store(self, key: str, vector: list[float]) -> None:
        with self._lock:
            self._remember(key, vector)
            db = self._connection()
            if db is not None:
                db.execute(
                    "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
                    (key, json.dumps(vector)),
                )
                db.commit()

    def _remember(self, key: str, vector: list[float]) -> None:
        self._lru[key] = vector
        self._lru.move_to_end(key)
        while len(self._lru) > _LRU_MAX_ENTRIES:
            self._lru.popitem(last=False)
