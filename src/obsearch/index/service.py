"""Index build service: vault scan → chunk → BM25 + vectors, with a manifest.

The BM25 index lives in memory and is rebuilt from the vault on demand; the
vector store (embedded ChromaDB) is persistent and refreshed incrementally —
only new or changed notes are re-embedded, keyed by the manifest's content
hashes. The manifest on disk records what the last run indexed so
`index_status` survives restarts and reindex runs can report what changed.

Privacy: all scanning goes through :class:`VaultService`, which already
enforces the process privacy profile — under a ``public`` profile no private
note is ever chunked, indexed or embedded here (index-time exclusion, plan
§5). Vector cleanup is drift-based: any path present in the vector store but
absent from the current scan (deleted *or newly private*) is deleted on the
next reindex, which is the §7.9 transition guarantee for vectors.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

from obsearch.core.chunking import MarkdownChunker
from obsearch.core.graph import VaultGraph
from obsearch.core.models import ChunkRecord, IndexStatus, ManifestRecord, NoteLinks
from obsearch.core.vault import VaultService
from obsearch.index.bm25 import BM25Index
from obsearch.index.embeddings import EmbeddingBackend
from obsearch.index.manifest import Manifest, ManifestStore
from obsearch.index.vectors import DenseHit, VectorIndex

logger = logging.getLogger(__name__)

# How often the embed loop says something. Embedding is one HTTP round-trip
# per note against a local model, so a run is minutes of silence otherwise —
# the CLI bar covers a terminal, nothing covers a server's log.
_EMBED_LOG_EVERY = 20


@dataclass
class ReindexProgress:
    """How far the current (or last) rebuild got.

    Read by the ``reindex_progress`` tool, which a UI polls once a second
    while a rebuild runs. Kept as plain counters rather than a percentage so
    the caller decides how to render it — and so "3/258" stays meaningful
    when the total is not yet known.
    """

    running: bool = False
    done: int = 0
    total: int = 0
    #: ``"scanning"`` | ``"embedding"`` | ``"idle"``.
    phase: str = "idle"
    started_at: datetime | None = None
    finished_at: datetime | None = None
    embedded: int = 0
    #: Set on the paths that would otherwise swallow a failure silently.
    error: str | None = None

    def as_dict(self) -> dict:
        """Render as JSON-friendly primitives for the MCP tool."""

        return {
            "running": self.running,
            "done": self.done,
            "total": self.total,
            "phase": self.phase,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "embedded": self.embedded,
            "error": self.error,
        }


class IndexService:
    """Own the in-memory BM25 index, the vector store and the manifest."""

    def __init__(
        self,
        vault: VaultService,
        manifest_store: ManifestStore,
        chunker: MarkdownChunker | None = None,
        vectors: VectorIndex | None = None,
        embedder: EmbeddingBackend | None = None,
    ) -> None:
        """Initialize the service.

        Args:
            vault: Privacy-enforcing vault access (the only scan path).
            manifest_store: Persistence for the file manifest and status.
            chunker: Markdown chunker.  When omitted, one is built around the
                embedder's input window (see below).
            vectors: Persistent vector store; ``None`` disables semantic search.
            embedder: Embedding backend; ``None`` disables semantic search.
        """

        self._vault = vault
        self._store = manifest_store
        # Chunks are embedded verbatim, and every backend truncates silently
        # past its input window — a 6000-token chunk fed to a 512-token model
        # is indexed by its first paragraph and nothing else.  Size chunks to
        # the window so the whole chunk reaches the vector.
        if chunker is None:
            chunker = (
                MarkdownChunker(max_chunk_tokens=embedder.max_input_tokens)
                if embedder is not None
                else MarkdownChunker()
            )
        self._chunker = chunker
        self._bm25 = BM25Index()
        self._vectors = vectors
        self._embedder = embedder
        self._chunks: dict[str, ChunkRecord] = {}
        # One graph instance for the service's lifetime: consumers (rerankers)
        # hold a reference and see every rebuild.
        self._graph = VaultGraph()
        self._modified_by_path: dict[str, datetime] = {}
        self._built = False
        # MCP tool calls may arrive concurrently; index (re)builds must not.
        self._lock = threading.Lock()
        # Deliberately *not* guarded by `self._lock`: a rebuild holds that one
        # for its whole duration, so a poll taking it would block until the
        # very thing it is reporting on had finished.
        self._progress = ReindexProgress()
        self._progress_lock = threading.Lock()

    @property
    def bm25_ready(self) -> bool:
        """Return whether the in-memory index has been built."""

        return self._bm25.is_ready

    @property
    def semantic_enabled(self) -> bool:
        """Return whether this service was wired with a vector store."""

        return self._vectors is not None and self._embedder is not None

    def semantic_ready(self) -> bool:
        """Return whether dense search can serve queries right now.

        True when vectors exist on disk and the embedding model is usable
        without a download (plan §7.10: the server never downloads).
        """

        if self._vectors is None or self._embedder is None:
            return False
        if not self._embedder.is_available():
            return False
        try:
            return self._vectors.count() > 0
        except Exception:
            logger.exception("[INDEX] Vector store unreadable")
            return False

    def ensure_ready(self) -> None:
        """Build the index on first use (the server never blocks at startup)."""

        if self._built:
            return
        # Checked again under the lock: mcp 2.x runs sync tools on worker
        # threads, so two first searches can both see `_built` False. Without
        # the re-check the second waits out the first rebuild, then runs
        # another one for nothing.
        with self._lock:
            if not self._built:
                self._reindex_locked(None)

    def reindex(self, progress: Callable[[int, int], None] | None = None) -> dict:
        """Rebuild the BM25 index and incrementally refresh the vector store.

        The in-memory BM25 index is always rebuilt in full (cheap); vectors
        are only recomputed for notes whose content hash changed, plus any
        drift between the vector store and the current scan (new, deleted or
        newly-private notes). A model change resets the store and re-embeds
        everything.

        Args:
            progress: Optional ``(done, total)`` callback invoked as notes
                are embedded. Embedding is the only phase slow enough to
                need one — a remote backend spends seconds per note.

        Returns:
            Report dict with ``files``, ``chunks``, ``added``, ``changed``,
            ``removed`` counts plus ``embedded_files`` and ``semantic``.
        """

        with self._lock:
            return self._reindex_locked(progress)

    def _reindex_locked(self, progress: Callable[[int, int], None] | None) -> dict:
        """Run one rebuild with progress tracking. The caller holds the index lock."""

        self._begin_progress()
        try:
            return self._rebuild(progress)
        except Exception as error:
            self._record_progress_error(f"{type(error).__name__}: {error}")
            raise
        finally:
            self._end_progress()

    def progress_snapshot(self) -> dict:
        """Return how far the current (or last) rebuild got.

        Cheap and lock-light on purpose: this is polled about once a second
        while a rebuild runs.
        """

        with self._progress_lock:
            return self._progress.as_dict()

    def _begin_progress(self) -> None:
        """Start a fresh progress record. The previous run's is discarded."""

        with self._progress_lock:
            self._progress = ReindexProgress(
                running=True, phase="scanning", started_at=datetime.now(UTC)
            )

    def _end_progress(self) -> None:
        """Mark the run over, keeping its final counts readable by a late poll."""

        with self._progress_lock:
            self._progress.running = False
            self._progress.phase = "idle"
            self._progress.finished_at = datetime.now(UTC)

    def _record_progress_error(self, message: str) -> None:
        with self._progress_lock:
            self._progress.error = message

    def _progress_tick(
        self, forward: Callable[[int, int], None] | None
    ) -> Callable[[int, int], None]:
        """Wrap a caller's ``(done, total)`` callback so polls see it too.

        One mechanism, not two: the CLI bar and the poll tool are fed by the
        same ticks ``_sync_vectors`` already emits.
        """

        def tick(done: int, total: int) -> None:
            with self._progress_lock:
                self._progress.phase = "embedding"
                self._progress.done = done
                self._progress.total = total
            if forward is not None:
                forward(done, total)

        return tick

    def _rebuild(self, progress: Callable[[int, int], None] | None) -> dict:
        """Rebuild everything. The caller holds the index lock."""

        previous = self._store.load()
        documents = self._vault.scan_documents()
        # A rebuild that skipped an optional layer still reports files and
        # chunks, and reads as plain success for long enough to hide an index
        # with nothing in it. Whatever went wrong is said out loud in the
        # report instead.
        warnings: list[str] = []

        chunks: dict[str, ChunkRecord] = {}
        chunks_by_path: dict[str, list[ChunkRecord]] = {}
        records: dict[str, ManifestRecord] = {}
        for document in documents:
            doc_chunks = self._chunker.chunk_document(document)
            chunks_by_path[document.relative_path] = doc_chunks
            for chunk in doc_chunks:
                chunks[chunk.chunk_id] = chunk
            records[document.relative_path] = ManifestRecord(
                source_path=document.relative_path,
                title=document.title,
                content_hash=document.content_hash,
                modified_at=document.modified_at,
                chunk_count=len(doc_chunks),
            )

        self._bm25.build(
            [c.chunk_id for c in chunks.values()],
            [c.content for c in chunks.values()],
        )
        self._chunks = chunks
        self._modified_by_path = {
            path: record.modified_at for path, record in records.items()
        }
        # Marked built as soon as keyword search is serviceable, and before the
        # optional layers below. `ensure_ready()` only checks this flag, so an
        # exception raised past this point used to leave it False — the next
        # call re-ran the same rebuild, hit the same note, and raised again,
        # wedging `search_vault` permanently until the note was deleted.
        self._built = True
        # The graph is rebuilt from the same privacy-filtered scan, so a
        # public-profile graph never contains a private note (plan §5). It is a
        # retrieval *enhancement*: if it cannot be built, searching without
        # graph expansion beats not searching at all.
        try:
            self._graph.build(documents)
        except Exception as error:
            logger.exception("[INDEX] Graph build failed — search continues without it")
            warnings.append(f"graph build failed: {type(error).__name__}: {error}")

        added = [p for p in records if p not in previous.files]
        removed = [p for p in previous.files if p not in records]
        changed = [
            p
            for p, record in records.items()
            if p in previous.files
            and previous.files[p].content_hash != record.content_hash
        ]

        embed_model = previous.status.embed_model
        embedded_files = 0
        semantic = False
        if self._vectors is not None and self._embedder is not None:
            try:
                embedded_files = self._sync_vectors(
                    records,
                    chunks_by_path,
                    set(added) | set(changed),
                    embed_model,
                    progress=self._progress_tick(progress),
                )
            except Exception as error:
                logger.exception("[INDEX] Vector refresh failed — keyword index still updated")
                warning = f"vector refresh failed: {type(error).__name__}: {error}"
                warnings.append(warning)
                self._record_progress_error(warning)
            else:
                if embedded_files >= 0:
                    semantic = True
                    embed_model = self._embed_signature()
                else:
                    warning = (
                        f"embedding backend {self._embedder.model_id} unavailable — "
                        "no vectors written"
                    )
                    warnings.append(warning)
                    self._record_progress_error(warning)
        with self._progress_lock:
            self._progress.embedded = max(0, embedded_files)

        now = datetime.now(UTC)
        self._store.save(
            Manifest(
                files=records,
                status=IndexStatus(
                    file_count=len(records),
                    chunk_count=len(chunks),
                    last_indexed_at=now,
                    embed_model=embed_model,
                ),
            )
        )
        logger.info(
            "[INDEX] Reindexed %d files (%d chunks): +%d ~%d -%d, embedded %d",
            len(records),
            len(chunks),
            len(added),
            len(changed),
            len(removed),
            embedded_files,
        )
        report = {
            "files": len(records),
            "chunks": len(chunks),
            "added": len(added),
            "changed": len(changed),
            "removed": len(removed),
            "embedded_files": max(0, embedded_files),
            "semantic": semantic,
        }
        # Only when there is one: an always-present null would be a field every
        # caller has to check, and the common case has nothing to say.
        if warnings:
            report["warning"] = "; ".join(warnings)
        return report

    def _embed_signature(self) -> str:
        """Return the identity a stored index must match to be reusable.

        Combines the embedding model with the chunk budget it was built
        under: re-chunking at a different size invalidates existing vectors
        just as thoroughly as swapping models, so both belong in the value
        recorded as ``embed_model`` in the manifest.
        """

        assert self._embedder is not None
        return f"{self._embedder.model_id}@{self._chunker.max_chunk_tokens}"

    def _sync_vectors(
        self,
        records: dict[str, ManifestRecord],
        chunks_by_path: dict[str, list[ChunkRecord]],
        dirty_paths: set[str],
        previous_model: str,
        progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Bring the vector store in line with the current scan.

        Args:
            records: Manifest records for every note in the current scan.
            chunks_by_path: Chunks of every scanned note.
            dirty_paths: Notes that were added or changed since the manifest.
            previous_model: ``embed_model`` recorded by the previous run.
            progress: Optional ``(done, total)`` callback, ticked once per
                note — including notes that fail, so the bar always reaches
                its total.

        Returns:
            Number of notes (re-)embedded, or ``-1`` when embedding is
            currently unavailable (model not downloaded / Ollama down) and
            the store was intentionally left untouched.
        """

        assert self._vectors is not None and self._embedder is not None
        if not self._embedder.is_available():
            logger.warning(
                "[INDEX] Embedding backend %s unavailable — vectors not refreshed. "
                "Run `obsearch index` (fastembed) or start Ollama.",
                self._embedder.model_id,
            )
            return -1

        signature = self._embed_signature()
        if previous_model and previous_model != signature:
            logger.info(
                "[INDEX] Embedding model or chunk budget changed (%s → %s) — "
                "resetting vector store",
                previous_model,
                signature,
            )
            self._vectors.reset()

        existing = set(self._vectors.source_paths())
        # Deleted notes and notes that became private both vanish from the
        # scan; dropping everything not in `records` enforces the privacy
        # transition (§7.9) without a separate code path.
        stale = sorted(existing - set(records))
        if stale:
            self._vectors.delete_paths(stale)
            logger.info("[INDEX] Dropped vectors for %d stale/private note(s)", len(stale))

        # A note that chunks to nothing (an empty file, a bare template) can
        # never enter the store, so `p not in existing` holds for it forever:
        # without this it rejoins `to_embed` on every run, inflates the total
        # the progress bar divides by, and guarantees the backlog never reads
        # as zero.
        to_embed = sorted(
            p
            for p, record in records.items()
            if record.chunk_count > 0 and (p in dirty_paths or p not in existing)
        )
        refresh_existing = [p for p in to_embed if p in existing]
        if refresh_existing:
            self._vectors.delete_paths(refresh_existing)

        embedded = 0
        total = len(to_embed)
        if progress is not None:
            progress(0, total)
        for done, path in enumerate(to_embed, start=1):
            doc_chunks = chunks_by_path.get(path, [])
            if doc_chunks:
                try:
                    vectors = self._embedder.embed_texts([c.content for c in doc_chunks])
                    self._vectors.upsert(doc_chunks, vectors)
                    embedded += 1
                except Exception:
                    logger.exception("[INDEX] Failed to embed %r — skipping", path)
            if progress is not None:
                progress(done, total)
            if done % _EMBED_LOG_EVERY == 0 and done < total:
                logger.info("[INDEX] Embedded %d/%d note(s)…", done, total)
        logger.info(
            "[INDEX] Vector store synced — %d note(s) embedded, %d vectors total",
            embedded,
            self._vectors.count(),
        )
        return embedded

    def status(self) -> dict:
        """Return the persisted index status plus live readiness.

        Reads the manifest from disk so status is meaningful even before the
        in-memory index has been built in this process.
        """

        manifest = self._store.load()
        status = manifest.status
        semantic_ready = self.semantic_ready()
        embeddable, missing = self._embedding_backlog(manifest)
        return {
            "vault_name": self._vault.vault_name,
            "file_count": status.file_count,
            "chunk_count": status.chunk_count,
            "last_indexed_at": (
                status.last_indexed_at.isoformat() if status.last_indexed_at else None
            ),
            "bm25_ready": self.bm25_ready,
            "semantic_ready": semantic_ready,
            "embed_model": status.embed_model,
            "vector_count": self._vectors.count() if semantic_ready else 0,
            "embeddable_count": embeddable,
            "missing_count": missing,
        }

    def _embedding_backlog(self, manifest: Manifest) -> tuple[int | None, int | None]:
        """Return ``(embeddable, missing)`` notes for the vector store.

        ``missing`` is how many notes the manifest says should have vectors
        but do not — the number that stays pinned at the vault size when a
        run "succeeded" without an embedding backend, and the fastest way to
        see that from outside the process.

        Notes that chunk to nothing are excluded from both: they can never
        enter the store, so counting them would park the backlog at a small
        non-zero number forever and train everyone to ignore it.

        Returns ``(None, None)`` when there is no vector store to compare
        against, or when it cannot be read — an unknown backlog, not a zero
        one.
        """

        if self._vectors is None:
            return None, None
        embeddable = {
            path for path, record in manifest.files.items() if record.chunk_count > 0
        }
        try:
            stored = set(self._vectors.source_paths())
        except Exception:
            logger.exception("[INDEX] Vector store unreadable — backlog unknown")
            return len(embeddable), None
        return len(embeddable), len(embeddable - stored)

    def search_chunks(self, query: str, n: int) -> list[tuple[ChunkRecord, float]]:
        """Return the top-n BM25 chunk hits for a query.

        Args:
            query: Keyword query text.
            n: Maximum number of chunk hits.
        """

        self.ensure_ready()
        hits = self._bm25.search(query, n=n)
        return [(self._chunks[cid], score) for cid, score in hits if cid in self._chunks]

    def bm25_confidence(self, query: str, top_score: float) -> float:
        """Return 0–1 confidence that a BM25 ranking rests on evidence.

        Lets the fusion weight the lexical arm by how decisive it actually
        was, instead of treating every rank-1 hit as equally trustworthy.

        Args:
            query: The same keyword query passed to :meth:`search_chunks`.
            top_score: BM25 score of that query's best-ranked chunk.
        """

        return self._bm25.confidence(query, top_score)

    def search_dense(self, query: str, n: int) -> list[DenseHit]:
        """Return the top-n dense (semantic) chunk hits for a query.

        Reads the persisted vector store directly — no reindex is triggered
        and no model is ever downloaded here (plan §7.10). Returns an empty
        list when semantic search is unavailable so callers can degrade to
        keyword-only retrieval.

        Args:
            query: Natural-language query text.
            n: Maximum number of chunk hits.
        """

        if not self.semantic_ready():
            return []
        assert self._vectors is not None and self._embedder is not None
        try:
            # Queries are embedded through the backend's query path, which
            # for an instruct-tuned model is not the passage path.
            embedding = self._embedder.embed_texts(
                [self._embedder.query_text(query)]
            )[0]
            return self._vectors.query(embedding, n)
        except Exception:
            logger.exception("[INDEX] Dense search failed — falling back to keyword-only")
            return []

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        """Return an in-memory chunk by id, if the BM25 build has seen it."""

        return self._chunks.get(chunk_id)

    def chunks_for_path(self, source_path: str) -> list[ChunkRecord]:
        """Return a note's in-memory chunks in document order.

        Args:
            source_path: Vault-relative note path.
        """

        found = [c for c in self._chunks.values() if c.source_path == source_path]
        return sorted(found, key=lambda c: c.chunk_index)

    def modified_at(self, source_path: str) -> datetime | None:
        """Return the last-modified time recorded for a note, if indexed."""

        return self._modified_by_path.get(source_path)

    @property
    def graph(self) -> VaultGraph:
        """Return the vault graph (rebuilt on every reindex)."""

        return self._graph

    def note_links(self, path: str, connected_limit: int | None = None) -> NoteLinks | None:
        """Return the graph link structure of a note, building on first use.

        Args:
            path: Vault-relative note path.
            connected_limit: Cap on the connected-paths list; the result is
                flagged as truncated when it bites.
        """

        self.ensure_ready()
        return self._graph.get_note_links(path, connected_limit=connected_limit)
