"""Embedded ChromaDB vector store.

Each privacy profile gets its own persistence directory *and* collection
name (``vault_public`` / ``vault_full``): a ``public``-profile process
never opens a directory containing private vectors, which is a stronger
version of the dual-collection design in plan §5 ("no private vectors
exist in what the server reads").

chromadb is imported lazily — it is a heavy import and the MCP server must
start instantly so clients never time out on the handshake.
"""

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from obsearch.core.models import ChunkRecord

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DenseHit:
    """One nearest-neighbour hit from the vector store."""

    chunk_id: str
    source_path: str
    title: str
    content: str
    distance: float


class VectorIndex:
    """Own one embedded ChromaDB collection of chunk vectors."""

    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        """Initialize the index.

        Args:
            persist_dir: Directory for ChromaDB persistence (per vault+profile).
            collection_name: ``vault_public`` or ``vault_full``.
        """

        self._persist_dir = persist_dir
        self._collection_name = collection_name
        self._client = None
        self._collection = None
        self._lock = threading.Lock()

    @property
    def collection_name(self) -> str:
        """Return the profile-specific collection name."""

        return self._collection_name

    def _get_client(self):
        if self._client is None:
            import chromadb

            self._persist_dir.mkdir(parents=True, exist_ok=True)
            self._client = chromadb.PersistentClient(path=str(self._persist_dir))
        return self._client

    def _get_collection(self):
        with self._lock:
            if self._collection is None:
                self._collection = self._get_client().get_or_create_collection(
                    name=self._collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                logger.info(
                    "[CHROMA] Collection %s open at %s (%d vectors)",
                    self._collection_name,
                    self._persist_dir,
                    self._collection.count(),
                )
            return self._collection

    def upsert(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        """Store chunk vectors, replacing any existing entries by chunk id.

        Args:
            chunks: Chunk records aligned with ``embeddings``.
            embeddings: One vector per chunk.
        """

        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        self._get_collection().upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.content for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
            embeddings=embeddings,
        )

    def delete_paths(self, source_paths: list[str]) -> None:
        """Remove all vectors belonging to the given notes."""

        if not source_paths:
            return
        self._get_collection().delete(where={"source_path": {"$in": source_paths}})

    def query(self, embedding: list[float], n: int) -> list[DenseHit]:
        """Return the n nearest chunks for a query embedding."""

        collection = self._get_collection()
        total = collection.count()
        if total == 0:
            return []
        result = collection.query(
            query_embeddings=[embedding],
            n_results=min(n, total),
            include=["documents", "metadatas", "distances"],
        )
        hits: list[DenseHit] = []
        for cid, doc, meta, distance in zip(
            result.get("ids", [[]])[0],
            result.get("documents", [[]])[0],
            result.get("metadatas", [[]])[0],
            result.get("distances", [[]])[0],
        ):
            meta = meta or {}
            hits.append(
                DenseHit(
                    chunk_id=cid,
                    source_path=str(meta.get("source_path", "")),
                    title=str(meta.get("title", "")),
                    content=doc or "",
                    distance=float(distance),
                )
            )
        return hits

    def count(self) -> int:
        """Return the number of stored vectors."""

        return int(self._get_collection().count())

    def source_paths(self) -> list[str]:
        """Return the distinct note paths present in the store."""

        result = self._get_collection().get(include=["metadatas"])
        paths = {
            str(meta.get("source_path", ""))
            for meta in result.get("metadatas") or []
            if meta and meta.get("source_path")
        }
        return sorted(paths)

    def reset(self) -> None:
        """Drop and recreate the collection (model change, force reindex)."""

        with self._lock:
            client = self._get_client()
            try:
                client.delete_collection(self._collection_name)
            except Exception:
                pass  # absent collection is the desired end state
            self._collection = client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            logger.info("[CHROMA] Collection %s reset", self._collection_name)
