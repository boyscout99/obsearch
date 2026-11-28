"""JSON file manifest of indexed notes.

Replaces the platform's MongoDB repository: one JSON file next to the index
data, holding per-file records (for incremental-change detection) and the
aggregate status of the last index run.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from obsearch.core.models import IndexStatus, ManifestRecord

logger = logging.getLogger(__name__)

_FORMAT_VERSION = 1


@dataclass
class Manifest:
    """Everything the manifest file persists."""

    files: dict[str, ManifestRecord] = field(default_factory=dict)
    status: IndexStatus = field(default_factory=IndexStatus)


class ManifestStore:
    """Load and save the manifest JSON file atomically."""

    def __init__(self, path: Path) -> None:
        """Initialize the store.

        Args:
            path: Location of the manifest JSON file (created on first save).
        """

        self._path = path

    @property
    def path(self) -> Path:
        """Return the manifest file location."""

        return self._path

    def load(self) -> Manifest:
        """Load the manifest; a missing or unreadable file yields an empty one."""

        if not self._path.is_file():
            return Manifest()
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            logger.warning("[MANIFEST] Unreadable manifest at %s — starting empty", self._path)
            return Manifest()

        # A manifest that parses as JSON can still be structurally wrong —
        # truncated by a full disk, hand-edited, or left behind by another
        # format version. It is a rebuildable cache, so any such damage
        # degrades to an empty manifest (triggering a fresh index) rather
        # than raising out of every tool call the server serves.
        try:
            files: dict[str, ManifestRecord] = {}
            for path, row in data["files"].items():
                files[path] = ManifestRecord(
                    source_path=path,
                    title=str(row.get("title", "")),
                    content_hash=str(row.get("content_hash", "")),
                    modified_at=datetime.fromisoformat(row["modified_at"]),
                    chunk_count=int(row.get("chunk_count", 0)),
                )
            raw_status = data.get("status", {})
            last = raw_status.get("last_indexed_at")
            status = IndexStatus(
                file_count=int(raw_status.get("file_count", 0)),
                chunk_count=int(raw_status.get("chunk_count", 0)),
                last_indexed_at=datetime.fromisoformat(last) if last else None,
                embed_model=str(raw_status.get("embed_model", "")),
            )
        except (AttributeError, LookupError, TypeError, ValueError):
            logger.warning(
                "[MANIFEST] Malformed manifest at %s — starting empty", self._path
            )
            return Manifest()
        return Manifest(files=files, status=status)

    def save(self, manifest: Manifest) -> None:
        """Persist the manifest, writing atomically via a temp file."""

        payload = {
            "version": _FORMAT_VERSION,
            "files": {
                record.source_path: {
                    "title": record.title,
                    "content_hash": record.content_hash,
                    "modified_at": record.modified_at.isoformat(),
                    "chunk_count": record.chunk_count,
                }
                for record in manifest.files.values()
            },
            "status": {
                "file_count": manifest.status.file_count,
                "chunk_count": manifest.status.chunk_count,
                "embed_model": manifest.status.embed_model,
                "last_indexed_at": (
                    manifest.status.last_indexed_at.isoformat()
                    if manifest.status.last_indexed_at
                    else None
                ),
            },
        }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._path)
