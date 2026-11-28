"""Domain models for vault content."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class ChunkRecord:
    """A chunk of a note — the unit of indexing and retrieval."""

    chunk_id: str
    source_path: str
    title: str
    content: str
    chunk_index: int
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ManifestRecord:
    """Per-file bookkeeping for the index manifest."""

    source_path: str
    title: str
    content_hash: str
    modified_at: datetime
    chunk_count: int


@dataclass(frozen=True)
class IndexStatus:
    """Aggregate state of the last completed index run."""

    file_count: int = 0
    chunk_count: int = 0
    last_indexed_at: datetime | None = None
    # Identifier of the embedding model the vectors were built with
    # (empty when the last run was keyword-only).
    embed_model: str = ""


@dataclass(frozen=True)
class SearchResult:
    """A ranked search hit returned to tools and the CLI."""

    source_path: str
    title: str
    score: float
    content: str
    retrieval_source: str = "bm25"
    # For graph-expanded hits: the retrieved note this one is connected to
    # (explains why it appears, e.g. "via Projects/Budget.md").
    graph_connector: str | None = None


@dataclass(frozen=True)
class NoteLinks:
    """Graph connections of a single vault note."""

    path: str
    backlinks: list[str] = field(default_factory=list)
    outlinks: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    # Directly connected paths (wikilink in either direction or shared tag),
    # ordered by connection strength descending.
    connected: list[str] = field(default_factory=list)
    # Whether `connected` was cut short by a cap. Deliberately a flag and not
    # a count: the number of trimmed paths is taken from the graph, which is
    # only privacy-filtered as of the last index run, so reporting "N more"
    # would tell the caller how many connected notes had turned private since
    # — the exact inference the serve-time recheck exists to prevent. The flag
    # is computed from the same graph and so does not move when one does.
    connected_truncated: bool = False


@dataclass(frozen=True)
class VaultDocument:
    """A Markdown file loaded from the Obsidian vault."""

    relative_path: str
    absolute_path: str
    title: str
    content: str
    raw_content: str
    content_hash: str
    modified_at: datetime
    frontmatter: dict[str, Any] = field(default_factory=dict)
    # Outgoing [[wikilinks]] extracted from the note body (targets, not aliases).
    wikilinks: list[str] = field(default_factory=list)
