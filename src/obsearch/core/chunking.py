"""Chunking logic for Markdown notes."""

import re
from hashlib import sha1
from pathlib import PurePosixPath

from obsearch.core.markdown import extract_tags
from obsearch.core.models import ChunkRecord, VaultDocument

# Conservative character-per-token ratio. Deliberately pessimistic: English
# prose tokenizes at roughly 4 chars/token, but Markdown punctuation, code
# fences and non-English text run closer to 3. The budget is now enforced
# against a real model window, where overshooting means silent truncation,
# so the estimate errs low.
_CHARS_PER_TOKEN = 3

# Budget used when no embedding backend is known (keyword-only indexes, and
# callers that construct a chunker directly). Large enough that most notes
# stay a single chunk.
DEFAULT_MAX_CHUNK_TOKENS = 6000

# Matches the first H1–H3 heading line (up to 3 leading spaces allowed per spec).
_HEADING_LINE_PATTERN = re.compile(r"^\s{0,3}#{1,3}\s+(.+)", re.MULTILINE)

# Ceiling on one flattened frontmatter value, and on how many ``fm_`` keys a
# chunk carries. Chunk metadata is meant to be lean — it is duplicated onto
# every chunk of a note and stored in the vector database — so a pasted
# multi-megabyte field, or a note with thousands of frontmatter keys, must not
# be able to inflate it without bound. Aliases are already rejected at parse
# (core/markdown.py), so this is the second layer: it bounds the damage from
# any *other* route to an outsized value.
MAX_METADATA_VALUE_CHARS = 1024
MAX_METADATA_FIELDS = 64


def _flatten_metadata_value(value: object) -> str:
    """Flatten a frontmatter value to a scalar string, capped in length.

    Vector stores (ChromaDB, slice 4) only support string, int, float, and
    bool metadata values.  Lists and nested structures are serialised as
    comma-separated strings.  ``None`` values return an empty string (the
    caller skips empty values).

    Long values are truncated to :data:`MAX_METADATA_VALUE_CHARS`; lists stop
    being joined once the cap is reached, so the flattening cost is bounded by
    the cap rather than by the size of the value handed in.

    Args:
        value: Raw frontmatter value (any YAML type).

    Returns:
        A flat string representation, or ``""`` for null/empty values.
    """

    if value is None:
        return ""
    if isinstance(value, list):
        parts: list[str] = []
        length = 0
        for item in value:
            if item is None:
                continue
            # Stringify one element at a time and stop at the cap: str() on the
            # whole list would materialise it in full before any truncation
            # could apply, which is exactly the cost being avoided here.
            part = str(item).strip()[:MAX_METADATA_VALUE_CHARS]
            if not part:
                continue
            parts.append(part)
            length += len(part) + 1
            if length >= MAX_METADATA_VALUE_CHARS:
                break
        return ",".join(parts)[:MAX_METADATA_VALUE_CHARS]
    return str(value).strip()[:MAX_METADATA_VALUE_CHARS]


class MarkdownChunker:
    """Semantic Markdown chunker that keeps one chunk per document when possible.

    Splitting priority (only triggered when a piece exceeds the token budget):
    1. Heading boundaries (H1-H3) — preserves logical sections
    2. Paragraph boundaries (blank lines) — merges paragraphs greedily
    3. Hard character split with overlap — last-resort for extremely long paragraphs
    """

    def __init__(self, max_chunk_tokens: int = DEFAULT_MAX_CHUNK_TOKENS) -> None:
        """Initialize the chunker.

        Args:
            max_chunk_tokens: Maximum tokens per chunk.  Should be the input
                window of the embedding backend in use: embedders truncate
                silently past their window, so a chunk larger than it is
                indexed by its opening text alone.  :class:`IndexService`
                derives this from the backend; the default applies only when
                no backend is known.
        """

        self._max_chunk_tokens = max(1, max_chunk_tokens)
        self._max_chars = self._max_chunk_tokens * _CHARS_PER_TOKEN

    @property
    def max_chunk_tokens(self) -> int:
        """Token budget this chunker was built with."""

        return self._max_chunk_tokens

    def chunk_document(self, document: VaultDocument) -> list[ChunkRecord]:
        """Produce the minimal set of chunks needed to index a document.

        Args:
            document: Parsed vault document.

        Returns:
            One or more chunk records.  A single-chunk result means the whole
            document fit within the token budget.
        """

        content = document.content
        if not content:
            return []

        # Fast path: whole document fits in one chunk.
        if len(content) <= self._max_chars:
            m = _HEADING_LINE_PATTERN.search(content)
            heading = m.group(1).strip() if m else ""
            records = [self._make_chunk(document, content, 0, section_heading=heading)]
        else:
            # Split on heading boundaries first, then refine large sections.
            # _split_on_headings returns (heading_text, section_content) pairs so
            # the heading is propagated to every paragraph-level sub-chunk of the
            # same section — not just the first one.
            records = []
            idx = 0
            for heading, section in self._split_on_headings(content):
                if not section:
                    continue
                if len(section) <= self._max_chars:
                    records.append(self._make_chunk(document, section, idx, section_heading=heading))
                    idx += 1
                else:
                    for piece in self._split_on_paragraphs(section):
                        records.append(self._make_chunk(document, piece, idx, section_heading=heading))
                        idx += 1

        # Patch total_chunks on every record's metadata dict.  ChunkRecord is a
        # frozen dataclass but its metadata value is a mutable dict, so this is
        # safe and avoids rebuilding the records just for a single counter field.
        total = len(records)
        for chunk in records:
            chunk.metadata["total_chunks"] = total

        return records

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _split_on_headings(self, text: str) -> list[tuple[str, str]]:
        """Split at H1-H3 heading boundaries, returning (heading, section_body) pairs.

        The heading is extracted from the first line of each section so it can
        be stored as ``chunk_heading`` metadata on every sub-chunk produced from
        that section, even when the section is later split further into paragraph
        chunks (which would otherwise lose the heading context).

        Args:
            text: Normalized Markdown content.

        Returns:
            List of ``(heading_text, section_text)`` tuples.  ``heading_text``
            is empty for any intro content before the first heading.
        """

        # Use a lookahead so headings are kept at the start of each part.
        parts = re.split(r"(?=^#{1,3}\s)", text, flags=re.MULTILINE)
        result: list[tuple[str, str]] = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            # Extract heading from the first line of the section.
            first_line = p.split("\n", 1)[0]
            m = _HEADING_LINE_PATTERN.match(first_line)
            heading = m.group(1).strip() if m else ""
            result.append((heading, p))
        return result

    def _split_on_paragraphs(self, text: str) -> list[str]:
        """Greedily merge paragraphs until the token budget is exhausted.

        Falls back to a hard character split (with 10% overlap) for any single
        paragraph that exceeds the budget on its own.

        Args:
            text: A Markdown section that is larger than ``_max_chars``.

        Returns:
            A list of text pieces, each within the token budget.
        """

        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for para in paragraphs:
            # Individual paragraph too large → hard split it first.
            if len(para) > self._max_chars:
                if current:
                    chunks.append("\n\n".join(current))
                    current, current_len = [], 0
                chunks.extend(self._hard_split(para))
                continue

            joined_len = current_len + (2 if current else 0) + len(para)
            if joined_len > self._max_chars and current:
                chunks.append("\n\n".join(current))
                current, current_len = [para], len(para)
            else:
                current.append(para)
                current_len = joined_len

        if current:
            chunks.append("\n\n".join(current))

        return chunks

    def _hard_split(self, text: str) -> list[str]:
        """Character-level split with 10% overlap as a last resort.

        Args:
            text: A single block of text larger than ``_max_chars``.

        Returns:
            Sub-chunks each within the token budget.
        """

        overlap = max(0, self._max_chars // 10)
        pieces: list[str] = []
        cursor = 0
        while cursor < len(text):
            end = min(len(text), cursor + self._max_chars)
            pieces.append(text[cursor:end])
            if end >= len(text):
                break
            cursor = end - overlap
        return pieces

    def _make_chunk(self, document: VaultDocument, content: str, idx: int, section_heading: str = "") -> ChunkRecord:
        """Build a stable :class:`ChunkRecord` for a text window.

        Stores all frontmatter fields as ``fm_<key>`` entries in the metadata
        dict so they survive into the vector store and are available to the
        retrieval layers.  Lists are flattened to comma-separated strings.
        Empty values are omitted to avoid polluting the metadata.

        Additional structural metadata fields are computed from the document
        path and chunk content:

        * ``folder_path`` — parent directory of the note (empty for root files).
        * ``depth`` — nesting level of the note (0 = vault root, 1 = one level).
        * ``chunk_heading`` — nearest H1–H3 section heading for this chunk.
        * ``inline_tags`` — inline ``#tag`` patterns found in the chunk body
          (separate from frontmatter ``tags``; code-block tags may be included).
        * ``word_count`` — approximate word count of the chunk content.
        * ``total_chunks`` — total chunk count for this document; patched by
          :meth:`chunk_document` after all chunks are created.

        Args:
            document: Source vault document.
            content: Text content of this chunk.
            idx: Zero-based position within the document's chunk list.
            section_heading: Heading text of the section this chunk belongs to.
                Propagated from :meth:`_split_on_headings` so all paragraph-level
                sub-chunks of the same section share the same heading.

        Returns:
            A ready-to-index chunk record.
        """

        chunk_id = sha1(
            f"{document.relative_path}:{document.content_hash}:{idx}".encode()
        ).hexdigest()
        frontmatter = document.frontmatter

        # Normalise the ``tags`` field: support both list and comma-string forms.
        tags = frontmatter.get("tags") or []
        if isinstance(tags, str):
            tags = [t.strip() for t in tags.split(",") if t.strip()]

        # Derive structural path fields.
        posix_path = PurePosixPath(document.relative_path)
        parent = str(posix_path.parent)
        folder_path = "" if parent == "." else parent
        # depth counts directory levels (0 = vault root, 1 = one subfolder, …).
        depth = len(posix_path.parts) - 1

        # Base metadata fields (always present).
        metadata: dict = {
            "source_path": document.relative_path,
            "title": document.title,
            "chunk_index": idx,
            "content_hash": document.content_hash,
            "tags": _flatten_metadata_value(tags),
            "modified_at": document.modified_at.isoformat(),
            "wikilinks": ",".join(document.wikilinks),
            # Structural / navigational fields.
            "folder_path": folder_path,
            "depth": depth,
            "chunk_heading": section_heading,
            "word_count": len(content.split()),
            # total_chunks is patched by chunk_document() once all chunks exist.
        }

        # Inline body tags (separate from frontmatter tags; may include tags
        # inside fenced code blocks due to regex-only extraction).
        body_tags = extract_tags(content)
        if body_tags:
            metadata["inline_tags"] = ",".join(body_tags)

        # Persist every frontmatter field under an ``fm_`` prefix so downstream
        # callers can filter or display structured note metadata without re-parsing.
        # Capped at MAX_METADATA_FIELDS: real notes carry a handful of fields,
        # and the cap keeps a pathological one from bloating every chunk.
        fields = 0
        for key, value in frontmatter.items():
            if key == "tags":
                continue  # already handled above
            flat = _flatten_metadata_value(value)
            if flat:  # skip empty values to keep metadata lean
                metadata[f"fm_{key}"] = flat
                fields += 1
                if fields >= MAX_METADATA_FIELDS:
                    break

        return ChunkRecord(
            chunk_id=chunk_id,
            source_path=document.relative_path,
            title=document.title,
            content=content,
            chunk_index=idx,
            content_hash=document.content_hash,
            metadata=metadata,
        )
