"""Vault scanning utilities."""

import fnmatch
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path

from obsearch.core.markdown import (
    extract_title,
    extract_wikilinks,
    normalize_markdown,
    parse_frontmatter,
    strip_frontmatter,
)
from obsearch.core.models import VaultDocument
from obsearch.privacy import PrivacyEngine

# Upper bound on the bytes read from a single note. Obsidian notes are prose;
# anything past this is a pasted blob or a mis-named binary, and reading it in
# full would blow out server memory (every note is held twice during a scan)
# and the MCP client's context window. Oversized notes are truncated, not
# dropped, so a note never silently disappears from search.
DEFAULT_MAX_NOTE_BYTES = 2 * 1024 * 1024

_TRUNCATION_NOTICE = "\n\n[truncated: note exceeds the configured size limit]"


class VaultService:
    """Load Markdown notes from an Obsidian vault directory.

    This is the only code path that touches vault files; the privacy policy
    is enforced here so every consumer (tools, indexing, search) inherits it.
    """

    def __init__(
        self,
        vault_path: Path,
        vault_name: str | None = None,
        ignore_patterns: list[str] | None = None,
        policy: PrivacyEngine | None = None,
        max_note_bytes: int = DEFAULT_MAX_NOTE_BYTES,
    ) -> None:
        """Initialize the vault service.

        Args:
            vault_path: Path to the vault directory on disk.
            vault_name: Human-readable vault name; defaults to the directory name.
            ignore_patterns: Glob patterns for paths to exclude (matched against
                each path segment and the full relative posix path).
            policy: Privacy engine consulted on every document access; ``None``
                behaves like a ``full``-profile engine (everything allowed).
            max_note_bytes: Bytes read from any single note before truncation.
        """

        self._vault_path = vault_path
        self._vault_name = vault_name or vault_path.name
        self._ignore_patterns = ignore_patterns or []
        self._policy = policy
        self._max_note_bytes = max_note_bytes

    @property
    def vault_name(self) -> str:
        """Return the human-readable vault name."""

        return self._vault_name

    def scan_documents(self) -> list[VaultDocument]:
        """Scan the vault and return every Markdown document it serves.

        Eager wrapper around :meth:`iter_documents`, which is where the
        containment and privacy rules are documented.

        Returns:
            A list of parsed Markdown documents.

        Raises:
            FileNotFoundError: If the vault path does not exist.
        """

        return list(self.iter_documents())

    def iter_documents(self) -> Iterator[VaultDocument]:
        """Yield the vault's Markdown documents lazily, in path order.

        Every candidate is resolved and required to land inside the vault
        root before it is read, and it is the *resolved* path that names the
        document and is handed to the privacy engine. Without that, a
        symlinked note would be judged by the rule-dodging path of the link
        rather than by its real location: ``shortcut.md -> journal/diary.md``
        would sail past a ``journal`` folder rule, and ``escape.md ->
        /etc/passwd`` would pull a file from outside the vault entirely — in
        both cases into the *public* BM25 index, vector store and graph.

        Streaming exists so a caller that only needs the first N notes reads
        and parses N notes rather than the whole vault (``list_notes``). The
        directory walk itself still completes — the listing must be ordered —
        but that is a stat-level cost, while reading is what dominates: the
        privacy engine inspects whole note bodies for inline ``#tags``. Every
        document goes through the identical per-document policy call in the
        identical order, so stopping early changes what is *read*, never what
        is *allowed*.

        Yields:
            Parsed Markdown documents the current profile permits.

        Raises:
            FileNotFoundError: If the vault path does not exist.
        """

        if not self._vault_path.exists():
            raise FileNotFoundError(f"Vault path does not exist: {self._vault_path}")

        root = self._vault_path.resolve()
        # Two links to one note (or a link plus the note itself) must yield a
        # single document, keyed by the real file.
        seen: set[Path] = set()
        for path in sorted(self._vault_path.rglob("*.md")):
            resolved = self._resolve_within_vault(path, root)
            if resolved is None or resolved in seen:
                continue
            relative = resolved.relative_to(root)
            if self._is_hidden(relative) or self._is_ignored(relative):
                continue
            seen.add(resolved)
            document = self._load_path(resolved, relative)
            if self._policy is not None and not self._policy.allows(document):
                continue
            yield document

    def _resolve_within_vault(self, path: Path, root: Path) -> Path | None:
        """Resolve *path* and return it only if it is a real note inside *root*.

        Shared containment guard: symlinks are followed, then the destination
        must still be a regular Markdown file under the vault root. Anything
        escaping the root — or resolving to the root itself, or to a
        directory or dangling link — is rejected.

        Args:
            path: Candidate path, possibly a symlink.
            root: The resolved vault root.
        """

        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return None
        if resolved == root or not resolved.is_relative_to(root):
            return None
        if resolved.suffix.lower() != ".md" or not resolved.is_file():
            return None
        return resolved

    def load_document(self, relative_path: str) -> VaultDocument | None:
        """Load a single Markdown note by its vault-relative path.

        The resolved path must stay inside the vault root: traversal attempts
        (``../`` segments, absolute paths, symlink escapes) return ``None``,
        as do hidden/ignored files and non-Markdown paths. This is the shared
        guard for every caller that accepts user-supplied note paths.

        Args:
            relative_path: Vault-relative path (e.g. ``folder/My Note.md``).

        Returns:
            The parsed document, or ``None`` if it does not exist or is not
            an allowed vault note.
        """

        root = self._vault_path.resolve()
        candidate = self._resolve_within_vault(root / relative_path, root)
        if candidate is None:
            return None
        # On case-insensitive filesystems (default macOS/Windows) `resolve()`
        # finds the file even when the caller mis-cased the path, but keeps the
        # caller's casing — so a request for `journal/x.md` against a `Journal`
        # folder rule would dodge the case-sensitive privacy check. Rebuild the
        # path from the real on-disk directory entries so the privacy engine
        # (and the returned `path`) always see the note's true casing.
        candidate = self._canonicalize_case(candidate, root)
        if candidate is None:
            return None
        relative = candidate.relative_to(root)
        if self._is_hidden(relative) or self._is_ignored(relative):
            return None
        document = self._load_path(candidate, relative)
        # Private notes are indistinguishable from missing ones — callers
        # (and MCP clients) cannot probe for their existence.
        if self._policy is not None and not self._policy.allows(document):
            return None
        return document

    def _canonicalize_case(self, resolved: Path, root: Path) -> Path | None:
        """Return ``resolved`` with each segment corrected to its on-disk case.

        Walks from the vault root, matching every path segment against the real
        directory entries and rebuilding the path from the actual names. This
        normalizes away the caller's casing so downstream privacy rules can
        never be dodged by a case variant on a case-insensitive filesystem.

        Resolution order per segment, and why it matters: an **exact** match
        wins outright; otherwise a Unicode-casefold match is used only when
        there is exactly **one**. A case-sensitive filesystem (Linux) can hold
        both ``Notes/`` and ``notes/``, and picking whichever ``os.scandir``
        happened to yield first made ``read_note`` nondeterministic — capable
        of returning a *different note's* content than the path asked for.
        Ambiguity now returns ``None``, i.e. "not found", which matches the
        fail-closed posture of the rest of this module.

        Args:
            resolved: An already-resolved absolute path under ``root``.
            root: The resolved vault root.

        Returns:
            The path rebuilt from real directory entries, or ``None`` if a
            segment is missing or ambiguously cased.
        """

        current = root
        for part in resolved.relative_to(root).parts:
            folded = part.casefold()
            matches: list[str] = []
            try:
                # One pass, and it stops early on an exact hit — which is the
                # overwhelmingly common case, since this runs per path segment
                # on every single load_document().
                with os.scandir(current) as entries:
                    for entry in entries:
                        if entry.name == part:
                            matches = [entry.name]
                            break
                        if entry.name.casefold() == folded:
                            matches.append(entry.name)
            except OSError:
                return None
            if len(matches) != 1:
                # 0: no such entry (cannot happen for a path that just
                # resolved, handled defensively). >1: two entries differing
                # only by case, neither of them what was asked for.
                return None
            current = current / matches[0]
        return current

    def _load_path(self, path: Path, relative: Path) -> VaultDocument:
        """Read and parse a single Markdown file into a ``VaultDocument``.

        Args:
            path: Absolute path of the file on disk.
            relative: Path relative to the vault root.
        """

        stat = path.stat()
        raw_content = self._read_capped(path, stat.st_size)
        content = normalize_markdown(strip_frontmatter(raw_content))
        title = extract_title(content, fallback=path.stem)
        # Extract wikilinks from the body only (frontmatter already stripped).
        wikilinks = extract_wikilinks(content)

        return VaultDocument(
            relative_path=relative.as_posix(),
            absolute_path=str(path),
            title=title,
            content=content,
            raw_content=raw_content,
            content_hash=sha256(raw_content.encode("utf-8")).hexdigest(),
            modified_at=datetime.fromtimestamp(stat.st_mtime, tz=UTC),
            frontmatter=parse_frontmatter(raw_content),
            wikilinks=wikilinks,
        )

    def _read_capped(self, path: Path, size: int) -> str:
        """Read *path* as text, stopping at the configured byte cap.

        Args:
            path: Absolute path of the file on disk.
            size: The file's size in bytes, from an already-taken ``stat``.
        """

        if size <= self._max_note_bytes:
            return path.read_text(encoding="utf-8", errors="ignore")
        with path.open("rb") as fh:
            head = fh.read(self._max_note_bytes)
        return head.decode("utf-8", errors="ignore") + _TRUNCATION_NOTICE

    def _is_hidden(self, relative: Path) -> bool:
        """Return whether a vault-relative path is inside a hidden file or directory.

        Args:
            relative: Path relative to the vault root.

        Returns:
            Whether the file should be skipped.
        """

        return any(part.startswith(".") for part in relative.parts)

    def _is_ignored(self, relative: Path) -> bool:
        """Return whether a path matches any user-configured ignore pattern.

        Patterns are matched against each individual path segment (folder/file
        name) and against the full relative POSIX path using ``fnmatch``.

        Args:
            relative: Path relative to the vault root.

        Returns:
            True if the file should be excluded.
        """

        if not self._ignore_patterns:
            return False

        rel_str = relative.as_posix()
        for pattern in self._ignore_patterns:
            if any(fnmatch.fnmatch(part, pattern) for part in relative.parts):
                return True
            if fnmatch.fnmatch(rel_str, pattern):
                return True
        return False
