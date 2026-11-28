"""In-memory vault graph for graph-aware retrieval.

The VaultGraph mirrors the BM25 index pattern: it is rebuilt from the
privacy-filtered scan on every index refresh and held in memory, enabling
zero-latency neighbour lookups during retrieval expansion. Because it is
built exclusively from ``VaultService.scan_documents()``, a ``public``-profile
graph never contains a private note (index-time exclusion, plan §5).

A note A is considered *connected* to note B when:
- They share at least one tag (frontmatter ``tags`` field or inline ``#tag``).
- A contains a ``[[wikilink]]`` pointing at B (outlink), or B links to A
  (backlink).

Wikilink resolution maps bare Obsidian link targets (e.g. ``"Meeting Notes"``)
to vault-relative file paths using a case-insensitive name→path index built
from scanned documents. Unresolvable targets are ignored during neighbour
lookups.
"""

import logging
import re
from dataclasses import dataclass, field

from obsearch.core.models import NoteLinks, VaultDocument

logger = logging.getLogger(__name__)

# HTML markup like <mark style="background: #ADCCFFA6;"> carries hex colors
# that the inline-tag regex would misread as #tags (Obsidian never parses
# tags inside HTML). Matches only the opening/closing tag markup itself,
# so the text between <mark>…</mark> stays scannable.
#
# `[^<>]` — not `[^>]` — is what keeps this linear. Excluding `>` alone let
# every `<` in the note start a scan that ran to end-of-input before failing,
# so a note of unclosed tags cost O(n²): 32 KB took 144 ms and a note at the
# 2 MB read cap would have burned ~10 minutes of CPU inside build(), stalling
# every reindex. Excluding `<` stops each scan at the next tag start instead
# (256 KB: 1.8 ms). Output is unchanged for real markup — a `<` can never
# appear inside a well-formed tag — which tests/test_adversarial_input.py pins.
_HTML_TAG_PATTERN = re.compile(r"</?[A-Za-z][^<>]*>")

_INLINE_TAG_PATTERN = re.compile(r"(?<!\w)#([A-Za-z0-9][A-Za-z0-9/_-]*)")


@dataclass
class NoteNode:
    """Graph node representing a single note and its connections.

    Attributes:
        path: Vault-relative path of the note (e.g. ``"notes/daily.md"``).
        tags: Set of normalised tag strings from frontmatter and inline tags.
        outlinks: Resolved vault paths this note links *to*.
        backlinks: Resolved vault paths that link *to* this note (populated
            by :meth:`VaultGraph.build` after processing all notes).
    """

    path: str
    tags: frozenset[str] = field(default_factory=frozenset)
    outlinks: frozenset[str] = field(default_factory=frozenset)
    backlinks: set[str] = field(default_factory=set)


def _normalise_tag(tag: object) -> str:
    """Lowercase and strip a tag (with or without leading ``#``).

    Frontmatter is user text, so a ``tags`` entry is not guaranteed to be a
    string: ``tags: [[Meeting Notes]]`` — a wikilink typed into the tags
    field, which an Obsidian user can plausibly write by hand — parses as a
    *nested list*, and a mapping entry parses as a dict. Non-strings return
    ``""`` and the caller drops them. They are deliberately not ``str()``-
    coerced: that would mint a junk tag like ``"['meeting notes']"`` which
    matches nothing and pollutes the tag index.
    """

    if not isinstance(tag, str):
        return ""
    return tag.lstrip("#").strip().lower()


def _stem(path: str) -> str:
    """Return the lowercase filename stem for wikilink target matching.

    Obsidian wikilinks use just the note name without ``.md``, so
    ``[[Meeting Notes]]`` must match a path like ``projects/Meeting Notes.md``.
    """

    basename = path.rsplit("/", 1)[-1] if "/" in path else path
    if basename.lower().endswith(".md"):
        basename = basename[:-3]
    return basename.lower()


class VaultGraph:
    """In-memory graph of vault note connections.

    Usage::

        graph = VaultGraph()
        graph.build(documents)
        neighbours = graph.connected_paths("notes/daily.md")
    """

    def __init__(self) -> None:
        # path → NoteNode
        self._nodes: dict[str, NoteNode] = {}
        # lowercase stem → list of vault paths (handles ambiguous link targets)
        self._stem_index: dict[str, list[str]] = {}

    def build(self, documents: list[VaultDocument]) -> None:
        """Build the graph from a list of vault documents.

        Called after each index refresh; resets any previous graph state.

        Args:
            documents: All scanned vault documents (privacy-filtered).
        """

        self._nodes = {}
        self._stem_index = {}

        # First pass: build stem→path index and create nodes.
        for doc in documents:
            stem = _stem(doc.relative_path)
            self._stem_index.setdefault(stem, []).append(doc.relative_path)
            self._nodes[doc.relative_path] = NoteNode(
                path=doc.relative_path,
                tags=self._tags_of(doc),
                # Outlinks resolved in second pass.
                outlinks=frozenset(),
            )

        # Second pass: resolve wikilinks to paths and build outlink/backlink edges.
        for doc in documents:
            node = self._nodes[doc.relative_path]
            resolved: set[str] = set()
            for target in doc.wikilinks:
                target_stem = target.lower()
                if target_stem in self._stem_index:
                    # Pick the first match (shortest path wins on ties).
                    candidates = sorted(self._stem_index[target_stem], key=len)
                    linked_path = candidates[0]
                    if linked_path != doc.relative_path:
                        resolved.add(linked_path)
                        self._nodes[linked_path].backlinks.add(doc.relative_path)
                else:
                    logger.debug(
                        "[GRAPH] Unresolved wikilink %r in %r", target, doc.relative_path
                    )
            self._nodes[doc.relative_path] = NoteNode(
                path=node.path,
                tags=node.tags,
                outlinks=frozenset(resolved),
                backlinks=node.backlinks,
            )

        logger.info(
            "[GRAPH] Built vault graph — %d nodes, %d edges",
            len(self._nodes),
            sum(len(n.outlinks) for n in self._nodes.values()),
        )

    def _tags_of(self, doc: VaultDocument) -> frozenset[str]:
        """Collect a note's frontmatter and inline tags, normalised.

        Fail-soft by design: the tags of *one* note are never worth aborting a
        whole vault's graph for. Anything unexpected in the frontmatter is
        logged and that note simply contributes no frontmatter tags — it keeps
        its node, its links, and its place in search.
        """

        raw_tags: list = []
        try:
            frontmatter_tags = doc.frontmatter.get("tags") or []
            if isinstance(frontmatter_tags, str):
                # Comma-separated string form: `tags: alpha, beta`.
                raw_tags = [t.strip() for t in frontmatter_tags.split(",") if t.strip()]
            elif isinstance(frontmatter_tags, list):
                raw_tags = frontmatter_tags
            else:
                logger.debug(
                    "[GRAPH] Ignoring non-list `tags` in %r (%s)",
                    doc.relative_path,
                    type(frontmatter_tags).__name__,
                )
        except Exception:
            logger.warning(
                "[GRAPH] Unreadable frontmatter tags in %r — note kept, tags dropped",
                doc.relative_path,
                exc_info=True,
            )

        # Also collect inline tags from the note body, after dropping HTML
        # markup (replaced with a space so words on either side of a tag
        # don't merge).
        body = _HTML_TAG_PATTERN.sub(" ", doc.content)
        inline_tags = _INLINE_TAG_PATTERN.findall(body)
        normalised = (_normalise_tag(t) for t in raw_tags + inline_tags)
        return frozenset(tag for tag in normalised if tag)

    def connected_paths(
        self,
        path: str,
        strategies: set[str] | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """Return vault paths directly connected to *path*.

        A path is connected when it shares at least one tag (``"tag"``
        strategy) or is linked via a wikilink in either direction
        (``"link"`` strategy). Results are sorted by connection strength
        (number of shared tags + link presence) descending.

        Args:
            path: Vault-relative path of the source note.
            strategies: Which connection types to use. Defaults to both
                ``{"tag", "link"}``.
            limit: Keep only the *limit* strongest connections. Unbounded by
                default, which is right for in-process retrieval expansion
                (it takes the top few anyway); callers that turn this list
                into per-note work should pass one — see
                :data:`obsearch.server.mcp.MAX_CONNECTED_NOTES`.

        Returns:
            Sorted list of connected vault paths (excludes *path* itself).
        """

        if strategies is None:
            strategies = {"tag", "link"}

        node = self._nodes.get(path)
        if node is None:
            return []

        scores: dict[str, int] = {}

        if "link" in strategies:
            # Direct outlinks and backlinks are strong signals.
            for linked in node.outlinks | node.backlinks:
                scores[linked] = scores.get(linked, 0) + 2

        if "tag" in strategies and node.tags:
            for other_path, other_node in self._nodes.items():
                if other_path == path:
                    continue
                shared = len(node.tags & other_node.tags)
                if shared:
                    scores[other_path] = scores.get(other_path, 0) + shared

        # Tie-break by path so the order — and therefore what a `limit` keeps —
        # is stable across runs rather than dependent on dict insertion order.
        ranked = sorted(scores, key=lambda p: (-scores[p], p))
        return ranked[:limit] if limit is not None else ranked

    def get_note_links(self, path: str, connected_limit: int | None = None) -> NoteLinks | None:
        """Return the link structure of a single note.

        Args:
            path: Vault-relative path of the note.
            connected_limit: Keep only this many of the strongest connected
                paths, flagging the result as truncated when it bites.

        Returns:
            NoteLinks with sorted backlinks/outlinks/tags plus connected
            paths ordered by connection strength, or None if the path is
            not in the graph.
        """

        node = self._nodes.get(path)
        if node is None:
            return None
        connected = self.connected_paths(path, strategies={"tag", "link"})
        return NoteLinks(
            path=path,
            backlinks=sorted(node.backlinks),
            outlinks=sorted(node.outlinks),
            tags=sorted(node.tags),
            connected=(
                connected[:connected_limit] if connected_limit is not None else connected
            ),
            connected_truncated=(
                connected_limit is not None and len(connected) > connected_limit
            ),
        )

    def get_backlink_count(self, path: str) -> int:
        """Return the number of notes that link *to* the given path."""

        node = self._nodes.get(path)
        return len(node.backlinks) if node else 0

    def get_max_backlink_count(self) -> int:
        """Return the highest backlink count across all notes in the vault.

        Used to normalise backlink scores to the 0–1 range. Returns 1 (not 0)
        when the graph is empty or no note has any backlinks so callers can
        divide without a zero-division guard.
        """

        if not self._nodes:
            return 1
        return max((len(n.backlinks) for n in self._nodes.values()), default=1) or 1

    def are_connected(self, path_a: str, path_b: str) -> bool:
        """Return True if the two notes are directly connected.

        Two notes are considered connected when *path_a* links to *path_b*,
        *path_b* links to *path_a*, or they share at least one tag.
        """

        node_a = self._nodes.get(path_a)
        node_b = self._nodes.get(path_b)
        if node_a is None or node_b is None:
            return False
        if path_b in node_a.outlinks or path_a in node_b.outlinks:
            return True
        return bool(node_a.tags & node_b.tags)

    @property
    def is_ready(self) -> bool:
        """Return True if the graph has been built from at least one document."""

        return bool(self._nodes)

    def node_count(self) -> int:
        """Return the number of notes in the graph."""

        return len(self._nodes)
