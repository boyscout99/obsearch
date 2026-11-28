"""Markdown parsing utilities."""

import re

import yaml

_FRONTMATTER_PATTERN = re.compile(r"^---\n.*?\n---\n?", re.DOTALL)
_HEADING_PATTERN = re.compile(r"^\s{0,3}#\s+(?P<title>.+?)\s*$", re.MULTILINE)
# Matches [[target]] and [[target|alias]] — captures the target part only.
_WIKILINK_PATTERN = re.compile(r"\[\[([^\[\]|#]+?)(?:[|#][^\[\]]*)?\]\]")


class _NoAliasLoader(yaml.SafeLoader):
    """SafeLoader that refuses YAML anchors/aliases (``&a`` / ``*a``).

    ``safe_load`` already blocks arbitrary object instantiation, but it
    happily expands aliases — and PyYAML resolves them as *shared
    references*, so a nested alias bomb parses in milliseconds and occupies
    almost no memory. The cost only lands later, when something stringifies
    the shared graph: a 289-byte frontmatter block at nesting depth 7
    materialises a 226 MB string, and every further level multiplies by nine.
    Since the scan and every serve-time recheck re-parse the note, one such
    file is a repeatable OOM.

    Obsidian has no use for anchors in frontmatter, so rejecting them outright
    is cheaper and more durable than trying to bound their expansion.
    """

    # Signature and name are PyYAML's, not ours.
    def compose_node(self, parent, index):
        if self.check_event(yaml.events.AliasEvent):
            raise yaml.YAMLError("YAML aliases are not permitted in frontmatter")
        return super().compose_node(parent, index)


def parse_frontmatter(text: str) -> dict:
    """Extract YAML frontmatter from a Markdown document as a dict. Returns {} if none."""
    match = re.match(r"^---\n(.*?)\n---\n?", text, re.DOTALL)
    if not match:
        return {}
    try:
        # `yaml.load` with an explicit loader, not `yaml.unsafe_load`:
        # _NoAliasLoader derives from SafeLoader, so this is safe_load plus an
        # alias refusal.
        result = yaml.load(match.group(1), Loader=_NoAliasLoader)
        return result if isinstance(result, dict) else {}
    except Exception:
        # Unparseable (or alias-bearing) frontmatter degrades to "this note has
        # no metadata" rather than failing the note: it still gets indexed and
        # stays searchable by its body.
        return {}


def strip_frontmatter(text: str) -> str:
    """Remove YAML frontmatter from a Markdown document.

    Args:
        text: Raw Markdown content.

    Returns:
        Markdown content without leading frontmatter.
    """

    return _FRONTMATTER_PATTERN.sub("", text, count=1)


def normalize_markdown(text: str) -> str:
    """Normalize Markdown whitespace for chunking and embedding.

    Args:
        text: Raw or parsed Markdown text.

    Returns:
        Normalized text with compact blank lines.
    """

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def extract_wikilinks(text: str) -> list[str]:
    """Extract outgoing Obsidian wikilink targets from a Markdown document.

    Parses ``[[target]]`` and ``[[target|alias]]`` patterns from the note body
    *after* frontmatter has been stripped.  Only the link target is returned
    (the alias and heading anchors ``#...`` are discarded).  Duplicate targets
    are deduplicated while preserving first-occurrence order.

    Args:
        text: Markdown content with frontmatter already removed.

    Returns:
        Ordered, deduplicated list of wikilink target strings (e.g.
        ``["Meeting Notes", "Project MINT"]``).
    """

    seen: set[str] = set()
    results: list[str] = []
    for match in _WIKILINK_PATTERN.finditer(text):
        target = match.group(1).strip()
        if target and target not in seen:
            seen.add(target)
            results.append(target)
    return results


def extract_tags(text: str) -> list[str]:
    """Extract inline Obsidian tags (``#tag``) from note body text.

    Tags inside code blocks or the frontmatter are not extracted here — use
    the ``tags`` frontmatter field for those.  Only tags starting with a letter
    or digit are returned (skips Markdown heading ``#``).

    Args:
        text: Markdown content with frontmatter already removed.

    Returns:
        Ordered, deduplicated list of tag strings without the leading ``#``
        (e.g. ``["project/MINT", "daily"]``).
    """

    seen: set[str] = set()
    results: list[str] = []
    for match in re.finditer(r"(?<!\w)#([A-Za-z0-9][A-Za-z0-9/_-]*)", text):
        tag = match.group(1)
        if tag not in seen:
            seen.add(tag)
            results.append(tag)
    return results


def extract_title(markdown_text: str, fallback: str) -> str:
    """Extract a title from the first H1 or fall back to the filename stem.

    Args:
        markdown_text: Parsed Markdown content.
        fallback: Default title if no heading exists.

    Returns:
        A best-effort title string.
    """

    match = _HEADING_PATTERN.search(markdown_text)
    if match:
        return match.group("title").strip()
    return fallback
