"""Privacy rules and the engine that enforces them.

Rules are evaluated against a *loaded* document on every request (never
against cached index state), so a note that just became private is
unreachable immediately — a stale index can never leak it.
"""

import fnmatch
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Literal

from obsearch.core.markdown import extract_tags
from obsearch.core.models import VaultDocument

Profile = Literal["public", "full"]

# Frontmatter values treated as "yes" when the flag is not a real boolean.
_TRUTHY_STRINGS = {"true", "yes", "on", "1"}


@dataclass(frozen=True)
class PrivacyRules:
    """Declarative rules marking notes as private.

    Attributes:
        folders: Glob patterns matched against each path segment and the full
            vault-relative POSIX path (same semantics as ignore patterns), so
            ``journal`` hides the folder anywhere and ``people/*`` hides a
            subtree. Matching is case-insensitive: over-matching is the safe
            failure mode for a privacy rule.
        tags: Tag names (without ``#``). A rule matches the exact tag and any
            nested child (rule ``private`` also matches ``private/work``).
            Both frontmatter tags and inline ``#tags`` in the body count.
        frontmatter_flag: Frontmatter key whose truthy value marks the note
            private (default ``private``, i.e. ``private: true``).
    """

    folders: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    frontmatter_flag: str = "private"


class PrivacyEngine:
    """Decide, per request, whether a document may cross the privacy boundary.

    The engine is constructed once with the process profile: a ``public``
    server never returns private notes; a ``full`` server (trusted local
    consumers) returns everything.
    """

    def __init__(self, rules: PrivacyRules | None = None, profile: Profile = "public") -> None:
        """Initialize the engine.

        Args:
            rules: Privacy rules; ``None`` means no note is private.
            profile: ``public`` enforces the rules, ``full`` bypasses them.
        """

        self._rules = rules or PrivacyRules()
        self._profile: Profile = profile

    @property
    def profile(self) -> Profile:
        """Return the process profile this engine enforces."""

        return self._profile

    def allows(self, document: VaultDocument) -> bool:
        """Return whether this document may be served under the current profile.

        Args:
            document: A freshly loaded document (current on-disk state).
        """

        if self._profile == "full":
            return True
        return not self.is_private(document)

    def is_private(self, document: VaultDocument) -> bool:
        """Return whether any rule marks this document private.

        Args:
            document: A freshly loaded document (current on-disk state).
        """

        return (
            self._matches_folder(document.relative_path)
            or self._has_flag(document.frontmatter)
            or self._matches_tag(document)
        )

    def _matches_folder(self, relative_path: str) -> bool:
        if not self._rules.folders:
            return False

        # Case-insensitive on purpose (defense in depth for the slice-6
        # case-bypass finding): a rule cased differently from the on-disk
        # folder must still fire. For a privacy rule, matching too much is
        # the safe failure mode.
        parts = [part.casefold() for part in PurePosixPath(relative_path).parts]
        folded_path = relative_path.casefold()
        for raw_pattern in self._rules.folders:
            pattern = raw_pattern.strip("/").casefold()
            if not pattern:
                continue
            if any(fnmatch.fnmatch(part, pattern) for part in parts):
                return True
            if fnmatch.fnmatch(folded_path, pattern):
                return True
        return False

    def _has_flag(self, frontmatter: dict[str, Any]) -> bool:
        value = frontmatter.get(self._rules.frontmatter_flag)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in _TRUTHY_STRINGS
        if isinstance(value, int):
            return bool(value)
        return False

    def _matches_tag(self, document: VaultDocument) -> bool:
        if not self._rules.tags:
            return False

        note_tags = _document_tags(document)
        for rule in self._rules.tags:
            rule = rule.lstrip("#")
            for tag in note_tags:
                if tag == rule or tag.startswith(rule + "/"):
                    return True
        return False


def _document_tags(document: VaultDocument) -> set[str]:
    """Collect a document's tags from frontmatter and inline ``#tags``."""

    tags: set[str] = set()
    raw = document.frontmatter.get("tags")
    if isinstance(raw, str):
        tags.update(part.strip().lstrip("#") for part in raw.split(","))
    elif isinstance(raw, list):
        tags.update(str(item).strip().lstrip("#") for item in raw)
    tags.update(extract_tags(document.content))
    tags.discard("")
    return tags
