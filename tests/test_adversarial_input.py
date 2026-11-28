"""Adversarial-input regressions: a hostile or merely mistyped note must not
cost more than a well-formed one.

Every note in a vault is attacker-influenced in the deployments this project
targets — a shared vault, a synced folder, a note pasted from the web. The
budgets here are deliberately loose (about 1s where the fixed code needs
single-digit milliseconds): they exist to catch the 100×–1000× blowups
recorded below, not to police micro-benchmarks, so they stay meaningful on a
loaded CI box.

Measured before the fixes landed, on the repo's own venv:

* ``_HTML_TAG_PATTERN`` on ``"<a" * n`` ran quadratically — 16 KB → 40 ms,
  32 KB → 144 ms, extrapolating to ~10 minutes of CPU for a single note at
  the 2 MB read cap, inside ``VaultGraph.build``.
* A YAML alias bomb in frontmatter amplified ~780,000× through
  ``_flatten_metadata_value``: a 289-byte payload at depth 7 materialised a
  226 MB string in 2.4 s, and each further nesting level multiplies by 9.
* ``tags: [[Meeting Notes]]`` — a wikilink typed into the tags field — parses
  to a *nested list* and crashed ``_normalise_tag`` with ``AttributeError``,
  which escaped ``reindex()`` and wedged search permanently.
"""

import time
from pathlib import Path

import pytest

from obsearch.core.chunking import MAX_METADATA_VALUE_CHARS, MarkdownChunker
from obsearch.core.graph import _HTML_TAG_PATTERN, VaultGraph
from obsearch.core.markdown import parse_frontmatter
from obsearch.core.vault import VaultService
from obsearch.index.manifest import ManifestStore
from obsearch.index.service import IndexService

from conftest import build_server, call_tool

# Loose enough to survive a busy CI runner, tight enough that the recorded
# blowups (2.4 s and rising, 144 ms and rising) fail it.
BUDGET_SECONDS = 1.0


def alias_bomb_frontmatter(depth: int) -> str:
    """Build frontmatter whose YAML aliases expand 9× per nesting level.

    Parsing this is cheap — PyYAML makes aliases *shared references*, so the
    bomb costs ~2 ms and ~0 bytes at parse time and looks harmless in a
    profiler. The blowup only happens downstream, when something calls
    ``str()`` on the shared graph and materialises it. Benchmark the full
    path, never ``parse_frontmatter`` alone.
    """

    lines = ['a: &a ["x","x","x","x","x","x","x","x","x"]']
    previous = "a"
    for offset in range(depth):
        current = chr(ord("b") + offset)
        lines.append(f"{current}: &{current} [" + ",".join([f"*{previous}"] * 9) + "]")
        previous = current
    return "---\n" + "\n".join(lines) + "\n---\n\n# Bomb\n\nBody.\n"


def markup_bomb_note(size_bytes: int) -> str:
    """Build a note of pathological HTML-ish markup: many tag *starts*, no ends.

    Each ``<`` opens a candidate match that the old pattern scanned to
    end-of-input before failing, which is where the quadratic came from.
    """

    return "# Markup\n\n" + "<a" * (size_bytes // 2)


@pytest.fixture
def vault_dir(tmp_path: Path) -> Path:
    vault = tmp_path / "vault"
    vault.mkdir()
    (vault / "Normal.md").write_text("# Normal\n\nOrdinary prose.\n", encoding="utf-8")
    return vault


class TestYamlAliasBomb:
    """Frontmatter aliases have no legitimate use in Obsidian; reject them."""

    def test_bomb_frontmatter_parses_to_nothing(self):
        # The loader raises, and parse_frontmatter's existing catch-all turns
        # that into "this note has no frontmatter" — the right failure mode:
        # the note still indexes, it just carries no metadata.
        assert parse_frontmatter(alias_bomb_frontmatter(depth=7)) == {}

    def test_bomb_note_scans_and_chunks_within_budget(self, vault_dir):
        # Depth 7 rather than the depth 9 that OOM-kills: a regression here
        # must fail the budget cleanly instead of taking the runner down with
        # it. Depth 7 already costs 2.4 s and 226 MB unfixed.
        (vault_dir / "Bomb.md").write_text(
            alias_bomb_frontmatter(depth=7), encoding="utf-8"
        )
        service = VaultService(vault_dir)
        chunker = MarkdownChunker()

        started = time.perf_counter()
        documents = service.scan_documents()
        for document in documents:
            chunker.chunk_document(document)
        elapsed = time.perf_counter() - started

        assert elapsed < BUDGET_SECONDS
        assert {doc.relative_path for doc in documents} == {"Bomb.md", "Normal.md"}

    def test_ordinary_frontmatter_is_untouched(self):
        # The guard rejects aliases, not YAML: everything an Obsidian user
        # actually writes must keep parsing identically.
        parsed = parse_frontmatter(
            "---\n"
            "title: My Note\n"
            "tags: [alpha, beta]\n"
            "private: true\n"
            "count: 3\n"
            "nested:\n"
            "  key: value\n"
            "---\n\nBody\n"
        )

        assert parsed == {
            "title": "My Note",
            "tags": ["alpha", "beta"],
            "private": True,
            "count": 3,
            "nested": {"key": "value"},
        }


class TestMetadataValueCap:
    """Defence in depth: no single frontmatter field may bloat chunk metadata."""

    def test_over_long_frontmatter_value_is_truncated(self, vault_dir):
        long_value = "x" * (MAX_METADATA_VALUE_CHARS * 4)
        (vault_dir / "Long.md").write_text(
            f"---\nsummary: {long_value}\n---\n\n# Long\n\nBody.\n", encoding="utf-8"
        )
        document = next(
            doc
            for doc in VaultService(vault_dir).scan_documents()
            if doc.relative_path == "Long.md"
        )

        chunk = MarkdownChunker().chunk_document(document)[0]

        assert len(chunk.metadata["fm_summary"]) <= MAX_METADATA_VALUE_CHARS


class TestMarkupReDoS:
    """The HTML-stripping pass must be linear in note size."""

    def test_graph_build_on_pathological_markup_is_fast(self, vault_dir):
        # 256 KB shows the quadratic unmistakably (the old pattern needed
        # ~9 s here) while keeping the suite fast.
        (vault_dir / "Markup.md").write_text(markup_bomb_note(256_000), encoding="utf-8")
        documents = VaultService(vault_dir).scan_documents()
        graph = VaultGraph()

        started = time.perf_counter()
        graph.build(documents)
        elapsed = time.perf_counter() - started

        assert elapsed < BUDGET_SECONDS
        assert graph.node_count() == 2

    @pytest.mark.parametrize(
        ("markup", "expected"),
        [
            # The reason the pattern exists: hex colours inside HTML attributes
            # must not survive to be misread as #tags by the inline-tag regex.
            ('<mark style="background: #ADCCFFA6;">hi</mark>', " hi "),
            ("<br/>", " "),
            # Bare comparison operators are prose, not markup.
            ("a < b and c > d", "a < b and c > d"),
            ('<div class="x">#tag</div>', " #tag "),
        ],
    )
    def test_html_tag_pattern_still_strips_what_it_must(self, markup, expected):
        # Pins the behaviour the graph.py comment describes, so a future
        # "simplification" of the pattern cannot silently reintroduce either
        # the quadratic or a #hexcolor leak.
        assert _HTML_TAG_PATTERN.sub(" ", markup) == expected


class TestMalformedTags:
    """A non-string `tags` value is a typo an Obsidian user can plausibly make."""

    @pytest.fixture
    def vault_with_bad_tags(self, vault_dir: Path) -> Path:
        # `[[Meeting Notes]]` is a wikilink written into the tags field; YAML
        # reads it as a nested list. The dict form is what an alias bomb
        # produces. Both used to crash the graph build.
        (vault_dir / "BadTags.md").write_text(
            "---\ntags: [[Meeting Notes]]\n---\n\n# Bad\n\nBody.\n", encoding="utf-8"
        )
        (vault_dir / "WorseTags.md").write_text(
            "---\ntags:\n  - {a: b}\n  - realtag\n---\n\n# Worse\n\nBody.\n",
            encoding="utf-8",
        )
        return vault_dir

    def test_graph_build_survives_non_string_tags(self, vault_with_bad_tags):
        documents = VaultService(vault_with_bad_tags).scan_documents()
        graph = VaultGraph()

        graph.build(documents)

        assert graph.node_count() == 3
        # The junk values are dropped, not str()-coerced into a tag like
        # "['meeting notes']" that would then match nothing and pollute the
        # tag index.
        assert graph.get_note_links("BadTags.md").tags == []
        assert graph.get_note_links("WorseTags.md").tags == ["realtag"]

    def test_reindex_is_repeatable_after_a_malformed_note(
        self, vault_with_bad_tags, tmp_path
    ):
        # The regression that proves the permanent wedge is gone: the crash
        # used to escape reindex() *before* `_built` was set, so ensure_ready()
        # re-ran and re-crashed on every later call, taking search down too.
        index = IndexService(
            VaultService(vault_with_bad_tags),
            ManifestStore(tmp_path / "index" / "manifest.json"),
        )

        first = index.reindex()
        second = index.reindex()

        assert first["files"] == 3
        assert second["files"] == 3
        assert index.status()["bm25_ready"] is True

    def test_search_still_works_with_a_malformed_note_in_the_vault(
        self, vault_with_bad_tags, tmp_path
    ):
        mcp = build_server(
            VaultService(vault_with_bad_tags), tmp_path / "index" / "manifest.json"
        )

        assert "Normal.md" in call_tool(mcp, "search_vault", {"query": "ordinary prose"})
