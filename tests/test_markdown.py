"""Tests for Markdown parsing helpers."""

import unittest

from obsearch.core.markdown import (
    extract_tags,
    extract_title,
    extract_wikilinks,
    normalize_markdown,
    parse_frontmatter,
    strip_frontmatter,
)


class MarkdownHelpersTestCase(unittest.TestCase):
    """Validate Markdown parsing helpers."""

    def test_strip_frontmatter_removes_yaml_header(self) -> None:
        """Frontmatter should be removed from Markdown content."""

        content = "---\ntitle: Sample\n---\n# Heading\nBody"
        self.assertEqual(strip_frontmatter(content), "# Heading\nBody")

    def test_parse_frontmatter_returns_dict(self) -> None:
        content = "---\ntags: [finance]\ntitle: Sample\n---\n# Heading\n"
        self.assertEqual(parse_frontmatter(content), {"tags": ["finance"], "title": "Sample"})

    def test_parse_frontmatter_missing_returns_empty(self) -> None:
        self.assertEqual(parse_frontmatter("# Heading\nBody"), {})

    def test_parse_frontmatter_invalid_yaml_returns_empty(self) -> None:
        self.assertEqual(parse_frontmatter("---\n: [broken\n---\n"), {})

    def test_extract_title_prefers_first_heading(self) -> None:
        """The first H1 should be used as the title."""

        content = "# Meeting Notes\n## Agenda"
        self.assertEqual(extract_title(content, fallback="fallback"), "Meeting Notes")

    def test_normalize_markdown_compacts_blank_lines(self) -> None:
        """Repeated blank lines should be collapsed."""

        content = "Line 1\n\n\n\nLine 2\r\n\r\nLine 3"
        self.assertEqual(normalize_markdown(content), "Line 1\n\nLine 2\n\nLine 3")


class ExtractWikilinksTestCase(unittest.TestCase):
    """Tests for extract_wikilinks()."""

    def test_plain_wikilink(self) -> None:
        links = extract_wikilinks("See also [[Meeting Notes]] for details.")
        self.assertEqual(links, ["Meeting Notes"])

    def test_aliased_wikilink_returns_target(self) -> None:
        """Alias after | should be ignored; only target is returned."""
        links = extract_wikilinks("[[Project MINT|MINT]] is active.")
        self.assertEqual(links, ["Project MINT"])

    def test_heading_anchor_stripped(self) -> None:
        """Heading anchors (#section) should be stripped from targets."""
        links = extract_wikilinks("[[Daily Notes#2026-05-15]]")
        self.assertEqual(links, ["Daily Notes"])

    def test_multiple_links_deduped(self) -> None:
        links = extract_wikilinks("[[A]] and [[B]] and [[A]] again.")
        self.assertEqual(links, ["A", "B"])

    def test_no_links(self) -> None:
        links = extract_wikilinks("Just plain text, no links here.")
        self.assertEqual(links, [])

    def test_empty_string(self) -> None:
        links = extract_wikilinks("")
        self.assertEqual(links, [])

    def test_links_in_code_block_not_excluded(self) -> None:
        """Links inside code blocks are technically matched (acceptable tradeoff)."""
        text = "```\n[[InCodeBlock]]\n```\n[[Outside]]"
        links = extract_wikilinks(text)
        # At minimum [[Outside]] should appear; [[InCodeBlock]] may or may not.
        self.assertIn("Outside", links)

    def test_order_preserved(self) -> None:
        links = extract_wikilinks("[[C]] [[A]] [[B]]")
        self.assertEqual(links, ["C", "A", "B"])


class ExtractTagsTestCase(unittest.TestCase):
    """Tests for extract_tags()."""

    def test_simple_tag(self) -> None:
        tags = extract_tags("Some text with #daily tag.")
        self.assertIn("daily", tags)

    def test_hierarchical_tag(self) -> None:
        tags = extract_tags("Working on #project/MINT today.")
        self.assertIn("project/MINT", tags)

    def test_markdown_heading_not_a_tag(self) -> None:
        tags = extract_tags("# This is a heading")
        self.assertEqual(tags, [])

    def test_no_tags(self) -> None:
        tags = extract_tags("No tags here at all.")
        self.assertEqual(tags, [])

    def test_deduplication(self) -> None:
        tags = extract_tags("#daily note and #daily reminder")
        self.assertEqual(tags.count("daily"), 1)


if __name__ == "__main__":
    unittest.main()
