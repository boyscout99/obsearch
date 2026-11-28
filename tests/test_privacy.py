"""Unit tests for the privacy engine: every rule type and the profile switch."""

from datetime import UTC, datetime

import pytest

from obsearch.core.models import VaultDocument
from obsearch.privacy import PrivacyEngine, PrivacyRules


def make_doc(
    relative_path: str = "note.md",
    content: str = "# Note\n\nBody.",
    frontmatter: dict | None = None,
) -> VaultDocument:
    return VaultDocument(
        relative_path=relative_path,
        absolute_path=f"/vault/{relative_path}",
        title="Note",
        content=content,
        raw_content=content,
        content_hash="0" * 64,
        modified_at=datetime.now(tz=UTC),
        frontmatter=frontmatter or {},
    )


class TestFolderRules:
    @pytest.mark.parametrize(
        "path",
        [
            "journal/2026-07-06.md",
            "journal/2026/July/day.md",  # nested under the folder
            "archive/journal/old.md",  # folder segment anywhere in the path
        ],
    )
    def test_folder_name_matches_anywhere(self, path):
        engine = PrivacyEngine(PrivacyRules(folders=["journal"]))
        assert engine.is_private(make_doc(path))

    def test_trailing_slash_is_normalized(self):
        engine = PrivacyEngine(PrivacyRules(folders=["journal/"]))
        assert engine.is_private(make_doc("journal/day.md"))

    def test_glob_pattern_on_full_path(self):
        engine = PrivacyEngine(PrivacyRules(folders=["people/*"]))
        assert engine.is_private(make_doc("people/Alice.md"))
        assert engine.is_private(make_doc("people/family/Bob.md"))

    def test_non_matching_folder_is_public(self):
        engine = PrivacyEngine(PrivacyRules(folders=["journal"]))
        assert not engine.is_private(make_doc("projects/journal-app.md"))

    @pytest.mark.parametrize(
        ("rule", "path"),
        [
            ("Journal", "journal/day.md"),  # rule cased unlike the folder
            ("journal", "Journal/day.md"),
            ("people/*", "People/Alice.md"),
        ],
    )
    def test_folder_rule_matches_case_insensitively(self, rule, path):
        # Defense in depth for the slice-6 case-bypass finding: over-matching
        # is the safe failure mode for a privacy rule.
        engine = PrivacyEngine(PrivacyRules(folders=[rule]))
        assert engine.is_private(make_doc(path))


class TestTagRules:
    def test_frontmatter_tag_list(self):
        engine = PrivacyEngine(PrivacyRules(tags=["private"]))
        assert engine.is_private(make_doc(frontmatter={"tags": ["private"]}))

    def test_frontmatter_tag_string_comma_separated(self):
        engine = PrivacyEngine(PrivacyRules(tags=["private"]))
        assert engine.is_private(make_doc(frontmatter={"tags": "work, private"}))

    def test_inline_body_tag(self):
        engine = PrivacyEngine(PrivacyRules(tags=["private"]))
        assert engine.is_private(make_doc(content="# Note\n\nSecret stuff #private here."))

    def test_nested_tag_matches_parent_rule(self):
        engine = PrivacyEngine(PrivacyRules(tags=["private"]))
        assert engine.is_private(make_doc(frontmatter={"tags": ["private/health"]}))

    def test_rule_with_hash_prefix_is_accepted(self):
        engine = PrivacyEngine(PrivacyRules(tags=["#private"]))
        assert engine.is_private(make_doc(frontmatter={"tags": ["private"]}))

    def test_unrelated_tag_is_public(self):
        engine = PrivacyEngine(PrivacyRules(tags=["private"]))
        assert not engine.is_private(make_doc(frontmatter={"tags": ["privateer"]}))


class TestFrontmatterFlag:
    @pytest.mark.parametrize("value", [True, "true", "Yes", 1])
    def test_truthy_flag_values(self, value):
        engine = PrivacyEngine(PrivacyRules())
        assert engine.is_private(make_doc(frontmatter={"private": value}))

    @pytest.mark.parametrize("value", [False, "false", "no", 0, None])
    def test_falsy_flag_values(self, value):
        engine = PrivacyEngine(PrivacyRules())
        assert not engine.is_private(make_doc(frontmatter={"private": value}))

    def test_custom_flag_key(self):
        engine = PrivacyEngine(PrivacyRules(frontmatter_flag="confidential"))
        assert engine.is_private(make_doc(frontmatter={"confidential": True}))
        assert not engine.is_private(make_doc(frontmatter={"private": True}))


class TestProfiles:
    def test_full_profile_allows_private_notes(self):
        engine = PrivacyEngine(PrivacyRules(folders=["journal"]), profile="full")
        doc = make_doc("journal/day.md")
        assert engine.is_private(doc)  # rules still classify it...
        assert engine.allows(doc)  # ...but the full profile serves it

    def test_public_profile_blocks_private_notes(self):
        engine = PrivacyEngine(PrivacyRules(folders=["journal"]), profile="public")
        assert not engine.allows(make_doc("journal/day.md"))
        assert engine.allows(make_doc("projects/plan.md"))

    def test_no_rules_means_nothing_private(self):
        engine = PrivacyEngine(None, profile="public")
        assert engine.allows(make_doc(frontmatter={"tags": ["anything"]}))
