"""Tests for XDG config loading."""

from pathlib import Path

import pytest

from obsearch.config import DEFAULT_IGNORE_PATTERNS, load_config
from obsearch.privacy import PrivacyRules


@pytest.fixture
def config_home(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    return tmp_path / "obsearch"


def _write_config(config_home: Path, body: str) -> None:
    config_home.mkdir(parents=True)
    (config_home / "config.toml").write_text(body, encoding="utf-8")


def test_load_config_reads_vault_section(config_home: Path):
    _write_config(
        config_home,
        '[vault]\npath = "/somewhere/vault"\nname = "notes"\nignore_patterns = ["Templates"]\n',
    )

    config = load_config()

    assert config.vault_path == Path("/somewhere/vault")
    assert config.vault_name == "notes"
    assert config.ignore_patterns == ["Templates"]


def test_load_config_defaults(config_home: Path):
    _write_config(config_home, '[vault]\npath = "/somewhere/vault"\n')

    config = load_config()

    assert config.vault_name is None
    assert config.ignore_patterns == DEFAULT_IGNORE_PATTERNS


def test_load_config_reads_privacy_section(config_home: Path):
    _write_config(
        config_home,
        '[vault]\npath = "/somewhere/vault"\n\n'
        '[privacy]\nfolders = ["journal", "people/*"]\ntags = ["private"]\n'
        'frontmatter_flag = "confidential"\n',
    )

    config = load_config()

    assert config.privacy_rules == PrivacyRules(
        folders=["journal", "people/*"],
        tags=["private"],
        frontmatter_flag="confidential",
    )


def test_privacy_section_defaults_to_no_rules(config_home: Path):
    _write_config(config_home, '[vault]\npath = "/somewhere/vault"\n')

    assert load_config().privacy_rules == PrivacyRules()


def test_vault_override_wins_and_makes_file_optional(config_home: Path):
    config = load_config(vault_override=Path("/cli/vault"))

    assert config.vault_path == Path("/cli/vault")


def test_missing_vault_raises_with_instructions(config_home: Path):
    with pytest.raises(FileNotFoundError, match="No vault configured"):
        load_config()


def test_retrieval_floor_defaults_to_auto(config_home: Path):
    """Unset means "use whatever was calibrated for the loaded model"."""

    _write_config(config_home, '[vault]\npath = "/somewhere/vault"\n')

    assert load_config().retrieval.dense_relevance_floor == "auto"


def test_retrieval_floor_accepts_a_number_or_off(config_home: Path):
    _write_config(
        config_home,
        '[vault]\npath = "/somewhere/vault"\n\n'
        "[retrieval]\ndense_relevance_floor = 0.35\n",
    )
    assert load_config().retrieval.dense_relevance_floor == 0.35

    (config_home / "config.toml").write_text(
        '[vault]\npath = "/somewhere/vault"\n\n'
        '[retrieval]\ndense_relevance_floor = "off"\n',
        encoding="utf-8",
    )
    assert load_config().retrieval.dense_relevance_floor == "off"


def test_unknown_retrieval_floor_is_rejected(config_home: Path):
    """A typo must not silently disable the behaviour it was meant to set."""

    _write_config(
        config_home,
        '[vault]\npath = "/somewhere/vault"\n\n'
        '[retrieval]\ndense_relevance_floor = "high"\n',
    )

    with pytest.raises(ValueError, match="dense_relevance_floor"):
        load_config()
