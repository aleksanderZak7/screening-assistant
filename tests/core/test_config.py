"""Loading config.json: the research and screening sections, research mode and path resolution."""

from pathlib import Path
from typing import Any

import pytest

from screening_assistant.core.config import (
    DEFAULT_RESEARCH_MAX_RESULTS,
    RESEARCH_TEMP_DIR_NAME,
    ConfigFile,
    ResearchConfig,
    load_config,
    research_temp_dir,
)
from screening_assistant.core.errors import ConfigError
from screening_assistant.core.settings import EnvironmentSettings
from screening_assistant.repositories.result_repository import compute_config_fingerprint
from tests.conftest import ConfigWriter

QUERY: str = "TITLE-ABS-KEY(test AND topic)"


def test_missing_research_section_means_research_is_off(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config({"screening": screening_section})

    config: ConfigFile = load_config(config_path)

    assert config.research.enabled is False
    assert config.research.max_results == DEFAULT_RESEARCH_MAX_RESULTS
    assert config.screening.articles_dir == config_path.parent / "articles"


def test_research_disabled_keeps_the_screening_articles_dir(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config({"research": {"enabled": False}, "screening": screening_section})

    config: ConfigFile = load_config(config_path)
    assert config.screening.articles_dir == config_path.parent / "articles"


def test_research_enabled_replaces_articles_dir_with_temp_next_to_config(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config({"research": {"enabled": True, "query": QUERY}, "screening": screening_section})

    config: ConfigFile = load_config(config_path)
    expected: Path = config_path.resolve().parent / RESEARCH_TEMP_DIR_NAME
    assert config.screening.articles_dir == expected
    assert config.screening.articles_dir.is_absolute()
    assert research_temp_dir(config_path) == expected


def test_research_enabled_does_not_create_the_temp_folder_on_load(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config({"research": {"enabled": True, "query": QUERY}, "screening": screening_section})

    load_config(config_path)

    assert not research_temp_dir(config_path).exists()


def test_research_output_file_is_resolved_against_the_config_folder(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config(
        {"research": {"output_file": "out/research.xlsx"}, "screening": screening_section}
    )

    config: ConfigFile = load_config(config_path)
    assert config.research.output_file == (config_path.parent / "out" / "research.xlsx").resolve()


def test_prescreen_rules_are_loaded(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    research: dict[str, Any] = {
        "enabled": True,
        "query": QUERY,
        "prescreen": {"context": "What we look for", "accept": ['a', 'b'], "skip": ['c']}
    }
    config_path: Path = write_config({"research": research, "screening": screening_section})

    config: ConfigFile = load_config(config_path)

    assert config.research.prescreen.context == "What we look for"
    assert config.research.prescreen.accept == ('a', 'b')
    assert config.research.prescreen.skip == ('c',)


def test_research_enabled_without_query_is_rejected(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config({"research": {"enabled": True, "query": "  "}, "screening": screening_section})

    with pytest.raises(ConfigError, match="research.query is required"):
        load_config(config_path)


@pytest.mark.parametrize(
    ("research", "message"),
    [
        ({"unknown_key": 1}, "unknown_key"),
        ({"max_results": 0}, "max_results"),
        ({"max_pdf_mb": 0}, "max_pdf_mb"),
        ({"output_file": "research.csv"}, ".xlsx"),
        ({"prescreen": {"include": []}}, "include")
    ],
)
def test_invalid_research_settings_are_rejected(write_config: ConfigWriter, screening_section: dict[str, Any], research: dict[str, Any], message: str) -> None:
    config_path: Path = write_config({"research": research, "screening": screening_section})

    with pytest.raises(ConfigError, match=message):
        load_config(config_path)


def test_unknown_top_level_section_is_rejected(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config({"screening": screening_section, "extra": {}})

    with pytest.raises(ConfigError, match="extra"):
        load_config(config_path)


def test_old_flat_layout_gets_a_migration_hint(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    config_path: Path = write_config(screening_section)

    with pytest.raises(ConfigError, match="old layout"):
        load_config(config_path)


def test_missing_screening_section_is_rejected(write_config: ConfigWriter) -> None:
    config_path: Path = write_config({"research": {"enabled": False}})

    with pytest.raises(ConfigError, match="screening"):
        load_config(config_path)


def test_non_object_json_is_rejected(tmp_path: Path) -> None:
    config_path: Path = tmp_path / "config.json"
    config_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ConfigError, match="JSON object"):
        load_config(config_path)


def test_missing_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "missing.json")


def test_research_section_does_not_change_the_screening_fingerprint(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    without_research: str = compute_config_fingerprint(load_config(write_config({"screening": screening_section})).screening)
    research: dict[str, Any] = {"enabled": True, "query": QUERY, "prescreen": {"context": 'x'}}

    with_research: str = compute_config_fingerprint(
        load_config(write_config({"research": research, "screening": screening_section})).screening
    )

    assert with_research == without_research


@pytest.mark.parametrize(
    ("configured", "environment", "expected"),
    [
        ("config-key", "env-key", "config-key"),
        ("  ", "env-key", "env-key"),
        (None, None, None)
    ],
)
def test_openalex_key_comes_from_config_then_environment(configured: str | None, environment: str | None, expected: str | None) -> None:
    research = ResearchConfig(openalex_api_key=configured)

    key: str | None = research.resolve_openalex_api_key(EnvironmentSettings(openalex_api_key=environment))

    assert key == expected


@pytest.mark.parametrize("file_name", ["config.json", "config.example.json"])
def test_repository_config_files_use_the_sectioned_layout(file_name: str) -> None:
    config_path: Path = Path(__file__).resolve().parents[2] / file_name
    if not config_path.exists():
        pytest.skip(f"{file_name} is not present")

    config: ConfigFile = load_config(config_path)
    assert config.screening.columns