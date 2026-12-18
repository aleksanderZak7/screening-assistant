"""The screening prompt takes the subject of the review only from config.json."""

from typing import Any

from screening_assistant.agent.prompts import build_submit_tool, build_system_prompt
from screening_assistant.core.config import AppConfig, load_config
from tests.conftest import ConfigWriter

PROJECT: dict[str, Any] = {
    "topic": "<Topic of work>",
    "description": "<Project description>",
    "inclusion_criteria": ["<Inclusion criterion>"],
    "exclusion_criteria": ["<Exclusion criterion>"]
}
COLUMNS: list[dict[str, str]] = [{"name": "Column_A", "instruction": "<Column instruction>"}]


def _load(write_config: ConfigWriter, screening_section: dict[str, Any], **changes: Any) -> AppConfig:
    return load_config(write_config({"screening": {**screening_section, **changes}})).screening


def test_prompt_contains_the_project_and_columns_from_the_config(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    prompt: str = build_system_prompt(_load(write_config, screening_section, project=PROJECT, columns=COLUMNS))

    for text in ("<Topic of work>", "<Project description>", "- <Inclusion criterion>", "- <Exclusion criterion>", "\"Column_A\": <Column instruction>"):
        assert text in prompt


def test_submit_tool_has_exactly_the_configured_columns(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    tool: dict[str, Any] = build_submit_tool(_load(write_config, screening_section, columns=COLUMNS))

    columns: dict[str, Any] = tool["function"]["parameters"]["properties"]["columns"]
    assert list(columns["properties"]) == ["Column_A"]
    assert columns["properties"]["Column_A"]["description"] == "<Column instruction>"