"""Shared fixtures: minimal valid config.json content and a helper that writes it."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

ConfigWriter = Callable[[dict[str, Any]], Path]


@pytest.fixture
def screening_section() -> dict[str, Any]:
    """The smallest valid "screening" section (no network, no secrets)."""
    return {
        "articles_dir": "articles",
        "output_file": "output/screening.xlsx",
        "llm": {"provider": "anthropic", "model": "claude-opus-5-5"},
        "project": {"topic": "Test topic"},
        "columns": [{"name": "Dataset", "instruction": "Which data were used?"}]
    }


@pytest.fixture
def write_config(tmp_path: Path) -> ConfigWriter:
    """Write a config.json into a temporary folder and return its path."""
    def write(content: dict[str, Any]) -> Path:
        config_path: Path = tmp_path / "config.json"
        config_path.write_text(json.dumps(content), encoding="utf-8")
        return config_path

    return write