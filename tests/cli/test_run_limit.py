"""The default of `run --limit`: 100 kept articles in research mode, every PDF in plain screening."""

from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from screening_assistant.cli import app as cli
from screening_assistant.domain.candidate import ResearchSummary
from screening_assistant.domain.result import RunSummary
from screening_assistant.services.research_service import ResearchOptions
from screening_assistant.services.screening_service import RunOptions, ScreeningService
from tests.conftest import ConfigWriter


@pytest.mark.parametrize(("arguments", "expected"), [([], 100), (["--limit", '5'], 5), (["--limit", "250"], 250)])
def test_research_limit(arguments: list[str], expected: int, write_config: ConfigWriter, screening_section: dict[str, Any],
                        monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[ResearchOptions] = []

    async def fake_research(*args: Any) -> ResearchSummary:
        received.append(args[-1])
        return ResearchSummary(started_at=datetime.now(), limit=args[-1].limit)

    monkeypatch.setenv("SCOPUS_API_KEY", "test")
    monkeypatch.setattr(cli, "_research", fake_research)
    config_path: Path = write_config({"research": {"enabled": True, "query": "TITLE(x)"}, "screening": screening_section})

    result = CliRunner().invoke(cli.app, ["run", str(config_path), "--stop-after", "search", *arguments])

    assert result.exit_code == 0, result.output
    assert [options.limit for options in received] == [expected]


def test_plain_screening_has_no_default_limit(write_config: ConfigWriter, screening_section: dict[str, Any],
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    received: list[RunOptions] = []

    async def fake_run(self: ScreeningService, options: RunOptions) -> RunSummary:
        received.append(options)
        return RunSummary(started_at=datetime.now())

    monkeypatch.setattr(ScreeningService, "run", fake_run)
    monkeypatch.setattr(cli, "_build_assessor", lambda *args: None)

    result = CliRunner().invoke(cli.app, ["run", str(write_config({"screening": screening_section}))])

    assert result.exit_code == 0, result.output
    assert [options.limit for options in received] == [None]


def test_download_needs_an_openalex_key(write_config: ConfigWriter, screening_section: dict[str, Any],
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SCOPUS_API_KEY", "test")
    monkeypatch.setenv("OPENALEX_API_KEY", '')
    research: dict[str, Any] = {"enabled": True, "query": "TITLE(x)", "prescreen": {"context": "<Description of the review>"}}

    result = CliRunner().invoke(cli.app, ["run", str(write_config({"research": research, "screening": screening_section}))])

    assert result.exit_code == cli.EXIT_USAGE_ERROR
    assert "OpenAlex API key" in result.output
