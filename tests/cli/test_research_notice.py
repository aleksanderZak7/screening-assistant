"""Commands that read the PDF folder say so when research mode replaces it with the temp folder."""

from pathlib import Path
from typing import Any

import pytest
from click.testing import Result
from typer.testing import CliRunner

from screening_assistant.cli import app as cli
from tests.conftest import ConfigWriter


@pytest.mark.parametrize("command", ["estimate", "trim-pdfs"])
@pytest.mark.parametrize("is_enabled", [True, False])
def test_folder_commands_mention_research_mode(command: str, is_enabled: bool, write_config: ConfigWriter, screening_section: dict[str, Any], tmp_path: Path) -> None:
    config_path: Path = write_config(
        {"research": {"enabled": is_enabled, "query": "TITLE(<keywords>)"}, "screening": screening_section}
    )
    for folder in ("temp", "articles"):
        (config_path.parent / folder).mkdir(exist_ok=True)

    result: Result = CliRunner().invoke(cli.app, [command, str(config_path)]) # type: ignore

    assert result.exit_code == 0, result.output
    assert ("Research mode is on" in result.output) is is_enabled