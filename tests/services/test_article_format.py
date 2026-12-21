"""screening.input.format: every engine sends the article as text by default, or as a PDF."""

import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest

from screening_assistant.core.config import AppConfig, ArticleFormat, load_config
from screening_assistant.core.errors import ArticleProcessingError, ConfigError
from screening_assistant.domain.result import ArticleResult
from screening_assistant.llm.messages import ChatMessage, ChatResponse, ToolCall, ToolDefinition
from screening_assistant.mcp_server.screening_tools import build_screening_instructions
from screening_assistant.repositories.result_repository import JsonResultRepository, compute_config_fingerprint
from screening_assistant.services import claude_code_assessor
from screening_assistant.services.claude_cli import CliOutcome
from screening_assistant.services.claude_code_assessor import ClaudeCodeAssessor
from screening_assistant.services.estimate_service import estimate_run
from screening_assistant.services.screening_service import AgentAssessor, build_server_parameters
from screening_assistant.services.trim_service import export_trimmed_pdfs
from tests.conftest import ConfigWriter

ARTICLE: str = "article.pdf"
SENTENCE: str = "The study describes the method and reports what was measured in every group."


class SubmittingClient:
    """A model that submits a valid assessment at once and keeps what it was sent."""

    def __init__(self) -> None:
        self.messages: list[ChatMessage] = []

    async def complete(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> ChatResponse:
        self.messages = list(messages)
        quote: dict[str, Any] = {"text": SENTENCE, "page": 1}
        assessment: dict[str, Any] = {
            "title": "Title", "publisher": "Publisher", "year": None, "doi": None, "summary": "Summary.",
            "abstract": None, "keywords": None, "agent_keywords": ["one"], "decision": "accepted",
            "decision_rationale": "Because.", "decision_quotes": [quote], "confidence": "high",
            "columns": {"Dataset": {"description": "Samples.", "quotes": [quote]}}
        }
        return ChatResponse(content=None, tool_calls=(ToolCall("1", "submit_assessment", json.dumps(assessment)),))


def _config_path(write_config: ConfigWriter, section: dict[str, Any], article_format: str | None) -> Path:
    if article_format is not None:
        section["input"] = {"format": article_format}
    config_path: Path = write_config({"screening": section})
    folder: Path = config_path.parent / "articles"
    folder.mkdir(exist_ok=True)
    with pymupdf.open() as pdf:
        pdf.new_page().insert_textbox((50, 60, 545, 300), f"{SENTENCE} " * 4, fontsize=11)
        pdf.save(folder / ARTICLE)
    return config_path


def test_text_is_the_default_and_other_formats_are_refused(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    assert load_config(_config_path(write_config, screening_section, None)).screening.input.format == ArticleFormat.TEXT
    with pytest.raises(ConfigError):
        load_config(_config_path(write_config, screening_section, "auto"))


@pytest.mark.slow
@pytest.mark.parametrize("article_format", ["text", "pdf"])
async def test_agent_gets_the_article_in_the_chosen_format(article_format: str, write_config: ConfigWriter,
                                                           screening_section: dict[str, Any]) -> None:
    """With the real MCP server process, so anything printed to its stdout would break the test."""
    config: AppConfig = load_config(_config_path(write_config, screening_section, article_format)).screening
    client = SubmittingClient()

    async with AgentAssessor(config, client, build_server_parameters(config)) as assessor:
        result: ArticleResult = await assessor.assess(ARTICLE, config.articles_dir / ARTICLE)

    parts: list[dict[str, Any]] = client.messages[1]["content"]
    assert [part["type"] for part in parts] == (["text", "text"] if article_format == "text" else ["text", "file"])
    assert (SENTENCE in parts[1].get("text", '')) is (article_format == "text")
    assert result.assessment is not None
    assert all(quote.is_verified for quote in result.assessment.all_quotes())


@pytest.mark.parametrize("article_format", ["text", "pdf"])
async def test_claude_code_gets_the_article_in_the_chosen_format(article_format: str, write_config: ConfigWriter,
                                                                 screening_section: dict[str, Any],
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    screening_section["llm"]["provider"] = "claude_code"
    config_path: Path = _config_path(write_config, screening_section, article_format)
    config: AppConfig = load_config(config_path).screening
    is_text: bool = article_format == "text"
    calls: list[str] = []

    async def run(command: list[str], prompt: str, work_dir: Path, timeout: float) -> CliOutcome:
        calls.append(prompt)
        assert command[command.index("--tools") + 1] == ('' if is_text else "Read")
        assert (work_dir / ARTICLE).exists() is not is_text
        assert (SENTENCE in prompt) is is_text
        return CliOutcome(0, {"result": "done"}, '')

    monkeypatch.setattr(claude_code_assessor, "run_claude", run)
    monkeypatch.setattr(claude_code_assessor, "find_claude_executable", lambda name: name)
    async with ClaudeCodeAssessor(config, config_path, JsonResultRepository(config.resolved_cache_dir)) as assessor:
        with pytest.raises(ArticleProcessingError):
            await assessor.assess(ARTICLE, config.articles_dir / ARTICLE)

    assert len(calls) == 1
    assert ("with the Read tool" in build_screening_instructions(config)) is not is_text


def test_changing_the_format_assesses_again(write_config: ConfigWriter, screening_section: dict[str, Any]) -> None:
    fingerprints: set[str] = {
        compute_config_fingerprint(load_config(_config_path(write_config, screening_section, name)).screening)
        for name in ("text", "pdf")
    }

    assert len(fingerprints) == 2


def test_estimate_and_export_follow_the_format(write_config: ConfigWriter, screening_section: dict[str, Any], tmp_path: Path) -> None:
    pdf_config: AppConfig = load_config(_config_path(write_config, screening_section, "pdf")).screening
    text_config: AppConfig = load_config(_config_path(write_config, screening_section, "text")).screening

    assert estimate_run(text_config).input_tokens < estimate_run(pdf_config).input_tokens
    export_trimmed_pdfs(pdf_config, tmp_path / "pdf")
    export_trimmed_pdfs(text_config, tmp_path / "text")
    assert [path.name for path in sorted((tmp_path / "pdf").iterdir())] == [ARTICLE]
    assert [path.name for path in sorted((tmp_path / "text").iterdir())] == [ARTICLE, f"{ARTICLE}.md"]