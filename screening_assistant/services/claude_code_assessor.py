"""Assessor that runs the local Claude Code CLI (`claude -p`) once per article.

Claude Code uses the user's Claude subscription. For each article this class writes the PDF without its reference
list into a work folder, starts Claude Code there with only the Read tool (which cannot reach files outside its
working folder) and the screening MCP server (`python -m screening_assistant.mcp_server --config`). The server
validates the submission, verifies quotes and stores the result, which is read back here.
"""

import json
import shutil
import sys
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from screening_assistant.agent.prompts import SUBMIT_TOOL_NAME, format_page_ranges
from screening_assistant.core.config import AppConfig
from screening_assistant.core.errors import ArticleProcessingError
from screening_assistant.documents.pdf_trimmer import TrimmedPdf, prepare_pdf_for_model
from screening_assistant.domain.result import ArticleResult
from screening_assistant.repositories.result_repository import ResultRepository, compute_config_fingerprint
from screening_assistant.services.claude_cli import (
    CliOutcome,
    find_claude_executable,
    raise_for_stopped_cli,
    run_claude,
    usage_from_report,
)

MCP_SERVER_MODULE: str = "screening_assistant.mcp_server"
MCP_SERVER_NAME: str = "screening"
ALLOWED_SERVER_TOOLS: tuple[str, ...] = ("get_screening_instructions", "get_article", "verify_quote", SUBMIT_TOOL_NAME)

BUILT_IN_TOOLS: str = "Read"
WORK_DIR_NAME: str = "claude_code_work"
MCP_CONFIG_FILE_NAME: str = "mcp.json"


def build_mcp_config(config_path: Path) -> dict[str, Any]:
    """Claude Code MCP config that starts the screening server for this config.json."""
    server: dict[str, Any] = {
        "command": sys.executable,
        "args": ["-m", MCP_SERVER_MODULE, "--config", str(config_path.resolve())]
    }
    return {"mcpServers": {MCP_SERVER_NAME: server}}


def work_pdf_name(article_id: str) -> str:
    """File name of the article copy in the work folder (articles from subfolders are flattened)."""
    return article_id.replace('/', "__")


def build_article_prompt(article_id: str, pdf_name: str, pdf: TrimmedPdf) -> str:
    references: str = "Its reference list has been removed. " if pdf.references_removed else ''
    return (
        f"Assess the article with article_id \"{article_id}\" for the screening project.\n"
        "1. Call get_screening_instructions and follow them exactly.\n"
        f"2. Read the whole PDF \"{pdf_name}\" in the working folder with the Read tool. {references}"
        f"It contains the original pages {format_page_ranges(list(pdf.original_page_numbers))}; "
        "cite original page numbers.\n"
        f"3. Call {SUBMIT_TOOL_NAME} with article_id=\"{article_id}\" and the complete assessment. If it is not "
        "accepted, fix the listed problems and submit again.\n"
        "Stop when the assessment is accepted and reply with one line: the decision."
    )


def build_claude_command(executable: str, mcp_config_path: Path, config: AppConfig) -> list[str]:
    allowed: str = ','.join(f"mcp__{MCP_SERVER_NAME}__{name}" for name in ALLOWED_SERVER_TOOLS)
    command: list[str] = [
        executable,
        "-p",
        "--output-format",
        "json",
        "--tools",
        BUILT_IN_TOOLS,
        "--mcp-config",
        str(mcp_config_path),
        "--strict-mcp-config",
        "--allowedTools",
        allowed,
        "--model",
        config.llm.model
    ]
    if config.llm.effort is not None:
        command.extend(["--effort", config.llm.effort.value])
    return command


class ClaudeCodeAssessor:
    """ArticleAssessor that delegates each article to a fresh `claude -p` session."""

    def __init__(self, config: AppConfig, config_path: Path, repository: ResultRepository) -> None:
        self.config: AppConfig = config
        self.config_path: Path = config_path.resolve()
        self.repository: ResultRepository = repository
        self.fingerprint: str = compute_config_fingerprint(config)
        # A full (resolved) path: Claude Code refuses to read through Windows 8.3 short names such as ALEKSA~1.
        self.work_dir: Path = config.output_file.parent.resolve() / WORK_DIR_NAME
        self._command: list[str] = []

    async def __aenter__(self) -> Self:
        executable: str = find_claude_executable(self.config.llm.claude_code.executable)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        mcp_config_path: Path = self.work_dir / MCP_CONFIG_FILE_NAME
        mcp_config_path.write_text(json.dumps(build_mcp_config(self.config_path), indent=2), encoding="utf-8")
        self._command = build_claude_command(executable, mcp_config_path, self.config)
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        self._command = []
        shutil.rmtree(self.work_dir, ignore_errors=True)

    async def assess(self, article_id: str, file_path: Path) -> ArticleResult:
        """Run one Claude Code session for the article and return the result it submitted.

        Raises:
            QuotaExceededError: If the subscription limit is used up.
            FatalLlmError: If the CLI itself fails (not logged in, unknown option or model).
            ArticleProcessingError: If the PDF cannot be prepared or the session ended without an accepted assessment.
        """
        if not self._command:
            raise RuntimeError("ClaudeCodeAssessor must be used as an async context manager")
        pdf: TrimmedPdf = prepare_pdf_for_model(file_path, remove_references=self.config.strip_references)
        pdf_path: Path = self.work_dir / work_pdf_name(article_id)
        pdf_path.write_bytes(pdf.data)
        previous: ArticleResult | None = self.repository.find(article_id)
        
        try:
            outcome: CliOutcome = await run_claude(
                self._command, build_article_prompt(article_id, pdf_path.name, pdf), self.work_dir,
                self.config.llm.claude_code.timeout_seconds
            )
        finally:
            pdf_path.unlink(missing_ok=True)
            
        stored: ArticleResult | None = self.repository.find(article_id)
        if stored is None or stored == previous or stored.config_fingerprint != self.fingerprint:
            raise_for_stopped_cli(outcome)
            raise ArticleProcessingError(f"Claude Code ended without an accepted assessment: {outcome.detail}")
        return stored.model_copy(
            update={"usage": usage_from_report(outcome.report), "references_stripped": pdf.references_removed}
        )