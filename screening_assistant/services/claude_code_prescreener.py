"""Prescreening through the local Claude Code CLI: one short `claude -p` session per Scopus record.

The session gets no built-in tools, only the decision tool of an MCP server bound to this one record
(`python -m screening_assistant.mcp_server --config ... --prescreen <candidate id>`), which checks the quotes and
stores the decision in the research cache.
"""

import json
import shutil
import sys
from pathlib import Path
from types import TracebackType
from typing import Any, Self

from screening_assistant.agent.prescreen import (
    DECISION_TOOL_NAME,
    PRESCREEN_EFFORT,
    PRESCREEN_MODEL,
    build_prescreen_system_prompt,
    build_record_message,
    compute_prescreen_fingerprint,
)
from screening_assistant.core.config import AppConfig, ResearchConfig
from screening_assistant.core.errors import ArticleProcessingError
from screening_assistant.domain.candidate import Candidate
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository
from screening_assistant.services.claude_cli import (
    CliOutcome,
    find_claude_executable,
    raise_for_stopped_cli,
    run_claude,
    usage_from_report,
)

MCP_SERVER_MODULE: str = "screening_assistant.mcp_server"
MCP_SERVER_NAME: str = "research"
WORK_DIR_NAME: str = "claude_code_prescreen"
MCP_CONFIG_FILE_NAME: str = "mcp.json"
SYSTEM_PROMPT_FILE_NAME: str = "system_prompt.md"

TIMEOUT_SECONDS: float = 300.0


def build_prescreen_mcp_config(config_path: Path, candidate_id: str) -> dict[str, Any]:
    server: dict[str, Any] = {
        "command": sys.executable,
        "args": ["-m", MCP_SERVER_MODULE, "--config", str(config_path.resolve()), f"--prescreen={candidate_id}"]
    }
    return {"mcpServers": {MCP_SERVER_NAME: server}}


def build_prescreen_command(executable: str, work_dir: Path) -> list[str]:
    return [
        executable,
        "-p",
        "--output-format",
        "json",
        "--tools",
        '',
        "--system-prompt-file",
        str(work_dir / SYSTEM_PROMPT_FILE_NAME),
        "--mcp-config",
        str(work_dir / MCP_CONFIG_FILE_NAME),
        "--strict-mcp-config",
        "--allowedTools",
        f"mcp__{MCP_SERVER_NAME}__{DECISION_TOOL_NAME}",
        "--model",
        PRESCREEN_MODEL,
        "--effort",
        PRESCREEN_EFFORT.value,
        "--no-session-persistence"
    ]


class ClaudeCodePrescreener:
    """Prescreener that runs on the user's Claude subscription."""

    def __init__(self, research: ResearchConfig, screening: AppConfig, config_path: Path, repository: JsonCandidateRepository) -> None:
        self.config_path: Path = config_path.resolve()
        self.repository: JsonCandidateRepository = repository
        self.executable_name: str = screening.llm.claude_code.executable
        self.system_prompt: str = build_prescreen_system_prompt(research.prescreen, screening.output_language)
        self.fingerprint: str = compute_prescreen_fingerprint(research.prescreen, screening.output_language)
        self.work_dir: Path = research.output_file.parent.resolve() / WORK_DIR_NAME
        self._command: list[str] = []

    async def __aenter__(self) -> Self:
        executable: str = find_claude_executable(self.executable_name)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        (self.work_dir / SYSTEM_PROMPT_FILE_NAME).write_text(self.system_prompt, encoding="utf-8")
        self._command = build_prescreen_command(executable, self.work_dir)
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        self._command = []
        shutil.rmtree(self.work_dir, ignore_errors=True)

    async def decide(self, candidate: Candidate) -> PrescreenDecision:
        """Run one session and return the decision it submitted (see Prescreener.decide for the errors)."""
        if not self._command:
            raise RuntimeError("ClaudeCodePrescreener must be used as an async context manager")
        # The server writes into the cache, so an old decision must not be mistaken for a new one.
        self.repository.save(candidate.model_copy(update={"prescreen": None}))
        mcp_config: dict[str, Any] = build_prescreen_mcp_config(self.config_path, candidate.candidate_id)
        (self.work_dir / MCP_CONFIG_FILE_NAME).write_text(json.dumps(mcp_config, indent=2), encoding="utf-8")
        outcome: CliOutcome = await run_claude(
            self._command, build_record_message(candidate.record), self.work_dir, TIMEOUT_SECONDS
        )
        stored: Candidate | None = self.repository.find(candidate.candidate_id)
        decision: PrescreenDecision | None = stored.prescreen if stored is not None else None
        if decision is None or decision.fingerprint != self.fingerprint:
            raise_for_stopped_cli(outcome)
            raise ArticleProcessingError(f"Claude Code ended without an accepted decision: {outcome.detail}")
        return decision.model_copy(update={"usage": usage_from_report(outcome.report)})