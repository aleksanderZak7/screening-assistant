"""Both prescreening engines: the Anthropic API loop and Claude Code with its MCP server."""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from screening_assistant.core.config import ConfigFile, load_config
from screening_assistant.core.errors import ArticleProcessingError, FatalLlmError, LlmError, QuotaExceededError
from screening_assistant.domain.candidate import Candidate, CandidateStatus, ScopusRecord
from screening_assistant.domain.prescreen import PrescreenDecision
from screening_assistant.llm.messages import ChatMessage, ChatResponse, ToolCall, ToolDefinition
from screening_assistant.mcp_server.prescreen_server import create_prescreen_server
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, research_cache_dir
from screening_assistant.services import claude_code_prescreener
from screening_assistant.services.claude_cli import CliOutcome, parse_reset_time, raise_for_stopped_cli
from screening_assistant.services.claude_code_prescreener import ClaudeCodePrescreener
from screening_assistant.services.prescreener import MAX_STEPS, ApiPrescreener
from tests.conftest import ConfigWriter

CANDIDATE = Candidate(
    record=ScopusRecord(eid='1', doi="10.1/a", title="<Topic of work>", abstract="We describe the topic of work."),
    status=CandidateStatus.SOURCE_CHECKED,
    updated_at="2026-12-18T10:00:00+00:00"
)
DECISION: dict[str, Any] = {
    "include": True, "reason": "Fits.", "quotes": [{"text": "We describe the topic of work", "field": "abstract"}]
}
LIMIT_TEXT: str = "You've hit your limit · resets 3pm (Europe/Warsaw)"


@pytest.fixture
def config_path(write_config: ConfigWriter, screening_section: dict[str, Any]) -> Path:
    research: dict[str, Any] = {"enabled": True, "query": "TITLE(x)", "prescreen": {"context": "<Description of the review>"}}
    return write_config({"research": research, "screening": screening_section})


@pytest.fixture
def config_file(config_path: Path) -> ConfigFile:
    return load_config(config_path)


class FakeChat:
    def __init__(self, *replies: ChatResponse | LlmError) -> None:
        self.replies: list[ChatResponse | LlmError] = list(replies)
        self.conversations: list[list[ChatMessage]] = []

    async def complete(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> ChatResponse:
        self.conversations.append(list(messages))
        reply: ChatResponse | LlmError = self.replies.pop(0)
        if isinstance(reply, LlmError):
            raise reply
        return reply


def tool_reply(arguments: dict[str, Any]) -> ChatResponse:
    call = ToolCall(id="c1", name="submit_research_decision", arguments=json.dumps(arguments))
    return ChatResponse(content=None, tool_calls=(call,), prompt_tokens=100, completion_tokens=10)


def api_failure(cause: Exception) -> LlmError:
    error = LlmError("failed")
    error.__cause__ = cause
    return error


async def test_api_reminds_about_the_tool_and_adds_up_tokens(config_file: ConfigFile) -> None:
    chat = FakeChat(ChatResponse(content="Yes", prompt_tokens=5, completion_tokens=1), tool_reply(DECISION))

    decision: PrescreenDecision = await ApiPrescreener(config_file.research, config_file.screening, chat).decide(CANDIDATE)

    assert decision.include
    assert decision.usage.prompt_tokens == 105
    assert "submit_research_decision" in chat.conversations[1][-1]["content"]


async def test_api_sends_wrong_quotes_back_to_the_model(config_file: ConfigFile) -> None:
    wrong: dict[str, Any] = {**DECISION, "quotes": [{"text": "nothing like this is written", "field": "abstract"}]}
    chat = FakeChat(tool_reply(wrong), tool_reply(DECISION))

    decision: PrescreenDecision = await ApiPrescreener(config_file.research, config_file.screening, chat).decide(CANDIDATE)

    assert decision.flags == ()
    assert "nothing like this is written" in chat.conversations[1][-1]["content"]


async def test_api_gives_up_after_the_step_limit(config_file: ConfigFile) -> None:
    chat = FakeChat(*[ChatResponse(content="No tool")] * MAX_STEPS)

    with pytest.raises(LlmError, match="valid decision"):
        await ApiPrescreener(config_file.research, config_file.screening, chat).decide(CANDIDATE)


async def test_api_rate_limit_stops_the_run_with_the_retry_time(config_file: ConfigFile) -> None:
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx2.Response(429, headers={"retry-after": "3600"}, request=request)
    chat = FakeChat(api_failure(anthropic.RateLimitError("rate limited", response=response, body=None)))

    with pytest.raises(QuotaExceededError) as caught:
        await ApiPrescreener(config_file.research, config_file.screening, chat).decide(CANDIDATE)

    assert caught.value.retry_at is not None
    assert 3500 < (caught.value.retry_at - datetime.now(UTC)).total_seconds() <= 3600


async def test_api_without_credit_stops_the_run(config_file: ConfigFile) -> None:
    chat = FakeChat(api_failure(ValueError("Your credit balance is too low to access the API")))

    with pytest.raises(QuotaExceededError, match="credit"):
        await ApiPrescreener(config_file.research, config_file.screening, chat).decide(CANDIDATE)


def _repository(config_file: ConfigFile) -> JsonCandidateRepository:
    return JsonCandidateRepository(research_cache_dir(config_file.screening.resolved_cache_dir))


async def test_mcp_tool_stores_the_decision_for_its_record(config_file: ConfigFile) -> None:
    repository: JsonCandidateRepository = _repository(config_file)
    repository.save(CANDIDATE)
    server = create_prescreen_server(config_file, "10.1/a", repository)

    await server.call_tool("submit_research_decision", {**DECISION, "quotes": []})
    after_first: Candidate | None = repository.find("10.1/a")
    await server.call_tool("submit_research_decision", DECISION)
    after_second: Candidate | None = repository.find("10.1/a")

    assert after_first is not None and after_first.prescreen is None
    assert after_second is not None and after_second.prescreen is not None
    assert after_second.prescreen.include
    assert after_second.status == CandidateStatus.SOURCE_CHECKED


def test_mcp_server_needs_a_stored_record(config_file: ConfigFile) -> None:
    with pytest.raises(ArticleProcessingError, match="10.1/missing"):
        create_prescreen_server(config_file, "10.1/missing", _repository(config_file))


def _claude(config_file: ConfigFile, config_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: CliOutcome, *, is_submitting: bool) -> ClaudeCodePrescreener:
    """A Claude Code prescreener whose CLI call is replaced; `is_submitting` plays the MCP tool call."""
    repository: JsonCandidateRepository = _repository(config_file)
    repository.save(CANDIDATE)

    async def run(command: list[str], prompt: str, work_dir: Path, timeout: float) -> CliOutcome:
        server_arguments: list[str] = json.loads((work_dir / "mcp.json").read_text(encoding="utf-8"))["mcpServers"]["research"]["args"]
        assert server_arguments[-1] == "--prescreen=10.1/a"
        assert "<Topic of work>" in prompt
        if is_submitting:
            await create_prescreen_server(config_file, "10.1/a", repository).call_tool("submit_research_decision", DECISION)
        return outcome

    monkeypatch.setattr(claude_code_prescreener, "run_claude", run)
    monkeypatch.setattr(claude_code_prescreener, "find_claude_executable", lambda name: name)
    return ClaudeCodePrescreener(config_file.research, config_file.screening, config_path, repository)


async def test_claude_code_returns_the_submitted_decision(config_file: ConfigFile, config_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    outcome = CliOutcome(0, {"result": "Done", "usage": {"input_tokens": 7, "output_tokens": 3}}, '')
    prescreener: ClaudeCodePrescreener = _claude(config_file, config_path, monkeypatch, outcome, is_submitting=True)

    async with prescreener:
        decision: PrescreenDecision = await prescreener.decide(CANDIDATE)

    assert decision.include
    assert decision.usage.prompt_tokens == 7
    assert not prescreener.work_dir.exists()


@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (CliOutcome(0, {"result": "I would include it."}, ''), ArticleProcessingError),
        (CliOutcome(1, {"is_error": True, "result": LIMIT_TEXT}, ''), QuotaExceededError),
        (CliOutcome(1, {"is_error": True, "result": "Not logged in · Please run /login"}, ''), FatalLlmError)
    ],
)
async def test_claude_code_without_a_decision(config_file: ConfigFile, config_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              outcome: CliOutcome, expected: type[Exception]) -> None:
    prescreener: ClaudeCodePrescreener = _claude(config_file, config_path, monkeypatch, outcome, is_submitting=False)

    async with prescreener:
        with pytest.raises(expected):
            await prescreener.decide(CANDIDATE)


def test_text_about_limits_in_a_successful_session_is_not_a_quota_error() -> None:
    raise_for_stopped_cli(CliOutcome(0, {"result": "The paper says: usage limit reached"}, ''))


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("resets 3pm (Europe/Warsaw)", datetime(2026, 12, 18, 15)),
        ("resets 9:30am", datetime(2026, 12, 19, 9, 30)),
        ("resets Dec 20, 5pm (Europe/Warsaw)", datetime(2026, 12, 20, 17)),
        ("resets Jan 2, 12am", datetime(2027, 1, 2))
    ],
)
def test_reset_time_is_the_next_such_moment_in_local_time(message: str, expected: datetime) -> None:
    assert parse_reset_time(message, now=datetime(2026, 12, 18, 10).astimezone()) == expected.astimezone()


def test_reset_time_from_a_timestamp_or_missing() -> None:
    assert parse_reset_time("usage limit reached|1797925292") == datetime.fromtimestamp(1797925292, tz=UTC)
    assert parse_reset_time("You've hit your limit") is None