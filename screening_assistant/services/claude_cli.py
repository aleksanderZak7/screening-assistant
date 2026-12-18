"""Running the local Claude Code CLI (`claude -p`) and reading its JSON report."""

import asyncio
import json
import logging
import os
import re
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from screening_assistant.core.errors import ArticleProcessingError, FatalLlmError, QuotaExceededError
from screening_assistant.domain.result import TokenUsage

logger: logging.Logger = logging.getLogger(__name__)

CLAUDE_CODE_SERVICE: str = "Claude Code"
API_KEY_VARIABLE: str = "ANTHROPIC_API_KEY"
MAX_DETAIL_CHARS: int = 400
LIMIT_MESSAGE: re.Pattern[str] = re.compile(
    r"hit your [\w' ]*limit|usage limit reached|out of usage credits|credit balance is too low", re.IGNORECASE
)
LOGIN_MESSAGE: re.Pattern[str] = re.compile(
    r"not logged in|run /login|invalid api key|oauth token (?:has )?(?:expired|revoked)", re.IGNORECASE
)

RESET_TIMESTAMP: re.Pattern[str] = re.compile(r"\|\s*(\d{10})\b")
RESET_CLOCK: re.Pattern[str] = re.compile(
    r"resets?\s+(?:at\s+)?(?:(?P<month>[A-Z][a-z]{2})[a-z]*\s+(?P<day>\d{1,2})(?:,|\s+at)?\s+)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<half>am|pm)", 
    re.IGNORECASE
)
MONTHS: tuple[str, ...] = ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec")


@dataclass(frozen=True)
class CliOutcome:
    return_code: int
    report: dict[str, Any]
    stderr: str

    @property
    def detail(self) -> str:
        """What the CLI said, shortened for an error message."""
        return str(self.report.get("result") or self.stderr or "no output")[:MAX_DETAIL_CHARS]


def find_claude_executable(name: str) -> str:
    """Full path of the CLI.

    Raises:
        FatalLlmError: If it is not installed.
    """
    executable: str | None = shutil.which(name)
    if executable is None:
        raise FatalLlmError(
            f"Claude Code CLI '{name}' not found - install Claude Code or "
            "set llm.claude_code.executable to the full path of claude(.exe)"
        )
    return executable


def subscription_environment() -> dict[str, str]:
    environment: dict[str, str] = dict(os.environ)
    if environment.pop(API_KEY_VARIABLE, None) is not None:
        logger.info(f"{API_KEY_VARIABLE} is not passed to Claude Code - it uses your Claude subscription")
    return environment


def parse_cli_report(stdout: bytes) -> dict[str, Any]:
    """The JSON report of `claude -p --output-format json`, or an empty dict when it is not JSON."""
    try:
        report: Any = json.loads(stdout.decode("utf-8", errors="replace"))
    except json.JSONDecodeError:
        return {}
    return report if isinstance(report, dict) else {}


def usage_from_report(report: dict[str, Any]) -> TokenUsage:
    usage: Any = report.get("usage")
    if not isinstance(usage, dict):
        return TokenUsage()
    prompt_tokens: int = sum(
        int(usage.get(key) or 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    )
    return TokenUsage(prompt_tokens=prompt_tokens, completion_tokens=int(usage.get("output_tokens") or 0))


async def run_claude(command: list[str], prompt: str, work_dir: Path, timeout: float) -> CliOutcome:
    """Run one `claude -p` session with the prompt on stdin.

    Raises:
        ArticleProcessingError: If it does not finish in time (the process is killed).
        FatalLlmError: If the CLI fails without a report (unknown option, broken installation).
    """
    process: asyncio.subprocess.Process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE, cwd=work_dir, env=subscription_environment()
    )
    try:
        stdout, stderr = await asyncio.wait_for(process.communicate(prompt.encode("utf-8")), timeout)
    except TimeoutError:
        process.kill()
        await process.wait()
        raise ArticleProcessingError(f"Claude Code did not finish within {timeout:.0f} s") from None
    outcome = CliOutcome(
        return_code=process.returncode or 0,
        report=parse_cli_report(stdout),
        stderr=stderr.decode("utf-8", errors="replace").strip()
    )
    if outcome.return_code != 0 and not outcome.report:
        raise FatalLlmError(
            f"Claude Code failed (exit code {outcome.return_code}): {outcome.stderr[-MAX_DETAIL_CHARS:]}"
        )
    return outcome


def parse_reset_time(message: str, now: datetime | None = None) -> datetime | None:
    """When the limit resets, if the message says so in a known form: the next such moment after `now`."""
    current: datetime = now if now is not None else datetime.now(UTC)
    stamp: re.Match[str] | None = RESET_TIMESTAMP.search(message)
    if stamp is not None:
        return datetime.fromtimestamp(int(stamp[1]), tz=UTC)
    clock: re.Match[str] | None = RESET_CLOCK.search(message)
    if clock is None:
        return None
    local: datetime = current.astimezone()
    hour: int = int(clock["hour"]) % 12 + (12 if clock["half"].lower() == "pm" else 0)
    try:
        reset: datetime = local.replace(hour=hour, minute=int(clock["minute"] or 0), second=0, microsecond=0)
        if clock["month"]:
            reset = reset.replace(month=MONTHS.index(clock["month"].lower()) + 1, day=int(clock["day"]))
            return reset if reset > local else reset.replace(year=reset.year + 1)
    except ValueError:
        return None
    return reset if reset > local else reset + timedelta(days=1)


def raise_for_stopped_cli(outcome: CliOutcome) -> None:
    """Stop the run when the session failed for a reason that would repeat for every article.

    Raises:
        QuotaExceededError: When the subscription limit is used up.
        FatalLlmError: When Claude Code is not logged in.
    """
    if outcome.return_code == 0 and not outcome.report.get("is_error"):
        return
    if LIMIT_MESSAGE.search(outcome.detail):
        raise QuotaExceededError(CLAUDE_CODE_SERVICE, parse_reset_time(outcome.detail), outcome.detail)
    if LOGIN_MESSAGE.search(outcome.detail):
        raise FatalLlmError(f"Claude Code is not logged in: {outcome.detail}")