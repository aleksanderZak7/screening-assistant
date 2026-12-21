"""Screening-mode MCP tools used by Claude Code.

Claude Code reads the article itself and submits its assessment here; this module validates it, verifies the
quotes against the article text and stores the result - the same checks the built-in agent applies.
"""

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BaseModel

from screening_assistant.agent.prompts import SUBMIT_TOOL_NAME, build_system_prompt
from screening_assistant.agent.submission_review import SubmissionReview, SubmissionReviewer, collect_flags
from screening_assistant.core.config import AppConfig, ArticleFormat
from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.document import compute_file_sha256
from screening_assistant.domain.article import QuoteVerification
from screening_assistant.domain.assessment import Assessment, Confidence, Decision
from screening_assistant.domain.result import ArticleResult
from screening_assistant.mcp_server.article_store import ArticleStore, LoadedArticle
from screening_assistant.repositories.result_repository import ResultRepository, compute_config_fingerprint

READ_TEXT_STEP: str = "Read the WHOLE article, which is included in the task as text."
READ_PDF_STEP: str = (
    "Read the WHOLE article PDF named in the task with the Read tool (for long PDFs read it in page ranges until "
    "you have seen every page). Its pages may differ from the original numbering - the task says how to map them."
)
CLAUDE_CODE_WORKFLOW: str = f"""

# Working in this session
1. {{read_step}}
2. Optionally check quotes with verify_quote(article_id, quote) before submitting.
3. Call {SUBMIT_TOOL_NAME}(article_id=..., ...) with the complete assessment. If the reply says it was NOT \
accepted, fix the listed problems and submit the complete assessment again."""


class QuoteInput(BaseModel):
    text: str
    page: int | None = None


class ColumnInput(BaseModel):
    description: str
    quotes: list[QuoteInput] = []


class SubmissionOutcome(BaseModel):
    is_accepted: bool
    message: str


@dataclass
class StoreQuoteVerifier:
    """QuoteVerifier backed directly by the article store (no MCP round trip)."""

    store: ArticleStore
    threshold: float

    async def verify_quote(self, article_id: str, quote: str) -> QuoteVerification:
        return self.store.get(article_id).quote_index.check(quote, self.threshold)


@dataclass
class ScreeningSession:
    """State shared by the screening tools for the lifetime of the server process."""

    config: AppConfig
    store: ArticleStore
    repository: ResultRepository
    reviewer: SubmissionReviewer
    fingerprint: str
    attempts: dict[str, int] = field(default_factory=dict)

    async def submit(self, article_id: str, payload: dict[str, object]) -> SubmissionOutcome:
        path: Path = self.store.resolve_path(article_id)
        loaded: LoadedArticle = self.store.get(article_id)
        has_text: bool = loaded.document.has_text
        attempt: int = self.attempts.get(article_id, 0) + 1
        self.attempts[article_id] = attempt
        review: SubmissionReview = await self.reviewer.review(article_id, json.dumps(payload, ensure_ascii=False))
        # Quotes of a scanned PDF cannot be verified, so sending them back would not help.
        can_fix_quotes: bool = has_text and attempt <= self.config.agent.max_quote_fix_rounds
        if review.assessment is None or review.problems or (review.quote_problems and can_fix_quotes):
            return SubmissionOutcome(is_accepted=False, message=review.to_feedback())

        assessment: Assessment = review.assessment
        self.repository.save(
            ArticleResult(
                article_id=article_id,
                file_path=str(path),
                file_sha256=compute_file_sha256(path),
                config_fingerprint=self.fingerprint,
                model=self.config.llm.model,
                processed_at=datetime.now(UTC).isoformat(timespec="seconds"),
                references_stripped=self.config.strip_references,
                assessment=assessment,
                flags=collect_flags(self.config, self.reviewer, assessment, has_text=has_text),
                agent_steps=attempt
            )
        )
        self.attempts.pop(article_id, None)
        unverified: int = sum(1 for quote in assessment.all_quotes() if quote.is_verified is False)
        note: str = f" {unverified} quote(s) remain unverified and are flagged for human review." if unverified else ''
        return SubmissionOutcome(
            is_accepted=True,
            message=f"Assessment accepted and saved ({assessment.decision.value}).{note}"
        )


def build_screening_instructions(config: AppConfig) -> str:
    read_step: str = READ_TEXT_STEP if config.input.format == ArticleFormat.TEXT else READ_PDF_STEP
    return build_system_prompt(config) + CLAUDE_CODE_WORKFLOW.format(read_step=read_step)


def _submit_description(config: AppConfig) -> str:
    columns: str = '\n'.join(f"- \"{column.name}\": {column.instruction}" for column in config.columns)
    return (
        "Submit the complete, final assessment of one article. Quotes are verified against the article text; "
        "if the reply says the assessment was not accepted, fix it and submit again. `abstract` is the "
        "article's complete abstract copied verbatim with its page (null only when there is none); "
        "`keywords` the article's own keyword list copied verbatim (null when it has none); "
        "`agent_keywords` 5-10 keywords you choose from the article's content.\n"
        f"`columns` must contain exactly these keys, each with a description and verbatim quotes:\n{columns}"
    )


def register_screening_tools(server: MCPServer, store: ArticleStore, config: AppConfig, repository: ResultRepository) -> None:
    """Add get_screening_instructions and submit_assessment."""
    session = ScreeningSession(
        config=config,
        store=store,
        repository=repository,
        reviewer=SubmissionReviewer(config, StoreQuoteVerifier(store, config.agent.quote_match_threshold)),
        fingerprint=compute_config_fingerprint(config)
    )
    instructions: str = build_screening_instructions(config)

    @server.tool()
    def get_screening_instructions() -> str:
        """Return the screening instructions: project, criteria, columns and grounding rules. Read them first."""
        return instructions

    @server.tool(name=SUBMIT_TOOL_NAME, description=_submit_description(config))
    async def submit_assessment(article_id: str, title: str, publisher: str, summary: str, decision: Decision, 
                                decision_rationale: str, decision_quotes: list[QuoteInput], confidence: Confidence, 
                                columns: dict[str, ColumnInput], year: str | None = None, doi: str | None = None,
                                abstract: QuoteInput | None = None, keywords: QuoteInput | None = None, 
                                agent_keywords: list[str] | None = None) -> SubmissionOutcome:
        payload: dict[str, object] = {
            "title": title,
            "publisher": publisher,
            "year": year,
            "doi": doi,
            "summary": summary,
            "abstract": abstract.model_dump() if abstract is not None else None,
            "keywords": keywords.model_dump() if keywords is not None else None,
            "agent_keywords": agent_keywords or [],
            "decision": decision.value,
            "decision_rationale": decision_rationale,
            "decision_quotes": [quote.model_dump() for quote in decision_quotes],
            "confidence": confidence.value,
            "columns": {name: value.model_dump() for name, value in columns.items()}
        }
        try:
            return await session.submit(article_id, payload)
        except DocumentError as e:
            raise ToolError(str(e)) from e