"""MCP server for prescreening with Claude Code: one tool, bound to one Scopus record."""

from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel

from screening_assistant.agent.prescreen import (
    DECISION_TOOL_DESCRIPTION,
    DECISION_TOOL_NAME,
    DecisionInput,
    DecisionReview,
    DecisionReviewer,
    QuoteInput,
    compute_prescreen_fingerprint,
)
from screening_assistant.core.config import ConfigFile
from screening_assistant.core.errors import ArticleProcessingError
from screening_assistant.domain.candidate import Candidate
from screening_assistant.repositories.candidate_repository import JsonCandidateRepository, research_cache_dir


class DecisionOutcome(BaseModel):
    is_accepted: bool
    message: str


def create_prescreen_server(config: ConfigFile, candidate_id: str,
                            repository: JsonCandidateRepository | None = None) -> MCPServer:
    """Build the server for one record, so text inside the record cannot make the model decide on another one.

    Raises:
        ArticleProcessingError: If the record is not in the research cache.
    """
    candidates: JsonCandidateRepository = (
        repository
        if repository is not None
        else JsonCandidateRepository(research_cache_dir(config.screening.resolved_cache_dir))
    )
    candidate: Candidate | None = candidates.find(candidate_id)
    if candidate is None:
        raise ArticleProcessingError(f"No stored record '{candidate_id}'")
    reviewer = DecisionReviewer(
        candidate.record,
        compute_prescreen_fingerprint(config.research.prescreen, config.screening.output_language),
        config.screening.agent.quote_match_threshold
    )
    server = MCPServer(name="research")

    @server.tool(name=DECISION_TOOL_NAME, description=DECISION_TOOL_DESCRIPTION)
    def submit_research_decision(include: bool, reason: str, quotes: list[QuoteInput]) -> DecisionOutcome:
        # Not validated here: the reviewer validates it and words the problems for the model
        submitted = DecisionInput.model_construct(include=include, reason=reason, quotes=quotes)
        review: DecisionReview = reviewer.review(submitted.model_dump_json())
        if review.decision is not None:
            candidates.save(candidate.model_copy(update={"prescreen": review.decision}))
        return DecisionOutcome(is_accepted=review.decision is not None, message=review.message)

    return server