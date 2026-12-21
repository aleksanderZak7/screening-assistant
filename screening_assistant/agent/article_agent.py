"""The screening agent: an LLM tool-calling loop over one article, backed by the articles MCP server."""

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from screening_assistant.agent.prompts import (
    SUBMIT_TOOL_NAME,
    build_article_message,
    build_submit_tool,
    build_system_prompt,
)
from screening_assistant.agent.submission_review import SubmissionReview, SubmissionReviewer, collect_flags
from screening_assistant.agent.toolbox import INJECTED_ARGUMENT, ArticleTools, ToolOutput
from screening_assistant.core.config import AppConfig, ArticleFormat
from screening_assistant.core.errors import ArticleProcessingError
from screening_assistant.documents.document import compute_file_sha256
from screening_assistant.domain.article import ArticleInfo, ArticlePdf, ArticleText
from screening_assistant.domain.assessment import Assessment
from screening_assistant.domain.result import ArticleResult, TokenUsage
from screening_assistant.llm.client import ChatClient
from screening_assistant.llm.messages import (
    ChatMessage,
    ChatResponse,
    ToolCall,
    ToolDefinition,
    system_message,
    tool_message,
    user_message,
)

logger: logging.Logger = logging.getLogger(__name__)

MODEL_TOOL_NAMES: tuple[str, ...] = ("verify_quote",)
SUBMIT_REMINDER: str = f"Do not answer in plain text. Call the `{SUBMIT_TOOL_NAME}` tool with the complete assessment."


@dataclass
class Conversation:
    """Mutable state of one article's tool-calling loop."""

    messages: list[ChatMessage]
    usage: TokenUsage = TokenUsage()
    steps: int = 0
    quote_fix_rounds: int = 0
    has_text: bool = True
    final: Assessment | None = None


class ArticleAgent:
    def __init__(self, config: AppConfig, llm: ChatClient, tools: ArticleTools) -> None:
        self.config: AppConfig = config
        self.llm: ChatClient = llm
        self.tools: ArticleTools = tools
        self.reviewer = SubmissionReviewer(config, tools)
        self.system_prompt: str = build_system_prompt(config)
        self.submit_tool: ToolDefinition = build_submit_tool(config)
        self._tool_definitions: list[ToolDefinition] | None = None

    async def assess(self, article_id: str, file_path: Path) -> ArticleResult:
        """Assess one article in a fresh conversation.

        Raises:
            ArticleProcessingError: If the article cannot be read or no valid assessment was submitted.
        """
        info: ArticleInfo = await self.tools.get_article(article_id)
        article: ArticlePdf | ArticleText = (
            await self.tools.get_article_text(article_id)
            if self.config.input.format == ArticleFormat.TEXT
            else await self.tools.get_article_pdf(article_id)
        )
        
        conversation = Conversation(
            messages=[system_message(self.system_prompt), user_message(build_article_message(info, article))],
            has_text=info.has_text
        )
        
        await self._run_loop(article_id, conversation)
        if conversation.final is None:
            raise ArticleProcessingError(f"The model did not submit a valid assessment within {conversation.steps} steps")
        
        return ArticleResult(
            article_id=article_id,
            file_path=str(file_path),
            file_sha256=compute_file_sha256(file_path),
            model=self.config.llm.model,
            processed_at=datetime.now(UTC).isoformat(timespec="seconds"),
            references_stripped=article.references_removed,
            assessment=conversation.final,
            flags=collect_flags(self.config, self.reviewer, conversation.final, has_text=info.has_text),
            usage=conversation.usage,
            agent_steps=conversation.steps
        )

    async def _tools_for_model(self) -> list[ToolDefinition]:
        if self._tool_definitions is None:
            self._tool_definitions = [*await self.tools.describe_for_model(MODEL_TOOL_NAMES), self.submit_tool]
        return self._tool_definitions

    async def _run_loop(self, article_id: str, conversation: Conversation) -> None:
        tool_definitions: list[ToolDefinition] = await self._tools_for_model()
        while conversation.final is None and conversation.steps < self.config.agent.max_steps:
            conversation.steps += 1
            response: ChatResponse = await self.llm.complete(conversation.messages, tool_definitions)
            conversation.usage = conversation.usage.plus(response.prompt_tokens, response.completion_tokens)
            
            conversation.messages.append(response.to_message())
            if not response.tool_calls:
                conversation.messages.append(user_message(SUBMIT_REMINDER))
                continue
            for call in response.tool_calls:
                reply: str = await self._handle_tool_call(article_id, call, conversation)
                conversation.messages.append(tool_message(call, reply))

    async def _handle_tool_call(self, article_id: str, call: ToolCall, conversation: Conversation) -> str:
        if call.name != SUBMIT_TOOL_NAME:
            return await self._run_model_tool(article_id, call)
        
        if conversation.final is not None:
            return "An assessment was already accepted."
        
        review: SubmissionReview = await self.reviewer.review(article_id, call.arguments)
        # Quotes of a scanned PDF cannot be verified, so sending them back would not help.
        can_fix_quotes: bool = (
            conversation.has_text and conversation.quote_fix_rounds < self.config.agent.max_quote_fix_rounds
        )
        if review.problems or (review.quote_problems and can_fix_quotes):
            if not review.problems:
                conversation.quote_fix_rounds += 1
            return review.to_feedback()
        conversation.final = review.assessment
        return "Assessment accepted."

    async def _run_model_tool(self, article_id: str, call: ToolCall) -> str:
        if call.name not in MODEL_TOOL_NAMES:
            return f"Error: unknown tool '{call.name}'."
        try:
            arguments: dict[str, Any] = json.loads(call.arguments or "{}")
        except json.JSONDecodeError as e:
            return f"Error: arguments are not valid JSON ({e})."
        output: ToolOutput = await self.tools.call_for_model(call.name, {**arguments, INJECTED_ARGUMENT: article_id})
        return f"Error: {output.text}" if output.is_error else output.text