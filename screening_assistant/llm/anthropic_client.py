"""Chat client for Claude through the Anthropic API (official `anthropic` SDK).

The agent keeps its conversation in the chat-completions shape; this module converts it to the Messages API
(system prompt, tool_use / tool_result blocks, PDF document blocks) and back.
"""

import json
import logging
from typing import Any

import anthropic
import httpx2
from anthropic import AsyncAnthropic

from screening_assistant.core.config import LlmConfig
from screening_assistant.core.errors import FatalLlmError, LlmError
from screening_assistant.llm.messages import PROVIDER_CONTENT_KEY, ChatMessage, ChatResponse, ToolCall, ToolDefinition

logger: logging.Logger = logging.getLogger(__name__)

TRANSIENT_ERROR_RETRIES: int = 4
# Thinking and long tool inputs (the whole assessment) need room; requests are streamed, so no HTTP timeout risk.
DEFAULT_ANTHROPIC_MAX_TOKENS: int = 32_000
PDF_DATA_URL_PREFIX: str = "data:application/pdf;base64,"
FALLBACK_BETA: str = "server-side-fallback-2026-07-01"
# Models that accept server-side refusal fallbacks (`fallbacks: "default"`).
FALLBACK_MODELS: frozenset[str] = frozenset(
    {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
)
# Blocks that must not be echoed back when they precede a mid-output fallback boundary.
PRE_FALLBACK_DROPPED_TYPES: frozenset[str] = frozenset({"thinking", "redacted_thinking", "tool_use", "server_tool_use"})
FATAL_ANTHROPIC_ERRORS: tuple[type[anthropic.AnthropicError], ...] = (
    anthropic.AuthenticationError,
    anthropic.PermissionDeniedError,
    anthropic.NotFoundError
)


class AnthropicClient:
    """ChatClient for Claude: adaptive thinking, prompt caching, PDF document blocks, refusal fallbacks."""

    def __init__(self, config: LlmConfig, http_client: httpx2.AsyncClient | None = None) -> None:
        self.config: LlmConfig = config
        options: dict[str, Any] = {
            "timeout": config.timeout_seconds,
            "max_retries": TRANSIENT_ERROR_RETRIES,
            "http_client": http_client
        }
        # Without a key in config.json the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile.
        if config.api_key:
            options["api_key"] = config.api_key
        if config.base_url:
            options["base_url"] = config.base_url
        self.client = AsyncAnthropic(**options)

    def build_request(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> dict[str, Any]:
        system, converted = to_anthropic_messages(messages)
        request: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_output_tokens or DEFAULT_ANTHROPIC_MAX_TOKENS,
            "messages": converted,
            "thinking": {"type": "adaptive"},
            # Caches the longest stable prefix (tools, system prompt, article, earlier turns).
            "cache_control": {"type": "ephemeral"}
        }
        if system:
            request["system"] = system
        if tools:
            request["tools"] = [to_anthropic_tool(tool) for tool in tools]
        if self.config.effort is not None:
            request["output_config"] = {"effort": self.config.effort.value}
        if self.config.model in FALLBACK_MODELS:
            request["betas"] = [FALLBACK_BETA]
            request["fallbacks"] = "default"
        return request

    async def complete(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> ChatResponse:
        """Send one streamed Messages API request and return the final message.

        Raises:
            FatalLlmError: On authentication, permission or unknown-model errors.
            LlmError: On other API errors, a refusal, or a reply cut off by max_tokens.
        """
        try:
            async with self.client.beta.messages.stream(**self.build_request(messages, tools)) as stream:
                message: Any = await stream.get_final_message()
        except FATAL_ANTHROPIC_ERRORS as e:
            raise FatalLlmError(f"Anthropic API error: {e}") from e
        except anthropic.AnthropicError as e:
            raise LlmError(f"Anthropic API request failed: {e}") from e
        return to_chat_response(message)


def to_anthropic_tool(tool: ToolDefinition) -> dict[str, Any]:
    """Convert an OpenAI-style function definition to an Anthropic tool."""
    function: dict[str, Any] = tool["function"]
    return {
        "name": function["name"],
        "description": function.get("description", ''),
        "input_schema": function.get("parameters") or {"type": "object", "properties": {}}
    }


def _user_blocks(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    documents: list[dict[str, Any]] = []
    texts: list[dict[str, Any]] = []
    for part in content:
        if part.get("type") == "file":
            data_url: str = part["file"]["file_data"]
            if not data_url.startswith(PDF_DATA_URL_PREFIX):
                raise LlmError("Only PDF files can be attached for the Anthropic provider")
            documents.append(
                {
                    "type": "document",
                    "source": {
                        "type": "base64",
                        "media_type": "application/pdf",
                        "data": data_url.removeprefix(PDF_DATA_URL_PREFIX)
                    }
                }
            )
        elif part.get("type") == "text":
            texts.append({"type": "text", "text": part["text"]})
    # Documents go before the instructions that refer to them.
    return [*documents, *texts]


def _assistant_blocks(message: ChatMessage) -> list[dict[str, Any]]:
    provider_content: list[dict[str, Any]] | None = message.get(PROVIDER_CONTENT_KEY)
    if provider_content is not None:
        return provider_content
    blocks: list[dict[str, Any]] = []
    if message.get("content"):
        blocks.append({"type": "text", "text": message["content"]})
    for call in message.get("tool_calls") or []:
        function: dict[str, Any] = call["function"]
        blocks.append(
            {
                "type": "tool_use",
                "id": call["id"],
                "name": function["name"],
                "input": json.loads(function.get("arguments") or "{}")
            }
        )
    return blocks


def to_anthropic_messages(messages: list[ChatMessage]) -> tuple[str, list[dict[str, Any]]]:
    """Split chat-completions messages into the system prompt and Messages API messages.

    Consecutive tool results are merged into one user message, as the API expects.
    """
    system_parts: list[str] = []
    converted: list[dict[str, Any]] = []
    for message in messages:
        role: str = message["role"]
        if role == "system":
            system_parts.append(message["content"])
        elif role == "assistant":
            converted.append({"role": "assistant", "content": _assistant_blocks(message)})
        elif role == "tool":
            result: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": message["tool_call_id"],
                "content": message["content"]
            }
            previous: dict[str, Any] | None = converted[-1] if converted else None
            if previous is not None and previous["role"] == "user" and _is_tool_result_list(previous["content"]):
                previous["content"].append(result)
            else:
                converted.append({"role": "user", "content": [result]})
        else:
            converted.append({"role": "user", "content": _user_blocks(message["content"])})
    return '\n\n'.join(system_parts), converted


def _is_tool_result_list(content: Any) -> bool:
    return isinstance(content, list) and all(block.get("type") == "tool_result" for block in content)


def _echo_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Content to send back next turn: after a mid-output fallback, drop model-internal blocks before it."""
    boundaries: list[int] = [index for index, block in enumerate(blocks) if block.get("type") == "fallback"]
    if not boundaries:
        return blocks
    last_boundary: int = boundaries[-1]
    return [
        block
        for index, block in enumerate(blocks)
        if index >= last_boundary or block.get("type") not in PRE_FALLBACK_DROPPED_TYPES
    ]


def to_chat_response(message: Any) -> ChatResponse:
    """Convert a (beta) Messages API response.

    Raises:
        LlmError: If the model refused or the reply was cut off by max_tokens (tool input may be incomplete).
    """
    if message.stop_reason == "refusal":
        details: Any = getattr(message, "stop_details", None)
        category: str = getattr(details, "category", None) or "unspecified"
        raise LlmError(f"The model declined the request (category: {category})")
    if message.stop_reason == "max_tokens":
        raise LlmError("The reply was cut off by max_tokens - increase llm.max_output_tokens in config.json")

    blocks: list[dict[str, Any]] = _echo_blocks([block.to_dict() for block in message.content])
    texts: list[str] = [block["text"] for block in blocks if block.get("type") == "text"]
    tool_calls: tuple[ToolCall, ...] = tuple(
        ToolCall(id=block["id"], name=block["name"], arguments=json.dumps(block.get("input") or {}))
        for block in blocks
        if block.get("type") == "tool_use"
    )
    usage: Any = message.usage
    prompt_tokens: int = (
        (usage.input_tokens or 0)
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
        + (getattr(usage, "cache_read_input_tokens", 0) or 0)
    )
    return ChatResponse(
        content='\n'.join(texts) or None,
        tool_calls=tool_calls,
        prompt_tokens=prompt_tokens,
        completion_tokens=usage.output_tokens or 0,
        provider_content=tuple(blocks)
    )