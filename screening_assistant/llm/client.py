"""Chat client for any OpenAI-compatible endpoint (OpenAI, Azure, OpenRouter, Ollama, vLLM, LM Studio...)."""

import logging
from typing import Any, Protocol

import httpx2
import openai
from openai import AsyncOpenAI

from screening_assistant.core.config import LlmConfig
from screening_assistant.core.errors import FatalLlmError, LlmError
from screening_assistant.llm.messages import ChatMessage, ChatResponse, ToolCall, ToolDefinition

logger: logging.Logger = logging.getLogger(__name__)

# The SDK retries transient failures (connection errors, 408/409/429/5xx) with exponential backoff.
TRANSIENT_ERROR_RETRIES: int = 4
# One retry per provider quirk we can adapt to (max_tokens name, unsupported temperature) plus the original call.
PARAMETER_ADAPTATION_ATTEMPTS: int = 3
# Errors that would repeat for every article.
FATAL_OPENAI_ERRORS: tuple[type[openai.OpenAIError], ...] = (
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.NotFoundError
)


class ChatClient(Protocol):
    async def complete(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> ChatResponse:
        """Send the conversation and return the model's reply.

        Raises:
            FatalLlmError: When every request would fail (authentication, unknown model).
            LlmError: When this request failed.
        """
        ...


class OpenAICompatibleClient:
    """Chat client that adapts to provider quirks (unsupported temperature / max_tokens parameters)."""

    def __init__(self, config: LlmConfig, api_key: str, http_client: httpx2.AsyncClient | None = None) -> None:
        self.config: LlmConfig = config
        self.client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=api_key,
            timeout=config.timeout_seconds,
            max_retries=TRANSIENT_ERROR_RETRIES,
            http_client=http_client
        )
        self.should_send_temperature: bool = config.temperature is not None
        self.max_tokens_parameter: str | None = "max_tokens" if config.max_output_tokens else None

    def _build_request(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> dict[str, Any]:
        request: dict[str, Any] = {"model": self.config.model, "messages": messages}
        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"
        if self.should_send_temperature:
            request["temperature"] = self.config.temperature
        if self.max_tokens_parameter:
            request[self.max_tokens_parameter] = self.config.max_output_tokens
        return request

    def _adapt_to(self, error: openai.BadRequestError) -> bool:
        """Adjust parameters after a rejected request; return True when a retry makes sense."""
        message: str = str(error).lower()
        if self.max_tokens_parameter == "max_tokens" and "max_tokens" in message:
            logger.info("Provider rejected max_tokens, retrying with max_completion_tokens")
            self.max_tokens_parameter = "max_completion_tokens"
            return True
        if self.should_send_temperature and "temperature" in message:
            logger.info("Provider rejected temperature, retrying without it")
            self.should_send_temperature = False
            return True
        return False

    async def complete(self, messages: list[ChatMessage], tools: list[ToolDefinition]) -> ChatResponse:
        """Send one chat-completions request.

        Raises:
            FatalLlmError: On authentication, permission or unknown-model errors.
            LlmError: When the provider rejects the request or stays unavailable after retries.
        """
        for _ in range(PARAMETER_ADAPTATION_ATTEMPTS):
            try:
                response: Any = await self.client.chat.completions.create(**self._build_request(messages, tools))
            except openai.BadRequestError as e:
                if not self._adapt_to(e):
                    raise LlmError(f"LLM request rejected: {e}") from e
                continue
            except FATAL_OPENAI_ERRORS as e:
                raise FatalLlmError(f"LLM provider error: {e}") from e
            except openai.OpenAIError as e:
                raise LlmError(f"LLM request failed: {e}") from e
            return _to_chat_response(response)
        raise LlmError("LLM request failed after adapting request parameters")


def _to_chat_response(response: Any) -> ChatResponse:
    message: Any = response.choices[0].message
    tool_calls: tuple[ToolCall, ...] = tuple(
        ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments or "{}")
        for call in (message.tool_calls or [])
        if getattr(call, "function", None) is not None
    )
    usage: Any = response.usage
    return ChatResponse(
        content=message.content,
        tool_calls=tool_calls,
        prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage, "completion_tokens", 0) or 0
    )