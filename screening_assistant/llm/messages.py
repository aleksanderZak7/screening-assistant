"""Provider-neutral representation of chat messages and tool calls."""

from dataclasses import dataclass, field
from typing import Any

ChatMessage = dict[str, Any]
ToolDefinition = dict[str, Any]
# Key of an assistant message holding the provider's own content blocks (e.g. Claude thinking blocks),
# which must be sent back unchanged on the next request.
PROVIDER_CONTENT_KEY: str = "provider_content"


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatResponse:
    content: str | None
    tool_calls: tuple[ToolCall, ...] = field(default_factory=tuple)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    provider_content: tuple[dict[str, Any], ...] | None = None

    def to_message(self) -> ChatMessage:
        """Assistant message in the chat-completions format, to append to the conversation."""
        message: ChatMessage = {"role": "assistant", "content": self.content or ''}
        if self.tool_calls:
            message["tool_calls"] = [
                {"id": call.id, "type": "function", "function": {"name": call.name, "arguments": call.arguments}}
                for call in self.tool_calls
            ]
        if self.provider_content is not None:
            message[PROVIDER_CONTENT_KEY] = list(self.provider_content)
        return message


def tool_message(call: ToolCall, content: str) -> ChatMessage:
    return {"role": "tool", "tool_call_id": call.id, "content": content}


def user_message(content: str | list[dict[str, Any]]) -> ChatMessage:
    return {"role": "user", "content": content}


def system_message(content: str) -> ChatMessage:
    return {"role": "system", "content": content}