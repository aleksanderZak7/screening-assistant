"""Typed access to the articles MCP server for the agent."""

import json
from dataclasses import dataclass
from typing import Any, Protocol, TypeVar

from mcp import Client
from mcp.types import CallToolResult, Tool
from pydantic import BaseModel, ValidationError

from screening_assistant.core.errors import ArticleProcessingError
from screening_assistant.domain.article import ArticleInfo, ArticlePdf, ArticleText, QuoteVerification
from screening_assistant.llm.messages import ToolDefinition

INJECTED_ARGUMENT: str = "article_id"

PayloadT = TypeVar("PayloadT", bound=BaseModel)


@dataclass(frozen=True)
class ToolOutput:
    is_error: bool
    text: str
    data: dict[str, Any] | None


class ArticleTools(Protocol):
    """What the agent needs from the articles server; a fake implementation is used in unit tests."""

    async def get_article(self, article_id: str) -> ArticleInfo: ...

    async def get_article_pdf(self, article_id: str) -> ArticlePdf: ...

    async def get_article_text(self, article_id: str) -> ArticleText: ...

    async def verify_quote(self, article_id: str, quote: str) -> QuoteVerification: ...

    async def call_for_model(self, name: str, arguments: dict[str, Any]) -> ToolOutput: ...

    async def describe_for_model(self, names: tuple[str, ...]) -> list[ToolDefinition]: ...


class McpArticleTools:
    """ArticleTools backed by an MCP client session."""

    def __init__(self, client: Client) -> None:
        self.client: Client = client

    async def call_for_model(self, name: str, arguments: dict[str, Any]) -> ToolOutput:
        """Call any tool and return its raw output (errors are returned, not raised)."""
        result: CallToolResult = await self.client.call_tool(name, arguments)
        text: str = '\n'.join(getattr(item, "text", '') for item in result.content)
        return ToolOutput(is_error=bool(result.is_error), text=text, data=result.structured_content)

    async def _call_typed(self, name: str, arguments: dict[str, Any], model: type[PayloadT]) -> PayloadT:
        output: ToolOutput = await self.call_for_model(name, arguments)
        if output.is_error or output.data is None:
            raise ArticleProcessingError(f"MCP tool {name} failed: {output.text}")
        try:
            return model.model_validate(output.data)
        except ValidationError as e:
            raise ArticleProcessingError(f"MCP tool {name} returned unexpected data: {e}") from e

    async def get_article(self, article_id: str) -> ArticleInfo:
        return await self._call_typed("get_article", {"article_id": article_id}, ArticleInfo)

    async def get_article_pdf(self, article_id: str) -> ArticlePdf:
        return await self._call_typed("get_article_pdf", {"article_id": article_id}, ArticlePdf)

    async def get_article_text(self, article_id: str) -> ArticleText:
        return await self._call_typed("get_article_text", {"article_id": article_id}, ArticleText)

    async def verify_quote(self, article_id: str, quote: str) -> QuoteVerification:
        return await self._call_typed("verify_quote", {"article_id": article_id, "quote": quote}, QuoteVerification)

    async def describe_for_model(self, names: tuple[str, ...]) -> list[ToolDefinition]:
        """Function definitions of the selected tools; article_id is hidden because the host injects it."""
        listed: list[Tool] = (await self.client.list_tools()).tools
        return [_to_function_definition(tool) for tool in listed if tool.name in names]


def _to_function_definition(tool: Tool) -> ToolDefinition:
    schema: dict[str, Any] = json.loads(json.dumps(tool.input_schema))
    schema.get("properties", {}).pop(INJECTED_ARGUMENT, None)
    schema["required"] = [item for item in schema.get("required", []) if item != INJECTED_ARGUMENT]
    schema.pop("title", None)
    return {
        "type": "function",
        "function": {"name": tool.name, "description": tool.description or '', "parameters": schema}
    }