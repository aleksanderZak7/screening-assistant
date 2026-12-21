"""Payloads exchanged between the articles MCP server and the agents (MCP structured tool output)."""

from pydantic import BaseModel, ConfigDict


class PayloadModel(BaseModel):
    model_config = ConfigDict(frozen=True)


class ArticleInfo(PayloadModel):
    """What is known about an article without reading it; the model reads the article itself."""

    article_id: str
    file_name: str
    page_count: int
    has_text: bool
    metadata: dict[str, str]


class ArticlePdf(PayloadModel):
    article_id: str
    file_name: str
    data_base64: str
    original_page_numbers: list[int]
    references_removed: bool


class ArticleText(PayloadModel):
    article_id: str
    file_name: str
    text: str
    original_page_numbers: list[int]
    references_removed: bool


class QuoteVerification(PayloadModel):
    is_verified: bool
    score: float
    page: int | None