"""Use case: estimate token usage and cost before a run."""

from dataclasses import dataclass

from screening_assistant.agent.prompts import build_submit_tool, build_system_prompt
from screening_assistant.core.config import AppConfig
from screening_assistant.core.errors import DocumentError
from screening_assistant.documents.document import Document, load_document
from screening_assistant.documents.pdf_trimmer import TrimmedPdf, prepare_pdf_for_model
from screening_assistant.services.screening_service import RunOptions, select_articles

CHARS_PER_TOKEN: float = 4.0
# Providers bill each PDF page as its extracted text plus a page image; this is a rough average for the image.
PDF_PAGE_IMAGE_TOKENS: int = 1000
ESTIMATED_OUTPUT_TOKENS: int = 2500
TOKENS_PER_MILLION: int = 1_000_000


@dataclass(frozen=True)
class ArticleEstimate:
    article_id: str
    page_count: int
    is_references_stripped: bool
    has_text: bool
    input_tokens: int
    error: str | None = None


@dataclass(frozen=True)
class Estimate:
    articles: tuple[ArticleEstimate, ...]
    input_tokens: int
    output_tokens: int
    cost: float | None


def _estimate_input_tokens(document: Document, pdf: TrimmedPdf, prompt_overhead: int) -> int:
    kept_chars: int = sum(len(document.pages[number - 1]) for number in pdf.original_page_numbers)
    return int(kept_chars / CHARS_PER_TOKEN) + len(pdf.original_page_numbers) * PDF_PAGE_IMAGE_TOKENS + prompt_overhead


def estimate_run(config: AppConfig) -> Estimate:
    """Approximate tokens (≈4 characters per token) for one pass over all articles.

    Each PDF page counts as its text plus a page image. Quote corrections add more; the cost is computed only
    when prices are configured.
    """
    prompt_overhead: int = int(
        (len(build_system_prompt(config)) + len(str(build_submit_tool(config)))) / CHARS_PER_TOKEN
    )
    estimates: list[ArticleEstimate] = []
    for article_id, path in select_articles(config, RunOptions()).items():
        try:
            document: Document = load_document(path, article_id)
            pdf: TrimmedPdf = prepare_pdf_for_model(path, remove_references=config.strip_references)
        except DocumentError as e:
            estimates.append(ArticleEstimate(article_id, 0, False, False, 0, error=str(e)))
            continue
        estimates.append(
            ArticleEstimate(
                article_id=article_id,
                page_count=len(pdf.original_page_numbers),
                is_references_stripped=pdf.references_removed,
                has_text=document.has_text,
                input_tokens=_estimate_input_tokens(document, pdf, prompt_overhead)
            )
        )
    input_tokens: int = sum(item.input_tokens for item in estimates)
    output_tokens: int = ESTIMATED_OUTPUT_TOKENS * sum(1 for item in estimates if item.error is None)
    cost: float | None = None
    if config.llm.price_per_million_input is not None and config.llm.price_per_million_output is not None:
        cost = (
            input_tokens * config.llm.price_per_million_input + output_tokens * config.llm.price_per_million_output
        ) / TOKENS_PER_MILLION
    return Estimate(tuple(estimates), input_tokens, output_tokens, cost)