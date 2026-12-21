"""Models and loader for the user's config.json (a "research" section on top, a "screening" section below)."""

import json
import re
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from screening_assistant.core.errors import ConfigError
from screening_assistant.core.settings import EnvironmentSettings

COLUMN_NAME_PATTERN: re.Pattern[str] = re.compile(r"[A-Za-z0-9_\- ]+")
DEFAULT_MAX_OUTPUT_TOKENS: int = 8000
DEFAULT_TIMEOUT_SECONDS: float = 300.0
DEFAULT_MAX_STEPS: int = 15
DEFAULT_QUOTE_FIX_ROUNDS: int = 2
DEFAULT_QUOTE_THRESHOLD: float = 90.0
DEFAULT_CLAUDE_CODE_TIMEOUT_SECONDS: float = 1800.0
DEFAULT_MAX_PDF_MB: float = 50.0
DEFAULT_RESEARCH_OUTPUT_FILE: Path = Path("output") / "research.xlsx"

RESEARCH_TEMP_DIR_NAME: str = "temp"
RESEARCH_SECTION: str = "research"
SCREENING_SECTION: str = "screening"
XLSX_SUFFIX: str = ".xlsx"


class LlmProvider(StrEnum):
    """Which engine runs the screening agent."""

    OPENAI = "openai"  # any OpenAI-compatible chat-completions endpoint
    ANTHROPIC = "anthropic"  # Claude through the Anthropic API (anthropic SDK)
    CLAUDE_CODE = "claude_code"  # the local Claude Code CLI drives the MCP server (Claude subscription)


class Effort(StrEnum):
    """Claude reasoning effort (output_config.effort)."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"
    MAX = "max"


class ArticleFormat(StrEnum):
    """How the model receives an article."""

    TEXT = "text"  # Markdown made from the PDF's text layer; fewer tokens
    PDF = "pdf"  # the PDF itself, with an image of every page


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InputConfig(StrictModel):
    recursive: bool = False
    format: ArticleFormat = ArticleFormat.TEXT


class ClaudeCodeConfig(StrictModel):
    executable: str = "claude"
    timeout_seconds: float = Field(default=DEFAULT_CLAUDE_CODE_TIMEOUT_SECONDS, gt=0)


class LlmConfig(StrictModel):
    provider: LlmProvider = LlmProvider.OPENAI
    base_url: str | None = None
    model: str
    effort: Effort | None = None
    api_key: str | None = None
    temperature: float | None = 0.0
    max_output_tokens: int | None = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    price_per_million_input: float | None = None
    price_per_million_output: float | None = None
    claude_code: ClaudeCodeConfig = Field(default_factory=ClaudeCodeConfig)

    @model_validator(mode="after")
    def validate_base_url(self) -> "LlmConfig":
        if self.provider == LlmProvider.OPENAI and not self.base_url:
            raise ValueError("llm.base_url is required for the 'openai' provider")
        return self

    def resolve_api_key(self, environment: EnvironmentSettings | None = None) -> str:
        """Return the API key from config.json, or from LLM_API_KEY in the environment / .env file.

        Raises:
            ConfigError: If no key is configured anywhere.
        """
        if self.api_key:
            return self.api_key
        settings: EnvironmentSettings = environment if environment is not None else EnvironmentSettings()
        if settings.llm_api_key:
            return settings.llm_api_key
        raise ConfigError(
            "API key not found: set LLM_API_KEY (environment or .env) or screening.llm.api_key in config.json"
        )


class ProjectConfig(StrictModel):
    topic: str
    description: str | None = None
    inclusion_criteria: tuple[str, ...] = ()
    exclusion_criteria: tuple[str, ...] = ()


class ColumnConfig(StrictModel):
    name: str
    instruction: str
    model_config = ConfigDict(extra="forbid", frozen=True)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        stripped: str = value.strip()
        if not COLUMN_NAME_PATTERN.fullmatch(stripped):
            raise ValueError(f"column name '{value}' may contain only letters, digits, spaces, '_' and '-'")
        return stripped


class AgentConfig(StrictModel):
    max_steps: int = Field(default=DEFAULT_MAX_STEPS, ge=1)
    max_quote_fix_rounds: int = Field(default=DEFAULT_QUOTE_FIX_ROUNDS, ge=0)
    quote_match_threshold: float = Field(default=DEFAULT_QUOTE_THRESHOLD, ge=0, le=100)


class SourceCheckConfig(StrictModel):
    """Checking where an article was published (Crossref, Scopus) and optionally filtering on it."""

    enabled: bool = False
    require_peer_reviewed: bool = False
    min_citescore_percentile: float | None = Field(default=None, ge=0, le=100)
    reject_unknown: bool = False
    scopus_api_key: str | None = None
    crossref_mailto: str | None = None
    timeout_seconds: float = Field(default=30.0, gt=0)

    def resolve_scopus_api_key(self, environment: EnvironmentSettings | None = None) -> str | None:
        """The Scopus key from config.json, or SCOPUS_API_KEY from the environment / .env - None when neither is set."""
        if self.scopus_api_key and self.scopus_api_key.strip():
            return self.scopus_api_key.strip()
        settings: EnvironmentSettings = environment if environment is not None else EnvironmentSettings()
        return settings.scopus_api_key or None


def _require_xlsx(value: Path) -> Path:
    if value.suffix.lower() != XLSX_SUFFIX:
        raise ValueError(f"output_file must end with {XLSX_SUFFIX} (got '{value.name}')")
    return value


class PrescreenConfig(StrictModel):
    """What the research agent accepts or skips when it reads only the title, keywords and abstract."""

    context: str = ''
    accept: tuple[str, ...] = ()
    skip: tuple[str, ...] = ()


class ResearchConfig(StrictModel):
    """Finding articles in Scopus, prescreening them and downloading open-access PDFs from OpenAlex."""

    enabled: bool = False
    query: str = ''
    prescreen: PrescreenConfig = Field(default_factory=PrescreenConfig)
    output_file: Path = DEFAULT_RESEARCH_OUTPUT_FILE
    openalex_api_key: str | None = None
    max_pdf_mb: float = Field(default=DEFAULT_MAX_PDF_MB, gt=0)

    @field_validator("output_file")
    @classmethod
    def validate_output_file(cls, value: Path) -> Path:
        return _require_xlsx(value)

    @model_validator(mode="after")
    def validate_query(self) -> "ResearchConfig":
        if self.enabled and not self.query.strip():
            raise ValueError("research.query is required when research.enabled is true")
        return self

    def resolve_openalex_api_key(self, environment: EnvironmentSettings | None = None) -> str | None:
        """The OpenAlex key from config.json, or OPENALEX_API_KEY from the environment / .env - None when neither is set."""
        if self.openalex_api_key and self.openalex_api_key.strip():
            return self.openalex_api_key.strip()
        settings: EnvironmentSettings = environment if environment is not None else EnvironmentSettings()
        return settings.openalex_api_key or None


class AppConfig(StrictModel):
    """The "screening" section: assessing article PDFs (the original configuration of the tool)."""

    articles_dir: Path
    output_file: Path
    cache_dir: Path | None = None
    output_language: str = "pl"
    strip_references: bool = True
    input: InputConfig = Field(default_factory=InputConfig)
    llm: LlmConfig
    project: ProjectConfig
    columns: tuple[ColumnConfig, ...]
    agent: AgentConfig = Field(default_factory=AgentConfig)
    source_check: SourceCheckConfig = Field(default_factory=SourceCheckConfig)

    @field_validator("output_file")
    @classmethod
    def validate_output_file(cls, value: Path) -> Path:
        return _require_xlsx(value)

    @model_validator(mode="after")
    def validate_columns(self) -> "AppConfig":
        if not self.columns:
            raise ValueError("at least one column must be configured")
        names: list[str] = [column.name.lower() for column in self.columns]
        duplicates: set[str] = {name for name in names if names.count(name) > 1}
        if duplicates:
            raise ValueError(f"duplicate column names: {', '.join(sorted(duplicates))}")
        return self

    @property
    def resolved_cache_dir(self) -> Path:
        return self.cache_dir if self.cache_dir is not None else self.output_file.parent / "cache"


class ConfigFile(StrictModel):
    """The whole config.json: research (optional, off by default) and screening."""

    research: ResearchConfig = Field(default_factory=ResearchConfig)
    screening: AppConfig


def _resolve_relative(path: Path, base_dir: Path) -> Path:
    return path if path.is_absolute() else (base_dir / path).resolve()


def research_temp_dir(config_path: Path) -> Path:
    """The folder next to config.json where research mode keeps the PDF being assessed (full path, no 8.3 names)."""
    return config_path.resolve().parent / RESEARCH_TEMP_DIR_NAME


def _read_json(config_path: Path) -> dict[str, Any]:
    try:
        raw: Any = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ConfigError(f"Config file not found: {config_path}") from e
    except json.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in {config_path}: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"Invalid config {config_path}: the file must contain a JSON object")
    return raw


def _reject_flat_layout(raw: dict[str, Any], config_path: Path) -> None:
    """A config.json from before the split has the screening settings at the top level."""
    if SCREENING_SECTION not in raw and set(raw) & set(AppConfig.model_fields):
        raise ConfigError(
            f"{config_path} uses the old layout: move all its settings into a \"{SCREENING_SECTION}\" section "
            f"and optionally add a \"{RESEARCH_SECTION}\" section above it (see config.example.json)"
        )


def _resolve_paths(config: ConfigFile, config_path: Path) -> ConfigFile:
    """Resolve relative paths against the folder of config.json; research mode replaces articles_dir with temp."""
    base_dir: Path = config_path.resolve().parent
    screening: AppConfig = config.screening
    cache_dir: Path | None = _resolve_relative(screening.cache_dir, base_dir) if screening.cache_dir else None
    articles_dir: Path = (
        research_temp_dir(config_path)
        if config.research.enabled
        else _resolve_relative(screening.articles_dir, base_dir)
    )
    resolved_screening: AppConfig = screening.model_copy(
        update={
            "articles_dir": articles_dir,
            "output_file": _resolve_relative(screening.output_file, base_dir),
            "cache_dir": cache_dir
        }
    )
    resolved_research: ResearchConfig = config.research.model_copy(
        update={"output_file": _resolve_relative(config.research.output_file, base_dir)}
    )
    return config.model_copy(update={"research": resolved_research, "screening": resolved_screening})


def load_config(config_path: Path) -> ConfigFile:
    """Load and validate config.json.

    Relative paths inside the file are resolved against the directory that contains it. With research.enabled
    the screening articles_dir is ignored and replaced by the temp folder next to config.json.

    Args:
        config_path: Path to config.json.

    Returns:
        The validated, immutable configuration.

    Raises:
        ConfigError: If the file is missing, is not valid JSON, uses the old flat layout or fails validation.
    """
    raw: dict[str, Any] = _read_json(config_path)
    _reject_flat_layout(raw, config_path)
    try:
        config = ConfigFile.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"Invalid config {config_path}:\n{e}") from e
    return _resolve_paths(config, config_path)