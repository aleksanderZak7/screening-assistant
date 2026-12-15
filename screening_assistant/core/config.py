"""Models and loader for the user's config.json."""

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


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InputConfig(StrictModel):
    recursive: bool = False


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
        raise ConfigError("API key not found: set LLM_API_KEY (environment or .env) or llm.api_key in config.json")


class ProjectConfig(StrictModel):
    topic: str
    description: str | None = None
    inclusion_criteria: tuple[str, ...] = ()
    exclusion_criteria: tuple[str, ...] = ()


class ColumnConfig(StrictModel):
    name: str
    instruction: str
    is_quote_required: bool = Field(default=True, alias="quote_required")

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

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


class AppConfig(StrictModel):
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
        if value.suffix.lower() != ".xlsx":
            raise ValueError(f"output_file must end with .xlsx (got '{value.name}')")
        return value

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


def _resolve_relative(path: Path, base_dir: Path) -> Path:
    return path if path.is_absolute() else (base_dir / path).resolve()


def load_config(config_path: Path) -> AppConfig:
    """Load and validate config.json.

    Relative paths inside the file are resolved against the directory that contains it.

    Args:
        config_path: Path to config.json.

    Returns:
        The validated, immutable configuration.

    Raises:
        ConfigError: If the file is missing, is not valid JSON or fails validation.
    """
    try:
        raw: dict[str, Any] = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ConfigError(f"Config file not found: {config_path}") from e
    except json.JSONDecodeError as e:
        raise ConfigError(f"Invalid JSON in {config_path}: {e}") from e

    try:
        config = AppConfig.model_validate(raw)
    except ValidationError as e:
        raise ConfigError(f"Invalid config {config_path}:\n{e}") from e

    base_dir: Path = config_path.resolve().parent
    cache_dir: Path | None = _resolve_relative(config.cache_dir, base_dir) if config.cache_dir else None
    
    return config.model_copy(
        update={
            "articles_dir": _resolve_relative(config.articles_dir, base_dir),
            "output_file": _resolve_relative(config.output_file, base_dir),
            "cache_dir": cache_dir
        }
    )