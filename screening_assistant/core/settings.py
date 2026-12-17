"""Secrets read from the environment or a git-ignored .env file."""

from pydantic_settings import BaseSettings, SettingsConfigDict


class EnvironmentSettings(BaseSettings):
    """Values that must not live in config.json under version control."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    llm_api_key: str | None = None
    scopus_api_key: str | None = None
    openalex_api_key: str | None = None