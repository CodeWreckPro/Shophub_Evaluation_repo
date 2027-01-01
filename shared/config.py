"""Centralized Pydantic settings for all ShopHub services.

Reads values from environment variables and (when present) the repository's
local `.env` file. LLM API keys remain empty by default so the entire system
runs offline in `LLM_MODE=fake`.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Matches a2a.utils.constants.AGENT_CARD_WELL_KNOWN_PATH in a2a-sdk 1.4.1
A2A_AGENT_CARD_PATH = "/.well-known/agent-card.json"


class Settings(BaseSettings):
    """Typed environment configuration shared across Store API, Orders Agent, and Orchestrator."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # --- LLM configuration ---
    LLM_MODE: Literal["fake", "gemini"] = "fake"
    GOOGLE_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TEMPERATURE: float | None = Field(default=None, ge=0.0, le=2.0)

    # --- PostgreSQL configuration ---
    POSTGRES_DB: str = "shophub"
    POSTGRES_USER: str = "shophub"
    POSTGRES_PASSWORD: str = "shophub_dev_password"
    POSTGRES_PORT: int = Field(default=5432, ge=1, le=65535)
    DATABASE_URL: str = ""
    RUN_DB_MIGRATIONS: bool = True

    # --- Service ports ---
    STORE_API_PORT: int = Field(default=8001, ge=1, le=65535)
    ORDERS_AGENT_PORT: int = Field(default=8002, ge=1, le=65535)
    ORCHESTRATOR_PORT: int = Field(default=8000, ge=1, le=65535)

    # --- Service URLs (overridden with Docker service names in docker-compose.yml) ---
    STORE_API_URL: str = ""
    ORDERS_AGENT_URL: str = ""
    ORDERS_AGENT_CARD_URL: str = ""
    ORCHESTRATOR_URL: str = ""

    # --- Synthetic development-only Store API bearer tokens ---
    STORE_TOKEN_MERCHANT_A: str = "mock-token-merchant-a"
    STORE_TOKEN_MERCHANT_B: str = "mock-token-merchant-b"
    STORE_TOKEN_MERCHANT_C: str = "mock-token-merchant-c"
    STORE_TOKEN_UNASSIGNED: str = "mock-token-unassigned"

    # --- Operational tuning (optional with safe defaults) ---
    HTTP_TIMEOUT_SECONDS: float = Field(default=15.0, gt=0)
    PROPOSAL_TTL_SECONDS: int = Field(default=900, gt=0)
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    ENABLE_TEST_RESET: bool = False
    TEST_RESET_TOKEN: str = ""

    @model_validator(mode="after")
    def _populate_derived_defaults(self) -> "Settings":
        if not self.STORE_API_URL:
            self.STORE_API_URL = f"http://localhost:{self.STORE_API_PORT}"
        if not self.ORDERS_AGENT_URL:
            self.ORDERS_AGENT_URL = f"http://localhost:{self.ORDERS_AGENT_PORT}"
        if not self.ORDERS_AGENT_CARD_URL:
            self.ORDERS_AGENT_CARD_URL = (
                f"{self.ORDERS_AGENT_URL.rstrip('/')}{A2A_AGENT_CARD_PATH}"
            )
        if not self.ORCHESTRATOR_URL:
            self.ORCHESTRATOR_URL = f"http://localhost:{self.ORCHESTRATOR_PORT}"
        if not self.DATABASE_URL:
            self.DATABASE_URL = (
                f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
                f"@localhost:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
            )
        return self

    @model_validator(mode="after")
    def _validate_distinct_tokens(self) -> "Settings":
        tokens = [
            self.STORE_TOKEN_MERCHANT_A,
            self.STORE_TOKEN_MERCHANT_B,
            self.STORE_TOKEN_MERCHANT_C,
            self.STORE_TOKEN_UNASSIGNED,
        ]
        if any(not tok or not tok.strip() for tok in tokens):
            raise ValueError("Store API bearer tokens must not be empty.")
        if len(set(tokens)) != len(tokens):
            raise ValueError("Each Store API bearer token must be unique.")
        return self

    @model_validator(mode="after")
    def _validate_llm_mode(self) -> "Settings":
        if self.LLM_MODE == "gemini" and not self.GOOGLE_API_KEY.strip():
            raise ValueError(
                "GOOGLE_API_KEY must be set when LLM_MODE=gemini. "
                "Use LLM_MODE=fake to run offline without an API key."
            )
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance loaded from environment / `.env`."""
    return Settings()


# Backward-compatible module-level accessors used by Phase 1 code
_default_settings = get_settings()
STORE_API_PORT: int = _default_settings.STORE_API_PORT
ORDERS_AGENT_PORT: int = _default_settings.ORDERS_AGENT_PORT
ORCHESTRATOR_PORT: int = _default_settings.ORCHESTRATOR_PORT
STORE_API_URL: str = _default_settings.STORE_API_URL
ORDERS_AGENT_URL: str = _default_settings.ORDERS_AGENT_URL
ORDERS_AGENT_CARD_URL: str = _default_settings.ORDERS_AGENT_CARD_URL
