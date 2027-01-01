"""Configuration and environment-variable validation tests."""

from __future__ import annotations

from pathlib import Path
from urllib.parse import urlparse

import pytest
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from dotenv import dotenv_values
from pydantic import ValidationError

from services.store_api.seed_data import build_seed_principals
from shared.config import A2A_AGENT_CARD_PATH, Settings, get_settings

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_NON_LLM_VARS = {
    "LLM_MODE",
    "GEMINI_MODEL",
    "POSTGRES_DB",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_PORT",
    "DATABASE_URL",
    "STORE_API_PORT",
    "ORDERS_AGENT_PORT",
    "ORCHESTRATOR_PORT",
    "STORE_API_URL",
    "ORDERS_AGENT_URL",
    "ORDERS_AGENT_CARD_URL",
    "ORCHESTRATOR_URL",
    "STORE_TOKEN_MERCHANT_A",
    "STORE_TOKEN_MERCHANT_B",
    "STORE_TOKEN_MERCHANT_C",
    "STORE_TOKEN_UNASSIGNED",
    "HTTP_TIMEOUT_SECONDS",
    "PROPOSAL_TTL_SECONDS",
    "LOG_LEVEL",
}


class TestEnvironmentFiles:
    """Validate .env, .env.example, docker.env.example, and .gitignore."""

    def test_gitignore_excludes_env(self) -> None:
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        assert ".env" in [line.strip() for line in gitignore.splitlines()]

    @pytest.mark.parametrize(
        "filename,expected_hosts",
        [
            (
                ".env",
                {
                    "STORE_API_URL": "localhost",
                    "ORDERS_AGENT_URL": "localhost",
                    "ORDERS_AGENT_CARD_URL": "localhost",
                    "ORCHESTRATOR_URL": "localhost",
                    "DATABASE_URL": "localhost",
                },
            ),
            (
                ".env.example",
                {
                    "STORE_API_URL": "localhost",
                    "ORDERS_AGENT_URL": "localhost",
                    "ORDERS_AGENT_CARD_URL": "localhost",
                    "ORCHESTRATOR_URL": "localhost",
                    "DATABASE_URL": "localhost",
                },
            ),
            (
                "docker.env.example",
                {
                    "STORE_API_URL": "store-api",
                    "ORDERS_AGENT_URL": "orders-agent",
                    "ORDERS_AGENT_CARD_URL": "orders-agent",
                    "ORCHESTRATOR_URL": "orchestrator",
                    "DATABASE_URL": "postgres",
                },
            ),
        ],
    )
    def test_env_file_completeness_and_consistency(
        self, filename: str, expected_hosts: dict[str, str]
    ) -> None:
        values = dotenv_values(ROOT / filename)

        # LLM API key MUST remain empty and mode MUST be fake
        assert values.get("LLM_MODE") == "fake"
        assert (values.get("GOOGLE_API_KEY") or "") == ""

        # Every non-LLM required variable must be present and non-empty
        for key in REQUIRED_NON_LLM_VARS:
            assert key in values, f"Missing {key} in {filename}"
            assert values[key] and values[key].strip(), f"Empty {key} in {filename}"

        # Service URLs and DATABASE_URL must match expected hostnames & ports
        for key, host in expected_hosts.items():
            parsed = urlparse(values[key] or "")
            assert parsed.hostname == host, f"{filename}: {key} host={parsed.hostname}"

        assert urlparse(values["STORE_API_URL"] or "").port == int(
            values["STORE_API_PORT"] or "0"
        )
        assert urlparse(values["ORDERS_AGENT_URL"] or "").port == int(
            values["ORDERS_AGENT_PORT"] or "0"
        )
        assert urlparse(values["ORCHESTRATOR_URL"] or "").port == int(
            values["ORCHESTRATOR_PORT"] or "0"
        )

        # A2A Agent Card URL must match the official a2a-sdk well-known path
        card_parsed = urlparse(values["ORDERS_AGENT_CARD_URL"] or "")
        assert card_parsed.path == AGENT_CARD_WELL_KNOWN_PATH
        assert card_parsed.port == int(values["ORDERS_AGENT_PORT"] or "0")

        # DATABASE_URL credentials & db name must match POSTGRES_* vars
        db_parsed = urlparse(values["DATABASE_URL"] or "")
        assert db_parsed.username == values["POSTGRES_USER"]
        assert db_parsed.password == values["POSTGRES_PASSWORD"]
        assert db_parsed.port == int(values["POSTGRES_PORT"] or "0")
        assert db_parsed.path.lstrip("/") == values["POSTGRES_DB"]


class TestSettingsValidation:
    """Validate Settings model behavior and token consistency."""

    def test_a2a_agent_card_path_matches_installed_sdk(self) -> None:
        assert A2A_AGENT_CARD_PATH == AGENT_CARD_WELL_KNOWN_PATH

    def test_loaded_settings_match_fake_mode_and_empty_key(self) -> None:
        settings = get_settings()
        assert settings.LLM_MODE == "fake"
        assert settings.GOOGLE_API_KEY == ""
        assert settings.ORDERS_AGENT_CARD_URL.endswith(AGENT_CARD_WELL_KNOWN_PATH)

    def test_store_api_seed_tokens_match_settings(self) -> None:
        settings = get_settings()
        principals = {p.user: p for p in build_seed_principals()}
        assert principals["support-user-a"].bearer_token == settings.STORE_TOKEN_MERCHANT_A
        assert principals["support-user-b"].bearer_token == settings.STORE_TOKEN_MERCHANT_B
        assert principals["support-user-c"].bearer_token == settings.STORE_TOKEN_MERCHANT_C
        assert principals["unassigned-user"].bearer_token == settings.STORE_TOKEN_UNASSIGNED
        assert principals["unassigned-user"].merchant is None

    def test_gemini_mode_requires_api_key(self) -> None:
        with pytest.raises(ValidationError, match="GOOGLE_API_KEY"):
            Settings(_env_file=None, LLM_MODE="gemini", GOOGLE_API_KEY="")

    def test_duplicate_merchant_tokens_rejected(self) -> None:
        with pytest.raises(ValidationError, match="unique"):
            Settings(
                _env_file=None,
                STORE_TOKEN_MERCHANT_A="same-token",
                STORE_TOKEN_MERCHANT_B="same-token",
            )
