"""Shared pytest fixtures for ShopHub tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from services.store_api.main import create_app
from services.store_api.store import OrderStore
from shared.config import get_settings

_settings = get_settings()
TOKEN_MERCHANT_A = _settings.STORE_TOKEN_MERCHANT_A
TOKEN_MERCHANT_B = _settings.STORE_TOKEN_MERCHANT_B
TOKEN_MERCHANT_C = _settings.STORE_TOKEN_MERCHANT_C
TOKEN_UNASSIGNED = _settings.STORE_TOKEN_UNASSIGNED


def auth_headers(token: str) -> dict[str, str]:
    """Build an Authorization Bearer header dictionary."""
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def store() -> OrderStore:
    """Fresh deterministic OrderStore instance per test."""
    return OrderStore()


@pytest.fixture
def client(store: OrderStore) -> TestClient:
    """FastAPI TestClient backed by an isolated in-memory OrderStore."""
    app = create_app(store=store)
    return TestClient(app)
