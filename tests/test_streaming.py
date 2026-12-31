"""Phase 6 SSE streaming tests for POST /chat/stream (R6)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from services.orchestrator.a2a_client import OrdersA2AClient
from services.orchestrator.approvals import ApprovalRegistry
from services.orchestrator.discovery import OrdersAgentDiscovery
from services.orchestrator.main import create_app as create_orchestrator_app
from services.orders_agent.main import create_app as create_orders_app
from services.orders_agent.proposals import ProposalStore
from services.orders_agent.store_client import StoreAPIClient
from services.store_api.main import create_app as create_store_app
from services.store_api.store import OrderStore
from tests.conftest import (
    TOKEN_MERCHANT_A,
    TOKEN_MERCHANT_B,
    TOKEN_UNASSIGNED,
    auth_headers,
)

STORE_URL = "http://store-api.test"
ORDERS_URL = "http://orders-agent.test"
ORDERS_CARD_URL = f"{ORDERS_URL}/.well-known/agent-card.json"
ORCH_URL = "http://orchestrator.test"


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data_lines.append(line.removeprefix("data:").strip())
        if event_name and data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _build_stack() -> dict[str, Any]:
    store = OrderStore()
    store_app = create_store_app(store=store)
    store_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
    )
    store_client = StoreAPIClient(base_url=STORE_URL, http_client=store_http)
    orders_app = create_orders_app(
        store_client=store_client,
        proposal_store=ProposalStore(ttl_seconds=900),
        public_base_url=ORDERS_URL,
    )
    a2a_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=orders_app), base_url=ORDERS_URL
    )
    discovery = OrdersAgentDiscovery(
        agent_card_url=ORDERS_CARD_URL, http_client=a2a_http
    )
    orch_app = create_orchestrator_app(
        discovery=discovery,
        a2a_client=OrdersA2AClient(discovery=discovery, http_client=a2a_http),
        checkpointer=MemorySaver(),
        approval_registry=ApprovalRegistry(ttl_seconds=900),
        store_api_url=STORE_URL,
        store_http_client=httpx.AsyncClient(
            transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
        ),
    )
    return {"store": store, "orch_app": orch_app}


class TestSSEStreaming:
    """Verify real LangGraph event streaming over Server-Sent Events."""

    @pytest.mark.anyio
    async def test_stream_paid_orders_emits_full_event_sequence(self) -> None:
        stack = _build_stack()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=stack["orch_app"]), base_url=ORCH_URL
        ) as client:
            resp = await client.post(
                "/chat/stream",
                json={"thread_id": "sse-paid", "message": "Show me my paid orders."},
                headers=auth_headers(TOKEN_MERCHANT_A),
            )

        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse(resp.text)
        names = [name for name, _ in events]

        assert names[0] == "message_started"
        assert names[1] == "agent_started"
        assert "tool_started" in names
        assert "tool_finished" in names
        assert names.index("tool_started") < names.index("tool_finished")
        assert names[-1] == "done"

        # Multiple incremental token chunks (not one giant fake blob)
        token_chunks = [data["text"] for name, data in events if name == "token"]
        assert len(token_chunks) >= 3
        full_text = "".join(token_chunks)
        assert "1042" in full_text
        assert "1043" in full_text
        assert "2001" not in full_text

        # Zero bearer tokens or customer PII in stream
        assert TOKEN_MERCHANT_A not in resp.text
        assert "@customer.example" not in resp.text
        assert "+1-555-" not in resp.text

    @pytest.mark.anyio
    async def test_stream_refund_emits_approval_required_without_mutating(self) -> None:
        stack = _build_stack()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=stack["orch_app"]), base_url=ORCH_URL
        ) as client:
            resp = await client.post(
                "/chat/stream",
                json={"thread_id": "sse-refund", "message": "Refund order 1042."},
                headers=auth_headers(TOKEN_MERCHANT_A),
            )

        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        names = [name for name, _ in events]
        assert "tool_started" in names
        assert "tool_finished" in names
        assert "approval_required" in names
        assert names[-1] == "done"

        approval_event = next(data for name, data in events if name == "approval_required")
        assert approval_event["action"] == "refund"
        assert approval_event["order_id"] == 1042
        assert approval_event["amount"] == 249.99
        proposal_id = approval_event["proposal_id"]

        # Order MUST still be PAID until explicit approve
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

        # Approve works seamlessly against proposal created via /chat/stream
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=stack["orch_app"]), base_url=ORCH_URL
        ) as client:
            approved = await client.post(
                f"/approvals/{proposal_id}/approve",
                headers=auth_headers(TOKEN_MERCHANT_A),
            )
        assert approved.status_code == 200
        assert approved.json()["order"]["status"] == "REFUNDED"

    @pytest.mark.anyio
    async def test_stream_cross_merchant_lookup_emits_error_event(self) -> None:
        stack = _build_stack()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=stack["orch_app"]), base_url=ORCH_URL
        ) as client:
            resp = await client.post(
                "/chat/stream",
                json={"thread_id": "sse-err", "message": "Find order 2001."},
                headers=auth_headers(TOKEN_MERCHANT_A),
            )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        names = [name for name, _ in events]
        assert "error" in names
        assert names[-1] == "done"
        err_event = next(data for name, data in events if name == "error")
        assert err_event["error_code"] == "not_found"
        assert "Lucas" not in resp.text

    @pytest.mark.anyio
    async def test_stream_auth_and_thread_isolation_fail_before_streaming(self) -> None:
        stack = _build_stack()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=stack["orch_app"]), base_url=ORCH_URL
        ) as client:
            unauth = await client.post(
                "/chat/stream", json={"thread_id": "s1", "message": "Hi"}
            )
            assert unauth.status_code == 401

            unassigned = await client.post(
                "/chat/stream",
                json={"thread_id": "s1", "message": "Hi"},
                headers=auth_headers(TOKEN_UNASSIGNED),
            )
            assert unassigned.status_code == 403

            owner = await client.post(
                "/chat/stream",
                json={"thread_id": "s-iso", "message": "Hello"},
                headers=auth_headers(TOKEN_MERCHANT_A),
            )
            assert owner.status_code == 200

            intruder = await client.post(
                "/chat/stream",
                json={"thread_id": "s-iso", "message": "Hello"},
                headers=auth_headers(TOKEN_MERCHANT_B),
            )
            assert intruder.status_code == 403
