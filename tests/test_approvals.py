"""Phase 4 tests for Human-in-the-Loop approval workflow (R5).

Exercises the complete stack:
  Chat / Approvals API -> Orchestrator (LangGraph interrupt/resume)
    -> A2A 1.0 JSON-RPC -> Orders Agent -> Store API
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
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


class _BoundaryRecorder(httpx.AsyncBaseTransport):
    """Records HTTP method, path, and Authorization header at a service boundary."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.calls: list[tuple[str, str, str | None]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(
            (request.method, request.url.path, request.headers.get("authorization"))
        )
        return await self._inner.handle_async_request(request)


def _make_orchestrator(
    *,
    store_app: Any,
    orders_app: Any,
    checkpointer: Any,
    approval_registry: ApprovalRegistry,
) -> tuple[Any, _BoundaryRecorder]:
    a2a_recorder = _BoundaryRecorder(httpx.ASGITransport(app=orders_app))
    a2a_http = httpx.AsyncClient(transport=a2a_recorder, base_url=ORDERS_URL)
    discovery = OrdersAgentDiscovery(
        agent_card_url=ORDERS_CARD_URL, http_client=a2a_http
    )
    a2a_client = OrdersA2AClient(discovery=discovery, http_client=a2a_http)
    orch_app = create_orchestrator_app(
        discovery=discovery,
        a2a_client=a2a_client,
        checkpointer=checkpointer,
        approval_registry=approval_registry,
        store_api_url=STORE_URL,
        store_http_client=httpx.AsyncClient(
            transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
        ),
    )
    return orch_app, a2a_recorder


def _build_stack(backend: Any | None = None) -> dict[str, Any]:
    store = OrderStore()
    store_app = create_store_app(store=store)
    store_recorder = _BoundaryRecorder(httpx.ASGITransport(app=store_app))
    store_http = httpx.AsyncClient(transport=store_recorder, base_url=STORE_URL)
    store_client = StoreAPIClient(base_url=STORE_URL, http_client=store_http)
    proposal_store = ProposalStore(ttl_seconds=900)
    orders_app = create_orders_app(
        store_client=store_client,
        proposal_store=proposal_store,
        public_base_url=ORDERS_URL,
    )
    checkpointer = MemorySaver()
    approvals = ApprovalRegistry(ttl_seconds=900, backend=backend)
    orch_app, a2a_recorder = _make_orchestrator(
        store_app=store_app,
        orders_app=orders_app,
        checkpointer=checkpointer,
        approval_registry=approvals,
    )
    return {
        "store": store,
        "store_app": store_app,
        "orders_app": orders_app,
        "proposal_store": proposal_store,
        "store_recorder": store_recorder,
        "a2a_recorder": a2a_recorder,
        "checkpointer": checkpointer,
        "approvals": approvals,
        "orch_app": orch_app,
    }


async def _req(app: Any, method: str, path: str, **kwargs: Any) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORCH_URL
    ) as client:
        return await client.request(method, path, **kwargs)


class TestRefundAndCancelHITLWorkflow:
    """Verify proposal creation interrupts, approve executes once, reject never executes."""

    @pytest.mark.anyio
    async def test_refund_proposal_interrupts_and_approve_executes_once(self) -> None:
        stack = _build_stack()
        headers = auth_headers(TOKEN_MERCHANT_A)

        # 1. Request refund -> pauses at LangGraph interrupt()
        chat_resp = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-hitl-refund", "message": "Refund order 1042."},
            headers=headers,
        )
        assert chat_resp.status_code == 200
        body = chat_resp.json()
        assert body["response_type"] == "approval_required"
        proposal = body["proposal"]
        proposal_id = proposal["proposal_id"]
        assert proposal["order_id"] == 1042
        assert proposal["amount"] == 249.99

        # Order MUST still be PAID and Store refund endpoint MUST NOT have been called
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]
        assert not any(
            path == "/orders/refund" for _, path, _ in stack["store_recorder"].calls
        )

        # Inspect GET /approvals/{id}
        details = await _req(
            stack["orch_app"], "GET", f"/approvals/{proposal_id}", headers=headers
        )
        assert details.status_code == 200
        assert details.json()["status"] == "PENDING"
        assert details.json()["order_id"] == 1042
        assert details.json()["amount"] == 249.99

        # 2. Bare natural language "yes" must NOT execute refund
        yes_resp = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-hitl-refund", "message": "yes"},
            headers=headers,
        )
        assert yes_resp.status_code == 200
        assert "explicit approval" in yes_resp.json()["response"].lower()
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

        # 3. Explicit approve resumes LangGraph interrupt & executes refund via A2A 1.0
        approve_resp = await _req(
            stack["orch_app"],
            "POST",
            f"/approvals/{proposal_id}/approve",
            json={
                "thread_id": "conv-hitl-refund",
                "order_id": 2001,  # spoofed — must be ignored
                "merchant_id": "merchant-b",  # spoofed — must be ignored
            },
            headers=headers,
        )
        assert approve_resp.status_code == 200
        res = approve_resp.json()
        assert res["status"] == "APPROVED"
        assert res["decision"] == "approve"
        assert res["order_id"] == 1042
        assert res["order"]["status"] == "REFUNDED"
        assert res["a2a_task_id"]
        assert stack["store"].get_order("merchant-a", 1042).status.value == "REFUNDED"  # type: ignore[union-attr]
        assert stack["store"].get_order("merchant-b", 2001).status.value == "PAID"  # type: ignore[union-attr]

        # Original bearer token forwarded unchanged across both boundaries on resume
        assert all(
            auth == f"Bearer {TOKEN_MERCHANT_A}"
            for _, _, auth in stack["store_recorder"].calls
        )
        assert all(
            auth == f"Bearer {TOKEN_MERCHANT_A}"
            for method, _, auth in stack["a2a_recorder"].calls
            if method == "POST"
        )

        # 4. Replay / duplicate approve MUST fail with 409 and zero extra Store API calls
        refund_calls_before = sum(
            1 for _, path, _ in stack["store_recorder"].calls if path == "/orders/refund"
        )
        dup_resp = await _req(
            stack["orch_app"],
            "POST",
            f"/approvals/{proposal_id}/approve",
            headers=headers,
        )
        assert dup_resp.status_code == 409
        refund_calls_after = sum(
            1 for _, path, _ in stack["store_recorder"].calls if path == "/orders/refund"
        )
        assert refund_calls_before == refund_calls_after == 1

        # Reject after approve MUST fail with 409
        rej_after = await _req(
            stack["orch_app"],
            "POST",
            f"/approvals/{proposal_id}/reject",
            headers=headers,
        )
        assert rej_after.status_code == 409

        # Checkpoint must remain free of raw bearer tokens and PII
        cp = stack["checkpointer"].get({"configurable": {"thread_id": "conv-hitl-refund"}})
        dumped = repr(cp)
        assert TOKEN_MERCHANT_A not in dumped
        assert "maria.santos@customer.example" not in dumped
        assert "+1-555-0101" not in dumped

    @pytest.mark.anyio
    async def test_refund_proposal_reject_never_mutates(self) -> None:
        stack = _build_stack()
        headers = auth_headers(TOKEN_MERCHANT_A)

        chat_resp = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-hitl-reject", "message": "Refund order 1042."},
            headers=headers,
        )
        proposal_id = chat_resp.json()["proposal"]["proposal_id"]

        rej_resp = await _req(
            stack["orch_app"],
            "POST",
            f"/approvals/{proposal_id}/reject",
            headers=headers,
        )
        assert rej_resp.status_code == 200
        assert rej_resp.json()["status"] == "REJECTED"
        assert rej_resp.json()["decision"] == "reject"
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]
        assert not any(
            path == "/orders/refund" for _, path, _ in stack["store_recorder"].calls
        )

        # Approving a rejected proposal MUST fail with 409
        app_after = await _req(
            stack["orch_app"],
            "POST",
            f"/approvals/{proposal_id}/approve",
            headers=headers,
        )
        assert app_after.status_code == 409
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

    @pytest.mark.anyio
    async def test_cancel_proposal_approve_and_reject(self) -> None:
        stack = _build_stack()
        headers = auth_headers(TOKEN_MERCHANT_A)

        # Cancel order 1044 -> approve -> CANCELLED
        c1 = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-cancel-ok", "message": "Cancel order 1044."},
            headers=headers,
        )
        p1 = c1.json()["proposal"]["proposal_id"]
        a1 = await _req(
            stack["orch_app"], "POST", f"/approvals/{p1}/approve", headers=headers
        )
        assert a1.status_code == 200
        assert a1.json()["order"]["status"] == "CANCELLED"
        assert stack["store"].get_order("merchant-a", 1044).status.value == "CANCELLED"  # type: ignore[union-attr]

        # Cancel order 1042 -> reject -> stays PAID
        c2 = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-cancel-no", "message": "Cancel order 1042."},
            headers=headers,
        )
        p2 = c2.json()["proposal"]["proposal_id"]
        r2 = await _req(
            stack["orch_app"], "POST", f"/approvals/{p2}/reject", headers=headers
        )
        assert r2.status_code == 200
        assert r2.json()["status"] == "REJECTED"
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]


class TestApprovalSecurityAndRecovery:
    """Cross-merchant isolation, thread mismatch, expiry, auth, and restart recovery."""

    @pytest.mark.anyio
    async def test_cross_merchant_and_unassigned_approval_blocked(self) -> None:
        stack = _build_stack()

        chat_resp = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-iso", "message": "Refund order 1042."},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        proposal_id = chat_resp.json()["proposal"]["proposal_id"]

        # Merchant B cannot inspect, approve, or reject Merchant A's proposal
        assert (
            await _req(
                stack["orch_app"],
                "GET",
                f"/approvals/{proposal_id}",
                headers=auth_headers(TOKEN_MERCHANT_B),
            )
        ).status_code == 404
        assert (
            await _req(
                stack["orch_app"],
                "POST",
                f"/approvals/{proposal_id}/approve",
                headers=auth_headers(TOKEN_MERCHANT_B),
            )
        ).status_code == 404
        assert (
            await _req(
                stack["orch_app"],
                "POST",
                f"/approvals/{proposal_id}/reject",
                headers=auth_headers(TOKEN_MERCHANT_B),
            )
        ).status_code == 404

        # Unauthenticated (401) and unassigned (403) fail closed
        assert (
            await _req(stack["orch_app"], "POST", f"/approvals/{proposal_id}/approve")
        ).status_code == 401
        assert (
            await _req(
                stack["orch_app"],
                "POST",
                f"/approvals/{proposal_id}/approve",
                headers=auth_headers(TOKEN_UNASSIGNED),
            )
        ).status_code == 403

        # Thread mismatch blocked with 409
        wrong_thread = await _req(
            stack["orch_app"],
            "POST",
            f"/approvals/{proposal_id}/approve",
            json={"thread_id": "different-thread"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert wrong_thread.status_code == 409

        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

    @pytest.mark.anyio
    async def test_expired_proposal_cannot_be_approved(self) -> None:
        stack = _build_stack()
        headers = auth_headers(TOKEN_MERCHANT_A)

        chat_resp = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-exp", "message": "Refund order 1042."},
            headers=headers,
        )
        proposal_id = chat_resp.json()["proposal"]["proposal_id"]

        # Force proposal expiry in registry
        rec = await stack["approvals"]._aload(proposal_id)
        assert rec is not None
        rec.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        await stack["approvals"]._asave(rec)

        expired = await _req(
            stack["orch_app"],
            "POST",
            f"/approvals/{proposal_id}/approve",
            headers=headers,
        )
        assert expired.status_code == 409
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

    @pytest.mark.anyio
    async def test_pending_proposal_survives_orchestrator_restart(self) -> None:
        from tests.test_persistence import InMemoryPostgresBackend

        shared_pg_backend = InMemoryPostgresBackend()
        stack = _build_stack(backend=shared_pg_backend)
        headers = auth_headers(TOKEN_MERCHANT_A)

        # App #1 creates pending proposal and pauses at LangGraph interrupt
        chat_resp = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "conv-restart", "message": "Refund order 1042."},
            headers=headers,
        )
        assert chat_resp.status_code == 200
        proposal_id = chat_resp.json()["proposal"]["proposal_id"]
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

        # Simulate full Orchestrator restart: brand-new ApprovalRegistry + FastAPI app
        restarted_registry = ApprovalRegistry(
            ttl_seconds=900, backend=shared_pg_backend
        )
        restarted_app, _ = _make_orchestrator(
            store_app=stack["store_app"],
            orders_app=stack["orders_app"],
            checkpointer=stack["checkpointer"],
            approval_registry=restarted_registry,
        )

        # Verify thread ownership persisted across restart
        intruder = await _req(
            restarted_app,
            "POST",
            "/chat",
            json={"thread_id": "conv-restart", "message": "Show paid orders."},
            headers=auth_headers(TOKEN_MERCHANT_B),
        )
        assert intruder.status_code == 403

        # Pending proposal is still visible after restart
        pending = await _req(
            restarted_app, "GET", f"/approvals/{proposal_id}", headers=headers
        )
        assert pending.status_code == 200
        assert pending.json()["status"] == "PENDING"

        # Approve on restarted Orchestrator executes refund exactly once
        approved = await _req(
            restarted_app, "POST", f"/approvals/{proposal_id}/approve", headers=headers
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "APPROVED"
        assert approved.json()["order"]["status"] == "REFUNDED"
        assert stack["store"].get_order("merchant-a", 1042).status.value == "REFUNDED"  # type: ignore[union-attr]
        assert (
            sum(
                1
                for _, path, _ in stack["store_recorder"].calls
                if path == "/orders/refund"
            )
            == 1
        )
