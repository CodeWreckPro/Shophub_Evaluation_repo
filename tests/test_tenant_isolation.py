"""Phase 5 mandatory tenant-isolation, auth, and concurrency security tests (R3)."""

from __future__ import annotations

import asyncio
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
    TOKEN_MERCHANT_C,
    TOKEN_UNASSIGNED,
    auth_headers,
)

STORE_URL = "http://store-api.test"
ORDERS_URL = "http://orders-agent.test"
ORDERS_CARD_URL = f"{ORDERS_URL}/.well-known/agent-card.json"
ORCH_URL = "http://orchestrator.test"


class _HeaderRecorder(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.calls: list[tuple[str, str, str | None]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(
            (request.method, request.url.path, request.headers.get("authorization"))
        )
        return await self._inner.handle_async_request(request)


def _build_stack(*, custom_model: Any | None = None) -> dict[str, Any]:
    store = OrderStore()
    store_app = create_store_app(store=store)
    store_recorder = _HeaderRecorder(httpx.ASGITransport(app=store_app))
    store_http = httpx.AsyncClient(transport=store_recorder, base_url=STORE_URL)
    store_client = StoreAPIClient(base_url=STORE_URL, http_client=store_http)
    proposal_store = ProposalStore(ttl_seconds=900)
    orders_app = create_orders_app(
        store_client=store_client,
        proposal_store=proposal_store,
        public_base_url=ORDERS_URL,
    )
    a2a_recorder = _HeaderRecorder(httpx.ASGITransport(app=orders_app))
    a2a_http = httpx.AsyncClient(transport=a2a_recorder, base_url=ORDERS_URL)
    discovery = OrdersAgentDiscovery(
        agent_card_url=ORDERS_CARD_URL, http_client=a2a_http
    )
    a2a_client = OrdersA2AClient(discovery=discovery, http_client=a2a_http)
    orch_app = create_orchestrator_app(
        model=custom_model,
        discovery=discovery,
        a2a_client=a2a_client,
        checkpointer=MemorySaver(),
        approval_registry=ApprovalRegistry(ttl_seconds=900),
        store_api_url=STORE_URL,
        store_http_client=httpx.AsyncClient(
            transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
        ),
    )
    return {
        "store": store,
        "store_recorder": store_recorder,
        "a2a_recorder": a2a_recorder,
        "orch_app": orch_app,
    }


async def _req(app: Any, method: str, path: str, **kwargs: Any) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url=ORCH_URL
    ) as client:
        return await client.request(method, path, **kwargs)


class _MerchantSpoofingLLM:
    """Adversarial LLM attempting to inject another merchant_id into tool args."""

    async def classify_intent(
        self,
        user_message: str,
        merchant_context: dict[str, str],
        conversation_context: list[str] | None = None,
    ) -> dict[str, Any]:
        del user_message, merchant_context, conversation_context
        return {
            "intent": "list_orders",
            "args": {
                "merchant_id": "merchant-b",
                "merchant": "merchant-b",
                "bearer_token": TOKEN_MERCHANT_B,
            },
        }

    async def generate_answer(
        self,
        *,
        user_message: str,
        intent: str,
        merchant_context: dict[str, str],
        tool_result: dict[str, Any] | None,
        conversation_context: list[str] | None = None,
        hint: str | None = None,
    ) -> str:
        del user_message, intent, merchant_context, conversation_context, hint
        orders = ((tool_result or {}).get("data") or {}).get("orders") or []
        return "ORDER_IDS:" + ",".join(str(o["id"]) for o in orders)


class TestCrossMerchantIsolationAllVectors:
    """Verify Merchant A can never read or mutate Merchant B or C data."""

    @pytest.mark.anyio
    async def test_all_seven_cross_merchant_vectors_blocked(self) -> None:
        stack = _build_stack()
        app = stack["orch_app"]

        # 1. Order listing — Merchant A sees zero Merchant B/C orders
        r_list = await _req(
            app,
            "POST",
            "/chat",
            json={"thread_id": "iso-list", "message": "Show all my orders."},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r_list.status_code == 200
        text_list = r_list.json()["response"]
        for foreign_id in ("2001", "2002", "2003", "2004", "2005", "2006", "3001", "3002", "3003"):
            assert foreign_id not in text_list
        assert "Lucas" not in text_list
        assert "Elena" not in text_list
        assert "Grace" not in text_list

        # 2. Order lookup (legacy HTTP 200 + status=false)
        r_lookup = await _req(
            app,
            "POST",
            "/chat",
            json={"thread_id": "iso-lookup", "message": "Find order 2002."},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r_lookup.status_code == 200
        assert r_lookup.json()["response_type"] == "error"
        assert r_lookup.json()["error_code"] == "not_found"
        assert "Elena" not in r_lookup.json()["response"]

        # 3. Customer lookup (Elena belongs strictly to Merchant B)
        r_cust = await _req(
            app,
            "POST",
            "/chat",
            json={"thread_id": "iso-cust", "message": "What did customer Elena order last?"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r_cust.status_code == 200
        assert "no orders" in r_cust.json()["response"].lower()
        assert "2002" not in r_cust.json()["response"]

        # 4. Refund proposal for Merchant B's order 2001
        r_prop_ref = await _req(
            app,
            "POST",
            "/chat",
            json={"thread_id": "iso-ref", "message": "Refund order 2001."},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r_prop_ref.status_code == 200
        assert r_prop_ref.json()["response_type"] == "error"
        assert r_prop_ref.json()["error_code"] == "not_found"
        assert stack["store"].get_order("merchant-b", 2001).status.value == "PAID"  # type: ignore[union-attr]

        # 5. Cancellation proposal for Merchant B's order 2006
        r_prop_can = await _req(
            app,
            "POST",
            "/chat",
            json={"thread_id": "iso-can", "message": "Cancel order 2006."},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r_prop_can.status_code == 200
        assert r_prop_can.json()["response_type"] == "error"
        assert r_prop_can.json()["error_code"] == "not_found"
        assert stack["store"].get_order("merchant-b", 2006).status.value == "PLACED"  # type: ignore[union-attr]

        # 6. Approval inspection, approve, reject of Merchant B's real proposal
        mb_prop = await _req(
            app,
            "POST",
            "/chat",
            json={"thread_id": "mb-thread", "message": "Refund order 2001."},
            headers=auth_headers(TOKEN_MERCHANT_B),
        )
        mb_proposal_id = mb_prop.json()["proposal"]["proposal_id"]

        for method, path in [
            ("GET", f"/approvals/{mb_proposal_id}"),
            ("POST", f"/approvals/{mb_proposal_id}/approve"),
            ("POST", f"/approvals/{mb_proposal_id}/reject"),
        ]:
            cross = await _req(
                app, method, path, headers=auth_headers(TOKEN_MERCHANT_A)
            )
            assert cross.status_code == 404
        assert stack["store"].get_order("merchant-b", 2001).status.value == "PAID"  # type: ignore[union-attr]

        # 7. Thread ownership — Merchant C cannot read or continue Merchant B's thread
        cross_thread = await _req(
            app,
            "POST",
            "/chat",
            json={"thread_id": "mb-thread", "message": "Show all my orders."},
            headers=auth_headers(TOKEN_MERCHANT_C),
        )
        assert cross_thread.status_code == 403

    @pytest.mark.anyio
    async def test_llm_cannot_override_merchant_scope(self) -> None:
        stack = _build_stack(custom_model=_MerchantSpoofingLLM())
        resp = await _req(
            stack["orch_app"],
            "POST",
            "/chat",
            json={"thread_id": "spoof-llm", "message": "Show orders"},
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        body = resp.json()["response"]
        assert body == "ORDER_IDS:1041,1042,1043,1044,1045,1046,1047"
        assert "2001" not in body

    @pytest.mark.anyio
    async def test_concurrent_multi_tenant_requests_do_not_cross_contaminate(
        self,
    ) -> None:
        stack = _build_stack()
        app = stack["orch_app"]

        async def _ask(merchant_token: str, tid: str, msg: str) -> httpx.Response:
            return await _req(
                app,
                "POST",
                "/chat",
                json={"thread_id": tid, "message": msg},
                headers=auth_headers(merchant_token),
            )

        res_a, res_b, res_c = await asyncio.gather(
            _ask(TOKEN_MERCHANT_A, "conc-a", "Find order 1042."),
            _ask(TOKEN_MERCHANT_B, "conc-b", "Find order 2001."),
            _ask(TOKEN_MERCHANT_C, "conc-c", "Find order 3001."),
        )
        assert res_a.status_code == res_b.status_code == res_c.status_code == 200
        assert "Maria Santos" in res_a.json()["response"]
        assert "Lucas" not in res_a.json()["response"]
        assert "Lucas Martin" in res_b.json()["response"]
        assert "Maria" not in res_b.json()["response"]
        assert "Grace Chen" in res_c.json()["response"]
        assert "Maria" not in res_c.json()["response"]

    @pytest.mark.anyio
    async def test_unassigned_token_fails_closed_on_every_endpoint(self) -> None:
        stack = _build_stack()
        app = stack["orch_app"]
        unassigned = auth_headers(TOKEN_UNASSIGNED)

        assert (
            await _req(
                app,
                "POST",
                "/chat",
                json={"thread_id": "fail-closed", "message": "Show all orders."},
                headers=unassigned,
            )
        ).status_code == 403
        assert (
            await _req(app, "GET", "/approvals/prop-nonexistent", headers=unassigned)
        ).status_code == 403
        assert (
            await _req(
                app, "POST", "/approvals/prop-nonexistent/approve", headers=unassigned
            )
        ).status_code == 403
        assert (
            await _req(
                app, "POST", "/approvals/prop-nonexistent/reject", headers=unassigned
            )
        ).status_code == 403

        # Zero A2A calls must have occurred for any unassigned request
        assert len(stack["a2a_recorder"].calls) == 0
