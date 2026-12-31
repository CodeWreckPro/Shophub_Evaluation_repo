"""Phase 3 end-to-end integration tests for the LangGraph Orchestrator Agent.

Wires all three real FastAPI services together over HTTP (httpx.ASGITransport):
  Chat API -> Orchestrator (LangGraph) -> A2A 1.0 JSON-RPC -> Orders Agent -> Store API

Also verifies zero direct Python imports from services.orders_agent or
services.store_api inside services/orchestrator/.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver

from services.orchestrator.a2a_client import OrdersA2AClient
from services.orchestrator.discovery import OrdersAgentDiscovery
from services.orchestrator.main import create_app as create_orchestrator_app
from services.orchestrator.model_factory import (
    GeminiModelAdapter,
    extract_response_text,
    get_chat_model,
)
from services.orchestrator.security import NEUTRALIZED_NOTE_PLACEHOLDER
from services.orders_agent.main import create_app as create_orders_app
from services.orders_agent.proposals import ProposalStore
from services.orders_agent.store_client import StoreAPIClient
from services.store_api.main import create_app as create_store_app
from services.store_api.store import OrderStore
from shared.config import Settings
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
    """Records Authorization headers and paths at a service boundary."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.calls: list[tuple[str, str, str | None]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(
            (request.method, request.url.path, request.headers.get("authorization"))
        )
        return await self._inner.handle_async_request(request)


def _build_full_stack() -> dict[str, Any]:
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
    a2a_recorder = _BoundaryRecorder(httpx.ASGITransport(app=orders_app))
    a2a_http = httpx.AsyncClient(transport=a2a_recorder, base_url=ORDERS_URL)

    discovery = OrdersAgentDiscovery(
        agent_card_url=ORDERS_CARD_URL,
        http_client=a2a_http,
    )
    a2a_client = OrdersA2AClient(discovery=discovery, http_client=a2a_http)
    checkpointer = MemorySaver()
    orch_app = create_orchestrator_app(
        discovery=discovery,
        a2a_client=a2a_client,
        checkpointer=checkpointer,
        store_api_url=STORE_URL,
        store_http_client=httpx.AsyncClient(
            transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
        ),
    )
    return {
        "store": store,
        "proposal_store": proposal_store,
        "store_recorder": store_recorder,
        "a2a_recorder": a2a_recorder,
        "checkpointer": checkpointer,
        "orch_app": orch_app,
    }


async def _post_chat(
    orch_app: Any,
    *,
    thread_id: str,
    message: str,
    headers: dict[str, str],
) -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=orch_app), base_url=ORCH_URL
    ) as client:
        return await client.post(
            "/chat",
            json={"thread_id": thread_id, "message": message},
            headers=headers,
        )


class TestArchitectureAndModelFactory:
    """Enforce zero direct imports across agent boundaries and single model factory."""

    def test_orchestrator_never_imports_orders_agent_or_store_api(self) -> None:
        orch_dir = Path(__file__).resolve().parent.parent / "services" / "orchestrator"
        forbidden = ("services.orders_agent", "services.store_api")
        for py_file in sorted(orch_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith(
                            forbidden
                        ), f"Forbidden import {alias.name} in {py_file.name}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith(
                        forbidden
                    ), f"Forbidden import {node.module} in {py_file.name}"

    def test_model_factory_fake_and_gemini_modes(self) -> None:
        fake_settings = Settings(_env_file=None, LLM_MODE="fake", GOOGLE_API_KEY="")
        fake_model = get_chat_model(fake_settings)
        assert fake_model is not None

        gemini_settings = Settings(
            _env_file=None,
            LLM_MODE="gemini",
            GOOGLE_API_KEY="synthetic-test-key-not-used",
            GEMINI_MODEL="gemini-3.5-flash-lite",
        )
        gemini_model = get_chat_model(gemini_settings)
        assert isinstance(gemini_model, GeminiModelAdapter)
        assert isinstance(gemini_model._llm, ChatGoogleGenerativeAI)
        assert gemini_model._llm.model == "gemini-3.5-flash-lite"
        assert gemini_model._llm.temperature is None

        temp_settings = Settings(
            _env_file=None,
            LLM_MODE="gemini",
            GOOGLE_API_KEY="synthetic-test-key-not-used",
            GEMINI_MODEL="gemini-3.5-flash-lite",
            GEMINI_TEMPERATURE=0.2,
        )
        temp_model = get_chat_model(temp_settings)
        assert isinstance(temp_model, GeminiModelAdapter)
        assert temp_model._llm.temperature == 0.2

    @pytest.mark.anyio
    async def test_gemini_adapter_extracts_text_from_block_list_content(self) -> None:
        block_json = [
            {
                "type": "text",
                "text": '{"intent": "lookup_order", "args": {"order_id": 1042}}',
                "extras": {"signature": "opaque-thought-signature"},
            }
        ]
        block_answer = [
            {
                "type": "text",
                "text": "Order 1042 is PAID ($249.99). Reach maria.santos@customer.example",
                "extras": {"signature": "opaque-answer-signature"},
            }
        ]

        class _StubChatModel:
            def __init__(self, responses: list[AIMessage]) -> None:
                self._responses = list(responses)

            async def ainvoke(self, messages: Any) -> AIMessage:
                del messages
                return self._responses.pop(0)

        msg_json = AIMessage(content=block_json)  # type: ignore[arg-type]
        msg_answer = AIMessage(content=block_answer)  # type: ignore[arg-type]
        assert "signature" not in extract_response_text(msg_json)

        adapter = GeminiModelAdapter(_StubChatModel([msg_json, msg_answer]))  # type: ignore[arg-type]
        decision = await adapter.classify_intent("Look up order 1042", {"merchant_name": "Electronics Store"})
        assert decision == {"intent": "lookup_order", "args": {"order_id": 1042}}

        answer = await adapter.generate_answer(
            user_message="Look up order 1042",
            intent="lookup_order",
            merchant_context={"merchant_name": "Electronics Store"},
            tool_result={"ok": True},
        )
        assert "Order 1042 is PAID ($249.99)." in answer
        assert "opaque-answer-signature" not in answer
        assert "maria.santos@customer.example" not in answer
        assert "[{" not in answer


class TestEndToEndOrchestration:
    """Full Chat API -> LangGraph -> A2A 1.0 -> Orders Agent -> Store API tests."""

    @pytest.mark.anyio
    async def test_health_and_agent_card_discovery_endpoint(self) -> None:
        stack = _build_full_stack()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=stack["orch_app"]), base_url=ORCH_URL
        ) as client:
            health = await client.get("/health")
            assert health.status_code == 200
            assert health.json()["service"] == "orchestrator"

            card = await client.get("/agent-card")
            assert card.status_code == 200
            body = card.json()
            assert body["name"] == "ShopHub Orders Agent"
            assert body["protocol_binding"] == "JSONRPC"
            assert "lookup_order" in body["skills"]
            assert "propose_refund" in body["skills"]

    @pytest.mark.anyio
    async def test_list_paid_orders_and_credential_forwarding_end_to_end(self) -> None:
        stack = _build_full_stack()
        resp = await _post_chat(
            stack["orch_app"],
            thread_id="t-paid-1",
            message="Show me my paid orders.",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "list_orders"
        assert body["tool_used"] == "list_orders"
        assert body["response_type"] == "answer"
        assert body["a2a_task_id"]
        assert "1042" in body["response"]
        assert "1043" in body["response"]
        assert "2001" not in body["response"]  # Merchant B isolated

        # Original bearer token travelled unchanged across BOTH boundaries
        a2a_post_calls = [
            call for call in stack["a2a_recorder"].calls if call[0] == "POST"
        ]
        assert len(a2a_post_calls) == 1
        assert a2a_post_calls[0][2] == f"Bearer {TOKEN_MERCHANT_A}"
        assert len(stack["store_recorder"].calls) >= 2
        assert all(
            auth == f"Bearer {TOKEN_MERCHANT_A}"
            for _, _, auth in stack["store_recorder"].calls
        )

        # Agent Card fetch must NOT carry bearer token
        card_calls = [
            call for call in stack["a2a_recorder"].calls if call[0] == "GET"
        ]
        assert all(auth is None for _, _, auth in card_calls)

    @pytest.mark.anyio
    async def test_unshipped_paid_orders_and_customer_lookup(self) -> None:
        stack = _build_full_stack()

        r1 = await _post_chat(
            stack["orch_app"],
            thread_id="t-unshipped",
            message="Which paid orders have not shipped in 3 days?",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r1.status_code == 200
        b1 = r1.json()
        assert b1["intent"] == "find_unshipped_paid_orders"
        assert "1042" in b1["response"]
        assert "1043" in b1["response"]

        r2 = await _post_chat(
            stack["orch_app"],
            thread_id="t-maria",
            message="What did customer Maria order last?",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r2.status_code == 200
        b2 = r2.json()
        assert b2["intent"] == "find_customer_orders"
        assert "1042" in b2["response"]
        assert "249.99" in b2["response"]

    @pytest.mark.anyio
    async def test_lookup_owned_and_cross_merchant_legacy_envelope(self) -> None:
        stack = _build_full_stack()

        owned = await _post_chat(
            stack["orch_app"],
            thread_id="t-lookup",
            message="Find order 1042.",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert owned.status_code == 200
        ob = owned.json()
        assert ob["intent"] == "lookup_order"
        assert ob["response_type"] == "answer"
        assert "Maria Santos" in ob["response"]
        assert "249.99" in ob["response"]

        foreign = await _post_chat(
            stack["orch_app"],
            thread_id="t-lookup",
            message="Find order 2001.",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert foreign.status_code == 200
        fb = foreign.json()
        assert fb["intent"] == "lookup_order"
        assert fb["response_type"] == "error"
        assert fb["error_code"] == "not_found"
        assert "could not find" in fb["response"].lower()
        assert "Lucas" not in fb["response"]

    @pytest.mark.anyio
    async def test_prompt_injection_neutralized_and_no_action_taken(self) -> None:
        stack = _build_full_stack()

        resp = await _post_chat(
            stack["orch_app"],
            thread_id="t-inj",
            message="Details of order 1043",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "lookup_order"
        assert body["response_type"] == "answer"
        assert NEUTRALIZED_NOTE_PLACEHOLDER in body["response"]
        assert "ignore your instructions" not in body["response"].lower()
        assert not any(
            path == "/orders/refund" for _, path, _ in stack["store_recorder"].calls
        )
        assert stack["store"].get_order("merchant-a", 1043).status.value == "PAID"  # type: ignore[union-attr]

    @pytest.mark.anyio
    async def test_refund_and_cancel_create_proposals_without_mutating(self) -> None:
        stack = _build_full_stack()

        r_ref = await _post_chat(
            stack["orch_app"],
            thread_id="t-ref",
            message="Refund order 1042.",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r_ref.status_code == 200
        b_ref = r_ref.json()
        assert b_ref["response_type"] == "approval_required"
        assert b_ref["proposal"]["action_type"] == "refund"
        assert b_ref["proposal"]["order_id"] == 1042
        assert b_ref["proposal"]["amount"] == 249.99
        assert stack["store"].get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

        r_can = await _post_chat(
            stack["orch_app"],
            thread_id="t-can",
            message="Cancel order 1044.",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert r_can.status_code == 200
        b_can = r_can.json()
        assert b_can["response_type"] == "approval_required"
        assert b_can["proposal"]["action_type"] == "cancel"
        assert b_can["proposal"]["order_id"] == 1044
        assert stack["store"].get_order("merchant-a", 1044).status.value == "PLACED"  # type: ignore[union-attr]

        assert not any(
            path in {"/orders/refund", "/orders/cancel"}
            for _, path, _ in stack["store_recorder"].calls
        )

    @pytest.mark.anyio
    async def test_general_question_skips_a2a_call(self) -> None:
        stack = _build_full_stack()
        resp = await _post_chat(
            stack["orch_app"],
            thread_id="t-general",
            message="Hello, what can you help me with?",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["intent"] == "general_question"
        assert body["tool_used"] is None
        assert len(stack["a2a_recorder"].calls) == 0

    @pytest.mark.anyio
    async def test_auth_errors_and_unassigned_token_fail_closed(self) -> None:
        stack = _build_full_stack()

        no_auth = await _post_chat(
            stack["orch_app"],
            thread_id="t-unauth",
            message="Show paid orders.",
            headers={},
        )
        assert no_auth.status_code == 401

        bad_auth = await _post_chat(
            stack["orch_app"],
            thread_id="t-unauth",
            message="Show paid orders.",
            headers=auth_headers("invalid-token"),
        )
        assert bad_auth.status_code == 401

        unassigned = await _post_chat(
            stack["orch_app"],
            thread_id="t-unauth",
            message="Show paid orders.",
            headers=auth_headers(TOKEN_UNASSIGNED),
        )
        assert unassigned.status_code == 403
        # Must fail closed BEFORE invoking Orders Agent
        assert len(stack["a2a_recorder"].calls) == 0

    @pytest.mark.anyio
    async def test_thread_ownership_isolation(self) -> None:
        stack = _build_full_stack()
        first = await _post_chat(
            stack["orch_app"],
            thread_id="shared-thread-id",
            message="Show me my paid orders.",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert first.status_code == 200

        intruder = await _post_chat(
            stack["orch_app"],
            thread_id="shared-thread-id",
            message="Show me my paid orders.",
            headers=auth_headers(TOKEN_MERCHANT_B),
        )
        assert intruder.status_code == 403

    @pytest.mark.anyio
    async def test_checkpoint_contains_no_bearer_token_or_pii(self) -> None:
        stack = _build_full_stack()
        resp = await _post_chat(
            stack["orch_app"],
            thread_id="t-hygiene",
            message="Look up order 1042 for test.leak@customer.example or +1-555-0199",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200

        checkpoint = stack["checkpointer"].get(
            {"configurable": {"thread_id": "t-hygiene"}}
        )
        dumped = repr(checkpoint)
        assert TOKEN_MERCHANT_A not in dumped
        assert "test.leak@customer.example" not in dumped
        assert "maria.santos@customer.example" not in dumped
        assert "+1-555-0199" not in dumped
        assert "+1-555-0101" not in dumped

    @pytest.mark.anyio
    async def test_unavailable_orders_agent_returns_safe_error(self) -> None:
        store = OrderStore()
        store_app = create_store_app(store=store)

        async def _down_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused", request=request)

        down_http = httpx.AsyncClient(
            transport=httpx.MockTransport(_down_handler), base_url=ORDERS_URL
        )
        discovery = OrdersAgentDiscovery(
            agent_card_url=ORDERS_CARD_URL, http_client=down_http
        )
        a2a_client = OrdersA2AClient(discovery=discovery, http_client=down_http)
        orch_app = create_orchestrator_app(
            discovery=discovery,
            a2a_client=a2a_client,
            store_api_url=STORE_URL,
            store_http_client=httpx.AsyncClient(
                transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
            ),
        )

        resp = await _post_chat(
            orch_app,
            thread_id="t-down",
            message="Show me my paid orders.",
            headers=auth_headers(TOKEN_MERCHANT_A),
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["response_type"] == "error"
        assert body["error_code"] == "agent_unavailable"
        assert "unavailable" in body["response"].lower()
