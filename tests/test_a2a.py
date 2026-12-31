"""Phase 2 tests for the Orders Sub-Agent over Google's official A2A 1.0 protocol.

Exercises the real Store API FastAPI app AND the real Orders Sub-Agent A2A
JSON-RPC 2.0 server via httpx ASGITransport and the official `a2a-sdk` client
(`A2ACardResolver` + `ClientFactory` + `ClientCallContext`).
"""

from __future__ import annotations

import uuid
from typing import Any

import httpx
import pytest
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.client.client import ClientCallContext
from a2a.helpers.proto_helpers import get_data_parts, new_data_part
from a2a.types.a2a_pb2 import Message, Role, SendMessageRequest, TaskState
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH

from services.orders_agent.main import create_app as create_orders_app
from services.orders_agent.proposals import ProposalStore
from services.orders_agent.security import NEUTRALIZED_NOTE_PLACEHOLDER
from services.orders_agent.store_client import StoreAPIClient
from services.store_api.main import create_app as create_store_app
from services.store_api.store import OrderStore
from tests.conftest import (
    TOKEN_MERCHANT_A,
    TOKEN_MERCHANT_B,
    TOKEN_UNASSIGNED,
)

ORDERS_BASE_URL = "http://orders-agent.test"
STORE_BASE_URL = "http://store-api.test"

EXPECTED_SKILLS = {
    "list_orders",
    "lookup_order",
    "find_customer_orders",
    "find_unshipped_paid_orders",
    "propose_refund",
    "propose_cancel",
    "approve_proposal",
    "reject_proposal",
}


class _TokenRecordingTransport(httpx.AsyncBaseTransport):
    """Wraps an ASGI transport and records Authorization headers + paths."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner
        self.recorded_requests: list[tuple[str, str, str | None]] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.recorded_requests.append(
            (request.method, request.url.path, request.headers.get("authorization"))
        )
        return await self._inner.handle_async_request(request)


async def _call_a2a(
    orders_app: Any,
    payload: dict[str, Any],
    authorization: str | None,
    *,
    streaming: bool = False,
) -> tuple[int | None, dict[str, Any]]:
    transport = httpx.ASGITransport(app=orders_app)
    async with httpx.AsyncClient(
        transport=transport, base_url=ORDERS_BASE_URL
    ) as http_client:
        resolver = A2ACardResolver(httpx_client=http_client, base_url=ORDERS_BASE_URL)
        card = await resolver.get_agent_card()
        factory = ClientFactory(
            ClientConfig(httpx_client=http_client, streaming=streaming)
        )
        client = factory.create(card)

        message = Message(
            message_id=uuid.uuid4().hex,
            role=Role.ROLE_USER,
            parts=[new_data_part(payload)],
        )
        req = SendMessageRequest(message=message)
        service_params = {"Authorization": authorization} if authorization else None
        call_ctx = ClientCallContext(service_parameters=service_params)

        state: int | None = None
        artifact_data: dict[str, Any] = {}
        async for event in client.send_message(req, context=call_ctx):
            if event.HasField("task"):
                state = event.task.status.state
                for art in event.task.artifacts:
                    parts = get_data_parts(art.parts)
                    if parts:
                        artifact_data = parts[0]
            elif event.HasField("status_update"):
                state = event.status_update.status.state
            elif event.HasField("artifact_update"):
                parts = get_data_parts(event.artifact_update.artifact.parts)
                if parts:
                    artifact_data = parts[0]
        return state, artifact_data


def _build_stack() -> tuple[OrderStore, ProposalStore, _TokenRecordingTransport, Any]:
    store = OrderStore()
    store_app = create_store_app(store=store)
    recorder = _TokenRecordingTransport(httpx.ASGITransport(app=store_app))
    store_http = httpx.AsyncClient(transport=recorder, base_url=STORE_BASE_URL)
    store_client = StoreAPIClient(base_url=STORE_BASE_URL, http_client=store_http)
    proposal_store = ProposalStore(ttl_seconds=900)
    orders_app = create_orders_app(
        store_client=store_client,
        proposal_store=proposal_store,
        public_base_url=ORDERS_BASE_URL,
    )
    return store, proposal_store, recorder, orders_app


class TestAgentCardDiscovery:
    """Verify official A2A Agent Card discovery and advertised skills."""

    @pytest.mark.anyio
    async def test_agent_card_retrieval_and_skills(self) -> None:
        _, _, _, orders_app = _build_stack()
        transport = httpx.ASGITransport(app=orders_app)
        async with httpx.AsyncClient(
            transport=transport, base_url=ORDERS_BASE_URL
        ) as http_client:
            raw_resp = await http_client.get(AGENT_CARD_WELL_KNOWN_PATH)
            assert raw_resp.status_code == 200
            raw_json = raw_resp.json()
            assert raw_json["name"] == "ShopHub Orders Agent"

            resolver = A2ACardResolver(
                httpx_client=http_client, base_url=ORDERS_BASE_URL
            )
            card = await resolver.get_agent_card()
            assert card.name == "ShopHub Orders Agent"
            assert card.version == "1.0.0"
            assert card.capabilities.streaming is True
            assert len(card.supported_interfaces) == 1
            assert card.supported_interfaces[0].protocol_binding == "JSONRPC"
            assert {skill.id for skill in card.skills} == EXPECTED_SKILLS


class TestA2AOperationsAndSecurity:
    """Verify A2A task execution, auth forwarding, legacy envelope, and guardrails."""

    @pytest.mark.anyio
    async def test_list_orders_forwards_original_bearer_token_and_strips_pii(
        self,
    ) -> None:
        _, _, recorder, orders_app = _build_stack()
        state, result = await _call_a2a(
            orders_app,
            {"action": "list_orders", "status": "PAID"},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )

        assert state == TaskState.TASK_STATE_COMPLETED
        assert result["ok"] is True
        assert result["result_type"] == "orders"
        orders = result["data"]["orders"]
        assert [o["id"] for o in orders] == [1042, 1043, 1047]

        # Original bearer token must travel unchanged to every Store API call
        assert len(recorder.recorded_requests) >= 2
        assert all(
            auth == f"Bearer {TOKEN_MERCHANT_A}"
            for _, _, auth in recorder.recorded_requests
        )

        # PII must NOT appear in A2A result artifacts
        serialized = str(result)
        assert "customer_email" not in serialized
        assert "customer_phone" not in serialized
        assert "@customer.example" not in serialized
        assert "+1-555-" not in serialized

        # Prompt injection note on order 1043 must be neutralized
        order_1043 = next(o for o in orders if o["id"] == 1043)
        assert order_1043["note_flagged"] is True
        assert order_1043["customer_note"] == NEUTRALIZED_NOTE_PLACEHOLDER

    @pytest.mark.anyio
    async def test_lookup_order_owned_and_legacy_200_failure_envelope(self) -> None:
        _, _, _, orders_app = _build_stack()

        # Owned order succeeds
        state_ok, result_ok = await _call_a2a(
            orders_app,
            {"action": "lookup_order", "order_id": 1042},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_ok == TaskState.TASK_STATE_COMPLETED
        assert result_ok["ok"] is True
        assert result_ok["data"]["order"]["id"] == 1042
        assert result_ok["data"]["order"]["customer_name"] == "Maria Santos"

        # Foreign order (Store API returns HTTP 200 with status=false!) must FAIL
        state_foreign, result_foreign = await _call_a2a(
            orders_app,
            {"action": "lookup_order", "order_id": 2001},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_foreign == TaskState.TASK_STATE_FAILED
        assert result_foreign["ok"] is False
        assert result_foreign["error_code"] == "not_found"
        assert "Lucas" not in str(result_foreign)

        # Unknown order must FAIL
        state_missing, result_missing = await _call_a2a(
            orders_app,
            {"action": "lookup_order", "order_id": 99999},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_missing == TaskState.TASK_STATE_FAILED
        assert result_missing["ok"] is False
        assert result_missing["error_code"] == "not_found"

    @pytest.mark.anyio
    async def test_find_customer_orders_is_merchant_scoped(self) -> None:
        _, _, _, orders_app = _build_stack()

        state, result = await _call_a2a(
            orders_app,
            {"action": "find_customer_orders", "customer_name": "Maria"},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state == TaskState.TASK_STATE_COMPLETED
        orders = result["data"]["orders"]
        assert [o["id"] for o in orders] == [1042, 1041]  # newest first

        # Merchant B searching for Maria must see 0 orders
        state_b, result_b = await _call_a2a(
            orders_app,
            {"action": "find_customer_orders", "customer_name": "Maria"},
            authorization=f"Bearer {TOKEN_MERCHANT_B}",
        )
        assert state_b == TaskState.TASK_STATE_COMPLETED
        assert result_b["data"]["count"] == 0

    @pytest.mark.anyio
    async def test_find_unshipped_paid_orders(self) -> None:
        _, _, _, orders_app = _build_stack()
        state, result = await _call_a2a(
            orders_app,
            {"action": "find_unshipped_paid_orders", "days": 3},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state == TaskState.TASK_STATE_COMPLETED
        orders = result["data"]["orders"]
        assert [o["id"] for o in orders] == [1042, 1043]

    @pytest.mark.anyio
    async def test_missing_invalid_and_unassigned_auth_fail_closed(self) -> None:
        _, _, _, orders_app = _build_stack()

        # Missing Authorization header
        state_none, res_none = await _call_a2a(
            orders_app,
            {"action": "list_orders"},
            authorization=None,
        )
        assert state_none == TaskState.TASK_STATE_FAILED
        assert res_none["error_code"] == "unauthorized"

        # Invalid token
        state_bad, res_bad = await _call_a2a(
            orders_app,
            {"action": "list_orders"},
            authorization="Bearer invalid-token",
        )
        assert state_bad == TaskState.TASK_STATE_FAILED
        assert res_bad["error_code"] == "unauthorized"

        # Valid unassigned token (merchant=null) MUST fail closed
        state_unassigned, res_unassigned = await _call_a2a(
            orders_app,
            {"action": "list_orders"},
            authorization=f"Bearer {TOKEN_UNASSIGNED}",
        )
        assert state_unassigned == TaskState.TASK_STATE_FAILED
        assert res_unassigned["error_code"] == "forbidden_no_merchant"

    @pytest.mark.anyio
    async def test_invalid_action_returns_structured_failure(self) -> None:
        _, _, _, orders_app = _build_stack()
        state, result = await _call_a2a(
            orders_app,
            {"action": "delete_everything"},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state == TaskState.TASK_STATE_FAILED
        assert result["ok"] is False
        assert result["error_code"] == "invalid_request"


class TestA2AProposalsAndExecution:
    """Verify proposals never mutate orders, and approve/reject enforce ownership."""

    @pytest.mark.anyio
    async def test_refund_proposal_does_not_mutate_until_approved(self) -> None:
        store, _, recorder, orders_app = _build_stack()

        state, prop_res = await _call_a2a(
            orders_app,
            {
                "action": "propose_refund",
                "order_id": 1042,
                "thread_id": "conv-refund-1",
            },
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
            streaming=True,
        )
        assert state == TaskState.TASK_STATE_COMPLETED
        assert prop_res["result_type"] == "proposal"
        proposal = prop_res["data"]["proposal"]
        assert proposal["action_type"] == "refund"
        assert proposal["order_id"] == 1042
        assert proposal["merchant_id"] == "merchant-a"
        assert proposal["amount"] == 249.99
        assert proposal["current_status"] == "PAID"
        assert proposal["proposed_status"] == "REFUNDED"
        assert proposal["approval_required"] is True
        assert proposal["proposal_status"] == "PENDING"
        assert TOKEN_MERCHANT_A not in str(prop_res)

        # Must NOT have called POST /orders/refund during proposal creation!
        assert not any(
            path == "/orders/refund" for _, path, _ in recorder.recorded_requests
        )
        assert store.get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

        proposal_id = proposal["proposal_id"]

        # Merchant B cannot approve Merchant A's proposal
        state_cross, res_cross = await _call_a2a(
            orders_app,
            {
                "action": "approve_proposal",
                "proposal_id": proposal_id,
                "thread_id": "conv-refund-1",
            },
            authorization=f"Bearer {TOKEN_MERCHANT_B}",
        )
        assert state_cross == TaskState.TASK_STATE_FAILED
        assert res_cross["error_code"] == "proposal_not_found"
        assert store.get_order("merchant-a", 1042).status.value == "PAID"  # type: ignore[union-attr]

        # Merchant A approves -> executes refund exactly once
        state_ok, res_ok = await _call_a2a(
            orders_app,
            {
                "action": "approve_proposal",
                "proposal_id": proposal_id,
                "thread_id": "conv-refund-1",
            },
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_ok == TaskState.TASK_STATE_COMPLETED
        assert res_ok["data"]["proposal"]["proposal_status"] == "APPROVED"
        assert res_ok["data"]["order"]["status"] == "REFUNDED"
        assert store.get_order("merchant-a", 1042).status.value == "REFUNDED"  # type: ignore[union-attr]

        # Duplicate approval must fail without calling Store API refund again
        refund_calls_before = sum(
            1 for _, path, _ in recorder.recorded_requests if path == "/orders/refund"
        )
        state_dup, res_dup = await _call_a2a(
            orders_app,
            {
                "action": "approve_proposal",
                "proposal_id": proposal_id,
                "thread_id": "conv-refund-1",
            },
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_dup == TaskState.TASK_STATE_FAILED
        assert res_dup["error_code"] == "proposal_conflict"
        refund_calls_after = sum(
            1 for _, path, _ in recorder.recorded_requests if path == "/orders/refund"
        )
        assert refund_calls_after == refund_calls_before == 1

    @pytest.mark.anyio
    async def test_cancel_proposal_and_reject_never_mutates(self) -> None:
        store, _, recorder, orders_app = _build_stack()

        state, prop_res = await _call_a2a(
            orders_app,
            {
                "action": "propose_cancel",
                "order_id": 1044,
                "thread_id": "conv-cancel-1",
            },
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state == TaskState.TASK_STATE_COMPLETED
        proposal = prop_res["data"]["proposal"]
        assert proposal["action_type"] == "cancel"
        assert proposal["order_id"] == 1044
        assert proposal["proposed_status"] == "CANCELLED"

        proposal_id = proposal["proposal_id"]

        state_rej, res_rej = await _call_a2a(
            orders_app,
            {
                "action": "reject_proposal",
                "proposal_id": proposal_id,
                "thread_id": "conv-cancel-1",
            },
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_rej == TaskState.TASK_STATE_COMPLETED
        assert res_rej["data"]["proposal"]["proposal_status"] == "REJECTED"
        assert not any(
            path == "/orders/cancel" for _, path, _ in recorder.recorded_requests
        )
        assert store.get_order("merchant-a", 1044).status.value == "PLACED"  # type: ignore[union-attr]

    @pytest.mark.anyio
    async def test_proposal_for_foreign_or_ineligible_order_fails(self) -> None:
        _, _, _, orders_app = _build_stack()

        # Foreign order
        state_foreign, res_foreign = await _call_a2a(
            orders_app,
            {"action": "propose_refund", "order_id": 2001},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_foreign == TaskState.TASK_STATE_FAILED
        assert res_foreign["error_code"] == "not_found"

        # Ineligible state (PLACED order 1044 cannot be refunded)
        state_bad, res_bad = await _call_a2a(
            orders_app,
            {"action": "propose_refund", "order_id": 1044},
            authorization=f"Bearer {TOKEN_MERCHANT_A}",
        )
        assert state_bad == TaskState.TASK_STATE_FAILED
        assert res_bad["error_code"] == "invalid_state"
