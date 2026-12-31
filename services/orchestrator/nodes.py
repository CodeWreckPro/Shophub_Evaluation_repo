"""LangGraph node implementations for the ShopHub Orchestrator."""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from services.orchestrator.a2a_client import OrdersA2AClient
from services.orchestrator.model_factory import OrchestratorModel
from services.orchestrator.security import (
    get_request_bearer_token,
    redact_pii,
    sanitize_untrusted_data,
)
from services.orchestrator.state import OrchestratorState

ALLOWED_ORDER_ACTIONS: frozenset[str] = frozenset(
    {
        "list_orders",
        "lookup_order",
        "find_customer_orders",
        "find_unshipped_paid_orders",
        "propose_refund",
        "propose_cancel",
    }
)


def _recent_human_texts(state: OrchestratorState) -> list[str]:
    messages = state.get("messages") or []
    return [
        redact_pii(str(msg.content))
        for msg in messages[:-1]
        if isinstance(msg, HumanMessage)
    ][-4:]


def _latest_user_text(state: OrchestratorState) -> str:
    messages = state.get("messages") or []
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return redact_pii(str(msg.content))
    return ""


class OrchestratorNodes:
    """Factory container binding model and A2A client into LangGraph nodes."""

    def __init__(
        self,
        model: OrchestratorModel,
        a2a_client: OrdersA2AClient,
    ) -> None:
        self._model = model
        self._a2a = a2a_client

    async def receive_message(self, state: OrchestratorState) -> dict[str, Any]:
        """Reset per-turn transient fields before classifying the latest message."""
        return {
            "current_intent": "",
            "planned_action": None,
            "classifier_hint": None,
            "a2a_task_id": None,
            "tool_result": None,
            "proposal": None,
            "response_type": "answer",
            "response": "",
            "error": None,
            "error_code": None,
        }

    async def classify_intent(self, state: OrchestratorState) -> dict[str, Any]:
        """Classify user intent and construct a validated action payload if needed."""
        user_text = _latest_user_text(state)
        merchant_ctx = state.get("merchant_context") or {}
        decision = await self._model.classify_intent(
            user_message=user_text,
            merchant_context=merchant_ctx,
            conversation_context=_recent_human_texts(state),
        )
        intent = str(decision.get("intent") or "general_question")
        hint = decision.get("hint")

        if intent not in ALLOWED_ORDER_ACTIONS:
            return {
                "current_intent": "general_question",
                "planned_action": None,
                "classifier_hint": str(hint) if hint else None,
            }

        raw_args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
        # Strip any merchant_id / token fields an LLM might try to inject
        safe_args = {
            k: v
            for k, v in raw_args.items()
            if k in {"status", "order_id", "customer_name", "days"} and v is not None
        }
        planned: dict[str, Any] = {
            "action": intent,
            "thread_id": state.get("thread_id"),
            **safe_args,
        }
        return {
            "current_intent": intent,
            "planned_action": planned,
            "classifier_hint": None,
        }

    async def call_orders_agent_via_a2a(
        self, state: OrchestratorState
    ) -> dict[str, Any]:
        """Invoke the remote Orders Sub-Agent strictly through A2A 1.0."""
        planned = state.get("planned_action")
        if not planned:
            return {
                "error": "No order action was planned.",
                "error_code": "invalid_plan",
            }
        bearer_token = get_request_bearer_token()
        result = await self._a2a.invoke(
            payload=planned,
            bearer_token=bearer_token,
            context_id=state.get("thread_id"),
        )
        sanitized_payload = sanitize_untrusted_data(
            {
                "ok": result.ok,
                "action": result.action,
                "result_type": result.result_type,
                "message": result.message,
                "error_code": result.error_code,
                "data": result.data,
            }
        )
        if not result.ok:
            return {
                "a2a_task_id": result.task_id,
                "tool_result": sanitized_payload,
                "error": sanitized_payload["message"],
                "error_code": sanitized_payload["error_code"] or "operation_failed",
            }
        return {
            "a2a_task_id": result.task_id,
            "tool_result": sanitized_payload,
            "error": None,
            "error_code": None,
        }

    async def generate_answer(self, state: OrchestratorState) -> dict[str, Any]:
        """Synthesize a concise, grounded, PII-free response."""
        answer = await self._model.generate_answer(
            user_message=_latest_user_text(state),
            intent=state.get("current_intent") or "general_question",
            merchant_context=state.get("merchant_context") or {},
            tool_result=state.get("tool_result"),
            conversation_context=_recent_human_texts(state),
            hint=state.get("classifier_hint"),
        )
        safe_answer = redact_pii(answer)
        return {
            "response_type": "answer",
            "response": safe_answer,
            "messages": [AIMessage(content=safe_answer)],
        }

    async def await_human_approval(self, state: OrchestratorState) -> dict[str, Any]:
        """Pause graph execution using native LangGraph interrupt() for HITL approval.

        Pure/idempotent before `interrupt()` so resuming replays cleanly without
        causing duplicate side effects or A2A calls.
        """
        from langgraph.types import interrupt

        tool_result = state.get("tool_result") or {}
        data = tool_result.get("data") or {}
        proposal = data.get("proposal") or {}
        proposal_id = str(proposal.get("proposal_id") or "")
        action_type = str(proposal.get("action_type") or "action")
        order_id = proposal.get("order_id")
        amount = proposal.get("amount")
        current_status = proposal.get("current_status")
        proposed_status = proposal.get("proposed_status")
        merchant_name = proposal.get("merchant_name") or (
            state.get("merchant_context") or {}
        ).get("merchant_name", "your store")

        message = (
            f"Approval required: proposal {proposal_id} will {action_type} "
            f"order {order_id} (${float(amount or 0):.2f}) for {merchant_name} "
            f"({current_status} -> {proposed_status}). No change has been made yet."
        )
        interrupt_payload = {
            "type": "approval_required",
            "proposal_id": proposal_id,
            "action": action_type,
            "order_id": order_id,
            "merchant": merchant_name,
            "customer": proposal.get("customer_name") or "",
            "amount": round(float(amount or 0.0), 2),
            "current_status": current_status,
            "proposed_status": proposed_status,
            "message": message,
            "proposal": proposal,
        }

        decision = interrupt(interrupt_payload)
        return {
            "pending_proposal_id": proposal_id,
            "proposal": proposal,
            "approval_decision": decision if isinstance(decision, dict) else {"decision": str(decision)},
            "response_type": "approval_required",
            "response": message,
        }

    async def execute_approval_decision(
        self, state: OrchestratorState
    ) -> dict[str, Any]:
        """Execute an explicit human approve/reject decision via A2A 1.0."""
        decision_obj = state.get("approval_decision") or {}
        decision = str(decision_obj.get("decision") or "").lower()
        proposal = state.get("proposal") or {}
        proposal_id = str(
            decision_obj.get("proposal_id")
            or state.get("pending_proposal_id")
            or proposal.get("proposal_id")
            or ""
        )

        if decision not in {"approve", "reject"} or not proposal_id:
            msg = "Invalid or missing approval decision."
            return {
                "response_type": "error",
                "response": msg,
                "error": msg,
                "error_code": "invalid_approval_decision",
                "messages": [AIMessage(content=msg)],
            }

        action = "approve_proposal" if decision == "approve" else "reject_proposal"
        bearer_token = get_request_bearer_token()
        result = await self._a2a.invoke(
            payload={
                "action": action,
                "proposal_id": proposal_id,
                "thread_id": state.get("thread_id"),
            },
            bearer_token=bearer_token,
            context_id=state.get("thread_id"),
        )
        sanitized_payload = sanitize_untrusted_data(
            {
                "ok": result.ok,
                "action": result.action,
                "result_type": result.result_type,
                "message": result.message,
                "error_code": result.error_code,
                "data": result.data,
            }
        )
        if not result.ok:
            msg = redact_pii(str(sanitized_payload["message"]))
            return {
                "a2a_task_id": result.task_id,
                "tool_result": sanitized_payload,
                "error": msg,
                "error_code": sanitized_payload["error_code"] or "approval_failed",
                "response_type": "error",
                "response": msg,
                "messages": [AIMessage(content=msg)],
            }

        new_status = "APPROVED" if decision == "approve" else "REJECTED"
        msg = redact_pii(str(sanitized_payload["message"]))
        return {
            "a2a_task_id": result.task_id,
            "tool_result": sanitized_payload,
            "approval_status": new_status,
            "pending_proposal_id": None,
            "error": None,
            "error_code": None,
            "response_type": "answer",
            "response": msg,
            "messages": [AIMessage(content=msg)],
        }

    async def explain_error(self, state: OrchestratorState) -> dict[str, Any]:
        """Return a safe, honest explanation when an A2A or Store operation fails."""
        error_code = state.get("error_code") or "operation_failed"
        raw_error = state.get("error") or "Unable to complete the request."

        if error_code == "not_found":
            text = (
                "I could not find that order in your store, or you do not have "
                "access to it."
            )
        elif error_code == "unauthorized":
            text = "Authentication failed. Please sign in with a valid merchant token."
        elif error_code == "forbidden_no_merchant":
            text = "Your account is not associated with any merchant store."
        elif error_code == "agent_unavailable":
            text = "The Orders service is currently unavailable. Please try again shortly."
        else:
            text = redact_pii(raw_error)

        return {
            "response_type": "error",
            "response": text,
            "messages": [AIMessage(content=text)],
        }
