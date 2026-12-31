"""Real Server-Sent Events (SSE) streaming driven by LangGraph astream_events."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from langchain_core.messages import HumanMessage

from services.orchestrator.approvals import ApprovalRegistry
from services.orchestrator.security import (
    redact_pii,
    reset_request_bearer_token,
    set_request_bearer_token,
)

logger = logging.getLogger("shophub.orchestrator.streaming")


def format_sse_event(event: str, data: dict[str, Any]) -> str:
    """Serialize one event using standard SSE wire framing."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _chunk_text_for_streaming(text: str, chunk_words: int = 3) -> list[str]:
    """Split finalized non-streaming model text into incremental token chunks."""
    words = text.split(" ")
    if not words:
        return []
    chunks: list[str] = []
    for idx in range(0, len(words), chunk_words):
        piece = " ".join(words[idx : idx + chunk_words])
        if idx + chunk_words < len(words):
            piece += " "
        chunks.append(piece)
    return chunks


async def stream_orchestrator_sse(
    *,
    graph: Any,
    approval_registry: ApprovalRegistry,
    thread_id: str,
    message: str,
    merchant_context: dict[str, str],
    bearer_token: str,
) -> AsyncIterator[str]:
    """Stream real LangGraph node/tool lifecycle events and tokens over SSE."""
    yield format_sse_event("message_started", {"thread_id": thread_id})
    yield format_sse_event("agent_started", {"agent": "orchestrator"})

    safe_user_message = redact_pii(message)
    config = {"configurable": {"thread_id": thread_id}}
    input_state = {
        "thread_id": thread_id,
        "merchant_context": merchant_context,
        "messages": [HumanMessage(content=safe_user_message)],
    }

    ctx_token = set_request_bearer_token(bearer_token)
    final_output: dict[str, Any] = {}
    planned_tool: str | None = None
    a2a_task_id: str | None = None
    intent = "general_question"
    response_type = "answer"
    error_code: str | None = None
    interrupt_payload: dict[str, Any] | None = None

    try:
        async for event in graph.astream_events(
            input_state, config=config, version="v2"
        ):
            kind = event.get("event")
            name = event.get("name")
            data = event.get("data") or {}

            if kind == "on_chain_end" and name == "classify_intent":
                output = data.get("output") or {}
                if isinstance(output, dict):
                    intent = str(output.get("current_intent") or intent)
                    planned = output.get("planned_action")
                    if isinstance(planned, dict) and planned.get("action"):
                        planned_tool = str(planned["action"])

            elif kind == "on_chain_start" and name == "call_orders_agent_via_a2a":
                yield format_sse_event(
                    "tool_started",
                    {
                        "tool": planned_tool or "orders_operation",
                        "agent": "orders-agent",
                    },
                )

            elif kind == "on_chain_end" and name == "call_orders_agent_via_a2a":
                output = data.get("output") or {}
                if isinstance(output, dict):
                    a2a_task_id = output.get("a2a_task_id") or a2a_task_id
                    err = output.get("error")
                    error_code = output.get("error_code")
                    yield format_sse_event(
                        "tool_finished",
                        {
                            "tool": planned_tool or "orders_operation",
                            "agent": "orders-agent",
                            "status": "error" if err else "success",
                            "a2a_task_id": a2a_task_id,
                            "error_code": error_code,
                        },
                    )

            elif kind == "on_chain_end" and name == "LangGraph":
                output = data.get("output") or {}
                if isinstance(output, dict):
                    final_output = output

        # Check graph snapshot for active LangGraph interrupt (HITL proposal)
        snapshot = await graph.aget_state(config)
        if snapshot.interrupts:
            first_interrupt = snapshot.interrupts[0]
            value = getattr(first_interrupt, "value", first_interrupt)
            if isinstance(value, dict) and value.get("type") == "approval_required":
                interrupt_payload = value

        if interrupt_payload is None:
            interrupts = final_output.get("__interrupt__")
            if interrupts:
                first = interrupts[0]
                value = getattr(first, "value", first)
                if isinstance(value, dict) and value.get("type") == "approval_required":
                    interrupt_payload = value

        if interrupt_payload is not None:
            proposal = interrupt_payload.get("proposal") or {}
            if proposal.get("proposal_id"):
                await approval_registry.aregister_proposal(
                    proposal=proposal,
                    thread_id=thread_id,
                    merchant_id=merchant_context["merchant_id"],
                    merchant_name=merchant_context["merchant_name"],
                )
            response_type = "approval_required"
            safe_proposal = {
                "type": "approval_required",
                "proposal_id": proposal.get("proposal_id"),
                "action": proposal.get("action_type"),
                "order_id": proposal.get("order_id"),
                "merchant": proposal.get("merchant_name")
                or merchant_context["merchant_name"],
                "customer": proposal.get("customer_name"),
                "amount": proposal.get("amount"),
                "current_status": proposal.get("current_status"),
                "proposed_status": proposal.get("proposed_status"),
                "message": redact_pii(
                    str(interrupt_payload.get("message") or "Approval required.")
                ),
            }
            yield format_sse_event("approval_required", safe_proposal)
        else:
            response_type = str(final_output.get("response_type") or "answer")
            error_code = final_output.get("error_code") or error_code
            response_text = redact_pii(str(final_output.get("response") or ""))
            if response_type == "error":
                yield format_sse_event(
                    "error",
                    {
                        "error_code": error_code or "operation_failed",
                        "message": response_text,
                    },
                )
            for chunk in _chunk_text_for_streaming(response_text):
                yield format_sse_event("token", {"text": chunk})

        yield format_sse_event(
            "done",
            {
                "thread_id": thread_id,
                "intent": intent,
                "response_type": response_type,
                "tool_used": planned_tool,
                "a2a_task_id": a2a_task_id,
                "error_code": error_code,
            },
        )
    except asyncio.CancelledError:
        logger.info("SSE stream cancelled by client", extra={"thread_id": thread_id})
        raise
    except Exception:
        logger.exception("Unexpected error during SSE streaming", extra={"thread_id": thread_id})
        yield format_sse_event(
            "error",
            {
                "error_code": "stream_error",
                "message": "An unexpected error occurred while processing the request.",
            },
        )
        yield format_sse_event("done", {"thread_id": thread_id, "response_type": "error"})
    finally:
        reset_request_bearer_token(ctx_token)
