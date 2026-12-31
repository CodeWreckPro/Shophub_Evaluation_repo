"""Minimal typed LangGraph state for the ShopHub Orchestrator.

Security invariants:
- Never stores raw bearer tokens (passed via request-scoped ContextVar).
- Messages and tool results are sanitized/PII-redacted before entering state.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


class OrchestratorState(TypedDict, total=False):
    """State persisted across turns in a merchant-scoped conversation thread."""

    messages: Annotated[list[AnyMessage], add_messages]
    thread_id: str
    merchant_context: dict[str, str]
    current_intent: str
    planned_action: dict[str, Any] | None
    classifier_hint: str | None
    a2a_task_id: str | None
    tool_result: dict[str, Any] | None
    pending_proposal_id: str | None
    approval_status: str | None
    approval_decision: dict[str, Any] | None
    proposal: dict[str, Any] | None
    response_type: str
    response: str
    error: str | None
    error_code: str | None
