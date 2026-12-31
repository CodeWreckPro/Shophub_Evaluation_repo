"""Pydantic request/response schemas for the Orchestrator API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """Incoming chat message payload for POST /chat and POST /chat/stream."""

    model_config = ConfigDict(extra="ignore")

    thread_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Conversation thread identifier scoped to the caller's merchant.",
    )
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User support message.",
    )


class ChatResponse(BaseModel):
    """Structured response returned by POST /chat."""

    thread_id: str
    intent: str
    response_type: Literal["answer", "approval_required", "error"]
    response: str
    tool_used: str | None = None
    a2a_task_id: str | None = None
    proposal: dict[str, Any] | None = None
    error_code: str | None = None


class ApprovalActionRequest(BaseModel):
    """Optional request body for POST /approvals/{proposal_id}/approve or /reject.

    Extra fields (such as spoofed order_id or merchant_id) are ignored; execution
    is always bound strictly to the stored proposal and authenticated bearer token.
    """

    model_config = ConfigDict(extra="ignore")

    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="Optional conversation thread ID to cross-check against the proposal.",
    )


class ApprovalDetailsResponse(BaseModel):
    """Response returned by GET /approvals/{proposal_id}."""

    proposal_id: str
    thread_id: str
    action: Literal["refund", "cancel"]
    order_id: int
    merchant_id: str
    merchant: str
    customer: str
    amount: float
    current_status: str
    proposed_status: str
    status: Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED"]
    created_at: datetime
    expires_at: datetime
    resolved_at: datetime | None = None
    message: str | None = None


class ApprovalResolutionResponse(BaseModel):
    """Response returned by POST /approvals/{proposal_id}/approve and /reject."""

    proposal_id: str
    thread_id: str
    decision: Literal["approve", "reject"]
    status: Literal["APPROVED", "REJECTED"]
    action: Literal["refund", "cancel"]
    order_id: int
    merchant: str
    amount: float
    message: str
    a2a_task_id: str | None = None
    order: dict[str, Any] | None = None


class DiscoveredAgentSummary(BaseModel):
    """Safe summary of the discovered A2A Orders Agent Card."""

    name: str
    version: str
    description: str
    rpc_url: str
    protocol_binding: str
    streaming: bool
    skills: list[str]
