"""Typed Pydantic schemas for Orders Sub-Agent operations and A2A artifacts."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class OrderAction(str, Enum):
    """Supported skills exposed by the ShopHub Orders Sub-Agent."""

    LIST_ORDERS = "list_orders"
    LOOKUP_ORDER = "lookup_order"
    FIND_CUSTOMER_ORDERS = "find_customer_orders"
    FIND_UNSHIPPED_PAID_ORDERS = "find_unshipped_paid_orders"
    PROPOSE_REFUND = "propose_refund"
    PROPOSE_CANCEL = "propose_cancel"
    APPROVE_PROPOSAL = "approve_proposal"
    REJECT_PROPOSAL = "reject_proposal"


class ProposalStatus(str, Enum):
    """Lifecycle status of a human-in-the-loop mutation proposal."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class OrderOperationRequest(BaseModel):
    """Validated structured command sent over A2A to the Orders Sub-Agent."""

    model_config = ConfigDict(extra="ignore")

    action: OrderAction
    status: str | None = None
    order_id: int | None = Field(default=None, gt=0)
    customer_name: str | None = None
    days: int = Field(default=3, ge=0, le=365)
    proposal_id: str | None = None
    thread_id: str | None = None


class SanitizedOrder(BaseModel):
    """Allowlisted order view safe for A2A artifacts and downstream LLM context.

    Deliberately excludes customer_email and customer_phone (PII).
    """

    id: int
    merchant: str
    customer_name: str
    status: str
    total: float
    placed_at: datetime
    customer_note: str
    note_flagged: bool = False


class ProposalArtifact(BaseModel):
    """Structured refund/cancel proposal returned over A2A (no PII or credentials)."""

    proposal_id: str
    action_type: Literal["refund", "cancel"]
    order_id: int
    merchant_id: str
    merchant_name: str
    customer_name: str
    amount: float
    current_status: str
    proposed_status: str
    explanation: str
    approval_required: bool = True
    created_at: datetime
    expires_at: datetime
    thread_id: str | None = None
    proposal_status: ProposalStatus = ProposalStatus.PENDING


class OrdersToolResult(BaseModel):
    """Unified structured result envelope returned inside A2A task artifacts."""

    ok: bool
    action: str
    result_type: Literal[
        "orders",
        "order",
        "proposal",
        "proposal_resolution",
        "error",
    ]
    message: str
    error_code: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)
