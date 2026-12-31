"""Pydantic request and response schemas for the mock Store API."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from services.store_api.models import Order, OrderStatus


class MerchantInfo(BaseModel):
    """Public representation of a merchant tenant."""

    id: str
    name: str


class AuthMeResponse(BaseModel):
    """Response for GET /auth/me. merchant may be null for unassigned tokens."""

    user: str
    merchant: MerchantInfo | None


class OrderResponse(BaseModel):
    """Serialized order returned by Store API endpoints."""

    model_config = ConfigDict(use_enum_values=True)

    id: int
    merchant: str
    customer_name: str
    customer_email: str
    customer_phone: str
    status: OrderStatus
    total: float
    placed_at: datetime
    customer_note: str

    @classmethod
    def from_domain(cls, order: Order) -> "OrderResponse":
        """Convert a domain Order dataclass to its API representation."""
        return cls(
            id=order.id,
            merchant=order.merchant_id,
            customer_name=order.customer_name,
            customer_email=order.customer_email,
            customer_phone=order.customer_phone,
            status=order.status,
            total=float(order.total.quantize(Decimal("0.01"))),
            placed_at=order.placed_at,
            customer_note=order.customer_note,
        )


class OrderLookupSuccess(BaseModel):
    """Legacy HTTP 200 envelope for a successful order lookup."""

    status: Literal[True] = True
    order: OrderResponse


class OrderLookupFailure(BaseModel):
    """Legacy HTTP 200 envelope for missing or cross-merchant order lookups."""

    status: Literal[False] = False
    message: str = "Order not found"


class OrderActionRequest(BaseModel):
    """Request body for POST /orders/refund and POST /orders/cancel.

    Note: extra fields (such as a spoofed merchant_id) are deliberately ignored;
    authorization always comes from the caller's bearer token.
    """

    model_config = ConfigDict(extra="ignore")

    id: int = Field(..., gt=0, description="Numeric ID of the order to modify.")


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok"] = "ok"
    service: str = "store-api"
