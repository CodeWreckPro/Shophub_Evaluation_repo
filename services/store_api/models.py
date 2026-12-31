"""Domain models and order state transition rules for the mock Store API.

Order lifecycle and allowed transitions:
- PLACED:    can be CANCELLED (not yet paid, so not refundable).
- PAID:      can be REFUNDED or CANCELLED.
- SHIPPED:   can be REFUNDED (already dispatched, so not cancellable).
- DELIVERED: can be REFUNDED (already received, so not cancellable).
- CANCELLED: terminal state (neither refundable nor cancellable).
- REFUNDED:  terminal state (neither refundable nor cancellable).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum


class OrderStatus(str, Enum):
    """Allowed lifecycle statuses for a ShopHub order."""

    PLACED = "PLACED"
    PAID = "PAID"
    SHIPPED = "SHIPPED"
    DELIVERED = "DELIVERED"
    CANCELLED = "CANCELLED"
    REFUNDED = "REFUNDED"


REFUNDABLE_STATUSES: frozenset[OrderStatus] = frozenset(
    {
        OrderStatus.PAID,
        OrderStatus.SHIPPED,
        OrderStatus.DELIVERED,
    }
)

CANCELLABLE_STATUSES: frozenset[OrderStatus] = frozenset(
    {
        OrderStatus.PLACED,
        OrderStatus.PAID,
    }
)


@dataclass(frozen=True)
class Merchant:
    """Represents a tenant merchant store on ShopHub."""

    merchant_id: str
    merchant_name: str


@dataclass(frozen=True)
class CallerIdentity:
    """Authenticated caller derived strictly from the bearer token."""

    user: str
    merchant: Merchant | None


@dataclass(frozen=True)
class AuthPrincipal:
    """Server-side bearer token binding to a user and optional merchant."""

    user: str
    bearer_token: str
    merchant: Merchant | None


@dataclass
class Order:
    """Represents a single merchant-scoped customer order."""

    id: int
    merchant_id: str
    customer_name: str
    customer_email: str
    customer_phone: str
    status: OrderStatus
    total: Decimal
    placed_at: datetime
    customer_note: str = ""
