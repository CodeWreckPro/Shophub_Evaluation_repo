"""In-memory tenant-scoped order store for the mock ShopHub Store API."""

from __future__ import annotations

import hmac
import threading
from copy import deepcopy

from services.store_api.models import (
    CANCELLABLE_STATUSES,
    REFUNDABLE_STATUSES,
    AuthPrincipal,
    CallerIdentity,
    Order,
    OrderStatus,
)
from services.store_api.seed_data import build_seed_orders, build_seed_principals


class OrderNotFoundError(Exception):
    """Raised when an order does not exist or belongs to another merchant."""


class InvalidOrderTransitionError(Exception):
    """Raised when a requested status transition is disallowed."""

    def __init__(self, order_id: int, current: OrderStatus, target: OrderStatus) -> None:
        self.order_id = order_id
        self.current = current
        self.target = target
        super().__init__(
            f"Order {order_id} in status {current.value} cannot transition to {target.value}."
        )


class OrderStore:
    """Thread-safe in-memory store enforcing merchant ownership on every read/write."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._principals: list[AuthPrincipal] = []
        self._orders: dict[int, Order] = {}
        self.reset()

    def reset(self) -> None:
        """Restore deterministic seed state (useful for tests and demos)."""
        with self._lock:
            self._principals = build_seed_principals()
            self._orders = {order.id: order for order in build_seed_orders()}

    def authenticate_token(self, token: str) -> CallerIdentity | None:
        """Resolve a bearer token to a CallerIdentity using constant-time comparison."""
        matched: AuthPrincipal | None = None
        for principal in self._principals:
            if hmac.compare_digest(token, principal.bearer_token):
                matched = principal
        if matched is None:
            return None
        return CallerIdentity(user=matched.user, merchant=matched.merchant)

    def list_orders(
        self, merchant_id: str, status: OrderStatus | None = None
    ) -> list[Order]:
        """List orders belonging strictly to the given merchant."""
        with self._lock:
            orders = [
                deepcopy(order)
                for order in self._orders.values()
                if order.merchant_id == merchant_id
                and (status is None or order.status == status)
            ]
        return sorted(orders, key=lambda o: o.id)

    def get_order(self, merchant_id: str, order_id: int) -> Order | None:
        """Fetch an order only if it exists and belongs to the given merchant."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None or order.merchant_id != merchant_id:
                return None
            return deepcopy(order)

    def refund_order(self, merchant_id: str, order_id: int) -> Order:
        """Transition an owned, refundable order to REFUNDED."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None or order.merchant_id != merchant_id:
                raise OrderNotFoundError(f"Order {order_id} not found.")
            if order.status not in REFUNDABLE_STATUSES:
                raise InvalidOrderTransitionError(
                    order_id=order_id,
                    current=order.status,
                    target=OrderStatus.REFUNDED,
                )
            order.status = OrderStatus.REFUNDED
            return deepcopy(order)

    def cancel_order(self, merchant_id: str, order_id: int) -> Order:
        """Transition an owned, cancellable order to CANCELLED."""
        with self._lock:
            order = self._orders.get(order_id)
            if order is None or order.merchant_id != merchant_id:
                raise OrderNotFoundError(f"Order {order_id} not found.")
            if order.status not in CANCELLABLE_STATUSES:
                raise InvalidOrderTransitionError(
                    order_id=order_id,
                    current=order.status,
                    target=OrderStatus.CANCELLED,
                )
            order.status = OrderStatus.CANCELLED
            return deepcopy(order)
