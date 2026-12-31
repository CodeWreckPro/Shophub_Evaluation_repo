"""Typed, validated order operations owned by the ShopHub Orders Sub-Agent."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any

from services.orders_agent.proposals import (
    ProposalError,
    ProposalStore,
)
from services.orders_agent.schemas import (
    OrderAction,
    OrderOperationRequest,
    OrdersToolResult,
    ProposalStatus,
)
from services.orders_agent.security import sanitize_order
from services.orders_agent.store_client import (
    StoreAPIClient,
    StoreAPIError,
    StoreForbiddenError,
)

REFUNDABLE_STATUSES: frozenset[str] = frozenset({"PAID", "SHIPPED", "DELIVERED"})
CANCELLABLE_STATUSES: frozenset[str] = frozenset({"PLACED", "PAID"})


class OrdersTools:
    """Implements all 8 advertised ShopHub Orders Agent skills.

    Every operation verifies the caller's bearer token against Store API
    GET /auth/me (fail closed if merchant is null) and forwards the exact
    original bearer token unchanged.
    """

    def __init__(
        self,
        store_client: StoreAPIClient,
        proposal_store: ProposalStore,
    ) -> None:
        self._store = store_client
        self._proposals = proposal_store
        self._execution_locks: dict[str, asyncio.Lock] = {}

    def _get_lock(self, proposal_id: str) -> asyncio.Lock:
        lock = self._execution_locks.get(proposal_id)
        if lock is None:
            lock = asyncio.Lock()
            self._execution_locks[proposal_id] = lock
        return lock

    async def _require_merchant(self, bearer_token: str) -> tuple[str, str]:
        """Resolve (merchant_id, merchant_name) or fail closed."""
        me = await self._store.get_auth_me(bearer_token)
        merchant = me.get("merchant")
        if not isinstance(merchant, dict) or not merchant.get("id"):
            raise StoreForbiddenError()
        return str(merchant["id"]), str(merchant.get("name") or merchant["id"])

    async def dispatch(
        self,
        request: OrderOperationRequest,
        bearer_token: str,
    ) -> OrdersToolResult:
        """Route a validated OrderOperationRequest to its typed handler."""
        try:
            action = request.action
            if action == OrderAction.LIST_ORDERS:
                return await self.list_orders(bearer_token, status=request.status)
            if action == OrderAction.LOOKUP_ORDER:
                if request.order_id is None:
                    return OrdersToolResult(
                        ok=False,
                        action=action.value,
                        result_type="error",
                        error_code="missing_order_id",
                        message="order_id is required for lookup_order.",
                    )
                return await self.lookup_order(bearer_token, order_id=request.order_id)
            if action == OrderAction.FIND_CUSTOMER_ORDERS:
                if not request.customer_name or not request.customer_name.strip():
                    return OrdersToolResult(
                        ok=False,
                        action=action.value,
                        result_type="error",
                        error_code="missing_customer_name",
                        message="customer_name is required for find_customer_orders.",
                    )
                return await self.find_customer_orders(
                    bearer_token, customer_name=request.customer_name
                )
            if action == OrderAction.FIND_UNSHIPPED_PAID_ORDERS:
                return await self.find_unshipped_paid_orders(
                    bearer_token, days=request.days
                )
            if action == OrderAction.PROPOSE_REFUND:
                if request.order_id is None:
                    return OrdersToolResult(
                        ok=False,
                        action=action.value,
                        result_type="error",
                        error_code="missing_order_id",
                        message="order_id is required for propose_refund.",
                    )
                return await self.propose_refund(
                    bearer_token,
                    order_id=request.order_id,
                    thread_id=request.thread_id,
                )
            if action == OrderAction.PROPOSE_CANCEL:
                if request.order_id is None:
                    return OrdersToolResult(
                        ok=False,
                        action=action.value,
                        result_type="error",
                        error_code="missing_order_id",
                        message="order_id is required for propose_cancel.",
                    )
                return await self.propose_cancel(
                    bearer_token,
                    order_id=request.order_id,
                    thread_id=request.thread_id,
                )
            if action == OrderAction.APPROVE_PROPOSAL:
                if not request.proposal_id or not request.proposal_id.strip():
                    return OrdersToolResult(
                        ok=False,
                        action=action.value,
                        result_type="error",
                        error_code="missing_proposal_id",
                        message="proposal_id is required for approve_proposal.",
                    )
                return await self.approve_proposal(
                    bearer_token,
                    proposal_id=request.proposal_id.strip(),
                    thread_id=request.thread_id,
                )
            if action == OrderAction.REJECT_PROPOSAL:
                if not request.proposal_id or not request.proposal_id.strip():
                    return OrdersToolResult(
                        ok=False,
                        action=action.value,
                        result_type="error",
                        error_code="missing_proposal_id",
                        message="proposal_id is required for reject_proposal.",
                    )
                return await self.reject_proposal(
                    bearer_token,
                    proposal_id=request.proposal_id.strip(),
                    thread_id=request.thread_id,
                )
            return OrdersToolResult(
                ok=False,
                action=str(action),
                result_type="error",
                error_code="unsupported_action",
                message=f"Unsupported action: {action}",
            )
        except (StoreAPIError, ProposalError) as exc:
            return OrdersToolResult(
                ok=False,
                action=request.action.value,
                result_type="error",
                error_code=exc.error_code,
                message=str(exc),
            )

    async def list_orders(
        self, bearer_token: str, status: str | None = None
    ) -> OrdersToolResult:
        merchant_id, merchant_name = await self._require_merchant(bearer_token)
        raw_orders = await self._store.list_orders(bearer_token, status=status)
        orders = [
            sanitize_order(o).model_dump(mode="json")
            for o in raw_orders
            if str(o.get("merchant")) == merchant_id
        ]
        suffix = f" with status {status.upper()}" if status else ""
        return OrdersToolResult(
            ok=True,
            action=OrderAction.LIST_ORDERS.value,
            result_type="orders",
            message=f"Found {len(orders)} order(s){suffix} for {merchant_name}.",
            data={"merchant_id": merchant_id, "count": len(orders), "orders": orders},
        )

    async def lookup_order(
        self, bearer_token: str, order_id: int
    ) -> OrdersToolResult:
        merchant_id, _ = await self._require_merchant(bearer_token)
        raw_order = await self._store.lookup_order(bearer_token, order_id=order_id)
        if str(raw_order.get("merchant")) != merchant_id:
            return OrdersToolResult(
                ok=False,
                action=OrderAction.LOOKUP_ORDER.value,
                result_type="error",
                error_code="not_found",
                message="Order not found.",
            )
        order = sanitize_order(raw_order).model_dump(mode="json")
        return OrdersToolResult(
            ok=True,
            action=OrderAction.LOOKUP_ORDER.value,
            result_type="order",
            message=f"Found order {order_id} ({order['status']}, ${order['total']:.2f}).",
            data={"order": order},
        )

    async def find_customer_orders(
        self, bearer_token: str, customer_name: str
    ) -> OrdersToolResult:
        merchant_id, merchant_name = await self._require_merchant(bearer_token)
        needle = customer_name.strip().lower()
        raw_orders = await self._store.list_orders(bearer_token)
        matched = [
            sanitize_order(o)
            for o in raw_orders
            if str(o.get("merchant")) == merchant_id
            and needle in str(o.get("customer_name", "")).lower()
        ]
        matched.sort(key=lambda o: o.placed_at, reverse=True)
        serialized = [o.model_dump(mode="json") for o in matched]
        return OrdersToolResult(
            ok=True,
            action=OrderAction.FIND_CUSTOMER_ORDERS.value,
            result_type="orders",
            message=(
                f"Found {len(serialized)} order(s) matching '{customer_name.strip()}' "
                f"for {merchant_name}."
            ),
            data={
                "merchant_id": merchant_id,
                "customer_query": customer_name.strip(),
                "count": len(serialized),
                "orders": serialized,
            },
        )

    async def find_unshipped_paid_orders(
        self,
        bearer_token: str,
        days: int = 3,
        now: datetime | None = None,
    ) -> OrdersToolResult:
        merchant_id, merchant_name = await self._require_merchant(bearer_token)
        reference_time = now or datetime.now(timezone.utc)
        if reference_time.tzinfo is None:
            reference_time = reference_time.replace(tzinfo=timezone.utc)
        cutoff = reference_time - timedelta(days=days)

        raw_orders = await self._store.list_orders(bearer_token, status="PAID")
        overdue: list[dict[str, Any]] = []
        for raw in raw_orders:
            if str(raw.get("merchant")) != merchant_id:
                continue
            sanitized = sanitize_order(raw)
            placed = sanitized.placed_at
            if placed.tzinfo is None:
                placed = placed.replace(tzinfo=timezone.utc)
            if placed <= cutoff:
                overdue.append(sanitized.model_dump(mode="json"))

        return OrdersToolResult(
            ok=True,
            action=OrderAction.FIND_UNSHIPPED_PAID_ORDERS.value,
            result_type="orders",
            message=(
                f"Found {len(overdue)} paid order(s) older than {days} day(s) "
                f"not yet shipped for {merchant_name}."
            ),
            data={
                "merchant_id": merchant_id,
                "days": days,
                "count": len(overdue),
                "orders": overdue,
            },
        )

    async def propose_refund(
        self,
        bearer_token: str,
        order_id: int,
        thread_id: str | None = None,
    ) -> OrdersToolResult:
        merchant_id, merchant_name = await self._require_merchant(bearer_token)
        raw_order = await self._store.lookup_order(bearer_token, order_id=order_id)
        if str(raw_order.get("merchant")) != merchant_id:
            return OrdersToolResult(
                ok=False,
                action=OrderAction.PROPOSE_REFUND.value,
                result_type="error",
                error_code="not_found",
                message="Order not found.",
            )
        order = sanitize_order(raw_order)
        if order.status not in REFUNDABLE_STATUSES:
            return OrdersToolResult(
                ok=False,
                action=OrderAction.PROPOSE_REFUND.value,
                result_type="error",
                error_code="invalid_state",
                message=(
                    f"Order {order_id} in status {order.status} is not eligible for refund."
                ),
            )
        proposal = self._proposals.create(
            action_type="refund",
            order_id=order.id,
            merchant_id=merchant_id,
            merchant_name=merchant_name,
            customer_name=order.customer_name,
            amount=order.total,
            current_status=order.status,
            proposed_status="REFUNDED",
            explanation=(
                f"Propose refunding ${order.total:.2f} for order {order.id} "
                f"({order.status} -> REFUNDED). No refund has been executed yet."
            ),
            thread_id=thread_id,
        )
        return OrdersToolResult(
            ok=True,
            action=OrderAction.PROPOSE_REFUND.value,
            result_type="proposal",
            message=f"Refund proposal {proposal.proposal_id} created for order {order.id}. Approval required.",
            data={"proposal": proposal.model_dump(mode="json")},
        )

    async def propose_cancel(
        self,
        bearer_token: str,
        order_id: int,
        thread_id: str | None = None,
    ) -> OrdersToolResult:
        merchant_id, merchant_name = await self._require_merchant(bearer_token)
        raw_order = await self._store.lookup_order(bearer_token, order_id=order_id)
        if str(raw_order.get("merchant")) != merchant_id:
            return OrdersToolResult(
                ok=False,
                action=OrderAction.PROPOSE_CANCEL.value,
                result_type="error",
                error_code="not_found",
                message="Order not found.",
            )
        order = sanitize_order(raw_order)
        if order.status not in CANCELLABLE_STATUSES:
            return OrdersToolResult(
                ok=False,
                action=OrderAction.PROPOSE_CANCEL.value,
                result_type="error",
                error_code="invalid_state",
                message=(
                    f"Order {order_id} in status {order.status} is not eligible for cancellation."
                ),
            )
        proposal = self._proposals.create(
            action_type="cancel",
            order_id=order.id,
            merchant_id=merchant_id,
            merchant_name=merchant_name,
            customer_name=order.customer_name,
            amount=order.total,
            current_status=order.status,
            proposed_status="CANCELLED",
            explanation=(
                f"Propose cancelling order {order.id} "
                f"({order.status} -> CANCELLED). No cancellation has been executed yet."
            ),
            thread_id=thread_id,
        )
        return OrdersToolResult(
            ok=True,
            action=OrderAction.PROPOSE_CANCEL.value,
            result_type="proposal",
            message=f"Cancellation proposal {proposal.proposal_id} created for order {order.id}. Approval required.",
            data={"proposal": proposal.model_dump(mode="json")},
        )

    async def approve_proposal(
        self,
        bearer_token: str,
        proposal_id: str,
        thread_id: str | None = None,
    ) -> OrdersToolResult:
        merchant_id, _ = await self._require_merchant(bearer_token)
        async with self._get_lock(proposal_id):
            proposal = self._proposals.validate_pending_for_execution(
                proposal_id=proposal_id,
                merchant_id=merchant_id,
                thread_id=thread_id,
            )
            if proposal.action_type == "refund":
                updated_raw = await self._store.refund_order(
                    bearer_token, order_id=proposal.order_id
                )
            else:
                updated_raw = await self._store.cancel_order(
                    bearer_token, order_id=proposal.order_id
                )
            resolved = self._proposals.transition(
                proposal_id=proposal_id,
                merchant_id=merchant_id,
                target_status=ProposalStatus.APPROVED,
                thread_id=thread_id,
            )
            updated_order = sanitize_order(updated_raw).model_dump(mode="json")
            return OrdersToolResult(
                ok=True,
                action=OrderAction.APPROVE_PROPOSAL.value,
                result_type="proposal_resolution",
                message=(
                    f"Proposal {proposal_id} approved and executed "
                    f"({proposal.action_type} order {proposal.order_id})."
                ),
                data={
                    "proposal": resolved.model_dump(mode="json"),
                    "order": updated_order,
                },
            )

    async def reject_proposal(
        self,
        bearer_token: str,
        proposal_id: str,
        thread_id: str | None = None,
    ) -> OrdersToolResult:
        merchant_id, _ = await self._require_merchant(bearer_token)
        async with self._get_lock(proposal_id):
            resolved = self._proposals.transition(
                proposal_id=proposal_id,
                merchant_id=merchant_id,
                target_status=ProposalStatus.REJECTED,
                thread_id=thread_id,
            )
            return OrdersToolResult(
                ok=True,
                action=OrderAction.REJECT_PROPOSAL.value,
                result_type="proposal_resolution",
                message=(
                    f"Proposal {proposal_id} rejected. "
                    f"No action was executed on order {resolved.order_id}."
                ),
                data={"proposal": resolved.model_dump(mode="json")},
            )
