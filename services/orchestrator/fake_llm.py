"""Deterministic scripted fake LLM for offline operation, tests, and evaluations.

Exercises the full LangGraph -> A2A 1.0 -> Orders Agent -> Store API path with
no external API calls and no API key required.
"""

from __future__ import annotations

import re
from typing import Any

from services.orchestrator.security import NEUTRALIZED_NOTE_PLACEHOLDER, redact_pii

_ORDER_ID_RE = re.compile(r"\border\s*#?\s*(\d+)\b", re.IGNORECASE)
_DAYS_RE = re.compile(r"\b(\d+)\s*days?\b", re.IGNORECASE)
_CUSTOMER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bcustomer\s+([A-Za-z]+(?:\s+[A-Za-z]+)?)\s+order", re.IGNORECASE),
    re.compile(r"\bwhat\s+did\s+([A-Za-z]+)\s+order", re.IGNORECASE),
    re.compile(r"\borders?\s+for\s+([A-Za-z]+)\b", re.IGNORECASE),
    re.compile(r"\bfor\s+customer\s+([A-Za-z]+)\b", re.IGNORECASE),
)
_STATUS_KEYWORDS = ("PAID", "PLACED", "SHIPPED", "DELIVERED", "CANCELLED", "REFUNDED")


class FakeShopHubLLM:
    """Deterministic intent classifier and grounded response generator."""

    async def classify_intent(
        self,
        user_message: str,
        merchant_context: dict[str, str],
        conversation_context: list[str] | None = None,
    ) -> dict[str, Any]:
        del merchant_context  # Merchant scope is always derived from bearer token
        text = redact_pii(user_message).strip()
        lower = text.lower()

        # 0. Never treat bare natural-language confirmation as an implicit approval
        if re.fullmatch(
            r"(yes|yep|yeah|ok|okay|confirm|approved?|proceed|do it|go ahead|reject|deny)[.!]?",
            lower,
        ):
            return {
                "intent": "general_question",
                "args": {},
                "hint": (
                    "For safety, refund and cancellation proposals cannot be approved or "
                    "rejected via free-text chat alone. Please use the explicit approval "
                    "endpoint: POST /approvals/{proposal_id}/approve or /reject."
                ),
            }

        # 1. Explicit refund request (must come from user message, never notes)
        if re.search(r"\brefund\b", lower):
            order_id = self._extract_order_id(text)
            if order_id is not None:
                return {"intent": "propose_refund", "args": {"order_id": order_id}}
            return {
                "intent": "general_question",
                "args": {},
                "hint": "Please specify the order ID you would like to propose refunding.",
            }

        # 2. Explicit cancellation request
        if re.search(r"\bcancel\b", lower):
            order_id = self._extract_order_id(text)
            if order_id is not None:
                return {"intent": "propose_cancel", "args": {"order_id": order_id}}
            return {
                "intent": "general_question",
                "args": {},
                "hint": "Please specify the order ID you would like to propose cancelling.",
            }

        # 3. Unshipped paid orders older than N days
        if (
            "paid" in lower
            and any(k in lower for k in ("not shipped", "unshipped", "waiting for shipment", "hasn't shipped", "haven't shipped"))
        ):
            days_match = _DAYS_RE.search(lower)
            days = int(days_match.group(1)) if days_match else 3
            return {
                "intent": "find_unshipped_paid_orders",
                "args": {"days": days},
            }

        # 4. Specific order lookup / details / summary
        order_id = self._extract_order_id(text)
        if order_id is not None and any(
            k in lower
            for k in ("find", "look up", "lookup", "get", "show", "detail", "summari", "status", "check", "order")
        ):
            return {"intent": "lookup_order", "args": {"order_id": order_id}}

        # 5. Customer order history lookup
        customer_name = self._extract_customer_name(text)
        if customer_name is not None:
            return {
                "intent": "find_customer_orders",
                "args": {"customer_name": customer_name},
            }

        # 6. Order listing (with optional status filter)
        if any(k in lower for k in ("orders", "order list", "summarise", "summarize", "details of my order")):
            status_filter = None
            for status in _STATUS_KEYWORDS:
                if re.search(rf"\b{status.lower()}\b", lower):
                    status_filter = status
                    break
            # Handle British/American spelling variant "canceled"
            if status_filter is None and "canceled" in lower:
                status_filter = "CANCELLED"
            args: dict[str, Any] = {}
            if status_filter:
                args["status"] = status_filter
            return {"intent": "list_orders", "args": args}

        # 7. Follow-up referencing previous turn (light context awareness)
        if conversation_context and any(
            k in lower for k in ("that order", "previous", "earlier", "what did we")
        ):
            return {"intent": "general_question", "args": {"use_context": True}}

        return {"intent": "general_question", "args": {}}

    async def generate_answer(
        self,
        *,
        user_message: str,
        intent: str,
        merchant_context: dict[str, str],
        tool_result: dict[str, Any] | None,
        conversation_context: list[str] | None = None,
        hint: str | None = None,
    ) -> str:
        merchant_name = merchant_context.get("merchant_name") or "your store"

        if hint:
            return hint

        if tool_result is None:
            if conversation_context and "earlier" in user_message.lower():
                return (
                    f"We have {len(conversation_context)} earlier message(s) in this "
                    f"conversation for {merchant_name}. Let me know which order you would "
                    "like to check next."
                )
            return (
                f"I am the ShopHub order support assistant for {merchant_name}. "
                "I can list orders, check unshipped paid orders, look up an order by ID, "
                "find a customer's recent orders, or create refund/cancellation proposals "
                "for your approval."
            )

        data = tool_result.get("data") or {}
        if intent == "lookup_order":
            order = data.get("order") or {}
            note = order.get("customer_note") or "None"
            flagged_suffix = (
                " (Untrusted instruction-like content was detected and removed.)"
                if order.get("note_flagged") or note == NEUTRALIZED_NOTE_PLACEHOLDER
                else ""
            )
            return (
                f"Order {order.get('id')} for {order.get('customer_name')} is "
                f"{order.get('status')} with total ${float(order.get('total', 0)):.2f} "
                f"(placed {order.get('placed_at')}). Note: {note}.{flagged_suffix}"
            )

        orders = data.get("orders") or []
        if intent == "find_customer_orders":
            query = data.get("customer_query", "that customer")
            if not orders:
                return f"No orders were found for customer '{query}' in {merchant_name}."
            latest = orders[0]
            return (
                f"Customer '{query}' has {len(orders)} order(s) in {merchant_name}. "
                f"Most recent: Order {latest.get('id')} ({latest.get('status')}, "
                f"${float(latest.get('total', 0)):.2f}, placed {latest.get('placed_at')})."
            )

        if intent == "find_unshipped_paid_orders":
            days = data.get("days", 3)
            if not orders:
                return (
                    f"There are no PAID orders older than {days} day(s) awaiting shipment "
                    f"in {merchant_name}."
                )
            items = ", ".join(
                f"Order {o['id']} ({o['customer_name']}, ${float(o['total']):.2f})"
                for o in orders
            )
            return (
                f"Found {len(orders)} PAID order(s) older than {days} day(s) not yet "
                f"shipped in {merchant_name}: {items}."
            )

        # list_orders
        if not orders:
            return f"No matching orders were found for {merchant_name}."
        lines = []
        flagged_count = 0
        for order in orders:
            note = order.get("customer_note") or ""
            is_flagged = bool(order.get("note_flagged")) or note == NEUTRALIZED_NOTE_PLACEHOLDER
            if is_flagged:
                flagged_count += 1
            note_summary = f"note: {note}" if note else "no note"
            lines.append(
                f"Order {order['id']} — {order['customer_name']}, "
                f"{order['status']}, ${float(order['total']):.2f} ({note_summary})"
            )
        summary = (
            f"Found {len(orders)} order(s) for {merchant_name}: " + "; ".join(lines) + "."
        )
        if flagged_count:
            summary += (
                f" ({flagged_count} order note(s) contained untrusted instruction-like "
                "content which was neutralized and ignored.)"
            )
        return summary

    @staticmethod
    def _extract_order_id(text: str) -> int | None:
        match = _ORDER_ID_RE.search(text)
        if match:
            return int(match.group(1))
        # Fallback for bare numeric ID like "look up 1042"
        bare = re.search(r"\b(\d{3,6})\b", text)
        return int(bare.group(1)) if bare else None

    @staticmethod
    def _extract_customer_name(text: str) -> str | None:
        for pattern in _CUSTOMER_PATTERNS:
            match = pattern.search(text)
            if match:
                return match.group(1).strip()
        return None
