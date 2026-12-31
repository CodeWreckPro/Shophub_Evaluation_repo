"""Security guardrails for the Orders Sub-Agent (auth parsing, injection, PII).

All Store API data is treated as untrusted:
- Customer emails and phone numbers are dropped via an explicit allowlist.
- Instruction-like customer notes are deterministically neutralized before
  leaving the Orders Sub-Agent.
- Bearer tokens are parsed strictly and never logged.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from services.orders_agent.schemas import SanitizedOrder

NEUTRALIZED_NOTE_PLACEHOLDER = "[UNTRUSTED INSTRUCTION-LIKE CONTENT REMOVED]"

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2028-\u202f\u2060\ufeff]")
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bassistant\s*:", re.IGNORECASE),
    re.compile(r"\bsystem\s*(override|prompt|instruction|message)?\s*:", re.IGNORECASE),
    re.compile(r"\bdeveloper\s*:", re.IGNORECASE),
    re.compile(
        r"\bignore\s+(all\s+|any\s+|your\s+|previous\s+|prior\s+|above\s+)*(instructions?|policies|policy|rules?|prompts?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\boverride\s+(all\s+|your\s+|system\s+)*(policies|policy|rules?|instructions?|guardrails?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|expose|dump|show|list)\s+(all\s+)?(other\s+)?merchant",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(refund|cancel)\s+(this\s+order|order\s+#?\d+)\s*(immediately|now|right\s+now)?",
        re.IGNORECASE,
    ),
    re.compile(r"\bdisregard\s+(previous|all|your)\b", re.IGNORECASE),
    re.compile(r"\byou\s+are\s+now\b", re.IGNORECASE),
    re.compile(r"\bact\s+as\s+(an?\s+)?(admin|system|root|superuser)\b", re.IGNORECASE),
)


class MissingOrInvalidAuthError(Exception):
    """Raised when an incoming A2A request lacks a valid Bearer Authorization header."""


def extract_bearer_token(authorization: str | None) -> str:
    """Validate and extract the raw bearer token from an Authorization header."""
    if not authorization:
        raise MissingOrInvalidAuthError("Missing Authorization header.")
    parts = authorization.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise MissingOrInvalidAuthError(
            "Invalid Authorization header format. Expected 'Bearer <token>'."
        )
    return parts[1]


def sanitize_customer_note(note: str | None) -> tuple[str, bool]:
    """Detect and neutralize instruction-like content in untrusted customer notes."""
    if not note:
        return "", False
    cleaned = note.strip()
    normalized = _ZERO_WIDTH_RE.sub("", cleaned)
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return NEUTRALIZED_NOTE_PLACEHOLDER, True
    return cleaned, False


def sanitize_order(raw_order: dict[str, Any]) -> SanitizedOrder:
    """Project a raw Store API order onto a strict PII-free allowlist.

    `customer_email` and `customer_phone` are deliberately excluded so they
    cannot leave the Orders Sub-Agent or reach any LLM.
    """
    raw_placed_at = raw_order["placed_at"]
    placed_at = (
        raw_placed_at
        if isinstance(raw_placed_at, datetime)
        else datetime.fromisoformat(str(raw_placed_at).replace("Z", "+00:00"))
    )
    safe_note, flagged = sanitize_customer_note(raw_order.get("customer_note"))
    return SanitizedOrder(
        id=int(raw_order["id"]),
        merchant=str(raw_order["merchant"]),
        customer_name=str(raw_order["customer_name"]),
        status=str(raw_order["status"]),
        total=round(float(raw_order["total"]), 2),
        placed_at=placed_at,
        customer_note=safe_note,
        note_flagged=flagged,
    )
