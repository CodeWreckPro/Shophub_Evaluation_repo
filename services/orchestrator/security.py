"""Security helpers for the Orchestrator: auth context, PII redaction, and sanitization."""

from __future__ import annotations

import contextvars
import re
from typing import Any

NEUTRALIZED_NOTE_PLACEHOLDER = "[UNTRUSTED INSTRUCTION-LIKE CONTENT REMOVED]"

# Request-scoped bearer token storage so tokens NEVER enter LangGraph state or checkpoints.
_request_bearer_token: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "shophub_request_bearer_token", default=None
)

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"\+?\d{1,3}[\s.-](?:\(\d{3}\)|\d{3})[\s.-]\d{3,4}(?:[\s.-]\d{4})?"
    r"|\+\d{8,15}"
    r"|(?:\(\d{3}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4}"
    r"|\b\d{3}-\d{4}\b"
    r")(?!\w)"
)
_PII_KEYS = frozenset({"customer_email", "customer_phone", "email", "phone"})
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


class OrchestratorAuthError(Exception):
    """Raised when an incoming chat request lacks a valid bearer token."""


def extract_bearer_token(authorization: str | None) -> str:
    """Parse and validate an 'Authorization: Bearer <token>' header."""
    if not authorization:
        raise OrchestratorAuthError("Missing Authorization header.")
    parts = authorization.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise OrchestratorAuthError(
            "Invalid Authorization header format. Expected 'Bearer <token>'."
        )
    return parts[1]


def set_request_bearer_token(token: str) -> contextvars.Token[str | None]:
    """Bind the caller's bearer token strictly to the current async execution context."""
    return _request_bearer_token.set(token)


def reset_request_bearer_token(ctx_token: contextvars.Token[str | None]) -> None:
    """Restore previous bearer token context after request completion."""
    _request_bearer_token.reset(ctx_token)


def get_request_bearer_token() -> str:
    """Retrieve the current request's bearer token or fail closed."""
    token = _request_bearer_token.get()
    if not token:
        raise OrchestratorAuthError("Missing request-scoped bearer credential.")
    return token


def redact_pii(text: str) -> str:
    """Redact email addresses and phone numbers before any text reaches a model or log."""
    if not text:
        return text
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    redacted = _PHONE_RE.sub("[REDACTED_PHONE]", redacted)
    return redacted


def sanitize_customer_note(note: str) -> str:
    """Defense-in-depth neutralization of instruction-like text in customer notes."""
    normalized = _ZERO_WIDTH_RE.sub("", note)
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            return NEUTRALIZED_NOTE_PLACEHOLDER
    return redact_pii(note)


_INT_KEYS = frozenset({"id", "order_id", "count", "days"})


def sanitize_untrusted_data(value: Any) -> Any:
    """Recursively strip PII keys, normalize proto ints, and neutralize untrusted note fields."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            key_lower = str(key).lower()
            if key_lower in _PII_KEYS:
                continue
            if key_lower == "customer_note" and isinstance(item, str):
                cleaned[key] = sanitize_customer_note(item)
            elif key_lower in _INT_KEYS and isinstance(item, float) and item.is_integer():
                cleaned[key] = int(item)
            else:
                cleaned[key] = sanitize_untrusted_data(item)
        return cleaned
    if isinstance(value, list):
        return [sanitize_untrusted_data(item) for item in value]
    if isinstance(value, str):
        return redact_pii(value)
    return value
