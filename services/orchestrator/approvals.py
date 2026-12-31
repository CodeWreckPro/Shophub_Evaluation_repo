"""Durable approval registry backed by PostgreSQL (with in-memory unit-test default).

SQLite persistence has been replaced with `PostgresPersistence` for production
and Docker Compose durability. All transitions enforce merchant ownership,
conversation thread binding, TTL expiry, and atomic single-use execution.
"""

from __future__ import annotations

import asyncio
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

ApprovalState = Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED"]


class ApprovalPersistenceBackend(Protocol):
    """Protocol implemented by PostgresPersistence."""

    async def claim_or_verify_thread(
        self, thread_id: str, merchant_id: str
    ) -> str | None: ...

    async def save_approval(
        self,
        *,
        proposal_id: str,
        merchant_id: str,
        thread_id: str,
        action_type: str,
        order_id: int,
        status: str,
        expires_at: datetime,
        payload: dict[str, Any],
    ) -> None: ...

    async def load_approval(self, proposal_id: str) -> dict[str, Any] | None: ...

    async def atomic_resolve_approval(
        self,
        *,
        proposal_id: str,
        merchant_id: str,
        target_status: str,
        resolved_at: datetime,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None: ...


class ApprovalRegistryError(Exception):
    """Base error for approval registry operations."""

    def __init__(self, message: str, error_code: str = "approval_error") -> None:
        self.error_code = error_code
        super().__init__(message)


class ApprovalNotFoundError(ApprovalRegistryError):
    """Raised when a proposal does not exist or belongs to another merchant."""

    def __init__(self, message: str = "Proposal not found.") -> None:
        super().__init__(message, error_code="proposal_not_found")


class ApprovalConflictError(ApprovalRegistryError):
    """Raised when a proposal is expired, already processed, or wrong thread."""

    def __init__(self, message: str, error_code: str = "proposal_conflict") -> None:
        super().__init__(message, error_code=error_code)


class ApprovalRecord(BaseModel):
    """Persisted record binding a proposal strictly to its merchant, thread, and order."""

    proposal_id: str
    thread_id: str
    merchant_id: str
    merchant_name: str
    action_type: Literal["refund", "cancel"]
    order_id: int
    customer_name: str
    amount: float
    current_status: str
    proposed_status: str
    status: ApprovalState = "PENDING"
    created_at: datetime
    expires_at: datetime
    resolved_at: datetime | None = None
    resolution_message: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def _parse_dt(value: Any, fallback: datetime) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if isinstance(value, str) and value.strip():
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return fallback


class ApprovalRegistry:
    """PostgreSQL-backed approval registry with per-proposal execution locking."""

    def __init__(
        self,
        *,
        ttl_seconds: int = 900,
        backend: ApprovalPersistenceBackend | None = None,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._backend = backend
        self._lock = threading.Lock()
        self._exec_locks: dict[str, asyncio.Lock] = {}
        self._records: dict[str, ApprovalRecord] = {}
        self._thread_owners: dict[str, str] = {}

    def attach_backend(self, backend: ApprovalPersistenceBackend) -> None:
        """Attach a PostgreSQL persistence backend during FastAPI lifespan startup."""
        self._backend = backend

    def get_execution_lock(self, proposal_id: str) -> asyncio.Lock:
        """Return an asyncio lock serializing concurrent approve/reject calls."""
        with self._lock:
            lock = self._exec_locks.get(proposal_id)
            if lock is None:
                lock = asyncio.Lock()
                self._exec_locks[proposal_id] = lock
            return lock

    async def aclaim_or_verify_thread(
        self, thread_id: str, merchant_id: str
    ) -> str | None:
        """Claim thread ownership or return conflicting merchant_id."""
        if self._backend is not None:
            return await self._backend.claim_or_verify_thread(thread_id, merchant_id)
        with self._lock:
            existing = self._thread_owners.get(thread_id)
            if existing is None:
                self._thread_owners[thread_id] = merchant_id
                return None
            return existing if existing != merchant_id else None

    async def aregister_proposal(
        self,
        *,
        proposal: dict[str, Any],
        thread_id: str,
        merchant_id: str,
        merchant_name: str,
        now: datetime | None = None,
    ) -> ApprovalRecord:
        """Persist a newly created pending proposal returned over A2A."""
        current_time = now or datetime.now(timezone.utc)
        created_at = _parse_dt(proposal.get("created_at"), current_time)
        default_expiry = created_at + timedelta(seconds=self._ttl_seconds)
        expires_at = _parse_dt(proposal.get("expires_at"), default_expiry)
        record = ApprovalRecord(
            proposal_id=str(proposal["proposal_id"]),
            thread_id=thread_id,
            merchant_id=merchant_id,
            merchant_name=str(proposal.get("merchant_name") or merchant_name),
            action_type=proposal["action_type"],
            order_id=int(proposal["order_id"]),
            customer_name=str(proposal.get("customer_name") or ""),
            amount=round(float(proposal.get("amount") or 0.0), 2),
            current_status=str(proposal.get("current_status") or ""),
            proposed_status=str(proposal.get("proposed_status") or ""),
            status="PENDING",
            created_at=created_at,
            expires_at=expires_at,
            extra={
                "explanation": str(proposal.get("explanation") or ""),
                "approval_required": True,
            },
        )
        if self._backend is not None:
            await self._backend.save_approval(
                proposal_id=record.proposal_id,
                merchant_id=record.merchant_id,
                thread_id=record.thread_id,
                action_type=record.action_type,
                order_id=record.order_id,
                status=record.status,
                expires_at=record.expires_at,
                payload=record.model_dump(mode="json"),
            )
        else:
            with self._lock:
                self._records[record.proposal_id] = record
        return record.model_copy(deep=True)

    async def _aload(self, proposal_id: str) -> ApprovalRecord | None:
        if self._backend is not None:
            raw = await self._backend.load_approval(proposal_id)
            return ApprovalRecord.model_validate(raw) if raw is not None else None
        with self._lock:
            rec = self._records.get(proposal_id)
            return rec.model_copy(deep=True) if rec is not None else None

    async def _asave(self, record: ApprovalRecord) -> None:
        if self._backend is not None:
            await self._backend.save_approval(
                proposal_id=record.proposal_id,
                merchant_id=record.merchant_id,
                thread_id=record.thread_id,
                action_type=record.action_type,
                order_id=record.order_id,
                status=record.status,
                expires_at=record.expires_at,
                payload=record.model_dump(mode="json"),
            )
            return
        with self._lock:
            self._records[record.proposal_id] = record

    async def aget_for_merchant(
        self,
        *,
        proposal_id: str,
        merchant_id: str,
        now: datetime | None = None,
    ) -> ApprovalRecord:
        """Return a proposal only if it exists and belongs to the caller's merchant."""
        current_time = now or datetime.now(timezone.utc)
        record = await self._aload(proposal_id)
        if record is None or record.merchant_id != merchant_id:
            raise ApprovalNotFoundError()
        if record.status == "PENDING" and current_time > record.expires_at:
            record.status = "EXPIRED"
            record.resolved_at = current_time
            if self._backend is not None:
                await self._backend.atomic_resolve_approval(
                    proposal_id=record.proposal_id,
                    merchant_id=merchant_id,
                    target_status="EXPIRED",
                    resolved_at=current_time,
                    payload=record.model_dump(mode="json"),
                )
            else:
                await self._asave(record)
        return record.model_copy(deep=True)

    async def avalidate_pending(
        self,
        *,
        proposal_id: str,
        merchant_id: str,
        thread_id: str | None = None,
        now: datetime | None = None,
    ) -> ApprovalRecord:
        """Verify ownership, thread match, expiry, and PENDING status."""
        record = await self.aget_for_merchant(
            proposal_id=proposal_id,
            merchant_id=merchant_id,
            now=now,
        )
        if thread_id is not None and thread_id != record.thread_id:
            raise ApprovalConflictError(
                "Proposal does not belong to this conversation thread.",
                error_code="thread_mismatch",
            )
        if record.status == "EXPIRED":
            raise ApprovalConflictError(
                f"Proposal {proposal_id} has expired and cannot be processed.",
                error_code="proposal_expired",
            )
        if record.status != "PENDING":
            raise ApprovalConflictError(
                f"Proposal {proposal_id} has already been {record.status}.",
                error_code="proposal_already_processed",
            )
        return record

    async def amark_resolved(
        self,
        *,
        proposal_id: str,
        merchant_id: str,
        target_status: Literal["APPROVED", "REJECTED", "EXPIRED"],
        resolution_message: str,
        now: datetime | None = None,
    ) -> ApprovalRecord:
        """Atomically record the final resolution of a proposal."""
        current_time = now or datetime.now(timezone.utc)
        record = await self._aload(proposal_id)
        if record is None or record.merchant_id != merchant_id:
            raise ApprovalNotFoundError()
        if record.status != "PENDING":
            raise ApprovalConflictError(
                f"Proposal {proposal_id} has already been {record.status}.",
                error_code="proposal_already_processed",
            )
        record.status = target_status
        record.resolved_at = current_time
        record.resolution_message = resolution_message
        if self._backend is not None:
            updated = await self._backend.atomic_resolve_approval(
                proposal_id=record.proposal_id,
                merchant_id=merchant_id,
                target_status=target_status,
                resolved_at=current_time,
                payload=record.model_dump(mode="json"),
            )
            if updated is None:
                raise ApprovalConflictError(
                    f"Proposal {proposal_id} has already been processed.",
                    error_code="proposal_already_processed",
                )
            return ApprovalRecord.model_validate(updated)
        await self._asave(record)
        return record.model_copy(deep=True)
