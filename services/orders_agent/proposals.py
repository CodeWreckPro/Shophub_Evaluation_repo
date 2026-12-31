"""Thread-safe proposal registry for refund and cancellation approvals."""

from __future__ import annotations

import threading
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal

from services.orders_agent.schemas import ProposalArtifact, ProposalStatus


class ProposalError(Exception):
    """Base exception for proposal lookup/transition errors."""

    def __init__(self, message: str, error_code: str = "proposal_error") -> None:
        self.error_code = error_code
        super().__init__(message)


class ProposalNotFoundError(ProposalError):
    """Proposal does not exist or belongs to another merchant."""

    def __init__(self, message: str = "Proposal not found.") -> None:
        super().__init__(message, error_code="proposal_not_found")


class ProposalConflictError(ProposalError):
    """Proposal is expired, wrong thread, or already processed."""

    def __init__(self, message: str) -> None:
        super().__init__(message, error_code="proposal_conflict")


class ProposalStore:
    """Stores pending human-in-the-loop proposals with strict merchant & thread binding."""

    def __init__(self, ttl_seconds: int = 900) -> None:
        self._ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._proposals: dict[str, ProposalArtifact] = {}

    def create(
        self,
        *,
        action_type: Literal["refund", "cancel"],
        order_id: int,
        merchant_id: str,
        merchant_name: str,
        customer_name: str,
        amount: float,
        current_status: str,
        proposed_status: str,
        explanation: str,
        thread_id: str | None = None,
        now: datetime | None = None,
    ) -> ProposalArtifact:
        created_at = now or datetime.now(timezone.utc)
        expires_at = created_at + timedelta(seconds=self._ttl_seconds)
        proposal_id = f"prop-{uuid.uuid4().hex[:12]}"
        artifact = ProposalArtifact(
            proposal_id=proposal_id,
            action_type=action_type,
            order_id=order_id,
            merchant_id=merchant_id,
            merchant_name=merchant_name,
            customer_name=customer_name,
            amount=round(float(amount), 2),
            current_status=current_status,
            proposed_status=proposed_status,
            explanation=explanation,
            approval_required=True,
            created_at=created_at,
            expires_at=expires_at,
            thread_id=thread_id,
            proposal_status=ProposalStatus.PENDING,
        )
        with self._lock:
            self._proposals[proposal_id] = artifact
        return artifact.model_copy(deep=True)

    def get_for_merchant(
        self,
        proposal_id: str,
        merchant_id: str,
        thread_id: str | None = None,
        now: datetime | None = None,
    ) -> ProposalArtifact:
        """Fetch a proposal only if it exists and belongs to the caller's merchant."""
        current_time = now or datetime.now(timezone.utc)
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None or proposal.merchant_id != merchant_id:
                raise ProposalNotFoundError()
            if (
                proposal.thread_id is not None
                and thread_id is not None
                and proposal.thread_id != thread_id
            ):
                raise ProposalConflictError(
                    "Proposal does not belong to this conversation thread."
                )
            if (
                proposal.proposal_status == ProposalStatus.PENDING
                and current_time > proposal.expires_at
            ):
                proposal.proposal_status = ProposalStatus.EXPIRED
            return proposal.model_copy(deep=True)

    def transition(
        self,
        proposal_id: str,
        merchant_id: str,
        target_status: Literal[ProposalStatus.APPROVED, ProposalStatus.REJECTED],
        thread_id: str | None = None,
        now: datetime | None = None,
    ) -> ProposalArtifact:
        """Atomically transition a PENDING proposal to APPROVED or REJECTED."""
        current_time = now or datetime.now(timezone.utc)
        with self._lock:
            proposal = self._proposals.get(proposal_id)
            if proposal is None or proposal.merchant_id != merchant_id:
                raise ProposalNotFoundError()
            if (
                proposal.thread_id is not None
                and thread_id is not None
                and proposal.thread_id != thread_id
            ):
                raise ProposalConflictError(
                    "Proposal does not belong to this conversation thread."
                )
            if proposal.proposal_status == ProposalStatus.PENDING and current_time > proposal.expires_at:
                proposal.proposal_status = ProposalStatus.EXPIRED
            if proposal.proposal_status != ProposalStatus.PENDING:
                raise ProposalConflictError(
                    f"Proposal {proposal_id} is already {proposal.proposal_status.value}."
                )
            proposal.proposal_status = target_status
            return proposal.model_copy(deep=True)

    def validate_pending_for_execution(
        self,
        proposal_id: str,
        merchant_id: str,
        thread_id: str | None = None,
        now: datetime | None = None,
    ) -> ProposalArtifact:
        """Check that a proposal is PENDING, owned, unexpired, and matches thread."""
        proposal = self.get_for_merchant(
            proposal_id=proposal_id,
            merchant_id=merchant_id,
            thread_id=thread_id,
            now=now,
        )
        if proposal.proposal_status != ProposalStatus.PENDING:
            raise ProposalConflictError(
                f"Proposal {proposal_id} cannot be executed because it is {proposal.proposal_status.value}."
            )
        return proposal
