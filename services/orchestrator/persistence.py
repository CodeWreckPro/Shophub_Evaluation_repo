"""PostgreSQL persistence for LangGraph checkpoints, pending approvals, and thread ownership.

Uses the official `langgraph-checkpoint-postgres` AsyncPostgresSaver backed by a
`psycopg_pool.AsyncConnectionPool`. All SQL statements are strictly parameterized.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from typing import Any

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger("shophub.orchestrator.persistence")

SCHEMA_MIGRATIONS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS pending_approvals (
        proposal_id TEXT PRIMARY KEY,
        merchant_id TEXT NOT NULL,
        thread_id TEXT NOT NULL,
        action_type TEXT NOT NULL,
        order_id INTEGER NOT NULL,
        status TEXT NOT NULL,
        expires_at TIMESTAMPTZ NOT NULL,
        payload_json JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        resolved_at TIMESTAMPTZ
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_pending_approvals_merchant_status
        ON pending_approvals (merchant_id, status)
    """,
    """
    CREATE TABLE IF NOT EXISTS thread_owners (
        thread_id TEXT PRIMARY KEY,
        merchant_id TEXT NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
    )
    """,
)


class PostgresPersistence:
    """Manages PostgreSQL connection pool, AsyncPostgresSaver, and approval tables."""

    def __init__(
        self,
        database_url: str,
        *,
        min_size: int = 1,
        max_size: int = 10,
        run_migrations: bool = True,
    ) -> None:
        self._database_url = database_url
        self._min_size = min_size
        self._max_size = max_size
        self._run_migrations = run_migrations
        self._pool: AsyncConnectionPool | None = None
        self._checkpointer: AsyncPostgresSaver | None = None

    @property
    def checkpointer(self) -> AsyncPostgresSaver:
        if self._checkpointer is None:
            raise RuntimeError("PostgresPersistence has not been opened.")
        return self._checkpointer

    async def open(self) -> None:
        """Open connection pool and optionally run idempotent LangGraph + app migrations."""
        if self._pool is not None:
            return
        pool = AsyncConnectionPool(
            conninfo=self._database_url,
            min_size=self._min_size,
            max_size=self._max_size,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        )
        await pool.open()
        checkpointer = AsyncPostgresSaver(pool)
        if self._run_migrations:
            await checkpointer.setup()
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    for statement in SCHEMA_MIGRATIONS:
                        await cur.execute(statement)
            logger.info("PostgreSQL persistence initialized (migrations applied)")
        else:
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    await cur.execute("SELECT 1")
            logger.info(
                "PostgreSQL persistence initialized (startup migrations skipped; RUN_DB_MIGRATIONS=false)"
            )

        self._pool = pool
        self._checkpointer = checkpointer

    async def close(self) -> None:
        """Cleanly close the PostgreSQL connection pool."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None
            self._checkpointer = None
            logger.info("PostgreSQL persistence closed")

    def _require_pool(self) -> AsyncConnectionPool:
        if self._pool is None:
            raise RuntimeError("PostgresPersistence has not been opened.")
        return self._pool

    async def claim_or_verify_thread(
        self, thread_id: str, merchant_id: str
    ) -> str | None:
        """Atomically claim a thread or return the conflicting owning merchant_id."""
        pool = self._require_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO thread_owners (thread_id, merchant_id)
                    VALUES (%s, %s)
                    ON CONFLICT (thread_id) DO NOTHING
                    """,
                    (thread_id, merchant_id),
                )
                await cur.execute(
                    "SELECT merchant_id FROM thread_owners WHERE thread_id = %s",
                    (thread_id,),
                )
                row = await cur.fetchone()
        if row is None:
            return None
        owner = str(row[0])
        return owner if owner != merchant_id else None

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
    ) -> None:
        """Insert or update a durable approval record using parameterized SQL."""
        pool = self._require_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    INSERT INTO pending_approvals (
                        proposal_id, merchant_id, thread_id, action_type,
                        order_id, status, expires_at, payload_json
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb)
                    ON CONFLICT (proposal_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        payload_json = EXCLUDED.payload_json
                    """,
                    (
                        proposal_id,
                        merchant_id,
                        thread_id,
                        action_type,
                        order_id,
                        status,
                        expires_at,
                        json.dumps(payload),
                    ),
                )

    async def load_approval(self, proposal_id: str) -> dict[str, Any] | None:
        """Load a persisted approval payload by proposal_id."""
        pool = self._require_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    "SELECT payload_json FROM pending_approvals WHERE proposal_id = %s",
                    (proposal_id,),
                )
                row = await cur.fetchone()
        if row is None:
            return None
        raw = row[0]
        return raw if isinstance(raw, dict) else json.loads(raw)

    async def atomic_resolve_approval(
        self,
        *,
        proposal_id: str,
        merchant_id: str,
        target_status: str,
        resolved_at: datetime,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Atomically transition a PENDING proposal in PostgreSQL."""
        pool = self._require_pool()
        async with pool.connection() as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    UPDATE pending_approvals
                    SET status = %s,
                        resolved_at = %s,
                        payload_json = %s::jsonb
                    WHERE proposal_id = %s
                      AND merchant_id = %s
                      AND status = 'PENDING'
                    RETURNING payload_json
                    """,
                    (
                        target_status,
                        resolved_at,
                        json.dumps(payload),
                        proposal_id,
                        merchant_id,
                    ),
                )
                row = await cur.fetchone()
        if row is None:
            return None
        raw = row[0]
        return raw if isinstance(raw, dict) else json.loads(raw)
