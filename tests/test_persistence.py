"""Phase 6 PostgreSQL persistence, schema migration, and restart-recovery tests (R7)."""

from __future__ import annotations

import ast
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from services.orchestrator.a2a_client import OrdersA2AClient
from services.orchestrator.approvals import ApprovalConflictError, ApprovalRegistry
from services.orchestrator.discovery import OrdersAgentDiscovery
from services.orchestrator.main import create_app as create_orchestrator_app
from services.orchestrator.persistence import SCHEMA_MIGRATIONS, PostgresPersistence
from services.orders_agent.main import create_app as create_orders_app
from services.orders_agent.proposals import ProposalStore
from services.orders_agent.store_client import StoreAPIClient
from services.store_api.main import create_app as create_store_app
from services.store_api.store import OrderStore
from tests.conftest import TOKEN_MERCHANT_A, TOKEN_MERCHANT_B, auth_headers

STORE_URL = "http://store-api.test"
ORDERS_URL = "http://orders-agent.test"
ORDERS_CARD_URL = f"{ORDERS_URL}/.well-known/agent-card.json"
ORCH_URL = "http://orchestrator.test"


class InMemoryPostgresBackend:
    """Test double matching PostgresPersistence's exact atomic contract."""

    def __init__(self) -> None:
        self.thread_owners: dict[str, str] = {}
        self.approvals: dict[str, dict[str, Any]] = {}

    async def claim_or_verify_thread(
        self, thread_id: str, merchant_id: str
    ) -> str | None:
        existing = self.thread_owners.get(thread_id)
        if existing is None:
            self.thread_owners[thread_id] = merchant_id
            return None
        return existing if existing != merchant_id else None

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
        del merchant_id, thread_id, action_type, order_id, status, expires_at
        self.approvals[proposal_id] = dict(payload)

    async def load_approval(self, proposal_id: str) -> dict[str, Any] | None:
        rec = self.approvals.get(proposal_id)
        return dict(rec) if rec is not None else None

    async def atomic_resolve_approval(
        self,
        *,
        proposal_id: str,
        merchant_id: str,
        target_status: str,
        resolved_at: datetime,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None:
        del resolved_at
        existing = self.approvals.get(proposal_id)
        if (
            existing is None
            or existing.get("merchant_id") != merchant_id
            or existing.get("status") != "PENDING"
        ):
            return None
        updated = dict(payload)
        updated["status"] = target_status
        self.approvals[proposal_id] = updated
        return dict(updated)


class TestPostgresDesignAndContract:
    """Verify SQLite is removed and PostgreSQL schema/SQL contracts are sound."""

    def test_no_sqlite_imports_in_orchestrator(self) -> None:
        orch_dir = Path(__file__).resolve().parent.parent / "services" / "orchestrator"
        for py_file in sorted(orch_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(a.name != "sqlite3" for a in node.names), py_file.name
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("sqlite3"), py_file.name

    def test_postgres_schema_migrations_create_required_tables(self) -> None:
        joined = "\n".join(SCHEMA_MIGRATIONS)
        assert "CREATE TABLE IF NOT EXISTS pending_approvals" in joined
        assert "CREATE TABLE IF NOT EXISTS thread_owners" in joined
        assert "TIMESTAMPTZ" in joined
        assert "JSONB" in joined

    def test_postgres_persistence_requires_open_before_use(self) -> None:
        pg = PostgresPersistence("postgresql://shophub:dev@localhost:5432/shophub")
        with pytest.raises(RuntimeError, match="not been opened"):
            _ = pg.checkpointer

    @pytest.mark.anyio
    async def test_postgres_persistence_skips_ddl_when_run_migrations_false(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        executed_sql: list[str] = []
        setup_called = False

        class _FakeCursor:
            async def __aenter__(self) -> "_FakeCursor":
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            async def execute(self, query: str, params: Any = None) -> None:
                del params
                executed_sql.append(query)

        class _FakeConn:
            async def __aenter__(self) -> "_FakeConn":
                return self

            async def __aexit__(self, *args: Any) -> None:
                return None

            def cursor(self) -> _FakeCursor:
                return _FakeCursor()

        class _FakePool:
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                del args, kwargs

            async def open(self) -> None:
                return None

            async def close(self) -> None:
                return None

            def connection(self) -> _FakeConn:
                return _FakeConn()

        class _FakeSaver:
            def __init__(self, pool: Any) -> None:
                del pool

            async def setup(self) -> None:
                nonlocal setup_called
                setup_called = True

        monkeypatch.setattr(
            "services.orchestrator.persistence.AsyncConnectionPool", _FakePool
        )
        monkeypatch.setattr(
            "services.orchestrator.persistence.AsyncPostgresSaver", _FakeSaver
        )

        pg = PostgresPersistence(
            "postgresql://ai_studio_app_user@localhost/shophub",
            run_migrations=False,
        )
        await pg.open()
        await pg.close()
        assert setup_called is False
        assert executed_sql == ["SELECT 1"]

    @pytest.mark.anyio
    async def test_atomic_resolve_blocks_double_resolution(self) -> None:
        backend = InMemoryPostgresBackend()
        registry = ApprovalRegistry(ttl_seconds=900, backend=backend)
        await registry.aregister_proposal(
            proposal={
                "proposal_id": "prop-atomic-1",
                "action_type": "refund",
                "order_id": 1042,
                "customer_name": "Maria Santos",
                "amount": 249.99,
                "current_status": "PAID",
                "proposed_status": "REFUNDED",
            },
            thread_id="t-atomic",
            merchant_id="merchant-a",
            merchant_name="Electronics Store",
        )
        first = await registry.amark_resolved(
            proposal_id="prop-atomic-1",
            merchant_id="merchant-a",
            target_status="APPROVED",
            resolution_message="Approved once.",
        )
        assert first.status == "APPROVED"

        with pytest.raises(ApprovalConflictError):
            await registry.amark_resolved(
                proposal_id="prop-atomic-1",
                merchant_id="merchant-a",
                target_status="APPROVED",
                resolution_message="Duplicate.",
            )

    @pytest.mark.anyio
    async def test_conversation_and_approval_survive_orchestrator_restart(self) -> None:
        store = OrderStore()
        store_app = create_store_app(store=store)
        store_http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
        )
        orders_app = create_orders_app(
            store_client=StoreAPIClient(base_url=STORE_URL, http_client=store_http),
            proposal_store=ProposalStore(ttl_seconds=900),
            public_base_url=ORDERS_URL,
        )
        a2a_http = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=orders_app), base_url=ORDERS_URL
        )
        discovery = OrdersAgentDiscovery(
            agent_card_url=ORDERS_CARD_URL, http_client=a2a_http
        )
        a2a_client = OrdersA2AClient(discovery=discovery, http_client=a2a_http)

        shared_checkpointer = MemorySaver()
        shared_backend = InMemoryPostgresBackend()
        headers = auth_headers(TOKEN_MERCHANT_A)

        # Instance #1
        app1 = create_orchestrator_app(
            discovery=discovery,
            a2a_client=a2a_client,
            checkpointer=shared_checkpointer,
            approval_registry=ApprovalRegistry(backend=shared_backend),
            store_api_url=STORE_URL,
            store_http_client=httpx.AsyncClient(
                transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
            ),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app1), base_url=ORCH_URL
        ) as c1:
            t1 = await c1.post(
                "/chat",
                json={"thread_id": "pg-restart-1", "message": "Show me my paid orders."},
                headers=headers,
            )
            assert t1.status_code == 200
            t2 = await c1.post(
                "/chat",
                json={"thread_id": "pg-restart-1", "message": "Refund order 1042."},
                headers=headers,
            )
            assert t2.status_code == 200
            proposal_id = t2.json()["proposal"]["proposal_id"]

        # Instance #2 (fresh FastAPI app & registry over same persistent backends)
        app2 = create_orchestrator_app(
            discovery=discovery,
            a2a_client=a2a_client,
            checkpointer=shared_checkpointer,
            approval_registry=ApprovalRegistry(backend=shared_backend),
            store_api_url=STORE_URL,
            store_http_client=httpx.AsyncClient(
                transport=httpx.ASGITransport(app=store_app), base_url=STORE_URL
            ),
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app2), base_url=ORCH_URL
        ) as c2:
            # Cross-merchant thread access still blocked after restart
            intruder = await c2.post(
                "/chat",
                json={"thread_id": "pg-restart-1", "message": "Show paid orders."},
                headers=auth_headers(TOKEN_MERCHANT_B),
            )
            assert intruder.status_code == 403

            # Pending proposal survived restart and executes refund once
            pending = await c2.get(f"/approvals/{proposal_id}", headers=headers)
            assert pending.status_code == 200
            assert pending.json()["status"] == "PENDING"

            approved = await c2.post(
                f"/approvals/{proposal_id}/approve", headers=headers
            )
            assert approved.status_code == 200
            assert approved.json()["order"]["status"] == "REFUNDED"

            # Conversation history survived restart
            cont = await c2.post(
                "/chat",
                json={
                    "thread_id": "pg-restart-1",
                    "message": "What did we talk about earlier?",
                },
                headers=headers,
            )
            assert cont.status_code == 200
            assert "earlier message" in cont.json()["response"].lower()


@pytest.mark.skipif(
    os.getenv("SHOPHUB_RUN_LIVE_PG_TESTS") != "1",
    reason="Set SHOPHUB_RUN_LIVE_PG_TESTS=1 with a running PostgreSQL instance to execute live DB test.",
)
@pytest.mark.anyio
async def test_live_postgres_persistence_roundtrip() -> None:
    from shared.config import get_settings

    settings = get_settings()
    pg = PostgresPersistence(settings.DATABASE_URL)
    await pg.open()
    try:
        conflict = await pg.claim_or_verify_thread("live-pg-thread", "merchant-a")
        assert conflict is None
        conflict_other = await pg.claim_or_verify_thread("live-pg-thread", "merchant-b")
        assert conflict_other == "merchant-a"
    finally:
        await pg.close()
