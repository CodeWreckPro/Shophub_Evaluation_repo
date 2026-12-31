"""Demonstrates PostgreSQL conversation persistence & pending approval recovery across restarts.

Usage (requires PostgreSQL, Store API :8001, Orders Agent :8002):
    python -m scripts.persistence_demo
"""

from __future__ import annotations

import asyncio

from services.orchestrator.approvals import ApprovalRegistry
from services.orchestrator.main import create_app
from services.orchestrator.persistence import PostgresPersistence
from shared.config import get_settings
import httpx


async def main() -> None:
    settings = get_settings()
    token = settings.STORE_TOKEN_MERCHANT_A
    headers = {"Authorization": f"Bearer {token}"}
    thread_id = "demo-restart-thread"

    print("1) Starting Orchestrator instance #1 with PostgreSQL...")
    pg1 = PostgresPersistence(settings.DATABASE_URL)
    await pg1.open()
    reg1 = ApprovalRegistry(ttl_seconds=settings.PROPOSAL_TTL_SECONDS, backend=pg1)
    app1 = create_app(checkpointer=pg1.checkpointer, approval_registry=reg1)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app1), base_url="http://orch.local"
    ) as client:
        r1 = await client.post(
            "/chat",
            json={"thread_id": thread_id, "message": "Show me my paid orders."},
            headers=headers,
        )
        print("   Turn 1:", r1.json()["response"])

        r2 = await client.post(
            "/chat",
            json={"thread_id": thread_id, "message": "Refund order 1042."},
            headers=headers,
        )
        proposal_id = r2.json()["proposal"]["proposal_id"]
        print(f"   Created pending proposal: {proposal_id}")

    print("2) Shutting down Orchestrator instance #1...")
    await pg1.close()

    print("3) Starting brand-new Orchestrator instance #2 against same PostgreSQL...")
    pg2 = PostgresPersistence(settings.DATABASE_URL)
    await pg2.open()
    reg2 = ApprovalRegistry(ttl_seconds=settings.PROPOSAL_TTL_SECONDS, backend=pg2)
    app2 = create_app(checkpointer=pg2.checkpointer, approval_registry=reg2)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app2), base_url="http://orch.local"
    ) as client:
        r3 = await client.post(
            "/chat",
            json={"thread_id": thread_id, "message": "What did we talk about earlier?"},
            headers=headers,
        )
        print("   Resumed context:", r3.json()["response"])

        pending = await client.get(f"/approvals/{proposal_id}", headers=headers)
        print("   Recovered pending proposal status:", pending.json()["status"])

        approved = await client.post(
            f"/approvals/{proposal_id}/approve", headers=headers
        )
        print("   Approved after restart:", approved.json()["status"])

    await pg2.close()


if __name__ == "__main__":
    asyncio.run(main())
