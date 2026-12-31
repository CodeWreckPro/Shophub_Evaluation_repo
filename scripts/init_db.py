"""One-time PostgreSQL schema initialization script for ShopHub Orchestrator.

Run with an admin/schema-owner DATABASE_URL when deploying against managed
PostgreSQL instances (such as Cloud SQL) where the runtime app connects as a
least-privilege data-only role and sets `RUN_DB_MIGRATIONS=false`.

Usage:
    DATABASE_URL=postgresql://admin:...@host/shophub python -m scripts.init_db
    DATABASE_URL=postgresql://admin:...@host/shophub python -m scripts.init_db --grant-role ai_studio_app_user
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from services.orchestrator.persistence import PostgresPersistence
from shared.config import get_settings

REQUIRED_TABLES: tuple[str, ...] = (
    "checkpoint_migrations",
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
    "pending_approvals",
    "thread_owners",
)


async def _init_schema(database_url: str, grant_role: str | None) -> None:
    pg = PostgresPersistence(database_url, run_migrations=True)
    await pg.open()
    await pg.close()

    if grant_role:
        pool = AsyncConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=1,
            open=False,
            kwargs={"autocommit": True},
        )
        await pool.open()
        try:
            async with pool.connection() as conn:
                async with conn.cursor() as cur:
                    role_id = sql.Identifier(grant_role)
                    for table in REQUIRED_TABLES:
                        await cur.execute(
                            sql.SQL(
                                "GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE {} TO {}"
                            ).format(sql.Identifier(table), role_id)
                        )
                    await cur.execute(
                        sql.SQL("GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO {}").format(
                            role_id
                        )
                    )
        finally:
            await pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Initialize LangGraph checkpoint and ShopHub approval tables."
    )
    parser.add_argument(
        "--database-url",
        default=None,
        help="Admin/schema-owner PostgreSQL URL. Defaults to DATABASE_URL from env/.env.",
    )
    parser.add_argument(
        "--grant-role",
        default=None,
        help="Optional least-privilege runtime DB role to grant DML privileges after creating tables.",
    )
    args = parser.parse_args()
    db_url = args.database_url or get_settings().DATABASE_URL
    asyncio.run(_init_schema(db_url, args.grant_role))
    print("Database migrations applied successfully.")
    if args.grant_role:
        print(f"Granted DML privileges on ShopHub tables to role {args.grant_role!r}.")
    else:
        print("Tip: grant SELECT, INSERT, UPDATE, DELETE on these tables to your data-only runtime role:")
        print("  " + ", ".join(REQUIRED_TABLES))
    return 0


if __name__ == "__main__":
    sys.exit(main())
