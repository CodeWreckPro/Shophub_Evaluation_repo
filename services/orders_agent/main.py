"""FastAPI server exposing the ShopHub Orders Sub-Agent over Google's official A2A protocol.

Run locally:
    uvicorn services.orders_agent.main:app --host 0.0.0.0 --port 8002
"""

from __future__ import annotations

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH
from fastapi import FastAPI

from services.orders_agent.agent_card import build_orders_agent_card
from services.orders_agent.executor import BearerAuthContextBuilder, OrdersAgentExecutor
from services.orders_agent.proposals import ProposalStore
from services.orders_agent.store_client import StoreAPIClient
from services.orders_agent.tools import OrdersTools
from shared.config import get_settings


def create_app(
    *,
    store_client: StoreAPIClient | None = None,
    proposal_store: ProposalStore | None = None,
    public_base_url: str | None = None,
) -> FastAPI:
    """Build the FastAPI + A2A 1.0 JSON-RPC application for the Orders Sub-Agent."""
    settings = get_settings()
    base_url = public_base_url or settings.ORDERS_AGENT_URL

    resolved_store_client = store_client or StoreAPIClient(
        base_url=settings.STORE_API_URL,
        timeout_seconds=settings.HTTP_TIMEOUT_SECONDS,
    )
    resolved_proposal_store = proposal_store or ProposalStore(
        ttl_seconds=settings.PROPOSAL_TTL_SECONDS
    )
    tools = OrdersTools(
        store_client=resolved_store_client,
        proposal_store=resolved_proposal_store,
    )
    agent_card = build_orders_agent_card(base_url=base_url, rpc_path="/")
    request_handler = DefaultRequestHandler(
        agent_executor=OrdersAgentExecutor(tools=tools),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    app = FastAPI(
        title="ShopHub Orders Sub-Agent (A2A)",
        description="Domain sub-agent exposed over Google's official A2A JSON-RPC 2.0 protocol.",
        version="1.0.0",
    )
    app.state.agent_card = agent_card
    app.state.proposal_store = resolved_proposal_store
    app.state.tools = tools

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "orders-agent"}

    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(
            agent_card=agent_card,
            card_url=AGENT_CARD_WELL_KNOWN_PATH,
        ),
        jsonrpc_routes=create_jsonrpc_routes(
            request_handler=request_handler,
            rpc_url="/",
            context_builder=BearerAuthContextBuilder(),
        ),
    )
    return app


app = create_app()
