"""Minimal Python client demonstrating real Google A2A communication with Orders Agent.

Usage (with Store API on :8001 and Orders Agent on :8002):
    python -m scripts.a2a_demo
"""

from __future__ import annotations

import asyncio
import json
import uuid

import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.client.client import ClientCallContext
from a2a.helpers.proto_helpers import get_data_parts, new_data_part
from a2a.types.a2a_pb2 import Message, Role, SendMessageRequest

from shared.config import get_settings


async def send_order_action(
    client,
    payload: dict,
    bearer_token: str,
) -> tuple[int | None, dict]:
    """Send one structured A2A command forwarding the caller's bearer token."""
    message = Message(
        message_id=uuid.uuid4().hex,
        role=Role.ROLE_USER,
        parts=[new_data_part(payload)],
    )
    request = SendMessageRequest(message=message)
    context = ClientCallContext(
        service_parameters={"Authorization": f"Bearer {bearer_token}"}
    )

    task_state = None
    artifact_data: dict = {}
    async for event in client.send_message(request, context=context):
        if event.HasField("task"):
            task_state = event.task.status.state
            for art in event.task.artifacts:
                data_parts = get_data_parts(art.parts)
                if data_parts:
                    artifact_data = data_parts[0]
        elif event.HasField("status_update"):
            task_state = event.status_update.status.state
        elif event.HasField("artifact_update"):
            data_parts = get_data_parts(event.artifact_update.artifact.parts)
            if data_parts:
                artifact_data = data_parts[0]
    return task_state, artifact_data


async def main() -> None:
    settings = get_settings()
    token = settings.STORE_TOKEN_MERCHANT_A

    async with httpx.AsyncClient(timeout=settings.HTTP_TIMEOUT_SECONDS) as http_client:
        resolver = A2ACardResolver(
            httpx_client=http_client,
            base_url=settings.ORDERS_AGENT_URL,
        )
        agent_card = await resolver.get_agent_card()
        print(f"Discovered agent: {agent_card.name} (v{agent_card.version})")
        print(f"Skills: {[s.id for s in agent_card.skills]}")

        factory = ClientFactory(
            ClientConfig(httpx_client=http_client, streaming=True)
        )
        client = factory.create(agent_card)

        for label, payload in [
            ("List PAID orders", {"action": "list_orders", "status": "PAID"}),
            ("Lookup order 1042", {"action": "lookup_order", "order_id": 1042}),
            ("Lookup foreign order 2001", {"action": "lookup_order", "order_id": 2001}),
            ("Propose refund 1042", {"action": "propose_refund", "order_id": 1042}),
        ]:
            state, result = await send_order_action(client, payload, token)
            print(f"\n--- {label} (task_state={state}) ---")
            print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
