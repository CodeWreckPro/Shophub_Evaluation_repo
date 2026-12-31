"""Official Google A2A 1.0 client used by the Orchestrator to call Orders Sub-Agent."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
from a2a.client import ClientConfig, ClientFactory
from a2a.client.client import ClientCallContext
from a2a.client.errors import A2AClientError
from a2a.helpers.proto_helpers import get_data_parts, new_data_part
from a2a.types.a2a_pb2 import Message, Role, SendMessageRequest, TaskState
from a2a.utils.errors import A2AError

from services.orchestrator.discovery import AgentDiscoveryError, OrdersAgentDiscovery
from services.orchestrator.security import sanitize_untrusted_data

logger = logging.getLogger("shophub.orchestrator.a2a_client")


@dataclass
class A2ACallResult:
    """Structured outcome returned from an A2A call to the Orders Sub-Agent."""

    ok: bool
    action: str
    result_type: str
    message: str
    task_id: str | None = None
    error_code: str | None = None
    data: dict[str, Any] = field(default_factory=dict)


class OrdersA2AClient:
    """Invokes Orders Sub-Agent skills strictly over A2A 1.0 JSON-RPC 2.0.

    Forwards the caller's original bearer token per-request via
    `ClientCallContext(service_parameters={"Authorization": ...})`.
    """

    def __init__(
        self,
        discovery: OrdersAgentDiscovery,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
        streaming: bool = True,
    ) -> None:
        self._discovery = discovery
        self._timeout = timeout_seconds
        self._external_client = http_client
        self._streaming = streaming

    async def invoke(
        self,
        payload: dict[str, Any],
        bearer_token: str,
        *,
        context_id: str | None = None,
    ) -> A2ACallResult:
        """Discover the Orders Agent Card and send a single structured A2A command."""
        action = str(payload.get("action", "unknown"))
        try:
            card = await self._discovery.discover()
        except AgentDiscoveryError as exc:
            return A2ACallResult(
                ok=False,
                action=action,
                result_type="error",
                error_code="agent_unavailable",
                message=str(exc),
            )

        advertised_skills = {skill.id for skill in card.skills}
        if action not in advertised_skills:
            return A2ACallResult(
                ok=False,
                action=action,
                result_type="error",
                error_code="unsupported_skill",
                message=f"Orders Agent does not advertise skill '{action}'.",
            )

        message = Message(
            message_id=uuid.uuid4().hex,
            context_id=context_id or "",
            role=Role.ROLE_USER,
            parts=[new_data_part(payload)],
        )
        request = SendMessageRequest(message=message)
        call_context = ClientCallContext(
            service_parameters={"Authorization": f"Bearer {bearer_token}"},
            timeout=self._timeout,
        )

        try:
            if self._external_client is not None:
                return await self._send_with_client(
                    self._external_client, card, request, call_context, action
                )
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                return await self._send_with_client(
                    client, card, request, call_context, action
                )
        except (A2AClientError, A2AError, httpx.HTTPError, httpx.TimeoutException):
            logger.warning("A2A call failed", extra={"action": action})
            return A2ACallResult(
                ok=False,
                action=action,
                result_type="error",
                error_code="a2a_communication_error",
                message="Failed to communicate with the Orders Sub-Agent.",
            )

    async def _send_with_client(
        self,
        http_client: httpx.AsyncClient,
        card: Any,
        request: SendMessageRequest,
        call_context: ClientCallContext,
        action: str,
    ) -> A2ACallResult:
        factory = ClientFactory(
            ClientConfig(httpx_client=http_client, streaming=self._streaming)
        )
        client = factory.create(card)

        task_id: str | None = None
        task_state: int | None = None
        artifact_data: dict[str, Any] = {}

        async for event in client.send_message(request, context=call_context):
            if event.HasField("task"):
                task_id = event.task.id or task_id
                task_state = event.task.status.state
                for artifact in event.task.artifacts:
                    parts = get_data_parts(artifact.parts)
                    if parts and isinstance(parts[0], dict):
                        artifact_data = parts[0]
            elif event.HasField("status_update"):
                task_id = event.status_update.task_id or task_id
                task_state = event.status_update.status.state
            elif event.HasField("artifact_update"):
                task_id = event.artifact_update.task_id or task_id
                parts = get_data_parts(event.artifact_update.artifact.parts)
                if parts and isinstance(parts[0], dict):
                    artifact_data = parts[0]

        sanitized = sanitize_untrusted_data(artifact_data) if artifact_data else {}
        ok = bool(sanitized.get("ok")) and task_state == TaskState.TASK_STATE_COMPLETED
        return A2ACallResult(
            ok=ok,
            action=str(sanitized.get("action", action)),
            result_type=str(sanitized.get("result_type", "error" if not ok else "orders")),
            message=str(
                sanitized.get("message")
                or ("Operation completed." if ok else "Order operation failed.")
            ),
            task_id=task_id,
            error_code=sanitized.get("error_code"),
            data=sanitized.get("data") if isinstance(sanitized.get("data"), dict) else {},
        )
