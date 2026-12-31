"""Official A2A AgentExecutor and auth context builder for the Orders Sub-Agent."""

from __future__ import annotations

import json
import logging

from a2a.auth.user import UnauthenticatedUser
from a2a.helpers.proto_helpers import (
    get_data_parts,
    get_text_parts,
    new_data_part,
    new_task_from_user_message,
    new_text_part,
)
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.context import ServerCallContext
from a2a.server.events import EventQueue
from a2a.server.routes.common import ServerCallContextBuilder
from a2a.server.tasks import TaskUpdater
from pydantic import ValidationError
from starlette.requests import Request

from services.orders_agent.schemas import OrderOperationRequest, OrdersToolResult
from services.orders_agent.security import (
    MissingOrInvalidAuthError,
    extract_bearer_token,
)
from services.orders_agent.tools import OrdersTools

logger = logging.getLogger("shophub.orders_agent.executor")


class _RedactedCredential:
    """Opaque credential holder preventing raw bearer tokens from appearing in repr/str/DEBUG logs."""

    __slots__ = ("_header",)

    def __init__(self, header: str) -> None:
        self._header = header

    def value(self) -> str:
        return self._header

    def __repr__(self) -> str:
        return "<REDACTED>"

    def __str__(self) -> str:
        return "<REDACTED>"


class BearerAuthContextBuilder(ServerCallContextBuilder):
    """Captures the Authorization header and safe A2A protocol headers.

    The raw token is kept request-scoped inside an opaque `_RedactedCredential`
    so neither our code nor third-party SDK debug logs can emit the token.
    """

    def build(self, request: Request) -> ServerCallContext:
        auth_header = request.headers.get("authorization")
        safe_headers: dict[str, str] = {}
        version_header = request.headers.get("a2a-version")
        if version_header:
            safe_headers["a2a-version"] = version_header
        state: dict[str, object] = {"headers": safe_headers}
        if auth_header:
            state["authorization"] = _RedactedCredential(auth_header)
        return ServerCallContext(user=UnauthenticatedUser(), state=state)


class OrdersAgentExecutor(AgentExecutor):
    """A2A AgentExecutor delegating structured order commands to OrdersTools."""

    def __init__(self, tools: OrdersTools) -> None:
        self._tools = tools

    @staticmethod
    def _parse_operation(context: RequestContext) -> OrderOperationRequest:
        message = context.message
        if message is None:
            raise ValueError("Missing A2A message payload.")

        data_parts = get_data_parts(message.parts)
        if data_parts:
            candidate = data_parts[0]
            if not isinstance(candidate, dict):
                raise ValueError("A2A data part must be a JSON object.")
            return OrderOperationRequest.model_validate(candidate)

        text_parts = get_text_parts(message.parts)
        if text_parts:
            raw_json = text_parts[0].strip()
            parsed = json.loads(raw_json)
            if not isinstance(parsed, dict):
                raise ValueError("A2A text command must decode to a JSON object.")
            return OrderOperationRequest.model_validate(parsed)

        raise ValueError("A2A message must contain a JSON data part or text command.")

    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        task = context.current_task
        if task is None and context.message is not None:
            task = new_task_from_user_message(context.message)
            await event_queue.enqueue_event(task)
            updater = TaskUpdater(
                event_queue=event_queue,
                task_id=task.id,
                context_id=task.context_id,
            )
        else:
            updater = TaskUpdater(
                event_queue=event_queue,
                task_id=context.task_id or "",
                context_id=context.context_id or "",
            )
        await updater.start_work()

        # 1. Extract request-scoped bearer token (fail closed if missing/malformed)
        call_state = context.call_context.state if context.call_context else {}
        raw_auth_obj = call_state.get("authorization")
        raw_auth = (
            raw_auth_obj.value()
            if isinstance(raw_auth_obj, _RedactedCredential)
            else raw_auth_obj
        )
        try:
            bearer_token = extract_bearer_token(raw_auth)
        except MissingOrInvalidAuthError as exc:
            error_result = OrdersToolResult(
                ok=False,
                action="auth",
                result_type="error",
                error_code="unauthorized",
                message=str(exc),
            )
            await self._finish(updater, error_result, artifact_name="orders_error")
            return

        # 2. Parse and validate structured A2A command
        try:
            operation = self._parse_operation(context)
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            error_result = OrdersToolResult(
                ok=False,
                action="parse_request",
                result_type="error",
                error_code="invalid_request",
                message=f"Invalid order operation request: {exc}",
            )
            await self._finish(updater, error_result, artifact_name="orders_error")
            return

        # 3. Execute typed order operation forwarding the caller's original token
        try:
            result = await self._tools.dispatch(operation, bearer_token=bearer_token)
        except Exception:
            logger.exception(
                "Unexpected error executing orders action",
                extra={"action": operation.action.value},
            )
            result = OrdersToolResult(
                ok=False,
                action=operation.action.value,
                result_type="error",
                error_code="internal_error",
                message="An unexpected error occurred while processing the order request.",
            )

        artifact_name = (
            "proposal_result"
            if result.result_type == "proposal"
            else "orders_result"
            if result.ok
            else "orders_error"
        )
        await self._finish(updater, result, artifact_name=artifact_name)

    @staticmethod
    async def _finish(
        updater: TaskUpdater,
        result: OrdersToolResult,
        artifact_name: str,
    ) -> None:
        payload = result.model_dump(mode="json")
        await updater.add_artifact(
            parts=[new_data_part(payload)],
            name=artifact_name,
        )
        summary_msg = updater.new_agent_message([new_text_part(result.message)])
        if result.ok:
            await updater.complete(message=summary_msg)
        else:
            await updater.failed(message=summary_msg)

    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        updater = TaskUpdater(
            event_queue=event_queue,
            task_id=context.task_id or "",
            context_id=context.context_id or "",
        )
        await updater.reject(
            message=updater.new_agent_message(
                [new_text_part("Task cancellation is not supported for atomic order operations.")]
            )
        )
