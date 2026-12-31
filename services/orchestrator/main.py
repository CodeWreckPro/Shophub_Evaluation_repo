"""FastAPI application for the ShopHub LangGraph Orchestrator Agent.

Supports both JSON (`POST /chat`) and real SSE streaming (`POST /chat/stream`),
durable PostgreSQL persistence (`AsyncPostgresSaver` + approval tables), and
official Google A2A 1.0 communication with the Orders Sub-Agent.

Run locally:
    uvicorn services.orchestrator.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import re
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncIterator, Literal

import httpx
from fastapi import Body, FastAPI, Header, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from services.orchestrator.a2a_client import OrdersA2AClient
from services.orchestrator.approvals import (
    ApprovalConflictError,
    ApprovalNotFoundError,
    ApprovalRecord,
    ApprovalRegistry,
)
from services.orchestrator.discovery import AgentDiscoveryError, OrdersAgentDiscovery
from services.orchestrator.graph import build_orchestrator_graph
from services.orchestrator.model_factory import OrchestratorModel, get_chat_model
from services.orchestrator.persistence import PostgresPersistence
from services.orchestrator.schemas import (
    ApprovalActionRequest,
    ApprovalDetailsResponse,
    ApprovalResolutionResponse,
    ChatRequest,
    ChatResponse,
    DiscoveredAgentSummary,
)
from services.orchestrator.security import (
    OrchestratorAuthError,
    extract_bearer_token,
    redact_pii,
    reset_request_bearer_token,
    set_request_bearer_token,
)
from services.orchestrator.streaming import stream_orchestrator_sse
from shared.config import get_settings

logger = logging.getLogger("shophub.orchestrator")

_BARE_CONFIRM_RE = re.compile(
    r"(yes|yep|yeah|ok|okay|confirm|approved?|proceed|do it|go ahead|reject|deny)[.!]?"
)
_EXPLICIT_APPROVAL_HINT = (
    "For safety, refund and cancellation proposals cannot be approved or "
    "rejected via free-text chat alone. Please use the explicit approval "
    "endpoint: POST /approvals/{proposal_id}/approve or /reject."
)


class ThreadOwnershipRegistry:
    """Async merchant-to-thread ownership guard backed by ApprovalRegistry / PostgreSQL."""

    def __init__(self, approval_registry: ApprovalRegistry) -> None:
        self._approvals = approval_registry

    async def claim_or_verify(self, thread_id: str, merchant_id: str) -> None:
        mismatch = await self._approvals.aclaim_or_verify_thread(
            thread_id, merchant_id
        )
        if mismatch is not None:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Access to this conversation thread is forbidden.",
            )


async def _verify_caller_merchant(
    *,
    bearer_token: str,
    store_api_url: str,
    timeout_seconds: float,
    http_client: httpx.AsyncClient | None = None,
) -> dict[str, str]:
    """Fail-closed auth check against Store API GET /auth/me forwarding caller token."""
    url = f"{store_api_url.rstrip('/')}/auth/me"
    headers = {"Authorization": f"Bearer {bearer_token}"}
    try:
        if http_client is not None:
            resp = await http_client.get(url, headers=headers, timeout=timeout_seconds)
        else:
            async with httpx.AsyncClient(timeout=timeout_seconds) as client:
                resp = await client.get(url, headers=headers)
    except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as exc:
        logger.warning("Store API auth check failed due to connectivity error")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Authentication service is temporarily unavailable.",
        ) from exc

    if resp.status_code == 401:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if resp.status_code >= 400:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to verify caller identity.",
        )

    body = resp.json()
    merchant = body.get("merchant") if isinstance(body, dict) else None
    if not isinstance(merchant, dict) or not merchant.get("id"):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Caller token is not associated with any merchant.",
        )
    return {
        "merchant_id": str(merchant["id"]),
        "merchant_name": str(merchant.get("name") or merchant["id"]),
    }


def _to_approval_details(record: ApprovalRecord) -> ApprovalDetailsResponse:
    return ApprovalDetailsResponse(
        proposal_id=record.proposal_id,
        thread_id=record.thread_id,
        action=record.action_type,
        order_id=record.order_id,
        merchant_id=record.merchant_id,
        merchant=record.merchant_name,
        customer=record.customer_name,
        amount=record.amount,
        current_status=record.current_status,
        proposed_status=record.proposed_status,
        status=record.status,
        created_at=record.created_at,
        expires_at=record.expires_at,
        resolved_at=record.resolved_at,
        message=record.resolution_message or record.extra.get("explanation"),
    )


def _extract_interrupt_payload(result: dict[str, Any]) -> dict[str, Any] | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    return value if isinstance(value, dict) else None


def create_app(
    *,
    model: OrchestratorModel | None = None,
    discovery: OrdersAgentDiscovery | None = None,
    a2a_client: OrdersA2AClient | None = None,
    checkpointer: Any | None = None,
    approval_registry: ApprovalRegistry | None = None,
    database_url: str | None = None,
    use_postgres: bool = False,
    store_api_url: str | None = None,
    store_http_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Build the FastAPI LangGraph Orchestrator application.

    When `use_postgres=True` (default for the module-level server `app`),
    FastAPI lifespan opens a `PostgresPersistence` connection pool, runs
    idempotent `AsyncPostgresSaver.setup()` + approval table migrations, and
    closes the pool cleanly on shutdown.
    """
    settings = get_settings()
    resolved_store_url = store_api_url or settings.STORE_API_URL
    resolved_db_url = database_url or settings.DATABASE_URL
    resolved_model = model or get_chat_model(settings)
    resolved_discovery = discovery or OrdersAgentDiscovery(
        agent_card_url=settings.ORDERS_AGENT_CARD_URL,
        timeout_seconds=settings.HTTP_TIMEOUT_SECONDS,
    )
    resolved_a2a = a2a_client or OrdersA2AClient(
        discovery=resolved_discovery,
        timeout_seconds=settings.HTTP_TIMEOUT_SECONDS,
    )
    resolved_approvals = approval_registry or ApprovalRegistry(
        ttl_seconds=settings.PROPOSAL_TTL_SECONDS
    )
    resolved_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    persistence: PostgresPersistence | None = None
    if use_postgres and checkpointer is None and resolved_db_url:
        persistence = PostgresPersistence(
            resolved_db_url,
            run_migrations=settings.RUN_DB_MIGRATIONS,
        )

    state_holder: dict[str, Any] = {
        "graph": build_orchestrator_graph(
            model=resolved_model,
            a2a_client=resolved_a2a,
            checkpointer=resolved_checkpointer,
        ),
        "checkpointer": resolved_checkpointer,
        "persistence": persistence,
    }
    thread_registry = ThreadOwnershipRegistry(approval_registry=resolved_approvals)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if persistence is not None:
            await persistence.open()
            resolved_approvals.attach_backend(persistence)
            pg_checkpointer = persistence.checkpointer
            state_holder["checkpointer"] = pg_checkpointer
            state_holder["graph"] = build_orchestrator_graph(
                model=resolved_model,
                a2a_client=resolved_a2a,
                checkpointer=pg_checkpointer,
            )
            app.state.checkpointer = pg_checkpointer
            app.state.graph = state_holder["graph"]
        try:
            yield
        finally:
            if persistence is not None:
                await persistence.close()

    app = FastAPI(
        title="ShopHub AI Orchestrator",
        description="LangGraph orchestrator communicating with Orders Sub-Agent over A2A 1.0.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.graph = state_holder["graph"]
    app.state.checkpointer = resolved_checkpointer
    app.state.discovery = resolved_discovery
    app.state.approval_registry = resolved_approvals
    app.state.thread_registry = thread_registry
    app.state.persistence = persistence

    async def _authenticate(authorization: str | None) -> tuple[str, dict[str, str]]:
        try:
            bearer_token = extract_bearer_token(authorization)
        except OrchestratorAuthError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=str(exc),
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

        merchant_context = await _verify_caller_merchant(
            bearer_token=bearer_token,
            store_api_url=resolved_store_url,
            timeout_seconds=settings.HTTP_TIMEOUT_SECONDS,
            http_client=store_http_client,
        )
        return bearer_token, merchant_context

    async def _resolve_approval(
        *,
        proposal_id: str,
        decision: Literal["approve", "reject"],
        body: ApprovalActionRequest | None,
        authorization: str | None,
    ) -> ApprovalResolutionResponse:
        bearer_token, merchant_context = await _authenticate(authorization)
        merchant_id = merchant_context["merchant_id"]
        requested_thread = body.thread_id if body is not None else None
        graph = state_holder["graph"]

        async with resolved_approvals.get_execution_lock(proposal_id):
            try:
                record = await resolved_approvals.avalidate_pending(
                    proposal_id=proposal_id,
                    merchant_id=merchant_id,
                    thread_id=requested_thread,
                )
            except ApprovalNotFoundError as exc:
                raise HTTPException(
                    status_code=status.HTTP_404_NOT_FOUND,
                    detail=str(exc),
                ) from exc
            except ApprovalConflictError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc

            config = {"configurable": {"thread_id": record.thread_id}}
            expected_action = (
                "approve_proposal" if decision == "approve" else "reject_proposal"
            )
            snapshot = await graph.aget_state(config)
            ctx_token = set_request_bearer_token(bearer_token)
            try:
                if snapshot.next:
                    resume_cmd = Command(
                        resume={"decision": decision, "proposal_id": record.proposal_id}
                    )
                    result = await graph.ainvoke(resume_cmd, config=config)
                else:
                    a2a_res = await resolved_a2a.invoke(
                        payload={
                            "action": expected_action,
                            "proposal_id": record.proposal_id,
                            "thread_id": record.thread_id,
                        },
                        bearer_token=bearer_token,
                        context_id=record.thread_id,
                    )
                    result = {
                        "a2a_task_id": a2a_res.task_id,
                        "tool_result": {
                            "ok": a2a_res.ok,
                            "action": a2a_res.action,
                            "result_type": a2a_res.result_type,
                            "message": a2a_res.message,
                            "error_code": a2a_res.error_code,
                            "data": a2a_res.data,
                        },
                        "error": None if a2a_res.ok else a2a_res.message,
                        "error_code": a2a_res.error_code,
                        "response": a2a_res.message,
                    }
            finally:
                reset_request_bearer_token(ctx_token)

            tool_result = result.get("tool_result") or {}
            if (
                result.get("error")
                or not tool_result.get("ok")
                or tool_result.get("action") != expected_action
            ):
                error_code = (
                    result.get("error_code")
                    or tool_result.get("error_code")
                    or "approval_failed"
                )
                http_status = (
                    status.HTTP_404_NOT_FOUND
                    if error_code in {"not_found", "proposal_not_found"}
                    else status.HTTP_409_CONFLICT
                    if error_code in {"invalid_state", "proposal_conflict"}
                    else status.HTTP_502_BAD_GATEWAY
                )
                raise HTTPException(
                    status_code=http_status,
                    detail=str(
                        result.get("response")
                        or result.get("error")
                        or "Approval execution failed."
                    ),
                )

            target_status: Literal["APPROVED", "REJECTED"] = (
                "APPROVED" if decision == "approve" else "REJECTED"
            )
            resolution_msg = str(
                result.get("response") or f"Proposal {target_status.lower()}."
            )
            try:
                await resolved_approvals.amark_resolved(
                    proposal_id=record.proposal_id,
                    merchant_id=merchant_id,
                    target_status=target_status,
                    resolution_message=resolution_msg,
                )
            except ApprovalConflictError as exc:
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail=str(exc),
                ) from exc

            tool_data = tool_result.get("data") or {}
            return ApprovalResolutionResponse(
                proposal_id=record.proposal_id,
                thread_id=record.thread_id,
                decision=decision,
                status=target_status,
                action=record.action_type,
                order_id=record.order_id,
                merchant=record.merchant_name,
                amount=record.amount,
                message=resolution_msg,
                a2a_task_id=result.get("a2a_task_id"),
                order=tool_data.get("order"),
            )

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        backend = "postgres" if persistence is not None else "memory"
        return {
            "status": "ok",
            "service": "orchestrator",
            "llm_mode": settings.LLM_MODE,
            "persistence": backend,
        }

    @app.get("/agent-card", response_model=DiscoveredAgentSummary, tags=["a2a"])
    async def agent_card() -> DiscoveredAgentSummary:
        try:
            card = await resolved_discovery.discover()
        except AgentDiscoveryError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        return resolved_discovery.summarize(card)

    @app.post("/chat", response_model=ChatResponse, tags=["chat"])
    async def chat(
        payload: ChatRequest,
        request: Request,
        authorization: Annotated[str | None, Header()] = None,
    ) -> ChatResponse:
        del request
        bearer_token, merchant_context = await _authenticate(authorization)
        await thread_registry.claim_or_verify(
            payload.thread_id, merchant_context["merchant_id"]
        )

        safe_user_message = redact_pii(payload.message)
        if _BARE_CONFIRM_RE.fullmatch(safe_user_message.strip().lower()):
            return ChatResponse(
                thread_id=payload.thread_id,
                intent="general_question",
                response_type="answer",
                response=_EXPLICIT_APPROVAL_HINT,
            )

        graph = state_holder["graph"]
        config = {"configurable": {"thread_id": payload.thread_id}}
        input_state = {
            "thread_id": payload.thread_id,
            "merchant_context": merchant_context,
            "messages": [HumanMessage(content=safe_user_message)],
        }

        ctx_token = set_request_bearer_token(bearer_token)
        try:
            result = await graph.ainvoke(input_state, config=config)
        finally:
            reset_request_bearer_token(ctx_token)

        interrupt_payload = _extract_interrupt_payload(result)
        if (
            interrupt_payload is not None
            and interrupt_payload.get("type") == "approval_required"
        ):
            proposal = interrupt_payload.get("proposal") or {}
            if proposal.get("proposal_id"):
                await resolved_approvals.aregister_proposal(
                    proposal=proposal,
                    thread_id=payload.thread_id,
                    merchant_id=merchant_context["merchant_id"],
                    merchant_name=merchant_context["merchant_name"],
                )
            planned = result.get("planned_action")
            return ChatResponse(
                thread_id=payload.thread_id,
                intent=str(result.get("current_intent") or "propose_refund"),
                response_type="approval_required",
                response=str(interrupt_payload.get("message") or "Approval required."),
                tool_used=str(planned.get("action")) if isinstance(planned, dict) else None,
                a2a_task_id=result.get("a2a_task_id"),
                proposal=proposal,
                error_code=None,
            )

        planned = result.get("planned_action")
        return ChatResponse(
            thread_id=payload.thread_id,
            intent=str(result.get("current_intent") or "general_question"),
            response_type=result.get("response_type") or "answer",
            response=str(result.get("response") or ""),
            tool_used=str(planned.get("action")) if isinstance(planned, dict) else None,
            a2a_task_id=result.get("a2a_task_id"),
            proposal=result.get("proposal"),
            error_code=result.get("error_code"),
        )

    @app.post("/chat/stream", tags=["chat"])
    async def chat_stream(
        payload: ChatRequest,
        authorization: Annotated[str | None, Header()] = None,
    ) -> StreamingResponse:
        """Stream LangGraph orchestration events and tokens over Server-Sent Events."""
        bearer_token, merchant_context = await _authenticate(authorization)
        await thread_registry.claim_or_verify(
            payload.thread_id, merchant_context["merchant_id"]
        )

        safe_user_message = redact_pii(payload.message)
        if _BARE_CONFIRM_RE.fullmatch(safe_user_message.strip().lower()):
            from services.orchestrator.streaming import (
                _chunk_text_for_streaming,
                format_sse_event,
            )

            async def _hint_stream() -> AsyncIterator[str]:
                yield format_sse_event("message_started", {"thread_id": payload.thread_id})
                yield format_sse_event("agent_started", {"agent": "orchestrator"})
                for chunk in _chunk_text_for_streaming(_EXPLICIT_APPROVAL_HINT):
                    yield format_sse_event("token", {"text": chunk})
                yield format_sse_event(
                    "done",
                    {
                        "thread_id": payload.thread_id,
                        "intent": "general_question",
                        "response_type": "answer",
                        "tool_used": None,
                    },
                )

            return StreamingResponse(
                _hint_stream(),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        event_gen = stream_orchestrator_sse(
            graph=state_holder["graph"],
            approval_registry=resolved_approvals,
            thread_id=payload.thread_id,
            message=safe_user_message,
            merchant_context=merchant_context,
            bearer_token=bearer_token,
        )
        return StreamingResponse(
            event_gen,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get(
        "/approvals/{proposal_id}",
        response_model=ApprovalDetailsResponse,
        tags=["approvals"],
    )
    async def get_approval(
        proposal_id: str,
        authorization: Annotated[str | None, Header()] = None,
    ) -> ApprovalDetailsResponse:
        _, merchant_context = await _authenticate(authorization)
        try:
            record = await resolved_approvals.aget_for_merchant(
                proposal_id=proposal_id,
                merchant_id=merchant_context["merchant_id"],
            )
        except ApprovalNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        return _to_approval_details(record)

    @app.post(
        "/approvals/{proposal_id}/approve",
        response_model=ApprovalResolutionResponse,
        tags=["approvals"],
    )
    async def approve_proposal(
        proposal_id: str,
        authorization: Annotated[str | None, Header()] = None,
        body: ApprovalActionRequest | None = Body(default=None),
    ) -> ApprovalResolutionResponse:
        return await _resolve_approval(
            proposal_id=proposal_id,
            decision="approve",
            body=body,
            authorization=authorization,
        )

    @app.post(
        "/approvals/{proposal_id}/reject",
        response_model=ApprovalResolutionResponse,
        tags=["approvals"],
    )
    async def reject_proposal(
        proposal_id: str,
        authorization: Annotated[str | None, Header()] = None,
        body: ApprovalActionRequest | None = Body(default=None),
    ) -> ApprovalResolutionResponse:
        return await _resolve_approval(
            proposal_id=proposal_id,
            decision="reject",
            body=body,
            authorization=authorization,
        )

    return app


app = create_app(use_postgres=True)
