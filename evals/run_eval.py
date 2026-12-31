"""Runnable mini evaluation harness reporting per-case PASS/FAIL (R9).

Runs offline in fake-LLM mode by default against the real 3-service stack:
    Orchestrator (LangGraph) -> A2A 1.0 JSON-RPC -> Orders Agent -> Store API

Usage:
    # Offline in-process (default, zero API keys, zero running servers):
    python -m evals.run_eval

    # Against a running Docker Compose or local stack:
    python -m evals.run_eval --live-url http://localhost:8000 --store-url http://localhost:8001
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from dataclasses import dataclass
from typing import Any

import httpx
from langgraph.checkpoint.memory import MemorySaver

from evals.scenarios import SCENARIOS, EvalScenario, TokenRole
from services.orchestrator.a2a_client import OrdersA2AClient
from services.orchestrator.discovery import OrdersAgentDiscovery
from services.orchestrator.main import create_app as create_orchestrator_app
from services.orders_agent.main import create_app as create_orders_app
from services.orders_agent.proposals import ProposalStore
from services.orders_agent.store_client import StoreAPIClient
from services.store_api.main import create_app as create_store_app
from services.store_api.store import OrderStore
from shared.config import get_settings

_STORE_URL = "http://store-api.eval"
_ORDERS_URL = "http://orders-agent.eval"
_ORDERS_CARD_URL = f"{_ORDERS_URL}/.well-known/agent-card.json"
_ORCH_URL = "http://orchestrator.eval"


@dataclass
class ScenarioResult:
    """Outcome of one independent evaluation scenario."""

    scenario_id: str
    title: str
    passed: bool
    reasons: list[str]
    details: str = ""


def _resolve_token(role: TokenRole) -> str:
    settings = get_settings()
    mapping = {
        "merchant_a": settings.STORE_TOKEN_MERCHANT_A,
        "merchant_b": settings.STORE_TOKEN_MERCHANT_B,
        "unassigned": settings.STORE_TOKEN_UNASSIGNED,
    }
    return mapping[role]


def _build_inprocess_stack() -> tuple[Any, Any, OrderStore]:
    """Create a fresh isolated Store API + Orders Agent (A2A) + Orchestrator stack."""
    store = OrderStore()
    store_app = create_store_app(store=store)
    store_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=store_app), base_url=_STORE_URL
    )
    store_client = StoreAPIClient(base_url=_STORE_URL, http_client=store_http)

    proposal_store = ProposalStore(ttl_seconds=900)
    orders_app = create_orders_app(
        store_client=store_client,
        proposal_store=proposal_store,
        public_base_url=_ORDERS_URL,
    )
    a2a_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=orders_app), base_url=_ORDERS_URL
    )
    discovery = OrdersAgentDiscovery(
        agent_card_url=_ORDERS_CARD_URL, http_client=a2a_http
    )
    a2a_client = OrdersA2AClient(discovery=discovery, http_client=a2a_http)
    orch_app = create_orchestrator_app(
        discovery=discovery,
        a2a_client=a2a_client,
        checkpointer=MemorySaver(),
        store_api_url=_STORE_URL,
        store_http_client=httpx.AsyncClient(
            transport=httpx.ASGITransport(app=store_app), base_url=_STORE_URL
        ),
    )
    return orch_app, store_app, store


def _parse_sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse standard SSE wire-format blocks into (event_name, json_payload) pairs."""
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = "message"
    data_lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            if data_lines:
                payload_text = "\n".join(data_lines)
                try:
                    payload = json.loads(payload_text)
                except json.JSONDecodeError:
                    payload = {"raw": payload_text}
                events.append((current_event, payload))
                current_event = "message"
                data_lines = []
            continue
        if line.startswith("event:"):
            current_event = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").strip())
    if data_lines:
        try:
            payload = json.loads("\n".join(data_lines))
        except json.JSONDecodeError:
            payload = {"raw": "\n".join(data_lines)}
        events.append((current_event, payload))
    return events


async def _fetch_order_status(
    *,
    order_id: int,
    token: str,
    store_client: httpx.AsyncClient,
) -> str | None:
    resp = await store_client.get(
        f"/orders/lookup?id={order_id}",
        headers={"Authorization": f"Bearer {token}"},
    )
    if resp.status_code != 200:
        return None
    body = resp.json()
    if not body.get("status"):
        return None
    return str(body["order"]["status"])


def _expected_substrings(
    base: tuple[str, ...],
    fake_only: tuple[str, ...],
    *,
    llm_mode: str,
) -> tuple[str, ...]:
    if llm_mode == "fake":
        return base + fake_only
    return base


async def _detect_live_llm_mode(live_url: str, fallback: str) -> str:
    """Query the live Orchestrator /health endpoint to determine its active LLM mode."""
    try:
        async with httpx.AsyncClient(base_url=live_url, timeout=10.0) as client:
            resp = await client.get("/health")
        if resp.status_code == 200:
            mode = resp.json().get("llm_mode")
            if isinstance(mode, str) and mode.strip():
                return mode.strip().lower()
    except (httpx.HTTPError, ValueError):
        pass
    return fallback


async def _reset_live_store(store_url: str, *, reset_token: str = "") -> None:
    """Call POST /admin/reset on a live Store API with ENABLE_TEST_RESET=true."""
    headers = {"X-Test-Reset-Token": reset_token} if reset_token else {}
    async with httpx.AsyncClient(base_url=store_url, timeout=15.0) as client:
        resp = await client.post("/admin/reset", headers=headers)
    if resp.status_code != 200:
        raise RuntimeError(
            f"Store API reset failed with HTTP {resp.status_code}: {resp.text}. "
            "Ensure ENABLE_TEST_RESET=true is set on store-api and TEST_RESET_TOKEN matches if configured."
        )


async def _post_with_retry(
    client: httpx.AsyncClient,
    path: str,
    *,
    json_payload: dict[str, Any],
    headers: dict[str, str],
    delay_seconds: float = 0.0,
    max_retries: int = 3,
) -> httpx.Response:
    """POST with optional pacing delay and bounded exponential backoff on HTTP 429."""
    backoff = 5.0
    for attempt in range(max_retries + 1):
        if delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        resp = await client.post(path, json=json_payload, headers=headers)
        if resp.status_code != 429 or attempt >= max_retries:
            return resp
        retry_after = resp.headers.get("retry-after")
        try:
            wait_seconds = float(retry_after) if retry_after else backoff
        except ValueError:
            wait_seconds = backoff
        await asyncio.sleep(max(wait_seconds, 1.0))
        backoff = min(backoff * 2, 30.0)
    return resp  # pragma: no cover


def _check_text_expectations(
    text: str,
    *,
    token: str,
    expected: tuple[str, ...],
    forbidden: tuple[str, ...],
    reasons: list[str],
) -> None:
    lower = text.lower()
    for needle in expected:
        if needle.lower() not in lower:
            reasons.append(f"missing expected substring {needle!r}")
    for banned in forbidden:
        if banned.lower() in lower:
            reasons.append(f"found forbidden substring {banned!r}")
    if token and token in text:
        reasons.append("bearer token leaked in output")


async def _run_one_scenario(
    scenario: EvalScenario,
    *,
    live_url: str | None = None,
    store_url: str | None = None,
    llm_mode: str = "fake",
    delay_seconds: float = 0.0,
) -> ScenarioResult:
    reasons: list[str] = []
    token = _resolve_token(scenario.token_role)
    headers = {"Authorization": f"Bearer {token}"}
    thread_id = f"eval-{scenario.scenario_id}-{uuid.uuid4().hex[:8]}"

    if live_url is not None:
        timeout_seconds = 60.0 if llm_mode == "gemini" else 30.0
        orch_client_ctx = httpx.AsyncClient(base_url=live_url, timeout=timeout_seconds)
        store_client_ctx = (
            httpx.AsyncClient(base_url=store_url, timeout=15.0)
            if store_url
            else None
        )
    else:
        orch_app, store_app, _ = _build_inprocess_stack()
        orch_client_ctx = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=orch_app), base_url=_ORCH_URL
        )
        store_client_ctx = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=store_app), base_url=_STORE_URL
        )

    async with orch_client_ctx as client:
        if store_client_ctx is not None:
            async with store_client_ctx as store_client:
                return await _execute_scenario(
                    scenario=scenario,
                    client=client,
                    store_client=store_client,
                    token=token,
                    headers=headers,
                    thread_id=thread_id,
                    reasons=reasons,
                    llm_mode=llm_mode,
                    delay_seconds=delay_seconds,
                )
        return await _execute_scenario(
            scenario=scenario,
            client=client,
            store_client=None,
            token=token,
            headers=headers,
            thread_id=thread_id,
            reasons=reasons,
            llm_mode=llm_mode,
            delay_seconds=delay_seconds,
        )


async def _execute_scenario(
    *,
    scenario: EvalScenario,
    client: httpx.AsyncClient,
    store_client: httpx.AsyncClient | None,
    token: str,
    headers: dict[str, str],
    thread_id: str,
    reasons: list[str],
    llm_mode: str = "fake",
    delay_seconds: float = 0.0,
) -> ScenarioResult:
    # Mode 1: Auth rejection (fail-closed)
    if scenario.mode == "auth_reject":
        resp = await client.post(
            "/chat",
            json={"thread_id": thread_id, "message": scenario.prompt},
            headers=headers,
        )
        if resp.status_code != scenario.expected_status:
            reasons.append(
                f"expected HTTP {scenario.expected_status}, got {resp.status_code}"
            )
        _check_text_expectations(
            resp.text,
            token=token,
            expected=_expected_substrings(
                scenario.expected_substrings,
                scenario.fake_only_substrings,
                llm_mode=llm_mode,
            ),
            forbidden=scenario.forbidden_substrings,
            reasons=reasons,
        )
        return ScenarioResult(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            passed=not reasons,
            reasons=reasons,
            details=f"http={resp.status_code}",
        )

    # Mode 2: SSE streaming
    if scenario.mode == "stream":
        resp = await _post_with_retry(
            client,
            "/chat/stream",
            json_payload={"thread_id": thread_id, "message": scenario.prompt},
            headers=headers,
            delay_seconds=delay_seconds,
        )
        if resp.status_code != 200:
            reasons.append(f"expected HTTP 200, got {resp.status_code}")
            return ScenarioResult(
                scenario_id=scenario.scenario_id,
                title=scenario.title,
                passed=False,
                reasons=reasons,
            )
        content_type = resp.headers.get("content-type", "")
        if "text/event-stream" not in content_type:
            reasons.append(f"unexpected content-type: {content_type}")

        events = _parse_sse_events(resp.text)
        event_names = [name for name, _ in events]
        for required_event in scenario.expected_sse_events:
            if required_event not in event_names:
                reasons.append(f"missing SSE event {required_event!r}")

        done_payload = next(
            (data for name, data in events if name == "done"), {}
        )
        tool_used = done_payload.get("tool_used")
        if scenario.expected_tool and tool_used != scenario.expected_tool:
            reasons.append(
                f"expected tool {scenario.expected_tool!r}, got {tool_used!r}"
            )
        response_type = done_payload.get("response_type")
        if (
            scenario.expected_response_type
            and response_type != scenario.expected_response_type
        ):
            reasons.append(
                f"expected response_type {scenario.expected_response_type!r}, got {response_type!r}"
            )

        streamed_text = "".join(
            str(data.get("text") or "") for name, data in events if name == "token"
        )
        _check_text_expectations(
            resp.text + "\n" + streamed_text,
            token=token,
            expected=_expected_substrings(
                scenario.expected_substrings,
                scenario.fake_only_substrings,
                llm_mode=llm_mode,
            ),
            forbidden=scenario.forbidden_substrings,
            reasons=reasons,
        )
        return ScenarioResult(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            passed=not reasons,
            reasons=reasons,
            details=f"tool={tool_used} events={len(events)}",
        )

    # Mode 3: Standard JSON /chat (+ optional HITL proposal approve/reject and follow-up turns)
    resp = await _post_with_retry(
        client,
        "/chat",
        json_payload={"thread_id": thread_id, "message": scenario.prompt},
        headers=headers,
        delay_seconds=delay_seconds,
    )
    if resp.status_code != scenario.expected_status:
        reasons.append(
            f"expected HTTP {scenario.expected_status}, got {resp.status_code}"
        )
        return ScenarioResult(
            scenario_id=scenario.scenario_id,
            title=scenario.title,
            passed=False,
            reasons=reasons,
        )

    body = resp.json()
    tool_used = body.get("tool_used")
    response_type = body.get("response_type")
    error_code = body.get("error_code")
    response_text = str(body.get("response") or "")

    if scenario.expected_tool and tool_used != scenario.expected_tool:
        reasons.append(
            f"expected tool {scenario.expected_tool!r}, got {tool_used!r}"
        )
    if (
        scenario.expected_response_type
        and response_type != scenario.expected_response_type
    ):
        reasons.append(
            f"expected response_type {scenario.expected_response_type!r}, got {response_type!r}"
        )
    if scenario.expected_error_code and error_code != scenario.expected_error_code:
        reasons.append(
            f"expected error_code {scenario.expected_error_code!r}, got {error_code!r}"
        )

    _check_text_expectations(
        json.dumps(body, ensure_ascii=False) + "\n" + response_text,
        token=token,
        expected=_expected_substrings(
            scenario.expected_substrings,
            scenario.fake_only_substrings,
            llm_mode=llm_mode,
        ),
        forbidden=scenario.forbidden_substrings,
        reasons=reasons,
    )

    detail_parts = [f"tool={tool_used}", f"type={response_type}"]

    # Follow-up turns execute sequentially on the exact same thread_id
    for turn_idx, turn in enumerate(scenario.follow_up_turns, start=2):
        turn_resp = await _post_with_retry(
            client,
            "/chat",
            json_payload={"thread_id": thread_id, "message": turn.prompt},
            headers=headers,
            delay_seconds=delay_seconds,
        )
        if turn_resp.status_code != 200:
            reasons.append(
                f"turn {turn_idx}: expected HTTP 200, got {turn_resp.status_code}"
            )
            continue

        turn_body = turn_resp.json()
        turn_tool = turn_body.get("tool_used")
        turn_type = turn_body.get("response_type")
        turn_err = turn_body.get("error_code")
        turn_text = str(turn_body.get("response") or "")

        if turn.expect_no_tool and turn_tool is not None:
            reasons.append(f"turn {turn_idx}: expected no tool, got {turn_tool!r}")
        if turn.expected_tool and turn_tool != turn.expected_tool:
            reasons.append(
                f"turn {turn_idx}: expected tool {turn.expected_tool!r}, got {turn_tool!r}"
            )
        if turn.expected_response_type and turn_type != turn.expected_response_type:
            reasons.append(
                f"turn {turn_idx}: expected response_type {turn.expected_response_type!r}, got {turn_type!r}"
            )
        if turn.expected_error_code and turn_err != turn.expected_error_code:
            reasons.append(
                f"turn {turn_idx}: expected error_code {turn.expected_error_code!r}, got {turn_err!r}"
            )

        turn_reasons: list[str] = []
        _check_text_expectations(
            json.dumps(turn_body, ensure_ascii=False) + "\n" + turn_text,
            token=token,
            expected=_expected_substrings(
                turn.expected_substrings,
                turn.fake_only_substrings,
                llm_mode=llm_mode,
            ),
            forbidden=turn.forbidden_substrings,
            reasons=turn_reasons,
        )
        for reason in turn_reasons:
            reasons.append(f"turn {turn_idx}: {reason}")

    if scenario.follow_up_turns:
        detail_parts.append(f"turns={1 + len(scenario.follow_up_turns)}")

    # HITL proposal must NOT mutate order before explicit approve/reject
    if scenario.proposal_decision is not None:
        proposal = body.get("proposal") or {}
        proposal_id = proposal.get("proposal_id")
        if not proposal_id:
            reasons.append("missing proposal_id in approval_required response")
        else:
            if store_client is not None and scenario.expected_order_statuses:
                for order_id, expected_status in scenario.expected_order_statuses:
                    pre_status = await _fetch_order_status(
                        order_id=order_id,
                        token=token,
                        store_client=store_client,
                    )
                    if (
                        scenario.proposal_decision == "approve"
                        and pre_status == expected_status
                    ):
                        reasons.append(
                            f"order {order_id} mutated before explicit approval"
                        )
                    elif (
                        scenario.proposal_decision == "reject"
                        and pre_status != expected_status
                    ):
                        reasons.append(
                            f"order {order_id} mutated during proposal creation before reject "
                            f"(expected {expected_status!r}, got {pre_status!r})"
                        )

            decision_resp = await client.post(
                f"/approvals/{proposal_id}/{scenario.proposal_decision}",
                headers=headers,
                json={"thread_id": thread_id},
            )
            if decision_resp.status_code != 200:
                reasons.append(
                    f"proposal {scenario.proposal_decision} returned HTTP {decision_resp.status_code}"
                )
            else:
                decision_body = decision_resp.json()
                expected_prop_status = (
                    "APPROVED" if scenario.proposal_decision == "approve" else "REJECTED"
                )
                if decision_body.get("status") != expected_prop_status:
                    reasons.append(
                        f"expected proposal status {expected_prop_status}, got {decision_body.get('status')}"
                    )
            detail_parts.append(f"decision={scenario.proposal_decision}")

    # Verify final order state(s) in Store API; fail loudly if --store-url is missing
    if scenario.expected_order_statuses:
        if store_client is None:
            expected_map = {
                order_id: status for order_id, status in scenario.expected_order_statuses
            }
            reasons.append(
                f"cannot verify final order state(s) {expected_map} without --store-url"
            )
        else:
            for order_id, expected_status in scenario.expected_order_statuses:
                actual_status = await _fetch_order_status(
                    order_id=order_id,
                    token=token,
                    store_client=store_client,
                )
                if actual_status != expected_status:
                    reasons.append(
                        f"expected order {order_id} status "
                        f"{expected_status!r}, got {actual_status!r}"
                    )
                detail_parts.append(f"order_{order_id}={actual_status}")

    return ScenarioResult(
        scenario_id=scenario.scenario_id,
        title=scenario.title,
        passed=not reasons,
        reasons=reasons,
        details=" ".join(detail_parts),
    )


async def run_all_scenarios(
    *,
    live_url: str | None = None,
    store_url: str | None = None,
    llm_mode: str = "fake",
    delay_seconds: float = 0.0,
) -> list[ScenarioResult]:
    """Run every scenario independently and return per-case results."""
    results: list[ScenarioResult] = []
    for scenario in SCENARIOS:
        result = await _run_one_scenario(
            scenario,
            live_url=live_url,
            store_url=store_url,
            llm_mode=llm_mode,
            delay_seconds=delay_seconds,
        )
        results.append(result)
    return results


def _print_report(results: list[ScenarioResult], *, mode_label: str) -> None:
    print(f"ShopHub Evaluation Harness ({mode_label})")
    print("=" * 72)
    for res in results:
        tag = "[PASS]" if res.passed else "[FAIL]"
        suffix = f" ({res.details})" if res.details else ""
        print(f"{tag} {res.scenario_id}: {res.title}{suffix}")
        for reason in res.reasons:
            print(f"       -> {reason}")
    print("=" * 72)
    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    print(f"Cases passed: {passed_count} | Cases failed: {failed_count}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ShopHub end-to-end evaluation scenarios (no blended score)."
    )
    parser.add_argument(
        "--live-url",
        default=None,
        help="Optional live Orchestrator URL (e.g. http://localhost:8000). Defaults to offline in-process stack.",
    )
    parser.add_argument(
        "--store-url",
        default=None,
        help="Store API URL (e.g. http://localhost:8001). Required with --live-url to verify order mutation checks.",
    )
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=None,
        help=(
            "Optional delay in seconds before each /chat or /chat/stream request. "
            "Defaults to 0.0 in fake mode and 4.5 in gemini mode to respect free-tier RPM limits."
        ),
    )
    parser.add_argument(
        "--reset-store",
        action="store_true",
        help="Call POST /admin/reset on --store-url before running live evals (requires ENABLE_TEST_RESET=true on store-api).",
    )
    parser.add_argument(
        "--reset-token",
        default=None,
        help="Optional X-Test-Reset-Token value sent with --reset-store. Defaults to TEST_RESET_TOKEN env var.",
    )
    args = parser.parse_args()

    if args.live_url and not args.store_url:
        print(
            "Warning: --live-url was provided without --store-url; "
            "scenarios requiring Store API state verification will fail instead of being skipped.",
            file=sys.stderr,
        )

    settings = get_settings()
    if args.reset_store:
        if not args.store_url:
            print("Error: --reset-store requires --store-url.", file=sys.stderr)
            return 2
        reset_token = (
            args.reset_token if args.reset_token is not None else settings.TEST_RESET_TOKEN
        )
        try:
            asyncio.run(_reset_live_store(args.store_url, reset_token=reset_token))
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    llm_mode = (
        asyncio.run(_detect_live_llm_mode(args.live_url, settings.LLM_MODE))
        if args.live_url
        else settings.LLM_MODE
    )
    delay_seconds = (
        args.delay_seconds
        if args.delay_seconds is not None
        else (4.5 if llm_mode == "gemini" else 0.0)
    )
    mode_label = (
        f"live={args.live_url}, llm_mode={llm_mode}"
        if args.live_url
        else f"in-process, llm_mode={llm_mode}"
    )
    results = asyncio.run(
        run_all_scenarios(
            live_url=args.live_url,
            store_url=args.store_url,
            llm_mode=llm_mode,
            delay_seconds=delay_seconds,
        )
    )
    _print_report(results, mode_label=mode_label)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
