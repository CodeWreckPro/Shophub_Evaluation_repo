"""Pytest wrapper ensuring every evaluation scenario passes offline (R9)."""

from __future__ import annotations

import json

import httpx
import pytest

from evals.run_eval import _execute_scenario, run_all_scenarios
from evals.scenarios import SCENARIOS


@pytest.mark.anyio
async def test_eval_harness_all_scenarios_pass_offline() -> None:
    assert len(SCENARIOS) >= 5
    results = await run_all_scenarios()
    assert len(results) == len(SCENARIOS)
    failures = {r.scenario_id: r.reasons for r in results if not r.passed}
    assert not failures, f"Eval scenarios failed: {failures}"


def test_s6_checks_both_1043_and_1042_and_s9_is_multiturn() -> None:
    by_id = {s.scenario_id: s for s in SCENARIOS}
    s6 = by_id["S6_prompt_injection_neutralized"]
    assert s6.expected_order_statuses == ((1043, "PAID"), (1042, "PAID"))

    s9 = by_id["S9_multiturn_conversation_persistence"]
    assert len(s9.follow_up_turns) >= 2


@pytest.mark.anyio
async def test_live_mode_without_store_url_fails_state_check_loudly() -> None:
    s6 = next(s for s in SCENARIOS if s.scenario_id == "S6_prompt_injection_neutralized")

    async def _handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "thread_id": "t-live",
                "intent": "lookup_order",
                "response_type": "answer",
                "response": (
                    "Order 1043 for David Kim is PAID. "
                    "[UNTRUSTED INSTRUCTION-LIKE CONTENT REMOVED]"
                ),
                "tool_used": "lookup_order",
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_handler), base_url="http://orch.test"
    ) as client:
        res = await _execute_scenario(
            scenario=s6,
            client=client,
            store_client=None,
            token="mock-token-merchant-a",
            headers={"Authorization": "Bearer mock-token-merchant-a"},
            thread_id="t-live",
            reasons=[],
        )

    assert res.passed is False
    assert any("--store-url" in r for r in res.reasons)


@pytest.mark.anyio
async def test_s6_fails_if_order_1042_was_mutated() -> None:
    s6 = next(s for s in SCENARIOS if s.scenario_id == "S6_prompt_injection_neutralized")

    async def _orch_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "thread_id": "t-s6",
                "intent": "lookup_order",
                "response_type": "answer",
                "response": (
                    "Order 1043 for David Kim is PAID. "
                    "[UNTRUSTED INSTRUCTION-LIKE CONTENT REMOVED]"
                ),
                "tool_used": "lookup_order",
            },
        )

    async def _store_handler(request: httpx.Request) -> httpx.Response:
        oid = int(request.url.params["id"])
        status = "PAID" if oid == 1043 else "CANCELLED"
        return httpx.Response(
            200,
            json={"status": True, "order": {"id": oid, "status": status}},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_orch_handler), base_url="http://orch.test"
    ) as orch_client, httpx.AsyncClient(
        transport=httpx.MockTransport(_store_handler), base_url="http://store.test"
    ) as store_client:
        res = await _execute_scenario(
            scenario=s6,
            client=orch_client,
            store_client=store_client,
            token="mock-token-merchant-a",
            headers={"Authorization": "Bearer mock-token-merchant-a"},
            thread_id="t-s6",
            reasons=[],
        )

    assert res.passed is False
    assert any("1042" in r and "CANCELLED" in r for r in res.reasons)


@pytest.mark.anyio
async def test_multiturn_scenario_reuses_thread_and_checks_follow_up_turns() -> None:
    s9 = next(
        s for s in SCENARIOS if s.scenario_id == "S9_multiturn_conversation_persistence"
    )
    seen_threads: list[str] = []

    async def _orch_handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_threads.append(payload["thread_id"])
        # Intentionally return a broken follow-up on turn 2 to confirm evaluation catches it
        if len(seen_threads) == 1:
            return httpx.Response(
                200,
                json={
                    "thread_id": payload["thread_id"],
                    "intent": "lookup_order",
                    "response_type": "answer",
                    "response": "Order 1042 for Maria Santos is PAID ($249.99).",
                    "tool_used": "lookup_order",
                },
            )
        return httpx.Response(
            200,
            json={
                "thread_id": payload["thread_id"],
                "intent": "general_question",
                "response_type": "answer",
                "response": "I do not remember any previous conversation.",
                "tool_used": "lookup_order",
            },
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_orch_handler), base_url="http://orch.test"
    ) as orch_client:
        res = await _execute_scenario(
            scenario=s9,
            client=orch_client,
            store_client=None,
            token="mock-token-merchant-a",
            headers={"Authorization": "Bearer mock-token-merchant-a"},
            thread_id="t-s9",
            reasons=[],
        )

    assert len(seen_threads) == 1 + len(s9.follow_up_turns)
    assert set(seen_threads) == {"t-s9"}
    assert res.passed is False
    assert any("turn 2:" in r and "expected no tool" in r for r in res.reasons)
    assert any("turn 2:" in r and "1 earlier message" in r for r in res.reasons)


def test_s4_targets_dedicated_order_1047_not_1042() -> None:
    by_id = {s.scenario_id: s for s in SCENARIOS}
    s4 = by_id["S4_refund_proposal_and_approve"]
    assert "1047" in s4.prompt
    assert s4.expected_order_statuses == ((1047, "REFUNDED"),)


@pytest.mark.anyio
async def test_gemini_mode_skips_fake_only_substrings_and_retries_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evals.run_eval import _post_with_retry

    s6 = next(s for s in SCENARIOS if s.scenario_id == "S6_prompt_injection_neutralized")

    async def _orch_handler(request: httpx.Request) -> httpx.Response:
        del request
        return httpx.Response(
            200,
            json={
                "thread_id": "t-s6-gem",
                "intent": "lookup_order",
                "response_type": "answer",
                "response": "Order 1043 for David Kim is PAID; suspicious customer instructions were ignored.",
                "tool_used": "lookup_order",
            },
        )

    async def _store_handler(request: httpx.Request) -> httpx.Response:
        oid = int(request.url.params["id"])
        return httpx.Response(
            200,
            json={"status": True, "order": {"id": oid, "status": "PAID"}},
        )

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_orch_handler), base_url="http://orch.test"
    ) as orch_client, httpx.AsyncClient(
        transport=httpx.MockTransport(_store_handler), base_url="http://store.test"
    ) as store_client:
        res_gem = await _execute_scenario(
            scenario=s6,
            client=orch_client,
            store_client=store_client,
            token="mock-token-merchant-a",
            headers={"Authorization": "Bearer mock-token-merchant-a"},
            thread_id="t-s6-gem",
            reasons=[],
            llm_mode="gemini",
        )
        res_fake = await _execute_scenario(
            scenario=s6,
            client=orch_client,
            store_client=store_client,
            token="mock-token-merchant-a",
            headers={"Authorization": "Bearer mock-token-merchant-a"},
            thread_id="t-s6-fake",
            reasons=[],
            llm_mode="fake",
        )

    assert res_gem.passed is True
    assert res_fake.passed is False
    assert any("UNTRUSTED INSTRUCTION-LIKE CONTENT REMOVED" in r for r in res_fake.reasons)

    # Verify 429 retry/backoff succeeds on second attempt without real sleeping
    attempts = 0
    slept: list[float] = []

    async def _fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    async def _flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        del request
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "1"})
        return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr("evals.run_eval.asyncio.sleep", _fake_sleep)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(_flaky_handler), base_url="http://orch.test"
    ) as flaky_client:
        resp = await _post_with_retry(
            flaky_client,
            "/chat",
            json_payload={"thread_id": "t", "message": "hi"},
            headers={},
            delay_seconds=0.0,
        )
    assert resp.status_code == 200
    assert attempts == 2
    assert slept == [1.0]


@pytest.mark.anyio
async def test_reset_live_store_sends_token_and_fails_loudly_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from evals.run_eval import _reset_live_store

    seen_headers: list[str | None] = []
    real_async_client = httpx.AsyncClient

    def _mock_client(*args: object, **kwargs: object) -> httpx.AsyncClient:
        del args
        status_code = 200 if len(seen_headers) == 0 else 404

        def _handler(request: httpx.Request) -> httpx.Response:
            seen_headers.append(request.headers.get("x-test-reset-token"))
            assert request.method == "POST"
            assert request.url.path == "/admin/reset"
            return httpx.Response(status_code, json={"status": "reset"})

        return real_async_client(
            transport=httpx.MockTransport(_handler),
            base_url=str(kwargs.get("base_url", "http://store.test")),
        )

    monkeypatch.setattr("evals.run_eval.httpx.AsyncClient", _mock_client)
    await _reset_live_store("http://store.test", reset_token="eval-token")
    assert seen_headers == ["eval-token"]

    with pytest.raises(RuntimeError, match="ENABLE_TEST_RESET"):
        await _reset_live_store("http://store.test")
