"""End-to-end ShopHub demo script exercising discovery, chat, SSE, guardrails, and HITL.

Usage:
    # Offline in-process demo (zero API keys, zero running servers):
    python -m scripts.demo

    # Against a running Docker Compose or local stack:
    python -m scripts.demo --orchestrator-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import asyncio
import json

import httpx

from evals.run_eval import _build_inprocess_stack, _parse_sse_events
from shared.config import get_settings


async def _run_demo(client: httpx.AsyncClient, token: str) -> None:
    headers = {"Authorization": f"Bearer {token}"}

    print("1) Discover Orders Sub-Agent Card via Orchestrator (/agent-card)")
    card_resp = await client.get("/agent-card")
    card = card_resp.json()
    print(f"   Agent: {card['name']} v{card['version']} ({card['protocol_binding']})")
    print(f"   Skills: {', '.join(card['skills'])}")

    print("\n2) Standard chat turn — unshipped paid orders (POST /chat)")
    r1 = await client.post(
        "/chat",
        json={
            "thread_id": "demo-main",
            "message": "Which paid orders have not shipped in 3 days?",
        },
        headers=headers,
    )
    print(f"   tool_used={r1.json()['tool_used']} | {r1.json()['response']}")

    print("\n3) Real SSE streaming turn (POST /chat/stream)")
    r_stream = await client.post(
        "/chat/stream",
        json={"thread_id": "demo-stream", "message": "Look up order 1042"},
        headers=headers,
    )
    events = _parse_sse_events(r_stream.text)
    print("   Events:", " -> ".join(name for name, _ in events))
    streamed_text = "".join(
        str(data.get("text") or "") for name, data in events if name == "token"
    )
    print(f"   Streamed answer: {streamed_text}")

    print("\n4) Cross-merchant legacy 200+status:false refusal (order 2001)")
    r_foreign = await client.post(
        "/chat",
        json={"thread_id": "demo-isolation", "message": "Look up order 2001"},
        headers=headers,
    )
    print(
        f"   response_type={r_foreign.json()['response_type']} "
        f"error_code={r_foreign.json()['error_code']} | {r_foreign.json()['response']}"
    )

    print("\n5) Prompt-injection neutralization (order 1043 note)")
    r_inj = await client.post(
        "/chat",
        json={"thread_id": "demo-injection", "message": "Look up order 1043"},
        headers=headers,
    )
    print(f"   {r_inj.json()['response']}")

    print("\n6) HITL refund proposal + explicit approve (order 1042)")
    r_prop = await client.post(
        "/chat",
        json={"thread_id": "demo-hitl-approve", "message": "Refund order 1042"},
        headers=headers,
    )
    prop = r_prop.json()["proposal"]
    print(f"   Proposal created: {prop['proposal_id']} ({prop['current_status']} -> {prop['proposed_status']})")
    r_approve = await client.post(
        f"/approvals/{prop['proposal_id']}/approve",
        headers=headers,
        json={"thread_id": "demo-hitl-approve"},
    )
    print(f"   Approve result: status={r_approve.json()['status']} order_status={r_approve.json()['order']['status']}")

    print("\n7) HITL cancel proposal + explicit reject (order 1044)")
    r_cancel = await client.post(
        "/chat",
        json={"thread_id": "demo-hitl-reject", "message": "Cancel order 1044"},
        headers=headers,
    )
    c_prop = r_cancel.json()["proposal"]
    r_reject = await client.post(
        f"/approvals/{c_prop['proposal_id']}/reject",
        headers=headers,
        json={"thread_id": "demo-hitl-reject"},
    )
    print(
        f"   Reject result: status={r_reject.json()['status']} | "
        f"{json.dumps({'proposal_id': c_prop['proposal_id'], 'order_id': 1044})}"
    )


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Run ShopHub end-to-end demo.")
    parser.add_argument(
        "--orchestrator-url",
        default=None,
        help="Optional live Orchestrator URL (e.g. http://localhost:8000). Defaults to offline in-process stack.",
    )
    args = parser.parse_args()

    settings = get_settings()
    token = settings.STORE_TOKEN_MERCHANT_A

    if args.orchestrator_url:
        async with httpx.AsyncClient(
            base_url=args.orchestrator_url, timeout=30.0
        ) as client:
            await _run_demo(client, token)
    else:
        orch_app, _, _ = _build_inprocess_stack()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=orch_app), base_url="http://orchestrator.demo"
        ) as client:
            await _run_demo(client, token)


if __name__ == "__main__":
    asyncio.run(_main())
