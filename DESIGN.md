# ShopHub AI Order Support — Design Document

## 1. Architecture

```text
                       Caller (curl / demo / eval)
                      Authorization: Bearer <token>
                                    |
                                    v
        +-------------------------------------------------------+
        |         Orchestrator Service (:8000, FastAPI)         |
        |  GET  /health               GET /agent-card           |
        |  POST /chat                 POST /chat/stream (SSE)   |
        |  GET  /approvals/{id}       POST /approvals/{id}/     |
        |                                  approve | reject     |
        |                                                       |
        |  [LangGraph StateGraph]                               |
        |    receive_message -> classify_intent                 |
        |      |-> generate_answer -> END                       |
        |      |-> call_orders_agent_via_a2a                    |
        |            |-> generate_answer -> END                 |
        |            |-> explain_error -> END                   |
        |            |-> await_human_approval (interrupt)       |
        |                  -> execute_approval_decision -> END  |
        |                                                       |
        |  get_chat_model(): FakeShopHubLLM | gemini-3.5-flash-lite
        |  Token scope: ContextVar (never stored in state/DB)   |
        +-------------+-------------------------+---------------+
                      |                         |
       A2A 1.0 JSON-RPC 2.0               PostgreSQL (:5432)
       GET /.well-known/agent-card.json   - AsyncPostgresSaver (4 tables)
       Authorization forwarded unchanged  - pending_approvals
                      |                   - thread_owners
                      v
        +-------------------------------------------------------+
        |       Orders Sub-Agent (:8002, FastAPI + a2a-sdk)     |
        |  8 skills | _RedactedCredential in ServerCallContext  |
        |  Allowlist PII stripping + note injection sanitizer   |
        |  ProposalStore (in-memory, TTL-bounded, locked)       |
        +-------------------------+-----------------------------+
                                  |
                     HTTP + forwarded Bearer token
                                  v
        +-------------------------------------------------------+
        |        Mock Store API (:8001, FastAPI)                |
        |  GET  /health        GET  /auth/me                    |
        |  GET  /orders        GET  /orders/lookup?id= (legacy  |
        |                           HTTP 200 status:false)      |
        |  POST /orders/refund POST /orders/cancel              |
        |  POST /admin/reset (disabled unless ENABLE_TEST_RESET)|
        |  3 merchants (16 orders) + 1 unassigned token (403)   |
        +-------------------------------------------------------+
```

- **Strict service boundary:** `services/orchestrator` has zero imports from `services/orders_agent` or `services/store_api`. All order operations cross HTTP/A2A 1.0.
- **Credential-free state:** `OrchestratorState` (`services/orchestrator/state.py`) stores only messages, `merchant_context`, intent, sanitized tool payloads, and proposal metadata — never bearer tokens.

## 2. Flow of One Turn

1. **Authenticate & isolate thread (fail closed):** Orchestrator extracts the bearer token, forwards it to `GET /auth/me` on the Store API, rejects missing/invalid (`401`) or unassigned (`403`) tokens, and calls `thread_owners` in PostgreSQL (`INSERT ... ON CONFLICT DO NOTHING` + owner check) so another merchant cannot reuse a `thread_id`.
2. **Pre-filter user input:** `redact_pii()` scrubs emails and phone numbers from the incoming message. Bare free-text confirmations (`"yes"`, `"ok"`, `"approve"`, `"reject"`, etc.) return a hint directing callers to `POST /approvals/{proposal_id}/approve|reject` without clearing any active LangGraph interrupt.
3. **Classify & strip untrusted args:** `classify_intent` routes either to `generate_answer` or to one of the 6 non-approval order actions (`ALLOWED_ORDER_ACTIONS`). Any spoofed `merchant_id` or token fields emitted by the model are discarded; only `{status, order_id, customer_name, days}` pass through.
4. **Discover & invoke Orders Sub-Agent over A2A 1.0:** `call_orders_agent_via_a2a` discovers/caches the remote Agent Card (`/.well-known/agent-card.json`), validates the skill is advertised, and sends a JSON-RPC 2.0 `SendMessageRequest` with the caller's bearer token attached per request in `ClientCallContext.service_parameters`. On the server side, `BearerAuthContextBuilder` wraps the header in `_RedactedCredential` so `repr`/`str`/`DEBUG` logs print `<REDACTED>`.
5. **Handle legacy errors & sanitize tool data:** `StoreAPIClient` maps HTTP `200` `{"status": false}` from `/orders/lookup` to `StoreNotFoundError`. Orders Agent projects orders onto `SanitizedOrder` (explicit allowlist dropping `customer_email`/`customer_phone`), strips zero-width Unicode characters, and replaces instruction-like customer note text with `[UNTRUSTED INSTRUCTION-LIKE CONTENT REMOVED]`. Orchestrator runs `sanitize_untrusted_data()` again on the A2A artifact before state storage or model invocation (also normalizing protobuf float-encoded ints like `1042.0`).
6. **Stream response or pause for HITL approval:**
   - **Read/error turns:** `streaming.py` consumes `graph.astream_events(..., version="v2")` to emit `message_started`, `agent_started`, `tool_started`, `tool_finished`, optional `error`, chunked `token` frames, and `done`. Errors return safe explanations without leaking cross-merchant details.
   - **Refund/cancel turns:** `await_human_approval` calls native LangGraph `interrupt()`. The proposal is persisted to `pending_approvals` and returned as `approval_required` (HTTP JSON or SSE event). No Store API mutation occurs yet.
   - **Explicit approval/rejection:** `POST /approvals/{proposal_id}/approve|reject` acquires a per-proposal `asyncio.Lock`, validates merchant ownership/thread/expiry/PENDING status, resumes the interrupted graph via `Command(resume=...)` (or calls A2A directly if no interrupt snapshot remains), executes `approve_proposal` or `reject_proposal` once, and atomically updates `pending_approvals` with `WHERE status = 'PENDING'`.
7. **Clear request credential:** The `ContextVar` storing the bearer token is reset in `finally:` on every path (including client disconnect/cancellation).

## 3. Key Trade-Offs & Rationale

- **Official `a2a-sdk==1.4.1` over hand-rolled JSON-RPC:** Real protocol compliance caught genuine integration issues — `a2a-version` header handling, initial task enqueueing, protobuf `Struct` float encoding of integer IDs, and `DEBUG`-level credential logging (mitigated with `_RedactedCredential`). Higher setup cost than a plain HTTP POST wrapper, but meaningfully more realistic.
- **Native LangGraph `interrupt()` + separate `pending_approvals` table:** Pairing `AsyncPostgresSaver` with a dedicated merchant-indexed `pending_approvals` table supports fast `GET /approvals/{id}` lookups, expiry checks, and atomic single-use transitions via SQL `WHERE status = 'PENDING'` while keeping LangGraph checkpoints minimal.
- **Chunked SSE from finalized answers:** Both `FakeShopHubLLM` and `GeminiModelAdapter` return complete grounded strings after tool execution, so `streaming.py` pairs real `astream_events(v2)` lifecycle events (`tool_started`, `tool_finished`, `approval_required`) with word-chunked `token` frames. This guarantees full PII redaction before any token leaves the server, at the cost of higher time-to-first-token in live Gemini mode.
- **Shared multi-stage Dockerfile:** `store-api`, `orders-agent`, and `orchestrator` share one slim non-root (`uid 10001`) image with distinct `uvicorn` commands in `docker-compose.yml`. Faster builds and uniform dependency pins (`services/requirements.txt`) at the cost of a slightly larger container image for the small Store API.
- **Realistic fake LLM behind `get_chat_model()`:** `FakeShopHubLLM` performs rule-based intent routing and grounded formatting over real A2A tool responses rather than returning stub strings, allowing offline tests and evals to catch real bugs in routing, legacy envelopes, injection handling, PII leakage, and HITL state transitions.
- **Safe `langchain-google-genai>=4.x` block extraction:** `extract_response_text()` parses structured content block lists instead of calling `str(response.content)`, preventing metadata/signature leaks into JSON parsing or user replies.
- **Unified `services/requirements.txt`:** Placed under `services/` rather than repo root so Node-based preview environments do not attempt to invoke a missing system `pip3`.

## 4. What Was Cut and Why

- **Out-of-scope features excluded:** No web UI, user registration, OAuth, real payment processing, RAG/vector DB, or multi-provider LLM abstraction. Focus stayed on R0–R11 correctness, tenant isolation, guardrails, A2A, HITL, streaming, and persistence.
- **In-memory `OrderStore` and `ProposalStore`:** Only the Orchestrator persists to PostgreSQL (`AsyncPostgresSaver`, `pending_approvals`, `thread_owners`). Restarting `orchestrator` preserves full conversation history and pending proposals, but restarting `orders-agent` drops its in-memory `ProposalStore` and restarting `store-api` resets seed orders. Moving both stores to PostgreSQL was cut to keep the mock backend small and focus engineering time on the agent layer.
- **No mutation idempotency keys on Store API:** Double-approval is blocked at both `ApprovalRegistry` (lock + SQL `WHERE status = 'PENDING'`) and `ProposalStore`, but there is no persistent idempotency-key header on `POST /orders/refund|cancel` across network retries.
- **Stretch goals S1–S4 omitted:** Prioritized complete R0–R11 implementation, adversarial tests, and the 9-scenario eval harness over partial stretch features.
- **Preview wrapper files:** `server.js`, `package.json`, and `metadata.json` exist solely for the Node-based workspace preview environment; they are excluded from the Python Docker image via `.dockerignore`.
- **Live Docker/PostgreSQL execution in sandbox & VCS history:** The build environment lacks Docker and a running PostgreSQL server, so live DB tests are gated behind `SHOPHUB_RUN_LIVE_PG_TESTS=1` rather than faked; static YAML/Dockerfile checks (`tests/test_docker_config.py`) and mock-backed persistence contract tests run in `pytest`. Also note this workspace snapshot has no `.git` directory; reviewers should verify the real commit history on the submitted Git repository.

## 5. Rough Cost & Latency Estimates per Turn

*Estimates only — not benchmarked in this offline container. Actual Gemini pricing and latency vary by region, prompt length, and quota tier.*

| Turn Type / Mode | Calls & Approximate Tokens | Est. Cost / Turn | Est. Latency / Turn |
|---|---|---|---|
| **Read turn (`gemini-3.5-flash-lite`)** | 2 LLM calls + 1 A2A hop + 1 Store API call (~1,000–2,000 in / ~150–350 out) | ~$0.0005–$0.0015 | ~1.2–3.0 s (LLM-dominated; local hops <30 ms) |
| **Proposal turn (`gemini-3.5-flash-lite`)** | 2 LLM calls + 1 A2A hop + lookup & proposal create | ~$0.0005–$0.0015 | ~1.2–2.8 s |
| **Approve / reject endpoint** | 0 LLM calls + 1 A2A hop + 1 Store API write + 1 PG update | $0 (LLM) | ~30–120 ms |
| **Any turn (`LLM_MODE=fake`)** | 0 external calls; full LangGraph → A2A → Store API path | $0 | ~10–40 ms in-process |

## 6. What I Would Do With Another Week

1. **PostgreSQL durability across all three services:** Persist `orders-agent`'s `ProposalStore` and `store-api`'s orders in PostgreSQL, add idempotency keys on `POST /orders/refund` and `/orders/cancel`, and handle orphaned proposals cleanly on cross-service restarts.
2. **End-to-end correlation IDs (S3) & per-merchant metering (S2):** Generate a request ID at the Orchestrator, propagate it over A2A metadata and HTTP headers, emit structured JSON logs, and add token/cost usage counters plus per-merchant rate limiting.
3. **True provider token streaming:** Stream partial chunks directly from `ChatGoogleGenerativeAI.astream()` through a windowed/buffered PII redactor so users see first tokens faster without risking split-token email/phone leaks.
4. **Automated CI pipeline:** Run `pytest`, `python -m evals.run_eval`, `docker compose up --build`, and `SHOPHUB_RUN_LIVE_PG_TESTS=1` against an ephemeral Postgres service on every PR, plus a scheduled live-Gemini eval job.
5. **Production deployment sketch (S1):** Add OpenTofu/Terraform manifests for ECS Fargate + ALB + Secrets Manager, least-privilege DB roles (`RUN_DB_MIGRATIONS=false` + `scripts/init_db.py`), strict service-to-service network isolation, and mTLS/signed workload identity.
6. **Expanded adversarial red-team evals:** Cover multi-turn indirect prompt injections, obfuscated/encoded PII, concurrent approve/reject races against live PostgreSQL row locks, and real-LLM eval runs.

## 7. AI Coding Assistant Disclosure

An AI coding assistant was used to support the implementation and development of this repository. The overall system design, architecture, technical decisions, and security boundaries were conceptualised and owned by me. AI assistance was leveraged to accelerate development, implementation, testing, and documentation. All generated code and outputs were reviewed, validated, and verified by me to ensure correctness, consistency with the intended architecture, and compliance with the project requirements.
