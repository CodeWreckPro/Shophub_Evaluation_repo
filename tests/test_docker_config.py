"""Static validation tests for Dockerfile, docker-compose.yml, and root requirements.txt."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_multistage_nonroot_and_healthcheck() -> None:
    content = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "AS builder" in content
    assert "AS runtime" in content
    assert "useradd" in content
    assert "USER appuser" in content
    assert "HEALTHCHECK" in content
    assert "requirements.txt" in content


def test_docker_compose_topology_healthchecks_and_env() -> None:
    data = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = data["services"]
    assert set(services.keys()) == {
        "postgres",
        "store-api",
        "orders-agent",
        "orchestrator",
    }

    # Every service must define a healthcheck
    for svc_name, svc in services.items():
        assert "healthcheck" in svc, f"Missing healthcheck for {svc_name}"

    # Persistent volume for PostgreSQL
    assert "shophub_pgdata" in data["volumes"]

    # Dependency readiness conditions
    assert services["orders-agent"]["depends_on"]["store-api"]["condition"] == "service_healthy"
    orch_deps = services["orchestrator"]["depends_on"]
    for dep in ("postgres", "store-api", "orders-agent"):
        assert orch_deps[dep]["condition"] == "service_healthy"

    # Container DNS wiring & safe default fake mode (fixed internal container ports)
    orch_env = services["orchestrator"]["environment"]
    assert "@postgres:5432/" in orch_env["DATABASE_URL"]
    assert orch_env["STORE_API_URL"] == "http://store-api:8001"
    assert orch_env["ORDERS_AGENT_URL"] == "http://orders-agent:8002"
    assert orch_env["ORDERS_AGENT_CARD_URL"] == "http://orders-agent:8002/.well-known/agent-card.json"
    assert orch_env["ORCHESTRATOR_URL"] == "http://orchestrator:8000"
    assert orch_env["LLM_MODE"] == "${LLM_MODE:-fake}"
    assert orch_env["GOOGLE_API_KEY"] == "${GOOGLE_API_KEY:-}"

    orders_env = services["orders-agent"]["environment"]
    assert orders_env["STORE_API_URL"] == "http://store-api:8001"
    assert orders_env["ORDERS_AGENT_URL"] == "http://orders-agent:8002"
    assert orders_env["ORDERS_AGENT_CARD_URL"] == "http://orders-agent:8002/.well-known/agent-card.json"


def test_unified_requirements_pins_core_packages() -> None:
    assert not (ROOT / "requirements.txt").exists()
    req = (ROOT / "services" / "requirements.txt").read_text(encoding="utf-8")
    for expected in (
        "fastapi==",
        "uvicorn[standard]==",
        "pydantic==2.14.4",
        "a2a-sdk[http-server]==1.4.1",
        "langgraph==1.3.6",
        "langgraph-checkpoint-postgres==3.3.1",
        "psycopg[binary,pool]==3.3.11",
        "langchain-google-genai==4.6.1",
        "pytest==",
    ):
        assert expected in req, f"Missing {expected} in services/requirements.txt"
