"""LangGraph workflow definition for the ShopHub Orchestrator (with HITL interrupt)."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from services.orchestrator.a2a_client import OrdersA2AClient
from services.orchestrator.model_factory import OrchestratorModel
from services.orchestrator.nodes import OrchestratorNodes
from services.orchestrator.state import OrchestratorState


def _route_after_classify(state: OrchestratorState) -> str:
    if state.get("planned_action"):
        return "call_orders_agent_via_a2a"
    return "generate_answer"


def _route_after_a2a(state: OrchestratorState) -> str:
    if state.get("error"):
        return "explain_error"
    tool_result = state.get("tool_result") or {}
    if tool_result.get("result_type") == "proposal":
        return "await_human_approval"
    return "generate_answer"


def build_orchestrator_graph(
    *,
    model: OrchestratorModel,
    a2a_client: OrdersA2AClient,
    checkpointer: Any | None = None,
) -> Any:
    """Compile the ShopHub Orchestrator StateGraph with interrupt/resume support."""
    nodes = OrchestratorNodes(model=model, a2a_client=a2a_client)
    graph = StateGraph(OrchestratorState)

    graph.add_node("receive_message", nodes.receive_message)
    graph.add_node("classify_intent", nodes.classify_intent)
    graph.add_node("call_orders_agent_via_a2a", nodes.call_orders_agent_via_a2a)
    graph.add_node("generate_answer", nodes.generate_answer)
    graph.add_node("await_human_approval", nodes.await_human_approval)
    graph.add_node("execute_approval_decision", nodes.execute_approval_decision)
    graph.add_node("explain_error", nodes.explain_error)

    graph.add_edge(START, "receive_message")
    graph.add_edge("receive_message", "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        _route_after_classify,
        {
            "call_orders_agent_via_a2a": "call_orders_agent_via_a2a",
            "generate_answer": "generate_answer",
        },
    )
    graph.add_conditional_edges(
        "call_orders_agent_via_a2a",
        _route_after_a2a,
        {
            "explain_error": "explain_error",
            "await_human_approval": "await_human_approval",
            "generate_answer": "generate_answer",
        },
    )
    graph.add_edge("await_human_approval", "execute_approval_decision")
    graph.add_edge("execute_approval_decision", END)
    graph.add_edge("generate_answer", END)
    graph.add_edge("explain_error", END)

    resolved_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return graph.compile(checkpointer=resolved_checkpointer)
