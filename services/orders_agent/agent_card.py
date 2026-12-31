"""Official Google A2A Agent Card definition for the ShopHub Orders Sub-Agent."""

from __future__ import annotations

from a2a.types.a2a_pb2 import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
)
from a2a.utils.constants import PROTOCOL_VERSION_CURRENT, TransportProtocol

DEFAULT_MODES = ["application/json", "text/plain"]


def build_orders_agent_card(base_url: str, rpc_path: str = "/") -> AgentCard:
    """Construct the A2A Protocol 1.0 AgentCard describing all 8 implemented skills."""
    rpc_url = f"{base_url.rstrip('/')}{rpc_path}"
    return AgentCard(
        name="ShopHub Orders Agent",
        description=(
            "Domain sub-agent owning merchant-scoped order queries, safe "
            "refund/cancellation proposals, and approved proposal execution "
            "against the ShopHub Store API."
        ),
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=rpc_url,
                protocol_binding=TransportProtocol.JSONRPC,
                protocol_version=PROTOCOL_VERSION_CURRENT,
            )
        ],
        capabilities=AgentCapabilities(
            streaming=True,
            push_notifications=False,
            extended_agent_card=False,
        ),
        default_input_modes=DEFAULT_MODES,
        default_output_modes=DEFAULT_MODES,
        skills=[
            AgentSkill(
                id="list_orders",
                name="List Orders",
                description="List orders scoped to the authenticated merchant with optional status filtering.",
                tags=["orders", "list", "read"],
                examples=['{"action": "list_orders", "status": "PAID"}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
            AgentSkill(
                id="lookup_order",
                name="Lookup Order",
                description="Look up a single order by ID, correctly handling legacy HTTP 200 status=false responses.",
                tags=["orders", "lookup", "read"],
                examples=['{"action": "lookup_order", "order_id": 1042}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
            AgentSkill(
                id="find_customer_orders",
                name="Find Customer Orders",
                description="Search orders by customer name within the authenticated merchant store.",
                tags=["orders", "customer", "search"],
                examples=['{"action": "find_customer_orders", "customer_name": "Maria"}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
            AgentSkill(
                id="find_unshipped_paid_orders",
                name="Find Unshipped Paid Orders",
                description="Find PAID orders older than the specified number of days that have not yet shipped.",
                tags=["orders", "unshipped", "paid"],
                examples=['{"action": "find_unshipped_paid_orders", "days": 3}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
            AgentSkill(
                id="propose_refund",
                name="Propose Refund",
                description="Validate eligibility and create a pending refund proposal without executing the refund.",
                tags=["orders", "refund", "proposal", "hitl"],
                examples=['{"action": "propose_refund", "order_id": 1042, "thread_id": "conv-1"}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
            AgentSkill(
                id="propose_cancel",
                name="Propose Cancellation",
                description="Validate eligibility and create a pending cancellation proposal without cancelling the order.",
                tags=["orders", "cancel", "proposal", "hitl"],
                examples=['{"action": "propose_cancel", "order_id": 1044, "thread_id": "conv-1"}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
            AgentSkill(
                id="approve_proposal",
                name="Approve Pending Proposal",
                description="Execute an owned, unexpired pending refund or cancellation proposal exactly once.",
                tags=["orders", "approval", "execute", "hitl"],
                examples=['{"action": "approve_proposal", "proposal_id": "prop-123", "thread_id": "conv-1"}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
            AgentSkill(
                id="reject_proposal",
                name="Reject Pending Proposal",
                description="Reject an owned pending proposal without executing any order mutation.",
                tags=["orders", "reject", "hitl"],
                examples=['{"action": "reject_proposal", "proposal_id": "prop-123", "thread_id": "conv-1"}'],
                input_modes=DEFAULT_MODES,
                output_modes=DEFAULT_MODES,
            ),
        ],
    )
