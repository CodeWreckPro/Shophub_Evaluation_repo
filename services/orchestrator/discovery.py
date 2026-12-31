"""Official A2A Agent Card discovery for the Orchestrator (no direct imports)."""

from __future__ import annotations

import logging
from urllib.parse import urlparse

import httpx
from a2a.client import A2ACardResolver
from a2a.types.a2a_pb2 import AgentCard
from a2a.utils.constants import AGENT_CARD_WELL_KNOWN_PATH, TransportProtocol

from services.orchestrator.schemas import DiscoveredAgentSummary

logger = logging.getLogger("shophub.orchestrator.discovery")


class AgentDiscoveryError(Exception):
    """Raised when the remote A2A Agent Card cannot be fetched or is invalid."""


class OrdersAgentDiscovery:
    """Discovers and validates the Orders Sub-Agent strictly via its HTTP Agent Card."""

    def __init__(
        self,
        agent_card_url: str,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        parsed = urlparse(agent_card_url)
        if not parsed.scheme or not parsed.netloc:
            raise ValueError(f"Invalid ORDERS_AGENT_CARD_URL: {agent_card_url}")
        self._base_url = f"{parsed.scheme}://{parsed.netloc}"
        self._card_path = parsed.path or AGENT_CARD_WELL_KNOWN_PATH
        self._timeout = timeout_seconds
        self._external_client = http_client
        self._cached_card: AgentCard | None = None

    async def discover(self, *, force_refresh: bool = False) -> AgentCard:
        """Fetch and validate the remote AgentCard over HTTP."""
        if self._cached_card is not None and not force_refresh:
            return self._cached_card

        try:
            if self._external_client is not None:
                resolver = A2ACardResolver(
                    httpx_client=self._external_client,
                    base_url=self._base_url,
                    agent_card_path=self._card_path,
                )
                card = await resolver.get_agent_card()
            else:
                async with httpx.AsyncClient(timeout=self._timeout) as client:
                    resolver = A2ACardResolver(
                        httpx_client=client,
                        base_url=self._base_url,
                        agent_card_path=self._card_path,
                    )
                    card = await resolver.get_agent_card()
        except Exception as exc:
            logger.warning("Failed to discover Orders Agent Card", extra={"base_url": self._base_url})
            raise AgentDiscoveryError(
                "Orders Sub-Agent is currently unavailable for discovery."
            ) from exc

        self._validate_card(card)
        self._cached_card = card
        return card

    @staticmethod
    def _validate_card(card: AgentCard) -> None:
        if not card.name:
            raise AgentDiscoveryError("Discovered Agent Card is missing a name.")
        jsonrpc_interfaces = [
            iface
            for iface in card.supported_interfaces
            if iface.protocol_binding == TransportProtocol.JSONRPC and iface.url
        ]
        if not jsonrpc_interfaces:
            raise AgentDiscoveryError(
                "Discovered Agent Card does not advertise a JSONRPC interface."
            )
        if not card.skills:
            raise AgentDiscoveryError("Discovered Agent Card advertises no skills.")

    @staticmethod
    def summarize(card: AgentCard) -> DiscoveredAgentSummary:
        iface = next(
            i
            for i in card.supported_interfaces
            if i.protocol_binding == TransportProtocol.JSONRPC
        )
        return DiscoveredAgentSummary(
            name=card.name,
            version=card.version,
            description=card.description,
            rpc_url=iface.url,
            protocol_binding=iface.protocol_binding,
            streaming=bool(card.capabilities.streaming),
            skills=[skill.id for skill in card.skills],
        )

    def clear_cache(self) -> None:
        self._cached_card = None
