"""Async HTTP client for the mock ShopHub Store API.

Forwards the caller's original bearer token unchanged on every request.
Never logs bearer tokens, customer emails, or customer phone numbers.
Properly treats legacy HTTP 200 + {"status": false} lookup responses as failures.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

logger = logging.getLogger("shophub.orders_agent.store_client")


class StoreAPIError(Exception):
    """Base exception for Store API failures."""

    def __init__(self, message: str, error_code: str = "store_error") -> None:
        self.error_code = error_code
        super().__init__(message)


class StoreAuthError(StoreAPIError):
    """HTTP 401 — invalid or missing bearer token."""

    def __init__(self, message: str = "Authentication failed against Store API.") -> None:
        super().__init__(message, error_code="unauthorized")


class StoreForbiddenError(StoreAPIError):
    """HTTP 403 or null merchant — caller token has no merchant scope."""

    def __init__(
        self, message: str = "Caller token is not associated with any merchant."
    ) -> None:
        super().__init__(message, error_code="forbidden_no_merchant")


class StoreNotFoundError(StoreAPIError):
    """Missing or cross-merchant order (including legacy HTTP 200 status=false)."""

    def __init__(self, message: str = "Order not found.") -> None:
        super().__init__(message, error_code="not_found")


class StoreConflictError(StoreAPIError):
    """HTTP 409 — invalid order state transition."""

    def __init__(self, message: str = "Order state does not allow this action.") -> None:
        super().__init__(message, error_code="invalid_state")


class StoreUnavailableError(StoreAPIError):
    """Network timeout, connection error, or unexpected 5xx response."""

    def __init__(self, message: str = "Store API is temporarily unavailable.") -> None:
        super().__init__(message, error_code="store_unavailable")


class StoreAPIClient:
    """Thin async client that forwards the caller's bearer token unchanged."""

    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 15.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_seconds
        self._external_client = http_client

    def _headers(self, bearer_token: str) -> dict[str, str]:
        return {"Authorization": f"Bearer {bearer_token}"}

    async def _request(
        self,
        method: str,
        path: str,
        bearer_token: str,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        url = f"{self._base_url}{path}"
        try:
            if self._external_client is not None:
                return await self._external_client.request(
                    method,
                    url,
                    headers=self._headers(bearer_token),
                    params=params,
                    json=json_body,
                    timeout=self._timeout,
                )
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                return await client.request(
                    method,
                    url,
                    headers=self._headers(bearer_token),
                    params=params,
                    json=json_body,
                )
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RequestError) as exc:
            logger.warning("Store API request error", extra={"method": method, "path": path})
            raise StoreUnavailableError() from exc

    @staticmethod
    def _raise_for_common_errors(response: httpx.Response) -> None:
        if response.status_code == 401:
            raise StoreAuthError()
        if response.status_code == 403:
            raise StoreForbiddenError()
        if response.status_code == 404:
            raise StoreNotFoundError()
        if response.status_code == 409:
            detail = "Order state does not allow this action."
            try:
                body = response.json()
                if isinstance(body, dict) and body.get("detail"):
                    detail = str(body["detail"])
            except ValueError:
                pass
            raise StoreConflictError(detail)
        if response.status_code >= 500:
            raise StoreUnavailableError()
        if response.status_code >= 400:
            raise StoreAPIError(
                f"Store API rejected the request (HTTP {response.status_code}).",
                error_code="bad_request",
            )

    async def get_auth_me(self, bearer_token: str) -> dict[str, Any]:
        """Resolve caller identity and merchant from Store API GET /auth/me."""
        response = await self._request("GET", "/auth/me", bearer_token)
        self._raise_for_common_errors(response)
        return dict(response.json())

    async def list_orders(
        self, bearer_token: str, status: str | None = None
    ) -> list[dict[str, Any]]:
        """List caller's merchant orders with optional status filter."""
        params = {"status": status.upper()} if status else None
        response = await self._request("GET", "/orders", bearer_token, params=params)
        self._raise_for_common_errors(response)
        data = response.json()
        if not isinstance(data, list):
            raise StoreAPIError("Unexpected response format from Store API.")
        return data

    async def lookup_order(self, bearer_token: str, order_id: int) -> dict[str, Any]:
        """Lookup a single order via the legacy HTTP 200 envelope endpoint.

        CRITICAL: Inspects JSON `status` boolean. HTTP 200 with `status: false`
        is ALWAYS treated as StoreNotFoundError.
        """
        response = await self._request(
            "GET",
            "/orders/lookup",
            bearer_token,
            params={"id": order_id},
        )
        self._raise_for_common_errors(response)
        try:
            body = response.json()
        except ValueError as exc:
            raise StoreAPIError("Invalid JSON received from Store API lookup.") from exc

        if not isinstance(body, dict) or body.get("status") is not True:
            message = (
                str(body.get("message", "Order not found."))
                if isinstance(body, dict)
                else "Order not found."
            )
            raise StoreNotFoundError(message)

        order = body.get("order")
        if not isinstance(order, dict):
            raise StoreAPIError("Lookup succeeded without order payload.")
        return order

    async def refund_order(self, bearer_token: str, order_id: int) -> dict[str, Any]:
        """Execute a refund on the Store API (called ONLY after explicit approval)."""
        response = await self._request(
            "POST",
            "/orders/refund",
            bearer_token,
            json_body={"id": order_id},
        )
        self._raise_for_common_errors(response)
        return dict(response.json())

    async def cancel_order(self, bearer_token: str, order_id: int) -> dict[str, Any]:
        """Execute a cancellation on the Store API (called ONLY after explicit approval)."""
        response = await self._request(
            "POST",
            "/orders/cancel",
            bearer_token,
            json_body={"id": order_id},
        )
        self._raise_for_common_errors(response)
        return dict(response.json())
