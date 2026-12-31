"""FastAPI application for the mock ShopHub Store API (R0).

Run locally:
    uvicorn services.store_api.main:app --host 0.0.0.0 --port 8001
"""

from __future__ import annotations

import hmac
import logging
from typing import Union

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status

from services.store_api.auth import get_caller_identity, get_store, require_merchant
from shared.config import get_settings
from services.store_api.models import CallerIdentity, Merchant, OrderStatus
from services.store_api.schemas import (
    AuthMeResponse,
    HealthResponse,
    MerchantInfo,
    OrderActionRequest,
    OrderLookupFailure,
    OrderLookupSuccess,
    OrderResponse,
)
from services.store_api.store import (
    InvalidOrderTransitionError,
    OrderNotFoundError,
    OrderStore,
)

logger = logging.getLogger("shophub.store_api")


def create_app(
    store: OrderStore | None = None,
    *,
    enable_test_reset: bool | None = None,
    test_reset_token: str | None = None,
) -> FastAPI:
    """Construct the FastAPI Store API application."""
    settings = get_settings()
    resolved_enable_reset = (
        settings.ENABLE_TEST_RESET if enable_test_reset is None else enable_test_reset
    )
    resolved_reset_token = (
        settings.TEST_RESET_TOKEN if test_reset_token is None else test_reset_token
    )
    app = FastAPI(
        title="ShopHub Mock Store API",
        description="Tenant-scoped mock e-commerce backend for ShopHub AI Order Support.",
        version="0.1.0",
    )
    app.state.store = store if store is not None else OrderStore()

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    async def health() -> HealthResponse:
        return HealthResponse()

    @app.post("/admin/reset", tags=["system"])
    async def reset_store(
        x_test_reset_token: str | None = Header(default=None, alias="X-Test-Reset-Token"),
        store_dep: OrderStore = Depends(get_store),
    ) -> dict[str, str]:
        """Dev/test-only reset hook. Disabled (HTTP 404) unless ENABLE_TEST_RESET=true."""
        if not resolved_enable_reset:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Not found.",
            )
        if resolved_reset_token:
            if not x_test_reset_token or not hmac.compare_digest(
                x_test_reset_token, resolved_reset_token
            ):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Invalid or missing reset token.",
                )
        store_dep.reset()
        logger.info("Store API seed data reset via /admin/reset")
        return {"status": "reset"}

    @app.get("/auth/me", response_model=AuthMeResponse, tags=["auth"])
    async def auth_me(
        identity: CallerIdentity = Depends(get_caller_identity),
    ) -> AuthMeResponse:
        merchant_info = (
            MerchantInfo(
                id=identity.merchant.merchant_id,
                name=identity.merchant.merchant_name,
            )
            if identity.merchant is not None
            else None
        )
        return AuthMeResponse(user=identity.user, merchant=merchant_info)

    @app.get("/orders", response_model=list[OrderResponse], tags=["orders"])
    async def list_orders(
        raw_status: str | None = Query(default=None, alias="status"),
        merchant: Merchant = Depends(require_merchant),
        store_dep: OrderStore = Depends(get_store),
    ) -> list[OrderResponse]:
        order_status: OrderStatus | None = None
        if raw_status is not None and raw_status.strip():
            normalized = raw_status.strip().upper()
            try:
                order_status = OrderStatus(normalized)
            except ValueError as exc:
                allowed = ", ".join(s.value for s in OrderStatus)
                raise HTTPException(
                    status_code=422,
                    detail=f"Invalid order status '{raw_status}'. Expected one of: {allowed}.",
                ) from exc

        orders = store_dep.list_orders(
            merchant_id=merchant.merchant_id,
            status=order_status,
        )
        logger.info(
            "Listed orders",
            extra={"merchant_id": merchant.merchant_id, "count": len(orders)},
        )
        return [OrderResponse.from_domain(order) for order in orders]

    @app.get(
        "/orders/lookup",
        response_model=Union[OrderLookupSuccess, OrderLookupFailure],
        tags=["orders"],
    )
    async def lookup_order(
        raw_id: str = Query(..., alias="id"),
        merchant: Merchant = Depends(require_merchant),
        store_dep: OrderStore = Depends(get_store),
    ) -> OrderLookupSuccess | OrderLookupFailure:
        """Legacy endpoint: always returns HTTP 200 with a status boolean envelope.

        On missing, malformed, or cross-merchant orders, returns HTTP 200 with
        {"status": false, "message": "Order not found"}.
        """
        try:
            order_id = int(raw_id)
        except ValueError:
            return OrderLookupFailure()

        order = store_dep.get_order(merchant_id=merchant.merchant_id, order_id=order_id)
        if order is None:
            return OrderLookupFailure()
        return OrderLookupSuccess(order=OrderResponse.from_domain(order))

    @app.post("/orders/refund", response_model=OrderResponse, tags=["orders"])
    async def refund_order(
        payload: OrderActionRequest,
        merchant: Merchant = Depends(require_merchant),
        store_dep: OrderStore = Depends(get_store),
    ) -> OrderResponse:
        try:
            order = store_dep.refund_order(
                merchant_id=merchant.merchant_id,
                order_id=payload.id,
            )
        except OrderNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Order not found.",
            ) from exc
        except InvalidOrderTransitionError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        return OrderResponse.from_domain(order)

    @app.post("/orders/cancel", response_model=OrderResponse, tags=["orders"])
    async def cancel_order(
        payload: OrderActionRequest,
        merchant: Merchant = Depends(require_merchant),
        store_dep: OrderStore = Depends(get_store),
    ) -> OrderResponse:
        try:
            order = store_dep.cancel_order(
                merchant_id=merchant.merchant_id,
                order_id=payload.id,
            )
        except OrderNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Order not found.",
            ) from exc
        except InvalidOrderTransitionError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc
        return OrderResponse.from_domain(order)

    return app


app = create_app()
