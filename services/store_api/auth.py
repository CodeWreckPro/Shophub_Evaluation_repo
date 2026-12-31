"""Bearer token authentication and fail-closed tenant authorization."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from services.store_api.models import CallerIdentity, Merchant
from services.store_api.store import OrderStore


def get_store(request: Request) -> OrderStore:
    """Retrieve the OrderStore attached to the FastAPI application state."""
    store: OrderStore = request.app.state.store
    return store


def _extract_bearer_token(authorization: str | None) -> str:
    """Parse an Authorization header of the form 'Bearer <token>'."""
    if not authorization:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing Authorization header.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    parts = authorization.strip().split()
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid Authorization header format. Expected 'Bearer <token>'.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return parts[1]


def get_caller_identity(
    authorization: Annotated[str | None, Header()] = None,
    store: OrderStore = Depends(get_store),
) -> CallerIdentity:
    """Validate the bearer token and return the caller identity.

    Valid tokens with no merchant are allowed through this dependency ONLY so
    GET /auth/me can report {"user": ..., "merchant": null}. All order routes
    must depend on `require_merchant`, which fails closed with HTTP 403.
    """
    token = _extract_bearer_token(authorization)
    identity = store.authenticate_token(token)
    if identity is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return identity


def require_merchant(
    identity: CallerIdentity = Depends(get_caller_identity),
) -> Merchant:
    """Fail closed if a valid bearer token has no associated merchant."""
    if identity.merchant is None:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Caller token is not associated with any merchant.",
        )
    return identity.merchant
