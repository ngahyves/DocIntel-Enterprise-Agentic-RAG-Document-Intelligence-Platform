"""API key authentication. One key for the whole API (single user, MVP)."""

import os
import secrets

from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False,
    description="API key required for all endpoints except /health and /metrics",
)

def verify_api_key(api_key: str | None = Security(api_key_header)) -> str:
    """Reject requests without a valid X-API-Key header.
    Fails closed (500) if API_KEY is unset — never open by accident."""
    expected = os.getenv("API_KEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server misconfigured: API_KEY is not set",
        )
    if not api_key or not secrets.compare_digest(api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header",
        )
    return api_key