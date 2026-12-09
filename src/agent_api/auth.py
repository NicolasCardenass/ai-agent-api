"""API key authentication.

Keys are configured as ``{"name": "key"}`` pairs. The name becomes the
*owner* of notes and runs, so each client only sees its own data. With no
keys configured (local development) every request acts as ``default``.
"""

import hmac
from typing import Annotated

from fastapi import Depends, Header, HTTPException, Response, status

from agent_api.dependencies import Resources, get_resources

DEFAULT_OWNER = "default"


def get_owner(
    resources: Annotated[Resources, Depends(get_resources)],
    x_api_key: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
) -> str:
    keys = resources.settings.api_keys
    if not keys:
        return DEFAULT_OWNER

    supplied = x_api_key
    if supplied is None and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if supplied:
        # Compare against every key in constant time so timing doesn't leak which one matched.
        matches = [
            name
            for name, key in keys.items()
            if hmac.compare_digest(supplied.encode(), key.get_secret_value().encode())
        ]
        if matches:
            return matches[0]
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key. Send it in the X-API-Key header.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def rate_limited_owner(
    response: Response,
    owner: Annotated[str, Depends(get_owner)],
    resources: Annotated[Resources, Depends(get_resources)],
) -> str:
    """The caller's identity, after charging one request to their rate limit."""
    limiter = resources.limiter
    retry_after = limiter.hit(owner)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit of {limiter.limit} runs per minute exceeded",
            headers={"Retry-After": str(retry_after), "X-RateLimit-Limit": str(limiter.limit)},
        )
    response.headers["X-RateLimit-Limit"] = str(limiter.limit)
    response.headers["X-RateLimit-Remaining"] = str(limiter.remaining(owner))
    return owner
