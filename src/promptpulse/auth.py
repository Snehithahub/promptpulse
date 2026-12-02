"""Client authentication. The tenant comes from the API key; a header can only pick the tenant
when auth is disabled (local dev) or when the caller holds the admin key."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

from fastapi import HTTPException, Request

from promptpulse.config import TENANT_RE, Settings

TENANT_HEADER = "x-promptpulse-tenant"


@dataclass(frozen=True)
class Principal:
    tenant: str
    is_admin: bool = False


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Authenticator:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        # Look keys up by digest so the comparison does not leak key prefixes via timing.
        self._by_digest = {_digest(k): t for k, t in settings.tenant_keys.items()}
        self._admin = settings.admin_key.get_secret_value() if settings.admin_key else None

    @staticmethod
    def _token(request: Request) -> str | None:
        auth = request.headers.get("authorization", "")
        if auth.lower().startswith("bearer "):
            return auth[7:].strip() or None
        return request.headers.get("x-api-key") or None

    def _header_tenant(self, request: Request) -> str:
        tenant = request.headers.get(TENANT_HEADER, self._settings.default_tenant).strip().lower()
        if not TENANT_RE.match(tenant):
            raise HTTPException(400, f"invalid {TENANT_HEADER} header")
        return tenant

    def __call__(self, request: Request) -> Principal:
        token = self._token(request)
        if token and self._admin and hmac.compare_digest(token, self._admin):
            return Principal(self._header_tenant(request), is_admin=True)
        if token:
            tenant = self._by_digest.get(_digest(token))
            if tenant is not None:
                return Principal(tenant)
        if not self._settings.require_auth:
            return Principal(self._header_tenant(request))
        raise HTTPException(401, "invalid or missing API key")
