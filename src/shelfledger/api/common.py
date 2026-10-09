"""Shared helpers: who is asking, the services, and turning results into JSON."""

import dataclasses
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, Request
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, Field

from shelfledger.alerts import ShelfAlertService
from shelfledger.api.limits import RateLimiter
from shelfledger.api.settings import ApiSettings
from shelfledger.carts import CartService
from shelfledger.cases import CaseService
from shelfledger.identity import Actor, IdentityService, SessionInvalid
from shelfledger.identity.db import ConnectionFactory
from shelfledger.ledger import LedgerService


@dataclass
class Services:
    connect: ConnectionFactory
    identity: IdentityService
    ledger: LedgerService
    cases: CaseService
    carts: CartService
    alerts: ShelfAlertService
    settings: ApiSettings
    login_limiter: RateLimiter
    device_limiter: RateLimiter


def get_services(request: Request) -> Services:
    return request.app.state.services


def client_ip(request: Request) -> str | None:
    """The address the connection came from. Behind a proxy, run uvicorn with
    --proxy-headers and --forwarded-allow-ips set to the proxy, so this is the real client."""
    return request.client.host if request.client else None


def bearer_token(request: Request) -> str:
    header = request.headers.get("authorization", "")
    scheme, _, token = header.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise SessionInvalid
    return token.strip()


def current_actor(request: Request) -> Actor:
    services = get_services(request)
    return services.identity.authenticate_session(bearer_token(request), ip=client_ip(request))


ActorDep = Annotated[Actor, Depends(current_actor)]
ServicesDep = Annotated[Services, Depends(get_services)]

# JSON has no UUID or time type: they arrive as text and are parsed (strictly checked) here
Uid = Annotated[UUID, Field(strict=False)]
When = Annotated[AwareDatetime, Field(strict=False)]

# short text a person typed: a reason, a note
Text = Annotated[str, Field(min_length=1, max_length=500)]


def plain(value: Any) -> Any:
    """Turn a service result into plain JSON data. Money becomes a string so nothing is lost."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [plain(v) for v in value]
    return value


def reply(value: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(plain(value), status_code=status)
