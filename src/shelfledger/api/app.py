"""Putting the API together."""

import os
from collections.abc import Callable
from datetime import UTC, datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from shelfledger.alerts import ShelfAlertService
from shelfledger.api.common import Services
from shelfledger.api.errors import install_error_handlers
from shelfledger.api.limits import RateLimiter
from shelfledger.api.middleware import SafetyMiddleware
from shelfledger.api.routes import (
    admin,
    alerts,
    auth,
    carts,
    cases,
    devices,
    health,
    stock,
    ui,
)
from shelfledger.api.settings import ApiSettings
from shelfledger.carts import CartService
from shelfledger.cases import CaseService
from shelfledger.identity import IdentityService, IdentitySettings, connect_with
from shelfledger.identity.db import ConnectionFactory
from shelfledger.ledger import LedgerService


def build_services(
    connect: ConnectionFactory,
    settings: ApiSettings,
    clock: Callable[[], datetime] | None = None,
    *,
    identity_connect: ConnectionFactory,
    mfa_key: bytes | None = None,
    identity_settings: IdentitySettings | None = None,
) -> Services:
    """`connect` is the business role (app_user); `identity_connect` is the identity role, the
    only one that can touch passwords, sessions, device keys and two-step secrets."""
    kwargs = {"clock": clock} if clock else {}
    identity = IdentityService(
        identity_connect, settings=identity_settings, mfa_key=mfa_key, **kwargs
    )
    ledger = LedgerService(connect, identity, **kwargs)
    return Services(
        connect=connect,
        identity=identity,
        ledger=ledger,
        cases=CaseService(connect, identity, **kwargs),
        carts=CartService(connect, identity, ledger, **kwargs),
        alerts=ShelfAlertService(connect, identity, ledger, **kwargs),
        settings=settings,
        login_limiter=RateLimiter(settings.login_per_minute),
        device_limiter=RateLimiter(settings.device_events_per_minute),
    )


def create_app(
    database_url: str | None = None,
    *,
    identity_database_url: str | None = None,
    mfa_key: bytes | None = None,
    identity_settings: IdentitySettings | None = None,
    settings: ApiSettings | None = None,
    clock: Callable[[], datetime] | None = None,
) -> FastAPI:
    """The app. `database_url` is the app_user connection (APP_DATABASE_URL by default) and
    `identity_database_url` the identity_user one (IDENTITY_DATABASE_URL): the API never holds
    the migration owner's password. `mfa_key` seals the two-step secrets; without it two-step
    sign-in cannot be set up."""
    settings = settings or ApiSettings()
    url = database_url or os.environ.get("APP_DATABASE_URL")
    if not url:
        raise RuntimeError("APP_DATABASE_URL is not set.")
    identity_url = identity_database_url or os.environ.get("IDENTITY_DATABASE_URL")
    if not identity_url:
        raise RuntimeError("IDENTITY_DATABASE_URL is not set.")
    app = FastAPI(
        title="ShelfLedger",
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url=None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
    )
    app.state.services = build_services(
        connect_with(url),
        settings,
        clock or (lambda: datetime.now(UTC)),
        identity_connect=connect_with(identity_url),
        mfa_key=mfa_key,
        identity_settings=identity_settings,
    )
    install_error_handlers(app)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["authorization", "content-type", "x-request-id"],
            allow_credentials=False,
            max_age=600,
        )
    app.add_middleware(SafetyMiddleware, settings=settings)
    for module in (health, auth, carts, cases, alerts, stock, admin, devices, ui):
        app.include_router(module.router)
    return app
