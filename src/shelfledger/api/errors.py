"""Turning the services' errors into safe HTTP answers.

The services already word their errors for people ("review needed", never an accusation) and keep
the precise reason of a failed login or a rejected device event in the audit log. The API passes
those messages on and adds a short code a screen can act on. Nothing unexpected is ever shown: an
error nobody planned for becomes a plain 500 with only a request ID.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from shelfledger.alerts import errors as alert_errors
from shelfledger.carts import errors as cart_errors
from shelfledger.cases import errors as case_errors
from shelfledger.identity import errors as identity_errors
from shelfledger.ledger import errors as ledger_errors

log = logging.getLogger("shelfledger.api")


class DeviceScope(Exception):
    """A signed event named something that is not in the device's store."""


class BadPayload(Exception):
    """A correctly signed event whose content is not acceptable (wrong shape, wrong time)."""

    def __init__(self, why: str = "The event payload is not valid.") -> None:
        super().__init__(why)


class RateLimited(Exception):
    def __init__(self, retry_after: int = 60) -> None:
        super().__init__("Too many requests.")
        self.retry_after = retry_after


# (exception class, status, code); the first match wins, so subclasses come before bases
_TABLE: list[tuple[type[Exception], int, str]] = [
    (identity_errors.MfaRequired, 401, "mfa_required"),
    (identity_errors.AuthenticationFailed, 401, "invalid_credentials"),
    (identity_errors.SessionInvalid, 401, "session_invalid"),
    (identity_errors.EventRejected, 401, "event_rejected"),
    (identity_errors.SetupRequired, 403, "setup_required"),
    (identity_errors.PermissionDenied, 403, "forbidden"),
    (identity_errors.NotFound, 404, "not_found"),
    (identity_errors.Conflict, 409, "conflict"),
    (identity_errors.PasswordPolicyError, 422, "password_policy"),
    (identity_errors.InvalidInput, 422, "invalid_input"),
    (ledger_errors.UnknownReference, 404, "not_found"),
    (ledger_errors.InsufficientStock, 409, "insufficient_stock"),
    (ledger_errors.InvalidEvent, 422, "invalid_input"),
    (ledger_errors.LedgerError, 400, "bad_request"),
    (case_errors.UnknownCase, 404, "not_found"),
    (case_errors.InvalidCaseChange, 409, "conflict"),
    (case_errors.BillDoesNotCover, 409, "bill_does_not_cover"),
    (case_errors.InvalidDecision, 422, "invalid_input"),
    (case_errors.CaseError, 400, "bad_request"),
    (cart_errors.UnknownCart, 404, "not_found"),
    (cart_errors.UnknownLine, 404, "not_found"),
    (cart_errors.UnknownProduct, 404, "not_found"),
    (cart_errors.NeedsCheck, 409, "needs_check"),
    (cart_errors.EmptyCart, 409, "empty_cart"),
    (cart_errors.CartConflict, 409, "conflict"),
    (cart_errors.InvalidCartChange, 409, "conflict"),
    (cart_errors.InvalidInput, 422, "invalid_input"),
    (cart_errors.CartError, 400, "bad_request"),
    (alert_errors.UnknownAlert, 404, "not_found"),
    (alert_errors.InvalidAlertChange, 409, "conflict"),
    (alert_errors.InvalidSighting, 422, "invalid_input"),
    (alert_errors.InvalidInput, 422, "invalid_input"),
    (alert_errors.AlertError, 400, "bad_request"),
]


def _body(request: Request, code: str, message: str, **extra) -> dict:
    return {
        "error": code,
        "message": message,
        **extra,
        "request_id": getattr(request.state, "request_id", None),
    }


def _lookup(exc: Exception) -> tuple[int, str] | None:
    for cls, status, code in _TABLE:
        if isinstance(exc, cls):
            return status, code
    return None


def install_error_handlers(app: FastAPI) -> None:
    async def device_scope(request: Request, exc: Exception) -> JSONResponse:
        # a device naming something outside its store learns nothing about other stores
        return JSONResponse(
            _body(request, "not_found", "That item was not found for this device."),
            status_code=404,
        )

    async def bad_payload(request: Request, exc: Exception) -> JSONResponse:
        return JSONResponse(_body(request, "invalid_payload", str(exc)), status_code=422)

    async def rate_limited(request: Request, exc: Exception) -> JSONResponse:
        retry = getattr(exc, "retry_after", 60)
        return JSONResponse(
            _body(request, "rate_limited", "Too many requests. Try again shortly."),
            status_code=429,
            headers={"Retry-After": str(retry)},
        )

    async def known(request: Request, exc: Exception) -> JSONResponse:
        status, code = _lookup(exc) or (400, "bad_request")
        headers = {}
        if status == 401 and code != "event_rejected":
            headers["WWW-Authenticate"] = "Bearer"
        return JSONResponse(
            _body(request, code, str(exc) or "Request refused."),
            status_code=status,
            headers=headers,
        )

    async def unexpected(request: Request, exc: Exception) -> JSONResponse:
        log.error(
            "unexpected %s on %s %s",
            type(exc).__name__,
            request.method,
            request.url.path,
            exc_info=exc,
        )
        return JSONResponse(
            _body(request, "internal", "Something went wrong. Please try again."),
            status_code=500,
        )

    async def bad_shape(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)
        # only where the problem is and what it is; never the value that was sent
        fields = [
            {
                "field": ".".join(str(part) for part in err.get("loc", ()) if part != "body"),
                "problem": str(err.get("msg", "invalid")),
            }
            for err in exc.errors()[:20]
        ]
        return JSONResponse(
            _body(request, "invalid_request", "The request is not valid.", fields=fields),
            status_code=422,
        )

    async def plain_http(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, StarletteHTTPException)
        codes = {404: "not_found", 405: "method_not_allowed", 401: "unauthorized"}
        return JSONResponse(
            _body(request, codes.get(exc.status_code, "error"), "Request not accepted."),
            status_code=exc.status_code,
            headers=getattr(exc, "headers", None),
        )

    for cls, _, _ in _TABLE:
        app.add_exception_handler(cls, known)
    app.add_exception_handler(DeviceScope, device_scope)
    app.add_exception_handler(BadPayload, bad_payload)
    app.add_exception_handler(RateLimited, rate_limited)
    app.add_exception_handler(RequestValidationError, bad_shape)
    app.add_exception_handler(StarletteHTTPException, plain_http)
    app.add_exception_handler(Exception, unexpected)
