"""Wrapping every request: a request ID, safe headers and a cap on the body size."""

import json
import re
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from shelfledger.api.settings import ApiSettings

DEVICE_PATH = "/v1/device/events"
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{8,64}$")

# An API answers data only. These headers stop a browser from guessing types, framing or caching.
SECURITY_HEADERS = {
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "content-security-policy": "default-src 'none'; frame-ancestors 'none'",
    "x-frame-options": "DENY",
    "permissions-policy": "camera=(), microphone=(), geolocation=()",
}


# A screen (the web app) sets its own cache and content-security rules; every other header below
# is forced onto every answer.
_ROUTE_MAY_SET = frozenset({"cache-control", "content-security-policy"})


class _TooLarge(Exception):
    pass


class SafetyMiddleware:
    def __init__(self, app: ASGIApp, settings: ApiSettings) -> None:
        self.app = app
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        asked = headers.get("x-request-id", "")
        request_id = asked if _REQUEST_ID.match(asked) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        limit = (
            self.settings.max_device_body_bytes
            if scope["path"] == DEVICE_PATH
            else self.settings.max_body_bytes
        )
        started = False
        swallow = False  # the body was too big: whatever the app answers is replaced by a 413
        too_big = False

        async def emit(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                out = MutableHeaders(scope=message)
                for name, value in SECURITY_HEADERS.items():
                    if name in _ROUTE_MAY_SET and name in out:
                        continue
                    out[name] = value
                out["x-request-id"] = request_id
            await send(message)

        async def refuse(status: int, code: str, text: str) -> None:
            body = json.dumps({"error": code, "message": text, "request_id": request_id}).encode()
            await emit(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                    ],
                }
            )
            await emit({"type": "http.response.body", "body": body})

        async def send_safely(message: Message) -> None:
            nonlocal swallow
            if swallow:
                return
            if too_big and message["type"] == "http.response.start":
                swallow = True
                await refuse(413, "payload_too_large", "The request is too large.")
                return
            await emit(message)

        declared = headers.get("content-length")
        if declared is not None:
            if not declared.isascii() or not declared.isdigit():
                await refuse(400, "bad_request", "The request length is not valid.")
                return
            if int(declared) > limit:
                await refuse(413, "payload_too_large", "The request is too large.")
                return

        received = 0

        async def receive_limited() -> Message:
            nonlocal received, too_big
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    too_big = True
                    raise _TooLarge
            return message

        try:
            await self.app(scope, receive_limited, send_safely)
        except _TooLarge:
            if not started:
                await refuse(413, "payload_too_large", "The request is too large.")
