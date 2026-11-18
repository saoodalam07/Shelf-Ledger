"""Sending events to the server, signed with this camera's own key.

* Every request is signed (Ed25519) with the device's private key; the server holds only the
  public key. The key file must be readable by its owner only.
* Addresses must be https. Plain http is accepted only for the machine itself (127.0.0.1, ::1,
  localhost) so a laptop demo works. Redirects are refused, and a response is read up to a small
  limit, so a hostile or broken server cannot lead the camera elsewhere or flood it.
* The network can fail. Events wait in a bounded queue and are retried with a growing pause, in
  order. An event too old for the server to accept is dropped rather than sent late. An event the
  server refuses for good (bad data, unknown lane) is dropped so it cannot block the ones behind.
* The pictures never leave the camera computer. Only the small JSON events do.
"""

from __future__ import annotations

import json
import logging
import os
import random
import ssl
import stat
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit
from uuid import UUID

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from shelfledger.identity import sign_event
from shelfledger.vision.events import OutEvent

log = logging.getLogger("shelfledger.vision.sender")

EVENTS_PATH = "/v1/device/events"
MAX_RESPONSE_BYTES = 64 * 1024
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class SenderError(ValueError):
    pass


class TransportError(Exception):
    """The request did not complete (no connection, timeout, bad TLS)."""


@dataclass(frozen=True)
class Response:
    status: int
    body: dict | None = None
    retry_after: float | None = None


class Transport(Protocol):
    def post(self, url: str, headers: dict[str, str], body: bytes, timeout: float) -> Response: ...


# --------------------------------------------------------------------------------- the key


def load_private_key(path: str | Path, password: bytes | None = None) -> Ed25519PrivateKey:
    p = Path(path)
    try:
        info = p.stat()
    except OSError:
        raise SenderError("The device key file cannot be read.") from None
    if os.name == "posix" and info.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise SenderError("The device key file must be readable by its owner only (chmod 600).")
    try:
        key = serialization.load_pem_private_key(p.read_bytes(), password=password)
    except (ValueError, TypeError, OSError):
        raise SenderError("The device key file is not a usable private key.") from None
    if not isinstance(key, Ed25519PrivateKey):
        raise SenderError("The device key must be an Ed25519 key.")
    return key


def write_private_key(path: str | Path, key: Ed25519PrivateKey) -> None:
    """Save a new key readable by its owner only, and never over an existing file."""
    data = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


# ------------------------------------------------------------------------------ the network


def check_base_url(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in ("https", "http") or not parts.hostname:
        raise SenderError("The server address must be an https:// address.")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise SenderError("The server address must not contain a password, query or fragment.")
    if parts.scheme == "http" and parts.hostname.lower() not in LOOPBACK:
        raise SenderError("Plain http is only allowed for localhost. Use https.")
    return url.rstrip("/")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class UrllibTransport:
    def __init__(self, cafile: str | None = None) -> None:
        context = ssl.create_default_context(cafile=cafile)  # certificate and host are checked
        self._opener = urllib.request.build_opener(
            _NoRedirect, urllib.request.HTTPSHandler(context=context)
        )

    def post(self, url, headers, body, timeout) -> Response:
        return self.request("POST", url, headers, body, timeout)

    def request(self, method, url, headers, body, timeout) -> Response:
        """Any method, same safety rules: no redirects, answer size capped, TLS checked."""
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        try:
            with self._opener.open(request, timeout=timeout) as reply:
                return Response(reply.status, _json(reply.read(MAX_RESPONSE_BYTES)))
        except urllib.error.HTTPError as err:
            retry = err.headers.get("Retry-After") if err.headers else None
            try:
                wait = float(retry) if retry is not None else None
            except ValueError:
                wait = None
            return Response(err.code, _json(err.read(MAX_RESPONSE_BYTES)), wait)
        except (urllib.error.URLError, OSError, ssl.SSLError, TimeoutError):
            raise TransportError from None


def _json(raw: bytes) -> dict | None:
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


# ------------------------------------------------------------------------------ the device


class DeviceClient:
    """Signs and posts one event at a time."""

    def __init__(
        self,
        base_url: str,
        device_id: UUID,
        key: Ed25519PrivateKey,
        *,
        transport: Transport | None = None,
        timeout: float = 3.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._url = check_base_url(base_url) + EVENTS_PATH
        self._device_id, self._key = device_id, key
        self._transport = transport or UrllibTransport()
        self._timeout, self._clock = timeout, clock

    def post(self, payload: dict) -> Response:
        # json_numpy_guard: a number that came from the detector may be a numpy float32
        body = json.dumps(
            payload,
            separators=(",", ":"),
            sort_keys=True,
            default=lambda o: o.item() if hasattr(o, "item") else str(o),
        ).encode()
        from base64 import urlsafe_b64encode

        event = sign_event(self._key, self._device_id, body, now=self._clock())
        headers = {
            "Content-Type": "application/json",
            "X-Device-Id": str(event.device_id),
            "X-Timestamp-Ms": str(event.ts_ms),
            "X-Nonce": event.nonce,
            "X-Signature": urlsafe_b64encode(event.signature).decode().rstrip("="),
        }
        return self._transport.post(self._url, headers, body, self._timeout)


class TrackIdSource:
    """Asks the server for anonymous person-track IDs. After a failure it stops asking for a
    short while, so a down server cannot stall the video loop."""

    def __init__(
        self,
        client: DeviceClient,
        *,
        pause_s: float = 5.0,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self._client, self._pause, self._mono = client, pause_s, monotonic
        self._blocked_until = 0.0
        self.failures = 0

    def open_track(self) -> UUID | None:
        if self._mono() < self._blocked_until:
            return None
        try:
            reply = self._client.post({"type": "track_open"})
            if reply.status == 200 and reply.body and "track_id" in reply.body:
                return UUID(str(reply.body["track_id"]))
        except (TransportError, ValueError):
            pass
        self.failures += 1
        self._blocked_until = self._mono() + self._pause
        return None


# ------------------------------------------------------------------------------- the queue


class EventSender:
    """A bounded, ordered outbox with retry."""

    def __init__(
        self,
        client: DeviceClient,
        *,
        max_queue: int = 2000,
        max_age_s: float = 240.0,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        monotonic: Callable[[], float] = time.monotonic,
        sleep_jitter: Callable[[], float] = random.random,
    ) -> None:
        if max_queue < 1 or not 1 <= max_age_s <= 540:
            raise SenderError("Unusable queue settings.")
        self._client, self._max_queue, self._max_age = client, max_queue, max_age_s
        self._clock, self._mono, self._jitter = clock, monotonic, sleep_jitter
        self._queue: deque[OutEvent] = deque()
        self._lock = threading.Lock()
        self._retry_at = 0.0
        self._backoff = 1.0
        self.stats: Counter[str] = Counter()
        self.auth_failures_in_a_row = 0

    def __len__(self) -> int:
        return len(self._queue)

    def submit(self, event: OutEvent) -> None:
        with self._lock:
            if len(self._queue) >= self._max_queue:
                self._queue.popleft()
                self.stats["dropped_overflow"] += 1
            self._queue.append(event)

    def pump(self, limit: int = 50) -> int:
        """Send what is waiting (at most `limit` events). Returns how many were accepted."""
        sent = 0
        while sent < limit and self._mono() >= self._retry_at:
            with self._lock:
                if not self._queue:
                    return sent
                event = self._queue[0]
            if (self._clock() - event.at).total_seconds() > self._max_age:
                self._pop(event)
                self.stats["dropped_stale"] += 1
                continue
            try:
                reply = self._client.post(event.payload)
            except TransportError:
                self._later(self._next_backoff())
                self.stats["network_errors"] += 1
                return sent
            outcome = self._classify(reply)
            if outcome == "ok":
                self._pop(event)
                self._backoff = 1.0
                self.auth_failures_in_a_row = 0
                self.stats["sent"] += 1
                sent += 1
            elif outcome == "retry":
                self._later(reply.retry_after or self._next_backoff())
                return sent
            else:  # refused for good: let the ones behind it through
                self._pop(event)
                self.stats[f"refused_{outcome}"] += 1
        return sent

    def _classify(self, reply: Response) -> str:
        if 200 <= reply.status < 300:
            return "ok"
        if reply.status == 429 or reply.status >= 500:
            self.stats["server_busy"] += 1
            return "retry"
        if reply.status == 401:
            self.auth_failures_in_a_row += 1
            log.error("the server did not accept this device's signature")
            return "auth"
        self.stats[f"status_{reply.status}"] += 1
        return "data"

    def _pop(self, event: OutEvent) -> None:
        with self._lock:
            if self._queue and self._queue[0] is event:
                self._queue.popleft()

    def _next_backoff(self) -> float:
        wait = self._backoff * (0.5 + self._jitter())
        self._backoff = min(30.0, self._backoff * 2)
        return wait

    def _later(self, seconds: float) -> None:
        self._retry_at = self._mono() + min(60.0, max(0.1, seconds))
