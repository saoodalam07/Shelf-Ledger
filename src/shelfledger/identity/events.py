"""Signed device events (SEC-DEV).

A camera or edge server signs every event it sends with its own Ed25519 private key. The
server stores only the public key. The signature covers the device ID, the time, a one-time
nonce and the payload, so an event cannot be altered, moved to another device, or replayed.

This module is shared by the device side (signing) and the server side (the message format).
"""

import hashlib
import re
import secrets
import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

_PREFIX = b"SHELFLEDGER-EVENT-V1\x00"  # domain separation: signatures are only valid for events
NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
MAX_PAYLOAD_BYTES = 256 * 1024


@dataclass(frozen=True)
class SignedEvent:
    device_id: UUID
    ts_ms: int  # milliseconds since the Unix epoch, set by the device
    nonce: str
    payload: bytes
    signature: bytes


@dataclass(frozen=True)
class VerifiedEvent:
    device_id: UUID
    ts: datetime
    nonce: str
    payload: bytes
    store_id: str | None = None  # the store the device belongs to (None: not assigned yet)
    device_type: str | None = None


def signing_input(device_id: UUID, ts_ms: int, nonce: str, payload: bytes) -> bytes:
    """The exact bytes that are signed. Fixed-size fields, so no two events can look alike."""
    nonce_bytes = nonce.encode("ascii")
    return (
        _PREFIX
        + device_id.bytes
        + struct.pack(">q", ts_ms)
        + struct.pack(">H", len(nonce_bytes))
        + nonce_bytes
        + hashlib.sha256(payload).digest()
    )


def generate_device_keypair() -> tuple[Ed25519PrivateKey, bytes]:
    """New key for a device. Returns (private key, 32-byte public key to register)."""
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(
        encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw
    )
    return private, public


def sign_event(
    private_key: Ed25519PrivateKey,
    device_id: UUID,
    payload: bytes,
    *,
    now: datetime | None = None,
    nonce: str | None = None,
) -> SignedEvent:
    moment = now or datetime.now(UTC)
    ts_ms = int(moment.timestamp() * 1000)
    chosen_nonce = nonce or secrets.token_urlsafe(16)
    signature = private_key.sign(signing_input(device_id, ts_ms, chosen_nonce, payload))
    return SignedEvent(device_id, ts_ms, chosen_nonce, payload, signature)
