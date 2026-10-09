"""Two-step sign-in helpers: time-based one-time codes (RFC 6238), recovery codes, and the
encryption of the shared secret at rest.

Nothing here touches the database. The codes follow RFC 4226/6238 with the settings every
authenticator app understands (SHA-1, 6 digits, 30 seconds), so any of them works.
"""

import base64
import hashlib
import hmac
import secrets
import struct
from urllib.parse import quote

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PERIOD_SECONDS = 30
DIGITS = 6
SECRET_BYTES = 20  # 160 bits, the size RFC 4226 recommends
WINDOW_STEPS = 1  # accept the previous, current and next 30-second step (phone clock drift)
ISSUER = "ShelfLedger"

RECOVERY_CODE_COUNT = 8
_RECOVERY_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o, 1/l/i: easy to read out loud
_RECOVERY_GROUP = 5

_KEY_VERSION = b"\x01"
_NONCE_BYTES = 12


class SecretUnreadable(Exception):
    """The stored secret cannot be opened (wrong key, damaged or tampered). Never shown to users."""


# ------------------------------------------------------------------------------ the codes


def new_secret() -> bytes:
    return secrets.token_bytes(SECRET_BYTES)


def secret_text(secret: bytes) -> str:
    """The secret as an authenticator app wants to be told it: base32, no padding."""
    return base64.b32encode(secret).decode("ascii").rstrip("=")


def group_text(text: str, size: int = 4) -> str:
    """'ABCDEFGH' -> 'ABCD EFGH', easier to copy by eye."""
    return " ".join(text[i : i + size] for i in range(0, len(text), size))


def otpauth_uri(secret: bytes, username: str) -> str:
    label = quote(f"{ISSUER}:{username}", safe="")
    return (
        f"otpauth://totp/{label}?secret={secret_text(secret)}&issuer={quote(ISSUER)}"
        f"&algorithm=SHA1&digits={DIGITS}&period={PERIOD_SECONDS}"
    )


def step_at(unix_seconds: float) -> int:
    return int(unix_seconds // PERIOD_SECONDS)


def code_for_step(secret: bytes, step: int, digits: int = DIGITS) -> str:
    """RFC 4226 HOTP of the counter `step` (RFC 6238 uses the time step as the counter)."""
    mac = hmac.new(secret, struct.pack(">Q", step), hashlib.sha1).digest()
    offset = mac[-1] & 0x0F
    number = struct.unpack(">I", mac[offset : offset + 4])[0] & 0x7FFFFFFF
    return str(number % 10**digits).zfill(digits)


def clean_code(text: str) -> str | None:
    """The six digits, from what a person typed ('123 456' is fine). None if it is not that."""
    if not isinstance(text, str):
        return None
    digits = "".join(text.split())
    return digits if len(digits) == DIGITS and digits.isascii() and digits.isdigit() else None


def matching_step(secret: bytes, typed: str, unix_seconds: float) -> int | None:
    """The time step the typed code belongs to, or None. Compares in constant time and always
    checks every step in the window so the time taken says nothing about which one matched."""
    code = clean_code(typed)
    if code is None:
        return None
    now = step_at(unix_seconds)
    found = None
    for step in range(now - WINDOW_STEPS, now + WINDOW_STEPS + 1):
        if step >= 0 and hmac.compare_digest(code_for_step(secret, step), code):
            found = step
    return found


# -------------------------------------------------------------------------- recovery codes


def new_recovery_codes() -> list[str]:
    """Eight one-use codes like 'k3m9x-q7wp2'. Shown once; only their hashes are stored."""
    codes = []
    while len(codes) < RECOVERY_CODE_COUNT:
        raw = "".join(secrets.choice(_RECOVERY_ALPHABET) for _ in range(2 * _RECOVERY_GROUP))
        code = f"{raw[:_RECOVERY_GROUP]}-{raw[_RECOVERY_GROUP:]}"
        if code not in codes:
            codes.append(code)
    return codes


def clean_recovery_code(text: str) -> str | None:
    """Lower-case and re-dash what a person typed, or None if it cannot be a recovery code."""
    if not isinstance(text, str):
        return None
    raw = "".join(ch for ch in text.lower() if not ch.isspace() and ch != "-")
    if len(raw) != 2 * _RECOVERY_GROUP or any(ch not in _RECOVERY_ALPHABET for ch in raw):
        return None
    return f"{raw[:_RECOVERY_GROUP]}-{raw[_RECOVERY_GROUP:]}"


def recovery_digest(code: str) -> bytes:
    """Recovery codes carry 50 bits of randomness and live for one use, so a plain SHA-256 is
    enough; the lockout on wrong codes (the same counter as passwords) stops guessing."""
    return hashlib.sha256(b"shelfledger-recovery:" + code.encode("ascii")).digest()


# ---------------------------------------------------------------------- secret at rest


def generate_mfa_key() -> str:
    """A new random 32-byte key as text, for the MFA_ENCRYPTION_KEY setting."""
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii").rstrip("=")


def parse_mfa_key(text: str) -> bytes:
    """Read the key from its text form. Raises ValueError if it is not exactly 32 bytes."""
    if not isinstance(text, str):
        raise ValueError("MFA key must be text.")
    padded = text.strip() + "=" * (-len(text.strip()) % 4)
    try:
        key = base64.urlsafe_b64decode(padded.encode("ascii"))
    except (ValueError, UnicodeEncodeError):
        raise ValueError("MFA key is not valid base64url text.") from None
    if len(key) != 32:
        raise ValueError("MFA key must be exactly 32 bytes (43 base64url characters).")
    return key


def seal(key: bytes, secret: bytes, owner: bytes) -> bytes:
    """Encrypt the secret. `owner` (the user id) is bound in, so a sealed secret copied onto
    another person's row refuses to open."""
    nonce = secrets.token_bytes(_NONCE_BYTES)
    return _KEY_VERSION + nonce + AESGCM(key).encrypt(nonce, secret, owner)


def unseal(key: bytes, sealed: bytes, owner: bytes) -> bytes:
    if not sealed or sealed[:1] != _KEY_VERSION or len(sealed) < 1 + _NONCE_BYTES + 16:
        raise SecretUnreadable
    nonce = sealed[1 : 1 + _NONCE_BYTES]
    try:
        return AESGCM(key).decrypt(nonce, sealed[1 + _NONCE_BYTES :], owner)
    except InvalidTag:
        raise SecretUnreadable from None
