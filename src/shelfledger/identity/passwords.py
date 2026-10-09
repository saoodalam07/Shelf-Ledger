"""Password hashing and policy (SEC-IAM, SEC-CRY).

Passwords are hashed with Argon2id. The plain password is never stored or logged.
The policy follows NIST SP 800-63B: length matters more than odd character rules.
"""

import secrets
import unicodedata
from functools import cache

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from shelfledger.identity.errors import PasswordPolicyError

MIN_LENGTH = 12
MAX_LENGTH = 128  # stops someone sending a huge string to burn server time

_hasher = PasswordHasher()  # argon2-cffi defaults: Argon2id with RFC 9106 low-memory settings

_COMMON = frozenset(
    {
        "password1234",
        "password12345",
        "passwordpassword",
        "123456789012",
        "1234567890123",
        "qwertyuiop12",
        "qwertyuiopas",
        "qwerty123456",
        "letmein12345",
        "welcome12345",
        "admin1234567",
        "administrator",
        "iloveyou1234",
        "changeme1234",
        "abcdefghijkl",
        "000000000000",
        "111111111111",
        "shelfledger1",
        "shelfledger123",
        "pakistan12345",
    }
)


def _normalise(password: str) -> str:
    # The same text typed on different keyboards can differ in bytes; NFKC makes it identical.
    return unicodedata.normalize("NFKC", password)


def validate_password(password: str, username: str = "") -> None:
    """Raise PasswordPolicyError if the password is not acceptable."""
    pw = _normalise(password)
    if len(pw) < MIN_LENGTH:
        raise PasswordPolicyError(f"Password must be at least {MIN_LENGTH} characters long.")
    if len(pw) > MAX_LENGTH:
        raise PasswordPolicyError(f"Password must be at most {MAX_LENGTH} characters long.")
    lowered = pw.lower()
    if lowered in _COMMON:
        raise PasswordPolicyError("This password is too common.")
    if len(set(lowered)) < 5:
        raise PasswordPolicyError("Password uses too few different characters.")
    uname = username.strip().lower()
    if len(uname) >= 3 and uname in lowered:
        raise PasswordPolicyError("Password must not contain the username.")


def hash_password(password: str) -> str:
    return _hasher.hash(_normalise(password))


def verify_password(password_hash: str, password: str) -> bool:
    """True only if the password matches. Never raises for bad input."""
    if len(password) > MAX_LENGTH:
        return False
    try:
        return _hasher.verify(password_hash, _normalise(password))
    except (VerificationError, InvalidHashError):
        return False


def needs_rehash(password_hash: str) -> bool:
    """True when the stored hash uses older settings and should be refreshed at next login."""
    return _hasher.check_needs_rehash(password_hash)


@cache
def _dummy_hash() -> str:
    return _hasher.hash("dummy-password-for-timing-only")


def burn_time(password: str) -> None:
    """Do the same work as a real check, so an unknown user takes as long as a known one."""
    verify_password(_dummy_hash(), password)


_TEMP_ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"  # no 0/o, 1/l/i: easy to read out loud


def generate_temporary_password(username: str = "") -> str:
    """A random one-time password like 'kx7m-q2wp-n9tc-4hbe' (80 bits), for an admin to read to
    someone. It passes the normal policy and is replaced by the person at first sign-in."""
    while True:
        groups = ["".join(secrets.choice(_TEMP_ALPHABET) for _ in range(4)) for _ in range(4)]
        candidate = "-".join(groups)
        try:
            validate_password(candidate, username)
        except PasswordPolicyError:
            continue
        return candidate
