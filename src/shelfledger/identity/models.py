"""Plain data objects shared by the identity modules."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from shelfledger.identity.roles import Role


@dataclass(frozen=True)
class IdentitySettings:
    """Security knobs. The defaults follow SEC-IAM in the SRS."""

    max_failed_attempts: int = 5
    lockout_minutes: int = 15
    session_ttl_hours: int = 8  # absolute limit, activity does not extend it
    session_idle_minutes: int = 30
    event_clock_skew_seconds: int = 60  # how far a device clock may differ from the server


@dataclass(frozen=True)
class Actor:
    """Who is doing something. Built by the service after a successful login or session check."""

    user_id: UUID
    username: str
    role: Role
    store_id: str


@dataclass(frozen=True)
class LoginResult:
    token: str  # shown once; only its SHA-256 hash is stored
    actor: Actor
    expires_at: datetime
