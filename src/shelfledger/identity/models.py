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
    # Roles that must use two-step sign-in. Until such a person has set it up, their session can
    # only finish that setup. Empty here so the library stays easy to use in tests; the
    # production entry point (shelfledger-api) turns it on for manager and admin.
    mfa_required_roles: frozenset[Role] = frozenset()
    temp_password_hours: int = 24  # how long a password issued by an admin stays usable


@dataclass(frozen=True)
class Actor:
    """Who is doing something. Built by the service after a successful login or session check."""

    user_id: UUID
    username: str
    role: Role
    store_id: str
    # What this person must finish before anything else: "password_change" (an admin issued a
    # temporary password) and/or "mfa_setup" (the role needs two-step sign-in and it is not on).
    # While this is not empty every permission check refuses; only the setup calls work.
    pending: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoginResult:
    token: str  # shown once; only its SHA-256 hash is stored
    actor: Actor
    expires_at: datetime


@dataclass(frozen=True)
class UserView:
    """A user as an admin sees them in a list. Never holds a password or its hash."""

    user_id: UUID
    username: str
    role: Role
    active: bool
    created_at: datetime
    mfa_enabled: bool = False


@dataclass(frozen=True)
class DeviceView:
    """A registered camera or sensor as an admin sees it. Never holds the key."""

    device_id: UUID
    name: str
    device_type: str
    status: str
    certificate_expiry: datetime | None
    created_at: datetime


@dataclass(frozen=True)
class TemporaryPassword:
    """What an admin gets after resetting someone's password. Shown once, never stored."""

    password: str
    expires_at: datetime


@dataclass(frozen=True)
class MfaSetup:
    """The secret of a new authenticator entry. Shown once, while setting up."""

    secret: str  # base32, grouped for reading
    uri: str  # otpauth:// link that authenticator apps can open


@dataclass(frozen=True)
class MfaStatus:
    enabled: bool
    required: bool  # the role must keep it on
    recovery_codes_left: int
