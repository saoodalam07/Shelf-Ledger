"""Identity service: who is allowed to do what, and a record of everything they did."""

from shelfledger.identity.db import connect_with
from shelfledger.identity.errors import (
    AuthenticationFailed,
    Conflict,
    EventRejected,
    IdentityError,
    InvalidInput,
    MfaRequired,
    NotFound,
    PasswordPolicyError,
    PermissionDenied,
    SessionInvalid,
    SetupRequired,
)
from shelfledger.identity.events import (
    SignedEvent,
    VerifiedEvent,
    generate_device_keypair,
    sign_event,
)
from shelfledger.identity.mfa import generate_mfa_key, parse_mfa_key
from shelfledger.identity.models import (
    Actor,
    DeviceView,
    IdentitySettings,
    LoginResult,
    MfaSetup,
    MfaStatus,
    TemporaryPassword,
    UserView,
)
from shelfledger.identity.roles import ROLE_PERMISSIONS, Permission, Role, is_allowed
from shelfledger.identity.service import IdentityService

__all__ = [
    "ROLE_PERMISSIONS",
    "Actor",
    "AuthenticationFailed",
    "Conflict",
    "DeviceView",
    "EventRejected",
    "IdentityError",
    "IdentityService",
    "IdentitySettings",
    "InvalidInput",
    "LoginResult",
    "MfaRequired",
    "MfaSetup",
    "MfaStatus",
    "NotFound",
    "PasswordPolicyError",
    "Permission",
    "PermissionDenied",
    "Role",
    "SessionInvalid",
    "SetupRequired",
    "SignedEvent",
    "TemporaryPassword",
    "UserView",
    "VerifiedEvent",
    "connect_with",
    "generate_device_keypair",
    "generate_mfa_key",
    "is_allowed",
    "parse_mfa_key",
    "sign_event",
]
