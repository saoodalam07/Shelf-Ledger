"""Identity service: who is allowed to do what, and a record of everything they did."""

from shelfledger.identity.db import connect_with
from shelfledger.identity.errors import (
    AuthenticationFailed,
    Conflict,
    EventRejected,
    IdentityError,
    InvalidInput,
    NotFound,
    PasswordPolicyError,
    PermissionDenied,
    SessionInvalid,
)
from shelfledger.identity.events import (
    SignedEvent,
    VerifiedEvent,
    generate_device_keypair,
    sign_event,
)
from shelfledger.identity.models import (
    Actor,
    DeviceView,
    IdentitySettings,
    LoginResult,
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
    "NotFound",
    "PasswordPolicyError",
    "Permission",
    "PermissionDenied",
    "Role",
    "SessionInvalid",
    "SignedEvent",
    "UserView",
    "VerifiedEvent",
    "connect_with",
    "generate_device_keypair",
    "is_allowed",
    "sign_event",
]
