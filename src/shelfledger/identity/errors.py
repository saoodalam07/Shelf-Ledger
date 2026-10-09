"""Errors raised by the identity service.

Messages are deliberately generic and safe to show to an end user. The precise reason
(for example "account_locked") goes to the audit log, never to the caller.
"""


class IdentityError(Exception):
    """Base class for every error the identity service raises on purpose."""


class AuthenticationFailed(IdentityError):
    """Wrong username or password, locked or inactive account. Always the same message."""

    def __init__(self) -> None:
        super().__init__("Invalid username or password.")


class SessionInvalid(IdentityError):
    """The session token is unknown, expired, idle for too long or revoked."""

    def __init__(self) -> None:
        super().__init__("Session is not valid. Please log in again.")


class PermissionDenied(IdentityError):
    """The actor's role does not allow this action."""

    def __init__(self) -> None:
        super().__init__("You are not allowed to do this.")


class MfaRequired(IdentityError):
    """The password was right, but this account needs a code from the authenticator app."""

    def __init__(self) -> None:
        super().__init__("A code from your authenticator app is needed.")


class PasswordPolicyError(IdentityError):
    """The password does not meet the policy. The message says which rule failed."""


class SetupRequired(PermissionDenied):
    """The person must finish account setup (new password or two-step sign-in) first."""

    def __init__(self) -> None:
        IdentityError.__init__(self, "Finish setting up your account first.")


class InvalidInput(IdentityError):
    """A value is malformed (username, store id, device key, ...)."""


class NotFound(IdentityError):
    """The user or device does not exist."""


class Conflict(IdentityError):
    """The action would break a rule (duplicate name, last admin, acting on yourself)."""


class EventRejected(IdentityError):
    """A signed device event failed verification. `reason` is a short code for the logs."""

    def __init__(self, reason: str) -> None:
        super().__init__("Event rejected.")
        self.reason = reason
