"""Errors raised by the shelf alert service. Messages are safe to show to a user."""


class AlertError(Exception):
    """Base class for every error the shelf alert service raises on purpose."""


class UnknownAlert(AlertError):
    """The alert does not exist."""


class InvalidAlertChange(AlertError):
    """The alert is not in a state where this can be done (for example, already fixed)."""


class InvalidSighting(AlertError):
    """The camera report does not make sense (unknown rack or product, product belongs there)."""


class InvalidInput(AlertError):
    """A quantity or a written note is malformed."""
