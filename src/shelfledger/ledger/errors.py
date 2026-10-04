"""Errors raised by the ledger service. Messages are safe to show to a user."""


class LedgerError(Exception):
    """Base class for every error the ledger raises on purpose."""


class InvalidEvent(LedgerError):
    """An input value is malformed or contradicts the data (bad count, unknown track, ...)."""


class UnknownReference(LedgerError):
    """A lane, SKU or track that was named does not exist."""


class InsufficientStock(LedgerError):
    """The movement would take more stock than there is."""
