"""Errors raised by the case service. Messages are safe to show to a user."""


class CaseError(Exception):
    """Base class for every error the case service raises on purpose."""


class UnknownCase(CaseError):
    """The case does not exist."""


class InvalidCaseChange(CaseError):
    """The case is not in a state where this can be done (for example, already closed)."""


class InvalidDecision(CaseError):
    """The decision is malformed: missing reason, unknown outcome, missing bill."""


class BillDoesNotCover(CaseError):
    """The bill named for a 'paid after check' decision does not pay for every open unit."""
