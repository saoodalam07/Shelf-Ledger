"""Errors raised by the cart service. Messages are safe to show to a cashier."""


class CartError(Exception):
    """Base class for every error the cart service raises on purpose."""


class UnknownCart(CartError):
    """The cart does not exist."""


class UnknownLine(CartError):
    """The cart line does not exist."""


class UnknownProduct(CartError):
    """No product has this barcode."""


class CartConflict(CartError):
    """The trolley already has a live cart, or the person is already tied to another cart."""


class InvalidCartChange(CartError):
    """The cart is not in a state where this can be done (for example, already paid)."""


class InvalidInput(CartError):
    """A value is malformed: bad quantity, missing reason, unknown confidence."""


class NeedsCheck(CartError):
    """The bill cannot be generated while some lines still wait for the cashier."""

    def __init__(self, lines: int) -> None:
        super().__init__(f"{lines} line(s) must be checked before the bill can be generated.")
        self.lines = lines


class EmptyCart(CartError):
    """A bill needs at least one product."""
