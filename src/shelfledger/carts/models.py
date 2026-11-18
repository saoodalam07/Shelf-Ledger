"""Plain data objects of the cart service."""

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from uuid import UUID


class CartState(StrEnum):
    OPEN = "Open"  # the camera is building the bill
    MANUAL = "Manual"  # the cashier scans everything, camera lines are ignored
    FINALISED = "Finalised"  # the cashier generated the bill, lines are frozen
    PAID = "Paid"  # the bill was recorded and stock counts it as sold
    CLOSED = "Closed"  # the trolley is free again


class LineClass(StrEnum):
    HIGH = "High"  # the camera is sure: counted without anyone touching it
    MEDIUM = "Medium"  # the camera is fairly sure: the cashier taps to confirm
    LOW = "Low"  # the camera is guessing: the cashier confirms or fixes
    UNKNOWN = "Unknown"  # the camera saw something it cannot name: the cashier picks the product


@dataclass(frozen=True)
class CartSettings:
    """How sure the camera must be. Below `high`, a person decides before anyone is charged."""

    high: float = 0.75
    medium: float = 0.60
    low: float = 0.30
    max_line_quantity: int = 100

    def __post_init__(self) -> None:
        if not 0.0 < self.low < self.medium < self.high <= 1.0:
            raise ValueError("thresholds must satisfy 0 < low < medium < high <= 1")
        if not 1 <= self.max_line_quantity <= 1000:
            raise ValueError("max_line_quantity must be between 1 and 1000")


@dataclass(frozen=True)
class LineView:
    line_id: UUID
    sku_id: UUID | None
    product: str | None  # None while the camera could not name it
    guess: str | None  # what the camera thought it might be (a hint, never charged)
    quantity: int
    line_class: LineClass
    confidence: float
    source: str  # camera, cashier_scan or cashier_fix
    confirmed: bool  # a cashier looked at it
    check: str | None  # why a person must look before it is charged, None when fine
    unit_price: Decimal | None  # the price at the time the bill was generated
    counted: bool  # included in the total

    @property
    def needs_check(self) -> bool:
        return self.check is not None


@dataclass(frozen=True)
class CartView:
    cart_id: UUID
    store_id: str
    trolley_no: int
    state: CartState
    manual: bool
    opened_at: datetime
    lines: tuple[LineView, ...]
    units: int  # units that are counted
    total: Decimal  # counted lines at today's price (the bill's own price once generated)
    needs_check: int  # lines waiting for the cashier
    late_events: int  # camera changes seen after the bill was generated
    tracks_linked: int
    notes: tuple[str, ...]  # hints for the cashier, always worded as "check", never as a charge
    bill_id: UUID | None = None


@dataclass(frozen=True)
class CartSummary:
    cart_id: UUID
    trolley_no: int
    state: CartState
    units: int
    total: Decimal
    needs_check: int
    late_events: int
    opened_at: datetime


@dataclass(frozen=True)
class BillLine:
    product: str
    quantity: int
    unit_price: Decimal
    subtotal: Decimal


@dataclass(frozen=True)
class BillView:
    cart_id: UUID
    lines: tuple[BillLine, ...]
    total: Decimal


@dataclass(frozen=True)
class Payment:
    cart_id: UUID
    bill_id: UUID
    total: Decimal
    cleared: int  # units the ledger marked as paid
    shortfall: int  # billed units the ledger had no matching pick for (nothing to clear)
    attributed: bool  # False: no person was tied to the trolley, so nothing could be cleared


@dataclass(frozen=True)
class CameraResult:
    """What happened to a camera report. A rejected report is normal (the cashier took over)."""

    accepted: bool
    line_id: UUID | None = None
    line_class: LineClass | None = None
    reason: str | None = None
    unmatched: int = 0  # units the camera saw put back that were never in the cart
