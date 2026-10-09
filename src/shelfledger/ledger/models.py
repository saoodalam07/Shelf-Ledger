"""Plain data objects of the ledger."""

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID


class EntryState(StrEnum):
    PENDING = "Pending"  # picked from the rack, not billed yet
    CLEARED = "Cleared"  # billed
    RETURNED = "Returned"  # put back on its own rack
    MISPLACED = "Misplaced"  # left on the wrong rack, still inside the store
    OPEN_CASE = "OpenCase"  # not billed by the time the person left: review needed


class MovementKind(StrEnum):
    RECEIVE = "receive"  # supplier -> godown
    RESTOCK = "restock"  # godown -> rack lane
    PULL_BACK = "pull_back"  # rack lane -> godown
    WRITE_OFF_GODOWN = "write_off_godown"  # damaged or expired in the godown
    WRITE_OFF_RACK = "write_off_rack"  # damaged or expired on a rack


@dataclass(frozen=True)
class LedgerSettings:
    # A person cannot plausibly shop longer than this. A unit still Pending after it is
    # sent to review by the daily audit even if nobody was seen at the exit line.
    max_pending_minutes: int = 240
    # Evidence clips: how much video around the moment is kept, and for how many days.
    clip_seconds_before: int = 30
    clip_seconds_after: int = 30
    evidence_days: int = 30
    # A rack count that rises can confirm a put-back, but only when it is safe: one person clearly
    # stood there (`rise_dominance`: every other person's score must be at most this share of
    # theirs) and no restock explains the rise (`rise_restock_minutes`). Set `rise_confirm` to
    # False to rely on the camera seeing the put-back alone.
    rise_confirm: bool = True
    rise_restock_minutes: int = 15
    rise_dominance: float = 0.5
    # The camera and the rack count often report the same put-back. Two reports of one put-back
    # within this many seconds settle one unit, not two.
    pair_window_seconds: int = 120

    def __post_init__(self) -> None:
        for name in ("max_pending_minutes", "clip_seconds_before", "clip_seconds_after"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if not 1 <= self.evidence_days <= 3650:
            raise ValueError("evidence_days must be between 1 and 3650")
        if self.pair_window_seconds <= 0:
            raise ValueError("pair_window_seconds must be positive")
        if self.rise_restock_minutes <= 0:
            raise ValueError("rise_restock_minutes must be positive")
        if not 0 <= self.rise_dominance < 1:
            raise ValueError("rise_dominance must be at least 0 and below 1")


@dataclass(frozen=True)
class Candidate:
    """Someone who might have taken the item. `track_id` is an anonymous per-visit ID."""

    track_id: UUID
    score: float  # 0..1, how likely according to the tracker
    reason: str | None = None


@dataclass(frozen=True)
class StockLevels:
    store_id: str
    sku_id: UUID
    godown: int
    shelf_expected: int
    shelf_observed: int | None  # None until every lane of this SKU has a camera count
    gap: int | None
    lanes_total: int
    lanes_observed: int

    @property
    def total_expected(self) -> int:
        return self.godown + self.shelf_expected


@dataclass(frozen=True)
class ShelfEventResult:
    event_id: UUID
    drop: int
    rise: int
    entry_ids: tuple[UUID, ...]
    discontinuity: bool  # the event's "before" count did not match the previous "after" count
    returned_entry_ids: tuple[UUID, ...] = ()  # units a rise safely confirmed as put back


@dataclass(frozen=True)
class ClearResult:
    cleared: tuple[UUID, ...]
    shortfall: int  # units billed for which no matching Pending entry existed


@dataclass(frozen=True)
class BillResult:
    bill_id: UUID
    cleared: int
    shortfall: int  # sold units with no recorded pick (the camera may have missed them)
    attributed: bool  # False when no track was given, so nothing could be cleared


@dataclass(frozen=True)
class Escalation:
    """A review case opened because units were not billed. Never an accusation."""

    case_id: UUID
    entry_ids: tuple[UUID, ...]
    items: tuple[tuple[str, int], ...]  # (product name, units)
    reason: str


@dataclass(frozen=True)
class CrossingResult:
    crossing_id: UUID
    escalation: Escalation | None


@dataclass(frozen=True)
class AuditLine:
    sku_id: UUID
    godown: int
    shelf_expected: int
    shelf_observed: int | None
    gap: int | None
    unresolved: int
    unexplained: int | None
    status: str


@dataclass(frozen=True)
class AuditReport:
    run_id: UUID
    store_id: str
    lines: tuple[AuditLine, ...]
    escalations: tuple[Escalation, ...]

    @property
    def findings(self) -> tuple[AuditLine, ...]:
        """Lines that need a person's attention."""
        return tuple(line for line in self.lines if line.status in ("mismatch", "incomplete"))


@dataclass(frozen=True)
class LaneView:
    """One rack lane and the product that belongs on it (what a restock screen needs)."""

    lane_id: UUID
    rack_id: str
    sku_id: UUID
    product: str
    barcode: str
