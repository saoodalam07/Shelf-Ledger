"""Plain data objects of the shelf alert service. None of them holds a person."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import UUID


class AlertState(StrEnum):
    OPEN = "Open"  # a product is on the wrong rack, staff should move it
    ESCALATED = "Escalated"  # staff could not find it, or nobody dealt with it in time
    FIXED = "Fixed"  # it is back on its own rack
    CLOSED = "Closed"  # a manager closed it with a written reason


LIVE_STATES = (AlertState.OPEN, AlertState.ESCALATED)


class Resolution(StrEnum):
    MOVED_BACK = "moved_back"  # staff moved it back
    CAMERA_SAW_IT_GONE = "camera_saw_it_gone"  # the camera no longer sees it on that rack
    NOT_FOUND = "not_found"
    MANAGER_CLOSED = "manager_closed"


@dataclass(frozen=True)
class AlertSettings:
    # An alert nobody has dealt with after this long goes to the manager.
    escalate_after_minutes: int = 30
    max_quantity: int = 100

    def __post_init__(self) -> None:
        if not 1 <= self.escalate_after_minutes <= 24 * 60:
            raise ValueError("escalate_after_minutes must be between 1 and 1440")
        if not 1 <= self.max_quantity <= 1000:
            raise ValueError("max_quantity must be between 1 and 1000")


@dataclass(frozen=True)
class AlertView:
    """What floor staff see: what to move, from where, to where. No person is ever shown."""

    alert_id: UUID
    store_id: str
    sku_id: UUID
    product: str
    quantity: int
    found_rack: str  # the rack it is on now (wrong)
    home_racks: tuple[str, ...]  # the rack(s) it belongs on
    state: AlertState
    first_seen: datetime
    last_seen: datetime
    escalated_why: str | None
    resolution: Resolution | None
    note: str | None

    @property
    def message(self) -> str:
        """The wording shown to staff: a task, never an accusation."""
        where = " or ".join(self.home_racks) if self.home_racks else "its own rack"
        return (
            f"{self.quantity} x {self.product} found on rack {self.found_rack}. "
            f"Please put it back on {where}."
        )


@dataclass(frozen=True)
class SightingResult:
    alert_id: UUID
    is_new: bool
    quantity: int
    linked_units: int  # ledger units now known to be misplaced rather than missing


@dataclass(frozen=True)
class MoveResult:
    alert_id: UUID
    state: AlertState
    quantity_left: int
    returned_units: int  # ledger units that went back to Returned
