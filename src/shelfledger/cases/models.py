"""Plain data objects of the case service."""

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from uuid import UUID


class CaseState(StrEnum):
    OPEN = "Open"  # raised, nobody has looked yet
    IN_REVIEW = "InReview"  # a person is checking
    CLOSED = "Closed"  # paid after check
    DISMISSED = "Dismissed"  # false alarm
    CONFIRMED = "Confirmed"  # the units are really missing


class Outcome(StrEnum):
    PAID_AFTER_CHECK = "paid_after_check"
    FALSE_ALARM = "false_alarm"
    LOSS_CONFIRMED = "loss_confirmed"


@dataclass(frozen=True)
class CaseSummary:
    case_id: UUID
    store_id: str
    state: CaseState
    source: str  # 'exit' (crossed the exit line) or 'sweep' (found by the daily audit)
    opened_at: datetime
    exit_at: datetime | None
    units_open: int
    items: tuple[tuple[str, int], ...]  # (product, units still open)


@dataclass(frozen=True)
class Pickup:
    """When and where units left a rack."""

    product: str
    rack_id: str
    at: datetime
    units: int
    state: str  # what happened to those units since


@dataclass(frozen=True)
class Clip:
    """A stretch of camera time to look at. `source` names the camera: the lane it watches, or
    the exit line. The window is always shown with its start and end."""

    kind: str  # 'pickup' or 'exit'
    source: str
    rack_id: str | None
    start: datetime
    end: datetime
    clip_ref: str
    retain_until: datetime


@dataclass(frozen=True)
class CaseDetail:
    summary: CaseSummary
    reason: str
    reviewer: str | None
    outcome: Outcome | None
    decision: str | None
    closed_at: datetime | None
    pickups: tuple[Pickup, ...]
    clips: tuple[Clip, ...]  # empty when the viewer may not see evidence
    tied_candidates: int  # more than 1: the camera could not tell people apart
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Resolution:
    case_id: UUID
    state: CaseState
    outcome: Outcome
    units_paid: int
    units_returned: int
    units_left_open: int
