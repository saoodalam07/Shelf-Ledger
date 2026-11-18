"""The settings of one camera: where its racks, trolleys and lines are in the picture, and the
thresholds the pipeline uses. Written once at installation, checked strictly when loaded, and
never changed while the camera runs. Coordinates are 0..1 across the picture."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from shelfledger.vision.geometry import polygon_area, polygon_is_simple

MAX_CONFIG_BYTES = 256 * 1024

Unit = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
Pt = tuple[Unit, Unit]
Poly = Annotated[list[Pt], Field(min_length=3, max_length=32)]


class ConfigError(ValueError):
    """The settings file is not acceptable. The message says what to fix, never the values."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


def _check_polygon(points: list[Pt], what: str) -> None:
    if polygon_area(points) < 1e-4:
        raise ValueError(f"{what}: the area is too small or the points are in a line")
    if not polygon_is_simple(points):
        raise ValueError(f"{what}: the edges cross each other")


class LaneZone(_Strict):
    lane_id: UUID
    sku_id: UUID  # the product that belongs on this rack lane
    polygon: Poly

    @model_validator(mode="after")
    def _shape(self) -> LaneZone:
        _check_polygon(self.polygon, f"lane {self.lane_id}")
        return self


class TrolleyZone(_Strict):
    trolley_no: Annotated[int, Field(ge=1, le=9999)]
    polygon: Poly  # the opening of the basket as the camera sees it
    # where a person stands when they push or hold this trolley; optional
    handle_polygon: Poly | None = None

    @model_validator(mode="after")
    def _shape(self) -> TrolleyZone:
        _check_polygon(self.polygon, f"trolley {self.trolley_no}")
        if self.handle_polygon is not None:
            _check_polygon(self.handle_polygon, f"trolley {self.trolley_no} handle")
        return self


class LineSpec(_Strict):
    kind: Literal["billing", "exit"]
    p: Pt
    q: Pt
    inbound_side: Literal["left", "right"]
    margin: Annotated[float, Field(ge=0.0, le=0.2, allow_inf_nan=False)] = 0.01

    @model_validator(mode="after")
    def _shape(self) -> LineSpec:
        if math.hypot(self.q[0] - self.p[0], self.q[1] - self.p[1]) < 0.05:
            raise ValueError(f"{self.kind} line is too short")
        return self


def _f(lo: float, hi: float, default: float):
    return Field(default=default, ge=lo, le=hi, allow_inf_nan=False)


class Tuning(_Strict):
    # what the detector must be sure of before the pipeline looks at a box
    person_min_score: float = _f(0.05, 0.99, 0.50)
    item_min_score: float = _f(0.05, 0.99, 0.35)
    # a detected trolley/basket box replaces the hand-drawn opening while it is being seen
    trolley_min_score: float = _f(0.05, 0.99, 0.50)
    trolley_hold_s: float = _f(0.0, 30.0, 3.0)  # keep the last box this long when it is hidden
    trolley_smooth: float = _f(0.05, 1.0, 0.3)  # 1.0 = follow every frame exactly
    trolley_margin: float = _f(0.0, 0.5, 0.05)  # grow the box a little: items sit on the rim
    # a packet whose centre is outside the basket box still counts as in it when this share of
    # the packet lies inside (a camera that sees the basket from the side). Below 0.5 it widens
    # the rule; 0.5 or more changes nothing, since a centre outside means at most half is inside
    trolley_overlap_min: float = _f(0.2, 1.0, 0.4)
    # a box that is mostly inside another packet's box (long settled in the trolley) is a part of
    # that stack, not a new item put in: it is never billed on its own, only shown for checking
    # a packet whose box is still this much inside the basket when its removal settles never left
    remove_inside_max: float = _f(0.2, 1.0, 0.5)
    stacked_inside: float = _f(0.3, 1.0, 0.6)
    stacked_min_age_s: float = _f(0.0, 30.0, 1.0)
    # a removal is held back this long: if the same product is put in again meanwhile, it was
    # a flicker (a box lost and found again), so neither the removal nor the add is sent
    remove_hold_s: float = _f(0.0, 10.0, 2.0)
    # a new automatic add that overlaps this much with a packet already in the basket that has
    # the same name is that same packet seen again, not a second one: it goes to the cashier
    dup_overlap: float = _f(0.1, 1.0, 0.3)
    # A basket is a rigid thing: a detection much bigger than the basket has been (its box that
    # swallowed a hand or a packet beside it) is ignored, unless it stays that way for a while
    trolley_grow_max: float = _f(1.0, 3.0, 1.2)
    trolley_resync_s: float = _f(0.2, 30.0, 2.0)
    # tracking
    item_iou_min: float = _f(0.01, 0.9, 0.20)
    item_gate_diagonals: float = _f(0.05, 5.0, 0.6)
    item_max_age_s: float = _f(0.1, 10.0, 0.8)
    person_iou_min: float = _f(0.01, 0.9, 0.20)
    person_max_age_s: float = _f(0.1, 30.0, 2.0)
    min_hits: int = Field(default=3, ge=1, le=30)
    # an item must stay in a new place this long before the move counts
    zone_dwell_s: float = _f(0.05, 5.0, 0.40)
    # a rack count must be steady this long, with nobody in the way, before it is reported
    shelf_stable_s: float = _f(0.1, 30.0, 1.0)
    occlusion_overlap: float = _f(0.01, 1.0, 0.20)
    candidate_window_s: float = _f(0.5, 30.0, 3.0)
    # how near the item must be to a person's box (fraction of the person's size) to count as held
    hold_grow: float = _f(0.0, 1.0, 0.15)
    # a hand that was close to a packet a moment ago still counts as its holder (a fast hand is
    # blurred or hidden for a few pictures exactly when the packet lands in the trolley)
    holder_memory_s: float = _f(0.0, 10.0, 2.0)
    link_seconds: float = _f(0.1, 30.0, 1.0)
    # a person is "standing" at a trolley handle when they move slower than this (widths per second)
    person_rest_speed: float = _f(0.0, 2.0, 0.06)
    # recognition
    min_similarity: float = _f(0.0, 1.0, 0.60)
    margin_ref: float = _f(0.01, 1.0, 0.10)
    full_votes: int = Field(default=5, ge=1, le=60)
    uncalibrated_cap: float = _f(0.0, 0.84, 0.80)
    wrong_rack_min_confidence: float = _f(0.3, 0.99, 0.70)
    put_back_min_confidence: float = _f(0.1, 0.99, 0.80)
    remove_min_confidence: float = _f(0.1, 0.99, 0.70)
    # when the pictures taken outside name the very product that was billed, this much is enough
    remove_agree_min_confidence: float = _f(0.1, 0.99, 0.40)
    max_vote_frames: int = Field(default=40, ge=1, le=1000)
    # a picture of a packet that is more blurred than this (0 = off) is not used to name it, so
    # the name comes from the sharp moments; after `blur_patience` such pictures in a row a track
    # that never gets a sharp one is named from what there is, so it is never left unnamed
    min_sharpness: float = _f(0.0, 2000.0, 0.0)
    blur_patience: int = Field(default=6, ge=0, le=60)
    # a picture in which other packets cover more than this share (0..1, 0 = off) of the packet's
    # box has the neighbour's colours in it, so it is not used to name the packet; like blur, it
    # waits only `crowd_patience` pictures so a packet that is never alone is still named
    max_crowding: float = _f(0.0, 1.0, 0.0)
    crowd_patience: int = Field(default=10, ge=0, le=100)
    # a named track is looked at again now and then: if the picture says another product for a few
    # looks in a row, the track has jumped to a different packet and is named afresh
    identity_probe_every: int = Field(default=5, ge=1, le=100)
    identity_switch_looks: int = Field(default=3, ge=2, le=20)
    identity_switch_min_similarity: float = _f(0.3, 1.0, 0.80)
    # an item first seen inside the basket is named from this many pictures (or this long) first
    add_settle_frames: int = Field(default=8, ge=1, le=60)
    add_settle_s: float = _f(0.1, 10.0, 1.0)
    # an item put on a rack must be this still (picture widths per second) to count as put down
    rest_speed: float = _f(0.0, 2.0, 0.08)
    # after start-up the camera only looks: whatever is already in a basket is not "added"
    warmup_s: float = _f(0.0, 60.0, 2.0)
    trolley_memory_s: float = _f(0.5, 60.0, 5.0)
    # a named packet held by a person vanishes outside, and a packet of the same product appears
    # inside the basket within this many seconds: the same packet, its track was just lost on
    # the way in (0 = off)
    vanish_link_s: float = _f(0.0, 5.0, 1.5)
    # a guess is shown to the cashier (and on the window) only when it is at least this sure;
    # below it the packet is simply an unknown item
    review_hint_min_confidence: float = _f(0.0, 1.0, 0.5)
    vanish_min_confidence: float = _f(0.0, 1.0, 0.7)  # how sure the name must be to be billed
    vanish_carried: float = _f(0.0, 2.0, 0.15)  # how far (picture widths) counts as carried
    # a person who vanishes and a new one who appears: only joined when it is clearly the same
    handoff_window_s: float = _f(0.5, 30.0, 6.0)
    handoff_distance: float = _f(0.02, 1.0, 0.30)
    handoff_min_similarity: float = _f(0.5, 0.999, 0.92)

    @model_validator(mode="after")
    def _order(self) -> Tuning:
        if self.item_max_age_s < self.zone_dwell_s:
            raise ValueError("item_max_age_s must not be shorter than zone_dwell_s")
        return self


class CameraConfig(_Strict):
    version: Literal[1]
    device_id: UUID
    lanes: Annotated[list[LaneZone], Field(max_length=200)] = []
    trolleys: Annotated[list[TrolleyZone], Field(max_length=100)] = []
    lines: Annotated[list[LineSpec], Field(max_length=8)] = []
    tuning: Tuning = Tuning()

    @model_validator(mode="after")
    def _unique(self) -> CameraConfig:
        lane_ids = [z.lane_id for z in self.lanes]
        if len(set(lane_ids)) != len(lane_ids):
            raise ValueError("the same lane_id is listed twice")
        numbers = [z.trolley_no for z in self.trolleys]
        if len(set(numbers)) != len(numbers):
            raise ValueError("the same trolley_no is listed twice")
        kinds = [ln.kind for ln in self.lines]
        if kinds.count("billing") > 2 or kinds.count("exit") > 2:
            raise ValueError("at most two billing lines and two exit lines")
        if not (self.lanes or self.trolleys or self.lines):
            raise ValueError("the camera has no lane, trolley or line: nothing to watch")
        return self


def parse_config(text: str) -> CameraConfig:
    try:
        return CameraConfig.model_validate_json(text)
    except ValidationError as err:
        # field names and reasons only: never the values, which could be anything
        problems = [
            f"{'.'.join(str(p) for p in e['loc']) or 'file'}: {e['msg']}" for e in err.errors()[:8]
        ]
        if any(e["type"] == "json_invalid" for e in err.errors()):
            raise ConfigError("The settings file is not valid JSON.") from None
        raise ConfigError("The settings file has problems: " + "; ".join(problems)) from None


def load_config(path: str | Path) -> CameraConfig:
    p = Path(path)
    try:
        size = p.stat().st_size
        if size > MAX_CONFIG_BYTES:
            raise ConfigError("The settings file is too large.")
        return parse_config(p.read_text(encoding="utf-8"))
    except OSError:
        raise ConfigError("The settings file cannot be read.") from None
    except UnicodeDecodeError:
        raise ConfigError("The settings file is not UTF-8 text.") from None
