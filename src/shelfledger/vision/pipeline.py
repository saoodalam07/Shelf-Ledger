"""From detections to events.

The detector says where people and items are in each picture. This module turns that into the
few facts the rest of ShelfLedger needs, using the lanes, trolleys and lines from the camera's
settings:

* a rack lane's count changed (and who stood near it)      -> shelf_count
* an item was put back on its own lane                      -> put_back
* an item sits on a lane that holds something else          -> shelf_sighting / shelf_gone
* an item went into a trolley or came out of it             -> cart_add / cart_remove
* a person tied to a trolley                                -> cart_link_track
* a person crossed the billing or exit line                 -> line_crossing
* the tracker lost a person and found them again            -> track_handoff

Rules that keep it honest:

* Nothing is reported from a single frame. A move must last `zone_dwell_s`, a count must stay the
  same for `shelf_stable_s` with nobody standing in the way.
* While a person covers a lane the count is frozen, so a hand reaching in is never a missing item.
* A person gets a server track ID only when they do something that needs one (touch an item, are
  near a count change, stand at a trolley handle). Passers-by never get an ID.
* Confidence is calibrated (see calibrate.py). When the camera is unsure it sends no product at all,
  only a guess for the cashier. A conflict between what the picture says and which rack the item
  came from lowers confidence; it never raises it.
* The pipeline keeps no pictures. Crops live only for the frame they were cut from.
"""

from __future__ import annotations

import logging
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Protocol
from uuid import UUID

import cv2
import numpy as np

from shelfledger.vision import events as ev
from shelfledger.vision.calibrate import Calibrator
from shelfledger.vision.config import CameraConfig, LaneZone, TrolleyZone, Tuning
from shelfledger.vision.events import OutEvent
from shelfledger.vision.geometry import (
    Line,
    point_in_polygon,
    polygon_area,
    polygon_box,
)
from shelfledger.vision.recognize import REPORT_FLOOR, Ranked, Recognizer, Voter
from shelfledger.vision.tracker import Track, Tracker
from shelfledger.vision.types import Box, Detection

log = logging.getLogger("shelfledger.vision")

Zone = tuple[str, int]  # ("lane", index) or ("trolley", index)
Recognize = Callable[[list[Detection], "np.ndarray | None"], list[Ranked]]


class TrackIds(Protocol):
    def open_track(self) -> UUID | None:
        """A fresh anonymous person-track ID from the server, or None if it cannot be had now."""


def _dt(seconds: float) -> datetime:
    return datetime.fromtimestamp(seconds, UTC)


# ------------------------------------------------------------------------ pictures -> numbers


def crop_recognizer(recognizer: Recognizer) -> Recognize:
    """Cut each item out of the frame and name it. A detection that carries its own crop uses it."""

    def run(dets: list[Detection], image: np.ndarray | None) -> list[Ranked]:
        crops: list[np.ndarray] = []
        slots: list[int] = []
        for i, d in enumerate(dets):
            crop = d.crop if d.crop is not None else _cut(image, d.box)
            if crop is not None:
                crops.append(crop)
                slots.append(i)
        ranked: list[Ranked] = [() for _ in dets]
        for slot, result in zip(slots, recognizer.recognize(crops), strict=True):
            ranked[slot] = result
        return ranked

    return run


def _cut(image: np.ndarray | None, box: Box) -> np.ndarray | None:
    if image is None or image.ndim != 3:
        return None
    h, w = image.shape[:2]
    pad_x, pad_y = box.w * 0.05, box.h * 0.05
    x1, x2 = int(max(0.0, box.x1 - pad_x) * w), int(min(1.0, box.x2 + pad_x) * w)
    y1, y2 = int(max(0.0, box.y1 - pad_y) * h), int(min(1.0, box.y2 + pad_y) * h)
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    return image[y1:y2, x1:x2]


def appearance(det: Detection, image: np.ndarray | None) -> np.ndarray | None:
    """A coarse colour fingerprint of the clothing on a person's upper body (not the face).
    Used only to be sure that a track which vanished and one which appeared are the same walk
    through the shop; it lives in memory for seconds and is never sent or stored."""
    if isinstance(det.hint, np.ndarray) and det.hint.ndim == 1:
        v = det.hint.astype(np.float32)
    else:
        b = det.box
        torso = Box(b.x1 + b.w * 0.2, b.y1 + b.h * 0.25, b.x2 - b.w * 0.2, b.y1 + b.h * 0.65)
        crop = _cut(image, torso)
        if crop is None:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).reshape(-1)
        v = np.sqrt(hist / max(1.0, float(hist.sum())))
    n = float(np.linalg.norm(v))
    return None if n == 0 else (v / n).astype(np.float32)


# ------------------------------------------------------------------------------ runtime state


@dataclass
class _ItemState:
    voter: Voter
    zone: Zone | None
    pending: Zone | None = None
    pending_since: float = 0.0
    holder: int | None = None  # local id of the person last seen holding it
    holder_t: float = -1e9
    from_lane: int | None = None  # the lane it was last taken from
    from_t: float = -1e9
    wrong_sku: UUID | None = None


@dataclass
class _PersonState:
    uuid: UUID | None = None
    sides: dict[int, int] = field(default_factory=dict)
    handle_since: dict[int, float] = field(default_factory=dict)
    linked: set[int] = field(default_factory=set)
    appearance: np.ndarray | None = None
    frames: int = 0


@dataclass
class _Lane:
    index: int
    cfg: LaneZone
    poly: list[tuple[float, float]]
    box: Box
    area: float
    stable: int | None = None
    window: list[tuple[float, int, float, bool]] = field(default_factory=list)
    near: deque = field(default_factory=lambda: deque(maxlen=600))
    departures: deque = field(default_factory=lambda: deque(maxlen=200))
    wrong_reported: dict[UUID, int] = field(default_factory=dict)
    wrong_window: list[tuple[float, dict[UUID, int]]] = field(default_factory=list)
    wrong_holder: dict[UUID, int | None] = field(default_factory=dict)


@dataclass
class _Trolley:
    index: int
    cfg: TrolleyZone
    poly: list[tuple[float, float]]
    handle: list[tuple[float, float]] | None
    memory: list[list] = field(default_factory=list)  # [box, last_seen, sku|None]


@dataclass
class _Lost:
    uuid: UUID
    box: Box
    last_seen: float
    appearance: np.ndarray


class Pipeline:
    def __init__(
        self,
        config: CameraConfig,
        *,
        ids: TrackIds,
        recognize: Recognize | None = None,
        calibrator: Calibrator | None = None,
    ) -> None:
        self.cfg = config
        self.tuning: Tuning = config.tuning
        self._ids = ids
        self._recognize = recognize
        self._calibrator = calibrator
        t = self.tuning
        self._persons = Tracker(
            iou_min=t.person_iou_min,
            gate_diagonals=0.5,
            max_age_s=t.person_max_age_s,
            min_hits=t.min_hits,
        )
        self._items = Tracker(
            iou_min=t.item_iou_min,
            gate_diagonals=t.item_gate_diagonals,
            max_age_s=t.item_max_age_s,
            min_hits=t.min_hits,
        )
        self.lanes = [
            _Lane(
                i, z, [tuple(p) for p in z.polygon], polygon_box(z.polygon), polygon_area(z.polygon)
            )
            for i, z in enumerate(config.lanes)
        ]
        self.trolleys = [
            _Trolley(
                i,
                z,
                [tuple(p) for p in z.polygon],
                [tuple(p) for p in z.handle_polygon] if z.handle_polygon else None,
            )
            for i, z in enumerate(config.trolleys)
        ]
        self.lines = [
            (spec, Line(tuple(spec.p), tuple(spec.q), spec.inbound_side, spec.margin))
            for spec in config.lines
        ]
        self._lost: list[_Lost] = []
        self._started: float | None = None
        self.stats: Counter[str] = Counter()

    # ------------------------------------------------------------------------------ main step

    def process(
        self, ts: datetime, detections: list[Detection], image: np.ndarray | None = None
    ) -> list[OutEvent]:
        if ts.tzinfo is None:
            raise ValueError("Frame time must carry a time zone.")
        t = ts.timestamp()
        if self._started is None:
            self._started = t
        tun = self.tuning
        people = [d for d in detections if d.role == "person" and d.score >= tun.person_min_score]
        things = [d for d in detections if d.role == "item" and d.score >= tun.item_min_score]
        out: list[OutEvent] = []
        pu = self._persons.update(t, people)
        iu = self._items.update(t, things)
        self.stats["frames"] += 1
        self._person_state(t, pu.born, pu.seen, image, out)
        self._lose_people(t, pu.lost)
        self._vote(iu.seen, image)
        self._item_flow(t, iu.seen, iu.born, out)
        self._lane_observe(t, out, blind=not people and not things)
        self._people_lines(t, pu.seen, out)
        return out

    # ----------------------------------------------------------------------------- the people

    def _pstate(self, track: Track) -> _PersonState:
        st = track.extra.get("p")
        if st is None:
            st = track.extra["p"] = _PersonState()
        return st

    def _uuid_for(self, track: Track) -> UUID | None:
        """The server's ID for this person; asked for only at the first moment one is needed."""
        st = self._pstate(track)
        if st.uuid is None:
            try:
                st.uuid = self._ids.open_track()
            except Exception:  # the camera must keep running whatever the server does
                log.warning("could not get a track id")
                st.uuid = None
            if st.uuid is None:
                self.stats["no_track_id"] += 1
        return st.uuid

    def _person_by_id(self, pid: int | None) -> Track | None:
        if pid is None:
            return None
        for p in self._persons.tracks:
            if p.id == pid:
                return p
        return None

    def _person_state(self, t, born, seen, image, out) -> None:
        for p in seen:
            st = self._pstate(p)
            st.frames += 1
            if st.appearance is None or st.frames % 10 == 0:
                if p.detection is not None:
                    fresh = appearance(p.detection, image)
                    if fresh is not None:
                        st.appearance = fresh
        for p in born:
            self._try_handoff(t, p, seen, out)
        # who stands (not walks past) at a trolley handle long enough is tied to that trolley
        tun_rest = self.tuning.person_rest_speed
        for tr in self.trolleys:
            if tr.handle is None:
                continue
            for p in seen:
                st = self._pstate(p)
                foot = (p.box.center[0], p.box.y2)
                if point_in_polygon(foot, tr.handle) and self._speed(p) <= tun_rest:
                    since = st.handle_since.setdefault(tr.index, t)
                    if t - since >= self.tuning.link_seconds and tr.index not in st.linked:
                        uid = self._uuid_for(p)
                        if uid is not None:
                            st.linked.add(tr.index)
                            out.append(ev.cart_link_track(tr.cfg.trolley_no, uid, _dt(t)))
                else:
                    st.handle_since.pop(tr.index, None)

    def _lose_people(self, t: float, lost: list[Track]) -> None:
        for p in lost:
            st = self._pstate(p)
            if st.uuid is not None and st.appearance is not None:
                self._lost.append(_Lost(st.uuid, p.box, p.last_seen, st.appearance))
        horizon = t - self.tuning.handoff_window_s
        self._lost = [x for x in self._lost if x.last_seen >= horizon]

    def _matches(self, lost: _Lost, box: Box, app: np.ndarray) -> bool:
        (lx, ly), (nx, ny) = lost.box.center, box.center
        near = ((lx - nx) ** 2 + (ly - ny) ** 2) ** 0.5 <= self.tuning.handoff_distance
        return near and float(lost.appearance @ app) >= self.tuning.handoff_min_similarity

    def _try_handoff(self, t: float, p: Track, seen: list[Track], out: list[OutEvent]) -> None:
        st = self._pstate(p)
        if st.appearance is None or st.uuid is not None:
            return
        horizon = t - self.tuning.handoff_window_s
        fits = [
            x
            for x in self._lost
            if x.last_seen >= horizon and self._matches(x, p.box, st.appearance)
        ]
        if len(fits) != 1:
            if len(fits) > 1:
                self.stats["handoff_ambiguous"] += 1
            return
        old = fits[0]
        # another new person who also fits the same lost one: the camera cannot be sure
        for other in seen:
            ost = self._pstate(other)
            if other is p or ost.uuid is not None or ost.appearance is None:
                continue
            if other.first_ts >= horizon and self._matches(old, other.box, ost.appearance):
                self.stats["handoff_ambiguous"] += 1
                return
        new_id = self._uuid_for(p)
        if new_id is None:
            return
        self._lost.remove(old)
        out.append(ev.track_handoff(old.uuid, new_id, _dt(t)))
        self.stats["handoffs"] += 1

    def _people_lines(self, t: float, seen: list[Track], out: list[OutEvent]) -> None:
        for p in seen:
            st = self._pstate(p)
            foot = (p.box.center[0], p.box.y2)
            for idx, (spec, line) in enumerate(self.lines):
                side = line.side(foot)
                if side == 0:
                    continue
                previous = st.sides.get(idx, 0)
                st.sides[idx] = side
                if previous != 0 and previous != side and st.uuid is not None:
                    direction = "inbound" if side == 1 else "outbound"
                    out.append(ev.line_crossing(st.uuid, spec.kind, direction, _dt(t), _dt(t)))

    # ------------------------------------------------------------------------------ the items

    def _zone_of(self, box: Box) -> Zone | None:
        c = box.center
        best: tuple[float, Zone] | None = None
        for lane in self.lanes:
            if point_in_polygon(c, lane.poly) and (best is None or lane.area < best[0]):
                best = (lane.area, ("lane", lane.index))
        for tr in self.trolleys:
            a = polygon_area(tr.poly)
            if point_in_polygon(c, tr.poly) and (best is None or a < best[0]):
                best = (a, ("trolley", tr.index))
        return best[1] if best else None

    def _holder_of(self, box: Box) -> int | None:
        """The person whose reach the item is in. If two people fit about equally, nobody: a wrong
        name is worse than none."""
        scored: list[tuple[float, int]] = []
        for p in self._persons.confirmed():
            if p.detection is None:
                continue
            f = box.fraction_inside(p.box.grown(self.tuning.hold_grow))
            if f >= 0.5:
                scored.append((f, p.id))
        if not scored:
            return None
        scored.sort(reverse=True)
        if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.05:
            self.stats["holder_ambiguous"] += 1
            return None
        return scored[0][1]

    def _vote(self, seen: list[Track], image: np.ndarray | None) -> None:
        if self._recognize is None:
            return
        todo = []
        for tr in seen:
            st = tr.extra.get("it")
            if st is None or tr.detection is None:
                continue
            if st.voter.frames < self.tuning.max_vote_frames:
                todo.append(tr)
        if not todo:
            return
        ranked = self._recognize([tr.detection for tr in todo], image)
        for tr, r in zip(todo, ranked, strict=True):
            tr.extra["it"].voter.add(r)

    def _istate(self, tr: Track) -> _ItemState:
        st = tr.extra.get("it")
        if st is None:
            st = tr.extra["it"] = _ItemState(
                Voter(self.tuning, self._calibrator), self._zone_of(tr.first_box or tr.box)
            )
        return st

    def _speed(self, tr: Track) -> float:
        return (tr.vx**2 + tr.vy**2) ** 0.5

    def _item_flow(self, t: float, seen: list[Track], born: list[Track], out: list[OutEvent]):
        warm = t - (self._started or t) < self.tuning.warmup_s
        born_ids = {b.id for b in born}
        for tr in self._items.confirmed():
            st = self._istate(tr)
            if tr.id in born_ids:
                self._on_birth(t, tr, st, warm, out)
        for tr in seen:
            st = self._istate(tr)
            if tr.id in born_ids:
                continue
            cur = self._zone_of(tr.box)
            if cur is None or cur[0] == "trolley" or self._speed(tr) > self.tuning.rest_speed:
                h = self._holder_of(tr.box)
                if h is not None:
                    st.holder, st.holder_t = h, t
            for trolley in self.trolleys:
                for mem in trolley.memory:
                    if mem[3] == tr.id:
                        mem[0], mem[1] = tr.box, t
            if cur == st.zone:
                st.pending = None
                continue
            if st.pending != cur:
                st.pending, st.pending_since = cur, t
                continue
            if t - st.pending_since < self.tuning.zone_dwell_s:
                continue
            if cur is not None and cur[0] == "lane" and self._speed(tr) > self.tuning.rest_speed:
                continue  # still moving through the rack: not put down yet
            old, st.zone, st.pending = st.zone, cur, None
            self._moved(t, tr, st, old, cur, warm, out)

    def _on_birth(self, t: float, tr: Track, st: _ItemState, warm: bool, out) -> None:
        zone = self._zone_of(tr.box)
        st.zone = zone
        if zone is None or zone[0] != "trolley":
            return
        trolley = self.trolleys[zone[1]]
        horizon = t - self.tuning.trolley_memory_s
        for mem in trolley.memory:
            if mem[1] >= horizon and mem[0].iou(tr.box) >= 0.3:
                mem[3] = tr.id  # the same item found again after a moment of hiding
                mem[0], mem[1] = tr.box, t
                self.stats["trolley_refound"] += 1
                return
        h = self._holder_of(tr.box)
        if warm or h is None:
            # already in the basket at start-up, or appeared with nobody near: no add is claimed
            trolley.memory.append([tr.box, t, None, tr.id])
            self.stats["trolley_baseline" if warm else "trolley_unexplained"] += 1
            return
        st.holder, st.holder_t = h, t
        self._cart_add(t, tr, st, trolley, out)

    # -------------------------------------------------------------------------- zone changes

    def _moved(self, t, tr, st, old, new, warm, out) -> None:
        if old is not None and old[0] == "lane":
            self._leave_lane(t, tr, st, self.lanes[old[1]])
        if old is not None and old[0] == "trolley":
            self._leave_trolley(t, tr, st, self.trolleys[old[1]], out)
        if new is None or warm:
            return
        if new[0] == "lane":
            self._enter_lane(t, tr, st, self.lanes[new[1]], out)
        else:
            self._enter_trolley(t, tr, st, self.trolleys[new[1]], out)

    def _leave_lane(self, t, tr, st, lane: _Lane) -> None:
        holder = st.holder if t - st.holder_t < 3.0 else self._holder_of(tr.box)
        lane.departures.append((t, holder))
        st.from_lane, st.from_t = lane.index, t
        self.stats["lane_departures"] += 1

    def _enter_lane(self, t, tr, st, lane: _Lane, out) -> None:
        d = st.voter.decide()
        holder = st.holder if t - st.holder_t < 3.0 else None
        if d.guess_sku_id is None or d.sku_id is None:
            self.stats["arrival_unclear"] += 1
            return
        if d.guess_sku_id == lane.cfg.sku_id:
            if d.confidence >= self.tuning.put_back_min_confidence:
                person = self._person_by_id(holder)
                uid = self._uuid_for(person) if person is not None else None
                if uid is not None:
                    out.append(ev.put_back(lane.cfg.lane_id, 1, uid, _dt(t)))
                    self.stats["put_backs"] += 1
                else:
                    self.stats["put_back_nobody"] += 1
            else:
                self.stats["put_back_unsure"] += 1
        elif d.confidence >= self.tuning.wrong_rack_min_confidence:
            lane.wrong_holder[d.guess_sku_id] = holder
            st.wrong_sku = d.guess_sku_id

    def _leave_trolley(self, t, tr, st, trolley: _Trolley, out) -> None:
        trolley.memory = [m for m in trolley.memory if m[3] != tr.id]
        d = st.voter.decide()
        if d.sku_id is not None and d.confidence >= self.tuning.remove_min_confidence:
            out.append(ev.cart_remove(trolley.cfg.trolley_no, d.sku_id, 1, _dt(t)))
            self.stats["cart_removes"] += 1
        else:
            self.stats["remove_unclear"] += 1

    def _enter_trolley(self, t, tr, st, trolley: _Trolley, out) -> None:
        self._cart_add(t, tr, st, trolley, out)

    def _cart_add(self, t, tr, st, trolley: _Trolley, out) -> None:
        d = st.voter.decide()
        prior = None
        if st.from_lane is not None and t - st.from_t <= 10.0:
            prior = self.lanes[st.from_lane].cfg.sku_id
        sku, guess, conf = d.sku_id, d.guess_sku_id, d.confidence
        if guess is not None and prior is not None and guess != prior:
            conf *= 0.6  # the picture and the rack disagree: be less sure, never more
            self.stats["add_conflict"] += 1
            if conf < REPORT_FLOOR:
                sku = None
        if guess is None and prior is not None:
            guess = prior  # a hint for the cashier; confidence stays at zero
        person = self._person_by_id(st.holder) if t - st.holder_t < 3.0 else None
        if person is not None:
            pst = self._pstate(person)
            if trolley.index not in pst.linked:
                uid = self._uuid_for(person)
                if uid is not None:
                    pst.linked.add(trolley.index)
                    out.append(ev.cart_link_track(trolley.cfg.trolley_no, uid, _dt(t)))
        out.append(ev.cart_add(trolley.cfg.trolley_no, sku, 1, conf, guess, _dt(t)))
        trolley.memory.append([tr.box, t, sku, tr.id])
        self.stats["cart_adds"] += 1

    # ---------------------------------------------------------------------------- rack counts

    def _lane_items(self, lane: _Lane) -> tuple[list[Track], dict[UUID, int]]:
        right: list[Track] = []
        wrong: dict[UUID, int] = {}
        for tr in self._items.confirmed():
            if self._zone_of(tr.box) != ("lane", lane.index):
                continue
            st = self._istate(tr)
            d = st.voter.decide()
            if (
                d.guess_sku_id is not None
                and d.guess_sku_id != lane.cfg.sku_id
                and d.confidence >= self.tuning.wrong_rack_min_confidence
            ):
                wrong[d.guess_sku_id] = wrong.get(d.guess_sku_id, 0) + 1
            else:
                right.append(tr)
        return right, wrong

    def _occlusion(self, lane: _Lane) -> float:
        worst = 0.0
        for p in self._persons.confirmed():
            if p.detection is None:
                continue
            worst = max(worst, p.box.intersection(lane.box) / lane.box.area if lane.box.area else 0)
        return worst

    def _lane_observe(self, t: float, out: list[OutEvent], blind: bool = False) -> None:
        """`blind`: nothing at all was found in the picture. That is a camera or detector fault
        (lights off, lens covered, model crashed) far more often than every packet in view
        vanishing without a single person near, so it counts as no picture rather than as
        'everything was taken'."""
        tun = self.tuning
        if blind:
            self.stats["blank_frames"] += 1
        for lane in self.lanes:
            near: dict[int, float] = {}
            for p in self._persons.confirmed():
                if p.detection is None:
                    continue
                c = min(1.0, p.box.grown(0.3).intersection(lane.box) / lane.box.area)
                if c > 0:
                    near[p.id] = c
            lane.near.append((t, near))
            occluded = blind or self._occlusion(lane) >= tun.occlusion_overlap
            if occluded:
                lane.window.clear()
                lane.wrong_window.clear()
                continue
            right, wrong = self._lane_items(lane)
            score = sum(tr.score for tr in right) / len(right) if right else 0.9
            lane.window.append((t, len(right), score, True))
            lane.wrong_window.append((t, wrong))
            horizon = t - tun.shelf_stable_s
            lane.window = [w for w in lane.window if w[0] >= horizon - 1e-9] or lane.window[-1:]
            lane.wrong_window = [
                w for w in lane.wrong_window if w[0] >= horizon - 1e-9
            ] or lane.wrong_window[-1:]
            self._count_change(lane, t, out)
            self._wrong_change(lane, t, out)

    def _steady(self, window, t: float):
        """True when the window spans the whole stable period."""
        return bool(window) and t - window[0][0] >= self.tuning.shelf_stable_s - 1e-9

    def _count_change(self, lane: _Lane, t: float, out: list[OutEvent]) -> None:
        if not self._steady(lane.window, t):
            return
        values = {w[1] for w in lane.window}
        if len(values) != 1:
            return
        value = values.pop()
        if lane.stable is None:
            lane.stable = value  # the first steady picture is the starting point, not an event
            return
        if value == lane.stable:
            return
        start = lane.window[0][0]
        before, lane.stable = lane.stable, value
        scores = [w[2] for w in lane.window]
        confidence = self._count_confidence(lane, before, value, start, sum(scores) / len(scores))
        candidates = self._candidates(lane, start)
        out.append(
            ev.shelf_count(
                lane.cfg.lane_id, _dt(start), before, value, confidence, candidates, _dt(t)
            )
        )
        self.stats["shelf_counts"] += 1

    def _count_confidence(self, lane, before, after, start, base) -> float:
        factor = 1.0
        if after < before:
            seen = sum(1 for (dt, _) in lane.departures if start - 3.0 <= dt <= start + 1.0)
            if seen < before - after:
                factor = 0.85 if seen > 0 else 0.7
        else:
            factor = 0.9
        return max(0.05, min(0.99, base * factor))

    def _candidates(self, lane: _Lane, start: float) -> list[tuple[UUID, float]]:
        tun = self.tuning
        best: dict[int, float] = {}
        for ts, near in lane.near:
            if start - tun.candidate_window_s <= ts <= start + 0.5:
                for pid, c in near.items():
                    best[pid] = max(best.get(pid, 0.0), c)
        for dt, pid in lane.departures:
            if pid is not None and start - tun.candidate_window_s <= dt <= start + 1.0:
                best[pid] = min(1.0, best.get(pid, 0.0) + 0.3)
        ranked = sorted(best.items(), key=lambda kv: (-kv[1], kv[0]))[:25]
        result: list[tuple[UUID, float]] = []
        for pid, score in ranked:
            person = self._person_by_id(pid)
            if person is None or score < 0.05:
                continue
            uid = self._uuid_for(person)
            if uid is not None:
                result.append((uid, min(1.0, score)))
        return result

    def _wrong_change(self, lane: _Lane, t: float, out: list[OutEvent]) -> None:
        if not self._steady(lane.wrong_window, t):
            return
        first = lane.wrong_window[0][1]
        if any(w[1] != first for w in lane.wrong_window):
            return
        for sku in sorted(set(first) | set(lane.wrong_reported), key=str):
            now, then = first.get(sku, 0), lane.wrong_reported.get(sku, 0)
            if now == then:
                continue
            if now > 0:
                holder = self._person_by_id(lane.wrong_holder.get(sku))
                uid = self._uuid_for(holder) if holder is not None else None
                out.append(ev.shelf_sighting(lane.cfg.lane_id, sku, min(100, now), uid, _dt(t)))
                lane.wrong_reported[sku] = now
                self.stats["sightings"] += 1
            else:
                out.append(ev.shelf_gone(lane.cfg.lane_id, sku, _dt(t)))
                lane.wrong_reported.pop(sku, None)
                self.stats["sightings_gone"] += 1
