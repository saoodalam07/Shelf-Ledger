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

import pathlib

import logging
import queue
import threading
from collections import Counter, deque
from collections.abc import Callable
from concurrent.futures import Future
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
from shelfledger.vision.tracker import Hybrid, Track, Tracker
from shelfledger.vision.types import Box, Detection

log = logging.getLogger("shelfledger.vision")

# where an unseen basket's opening is when baskets are found anywhere: outside the picture
_NO_TROLLEY = [(-2.0, -2.0), (-1.99, -2.0), (-1.99, -1.99), (-2.0, -1.99)]


_EVID_LAST: dict = {}


def _save_evidence(kind: str, image, label: str) -> None:
    """evidence_guard: keep a few pictures of the moments that matter (a packet picked up, hidden,
    taken across the exit line) in the 'evidence' folder, with a web page listing them, so a guard
    can look at what happened. It never stops the camera."""
    try:
        import time as _t
        from datetime import datetime as _dt_

        import cv2

        if image is None:
            return
        now = _t.time()
        if now - _EVID_LAST.get(kind, 0.0) < 1.5:
            return
        _EVID_LAST[kind] = now
        folder = pathlib.Path("evidence")
        folder.mkdir(exist_ok=True)
        stamp = _dt_.now().strftime("%Y%m%d-%H%M%S")
        name = f"{stamp}_{kind}.jpg"
        img = image.copy()
        cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(img, f"{stamp}  {kind.upper()}  {label}"[:90], (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imwrite(str(folder / name), img)
        files = sorted(folder.glob("*.jpg"), reverse=True)[:60]
        rows = "".join(
            f'<div style="display:inline-block;margin:6px"><img src="{f.name}" width="420"><br>{f.stem}</div>'
            for f in files
        )
        (folder / "index.html").write_text(
            "<html><body style='font-family:sans-serif'><h2>Evidence (newest first)</h2>"
            + rows
            + "</body></html>",
            encoding="utf-8",
        )
    except Exception:
        pass


class _NamingPool:
    """A few helper threads that run naming jobs. They are daemon threads on purpose: when the
    video is over the program ends at once, it does not sit waiting for an answer that no longer
    matters."""

    def __init__(self, workers: int) -> None:
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._workers = workers
        self._closed = False
        for n in range(workers):
            threading.Thread(target=self._work, name=f"naming-{n}", daemon=True).start()

    def submit(self, fn, *args) -> Future:  # type: ignore[no-untyped-def]
        job: Future = Future()
        self._jobs.put((job, fn, args))
        return job

    def shutdown(self) -> None:
        self._closed = True
        for _ in range(self._workers):
            self._jobs.put(None)

    def _work(self) -> None:
        while True:
            item = self._jobs.get()
            if item is None:
                return
            job, fn, args = item
            if self._closed or not job.set_running_or_notify_cancel():
                continue
            try:
                job.set_result(fn(*args))
            except BaseException as err:  # noqa: BLE001 - handed to whoever collects the answer
                job.set_exception(err)


_MAX_IN_FLIGHT = 3  # naming jobs one packet may have on their way at the same time
_PIECE_AREA = 0.25  # a piece is at most this share of the bigger box's area
_PIECE_INSIDE = 0.5  # and at least this share of it lies inside the (widened) bigger box
_PIECE_MARGIN = 0.15  # the bigger box is widened by this share of its size on every side
_COAST_BASKET_S = 2.0  # a packet in the basket or in a hand may stay out of sight this long
_WEAK_REACH = 0.15  # boxes this far below `item_min_score` may continue a track, never start one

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


def detection_names(dets: list[Detection], image: np.ndarray | None) -> list[Ranked]:
    """For a detector trained on the products themselves: the name is already on the detection,
    from this very picture. (Same shape as `crop_recognizer`'s answer.)"""
    return [d.named for d in dets]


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


SHARP_SIDE = 240  # every picture is made this size first, so big and small are fairly compared


def crop_sharpness(crop: np.ndarray | None) -> float:
    """How sharp a cut-out picture is (higher is sharper); 0 for no picture. The picture is made
    the same size first, so a small packet and a big one are compared fairly."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    scale = SHARP_SIDE / max(gray.shape[:2])
    inter = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=inter)
    return float(cv2.Laplacian(small, cv2.CV_64F).var())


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
    pending_add: tuple[float, int] | None = None  # (time first seen, trolley) until it is named
    review_only: bool = False  # arrived with nobody seen near: a line for the cashier, no bill
    pending_remove: tuple[float, int, Voter] | None = None  # (left at, trolley, voter from inside)
    probes: int = 0  # pictures since it was last looked at again once its naming had finished
    blur_skips: int = 0  # blurred pictures in a row that were not used for naming
    crowd_skips: int = 0  # pictures in a row with other packets over this one, not used
    contradicted: int = 0  # looks in a row that named another product than the track's
    in_cart: int | None = None  # the trolley it was added to and not (yet) removed from
    born_t: float | None = None  # when it first showed up inside the basket (held by someone)
    stacked: bool = False  # it showed up inside a packet already settled there
    leave_box: object = None  # stay_guard: where its box was when it first looked 'outside'
    reappeared: bool = False  # a billed packet seen again under a new track: no second review line
    fragment: bool = False  # a small box at the edge of a bigger packet's box: a piece of it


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
    live: Box | None = None  # where the detector last saw this trolley (smoothed)
    live_t: float = -1e9
    size: tuple[float, float] | None = None  # its usual width and height in the picture
    too_big_since: float | None = None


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
        auto_trolley: bool = False,
        background_naming: int = 0,
    ) -> None:
        # background_naming: how many naming jobs may run beside the video at once (0 = the video
        # waits for each answer, as before). The answers are used when they arrive, a little later.
        # auto_trolley: the configured trolleys are only places for baskets. Wherever a basket is
        # seen, the nearest free one takes it and its opening follows it; where no basket is
        # seen there is no trolley, so nothing can be added.
        self.auto_trolley = auto_trolley
        self.cfg = config
        self.tuning: Tuning = config.tuning
        self._ids = ids
        self._recognize = recognize
        self._calibrator = calibrator
        if not 0 <= background_naming <= 16:
            raise ValueError("background_naming must be between 0 and 16.")
        self._pool = (
            _NamingPool(background_naming) if background_naming and recognize is not None else None
        )
        self._pending: list[tuple[list[Track], Future, np.ndarray | None]] = []
        # named packets a person was holding that vanished outside the basket:
        # [last seen, product, holder, used]
        self._vanished: deque[list] = deque(maxlen=12)
        self._in_flight: Counter[int] = Counter()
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
            hybrid=Hybrid(start_min_score=t.item_min_score),
            age_limit=self._item_age_limit,
            track_name=self._track_name,
            det_name=self._det_name,
        )
        from shelfledger.vision.ultra_tracker import swap_item_tracker

        self._items = swap_item_tracker(self._items, self.tuning)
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
        self._held: list[tuple[float, OutEvent]] = []  # removals waiting to be confirmed
        self.ledger: Counter[tuple[int, str]] = Counter()  # what was billed: (trolley, sku) -> n
        self._recent_people: deque[tuple[float, Box]] = deque(maxlen=400)
        self._started: float | None = None
        self._now = 0.0
        self.stats: Counter[str] = Counter()
        # Optional diagnostics: called as trace(kind, info). Never used in normal running.
        self.trace: Callable[[str, dict], None] | None = None

    # ------------------------------------------------------------------------------ main step

    def process(
        self, ts: datetime, detections: list[Detection], image: np.ndarray | None = None
    ) -> list[OutEvent]:
        if ts.tzinfo is None:
            raise ValueError("Frame time must carry a time zone.")
        t = ts.timestamp()
        self._now = t
        if self._started is None:
            self._started = t
        tun = self.tuning
        people = [d for d in detections if d.role == "person" and d.score >= tun.person_min_score]
        things = [d for d in detections if d.role == "item" and d.score >= tun.item_min_score]
        # a blurred packet gives a weak box: it may keep a track going, but never starts one
        weak_floor = max(0.05, tun.item_min_score - _WEAK_REACH)
        things_all = [d for d in detections if d.role == "item" and d.score >= weak_floor]
        baskets = [
            d for d in detections if d.role == "trolley" and d.score >= tun.trolley_min_score
        ]
        out: list[OutEvent] = []
        self._follow_trolleys(t, baskets)
        for d in people:
            self._recent_people.append((t, d.box))
        pu = self._persons.update(t, people)
        self._trace_people(pu.seen, t)
        iu = self._items.update(t, things_all)
        self.stats["frames"] += 1
        self._person_state(t, pu.born, pu.seen, image, out)
        self._lose_people(t, pu.lost)
        self._vote(iu.seen, image)
        self._item_flow(t, iu.seen, iu.born, out)
        for gone in iu.lost:
            self._note_vanished(gone)
            self._settle_add(t, gone, out, force=True)
            self._settle_remove(t, gone, out, force=True)
        for li, ts_ in self.__dict__.pop("_takes", []):  # take_guard
            lane = self.lanes[li]
            before = lane.stable if lane.stable else 1
            after = max(before - 1, 0)
            out.append(
                ev.shelf_count(
                    lane.cfg.lane_id, _dt(ts_), before, after, 0.8, self._candidates(lane, ts_), _dt(t)
                )
            )
            if lane.stable:
                lane.stable = after  # the same missing packet is not counted a second time
            self.stats["take_reports"] += 1
        self._lane_observe(t, out, blind=not people and not things)
        self._people_lines(t, pu.seen, out)
        self._last_image = image
        self._item_lines(t, iu.seen, out)
        return self._through_ledger(t, out)

    def flush(self) -> list[OutEvent]:
        """End of the video: nothing contradicted the held removals, so they all go out."""
        done = [e for _, e in self._held]
        self._held.clear()
        for e in done:
            self._book(e)
        return done

    @staticmethod
    def _sku_of(e: OutEvent) -> str | None:
        return e.payload.get("sku_id") or e.payload.get("guess_sku_id")

    def _book(self, e: OutEvent) -> None:
        sku = e.payload.get("sku_id")
        if sku is None or e.type not in ("cart_add", "cart_remove"):
            return
        key = (int(e.payload["trolley_no"]), str(sku))
        if e.type == "cart_add":
            self.ledger[key] += 1
        elif e.type == "cart_remove" and self.ledger[key] > 0:
            self.ledger[key] -= 1

    def _through_ledger(self, t: float, out: list[OutEvent]) -> list[OutEvent]:
        """Bill only changes that last. A removal waits a moment: if the same product is put
        back in meanwhile (a box lost and found again), neither is sent."""
        hold = self.tuning.remove_hold_s
        sent: list[OutEvent] = []
        for e in out:
            if e.type == "cart_remove":
                self._held.append((t, e))
                continue
            if e.type == "cart_add":
                sku = self._sku_of(e)
                for i, (_, held) in enumerate(self._held):
                    same_trolley = held.payload["trolley_no"] == e.payload["trolley_no"]
                    if same_trolley and sku is not None and self._sku_of(held) == sku:
                        del self._held[i]
                        self.stats["flicker_cancelled"] += 1
                        e = None
                        break
                if e is None:
                    continue
            self._book(e)
            sent.append(e)
        keep = []
        for t0, e in self._held:
            if t - t0 >= hold:
                self._book(e)
                sent.append(e)
            else:
                keep.append((t0, e))
        self._held = keep
        return sent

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
            # cross_guard: a hand is not a person walking out; and a body cut off by the picture
            # has no feet in view, so its middle is what crosses the line
            if getattr(p.detection, "hint", None) == "hand":
                continue
            st = self._pstate(p)
            foot = p.box.center
            for idx, (spec, line) in enumerate(self.lines):
                side = line.side(foot)
                if side == 0:
                    continue
                previous = st.sides.get(idx, 0)
                st.sides[idx] = side
                if previous != 0 and previous != side and st.uuid is not None:
                    direction = "inbound" if side == 1 else "outbound"
                    out.append(ev.line_crossing(st.uuid, spec.kind, direction, _dt(t), _dt(t)))
                    if spec.kind == "exit" and direction == "outbound":
                        self._ev_shot("exit-person", f"person {p.id}")
                        if p.id in self.__dict__.get("_carry", {}):
                            self.stats["carry_exit_crossings"] += 1
                            if self.trace is not None:
                                self.trace("carry_cross", {"id": p.id})

    def _item_lines(self, t: float, seen: list[Track], out: list[OutEvent]) -> None:
        """item_exit_guard: a packet that is in a trolley's bill crossing the exit line counts as
        that trolley crossing it, whether or not a person is seen: the goods leaving unpaid is
        what matters. One stand-in track id per trolley carries the crossing to the server."""
        if not self.lines:
            return
        virt = self.__dict__.setdefault("_virt", {})
        last = self.__dict__.setdefault("_virt_last", {})
        for tr in seen:
            st = tr.extra.get("it")
            if st is None or st.in_cart is None:
                continue
            sides = tr.extra.setdefault("iside", {})
            for idx, (spec, line) in enumerate(self.lines):
                if spec.kind != "exit":
                    continue
                side = line.side(tr.box.center)
                if side == 0:
                    continue
                previous = sides.get(idx, 0)
                sides[idx] = side
                if previous == 0 or previous == side:
                    continue
                trolley = self.trolleys[st.in_cart]
                key = (trolley.index, side)
                if t - last.get(key, -1e9) < 5.0:
                    continue
                last[key] = t
                uid = virt.get(trolley.index)
                if uid is None:
                    try:
                        uid = self._ids.open_track()
                    except Exception:
                        uid = None
                    if uid is None:
                        continue
                    virt[trolley.index] = uid
                    out.append(ev.cart_link_track(trolley.cfg.trolley_no, uid, _dt(t)))
                direction = "inbound" if side == 1 else "outbound"
                out.append(ev.line_crossing(uid, spec.kind, direction, _dt(t), _dt(t)))
                self.stats["item_exit_crossings"] += 1
                if direction == "outbound":
                    self._ev_shot("exit-item", f"trolley {trolley.cfg.trolley_no} goods")
                    if self.trace is not None:
                        self.trace("item_cross", {"trolley": trolley.cfg.trolley_no})

    # ------------------------------------------------------------------------------ the items

    def _zone_of(self, box: Box) -> Zone | None:
        c = box.center
        best: tuple[float, Zone] | None = None
        for lane in self.lanes:
            if point_in_polygon(c, lane.poly) and (best is None or lane.area < best[0]):
                best = (lane.area, ("lane", lane.index))
        for tr in self.trolleys:
            poly = self._trolley_poly(tr)
            a = polygon_area(poly)
            if self._in_opening(box, poly) and (best is None or a < best[0]):
                best = (a, ("trolley", tr.index))
        return best[1] if best else None

    def _in_opening(self, box: Box, poly: list[tuple[float, float]]) -> bool:
        """The packet's centre is inside the opening, or (for a box-shaped opening) most of the
        packet is: a packet put in from the side has its centre on the rim for a moment."""
        if point_in_polygon(box.center, poly):
            return True
        xs, ys = {p[0] for p in poly}, {p[1] for p in poly}
        if len(poly) != 4 or len(xs) != 2 or len(ys) != 2 or box.area <= 0:
            return False
        opening = Box(min(xs), min(ys), max(xs), max(ys))
        return box.intersection(opening) / box.area >= self.tuning.trolley_overlap_min

    # ---------------------------------------------------------------- where the trolley is now

    def _trolley_poly(self, tr: _Trolley) -> list[tuple[float, float]]:
        """The opening to use now: the detected trolley box (a little grown) while it is being
        seen, and for a few seconds after it was last seen (a hand over it hides it); otherwise
        the one drawn in the config. A trolley that moves therefore carries its opening along."""
        if tr.live is not None and self._now - tr.live_t <= self._basket_hold():
            b = tr.live.grown(self.tuning.trolley_margin)
            return [(b.x1, b.y1), (b.x2, b.y1), (b.x2, b.y2), (b.x1, b.y2)]
        if self.auto_trolley:
            return _NO_TROLLEY
        return tr.poly

    def _basket_hold(self) -> float:
        """How long a basket that cannot be seen (a hand over it) keeps its opening. Longer when
        the basket is found anywhere: with no drawn opening to fall back to, losing it for a few
        seconds would look like everything in it was taken out."""
        hold = self.tuning.trolley_hold_s
        return max(hold, 10.0) if self.auto_trolley else hold

    def _follow_trolleys(self, t: float, baskets: list[Detection]) -> None:
        """Hand each detected trolley box to the configured trolley it belongs to: the one whose
        drawn opening it overlaps most, or is nearest to. One box belongs to one trolley."""
        if self.auto_trolley:
            for tr in self.trolleys:
                if tr.live is not None and t - tr.live_t > self._basket_hold():
                    tr.live, tr.size = None, None  # gone: free for a basket seen anywhere
        if not baskets or not self.trolleys:
            return
        used_trolleys: set[int] = set()
        used_boxes: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        for i, tr in enumerate(self.trolleys):
            ref = polygon_box(tr.poly) if tr.live is None else tr.live
            for j, d in enumerate(baskets):
                overlap = ref.iou(d.box)
                dist = (
                    (ref.center[0] - d.box.center[0]) ** 2 + (ref.center[1] - d.box.center[1]) ** 2
                ) ** 0.5
                near = ref.w + ref.h  # roughly a trolley's width and height away is too far
                if overlap > 0 or dist < near:
                    pairs.append((overlap - dist * 0.1 + d.score * 0.01, i, j))
        for _, i, j in sorted(pairs, reverse=True):
            tr, box = self.trolleys[i], baskets[j].box
            if i in used_trolleys or j in used_boxes:
                continue
            used_trolleys.add(i)
            used_boxes.add(j)
            a = self.tuning.trolley_smooth
            tun = self.tuning
            if tr.size is not None and (
                box.w > tr.size[0] * tun.trolley_grow_max
                or box.h > tr.size[1] * tun.trolley_grow_max
            ):
                tr.too_big_since = t if tr.too_big_since is None else tr.too_big_since
                if t - tr.too_big_since < tun.trolley_resync_s:
                    self.stats["trolley_box_rejected"] += 1
                    continue  # keep the last good box
                tr.size = None  # it stayed this big: the camera moved or zoomed, start again
            tr.too_big_since = None
            tr.size = (
                (box.w, box.h)
                if tr.size is None
                else (
                    tr.size[0] + 0.05 * (box.w - tr.size[0]),
                    tr.size[1] + 0.05 * (box.h - tr.size[1]),
                )
            )
            if tr.live is None or t - tr.live_t > tun.trolley_hold_s:
                tr.live = box
            else:
                p = tr.live
                tr.live = Box(
                    p.x1 + a * (box.x1 - p.x1),
                    p.y1 + a * (box.y1 - p.y1),
                    p.x2 + a * (box.x2 - p.x2),
                    p.y2 + a * (box.y2 - p.y2),
                )
            tr.live_t = t
            if self.trace is not None:
                poly = self._trolley_poly(tr)
                self.trace(
                    "basket",
                    {
                        "t": round(self._rel(), 2),
                        "trolley": tr.index,
                        "poly": [[round(x, 3), round(y, 3)] for x, y in poly],
                    },
                )

    def _inside_settled_item(self, t: float, tr: Track) -> bool:
        """Is this new box mostly inside a packet that has long been in the trolley? Then it is
        most likely a packet seen between or behind others, a part of the stack, not a new one."""
        tun = self.tuning
        for other in self._items.confirmed():
            if other.id == tr.id or t - other.first_ts < tun.stacked_min_age_s:
                continue
            ost = other.extra.get("it")
            if ost is None or ost.zone is None or ost.zone[0] != "trolley":
                continue
            if tr.box.fraction_inside(other.box) >= tun.stacked_inside:
                return True
        return False

    def _same_packet_inside(self, tr: Track, sku: UUID) -> bool:
        """Is a packet with this same name already in the basket under this new box?"""
        need = self.tuning.dup_overlap
        for other in self._items.confirmed():
            if other.id == tr.id:
                continue
            ost = other.extra.get("it")
            if ost is None or ost.zone is None or ost.zone[0] != "trolley" or ost.review_only:
                continue
            if ost.pending_add is not None:
                continue
            if ost.voter.decide().sku_id != sku:
                continue
            if tr.box.iou(other.box) >= need or tr.box.fraction_inside(other.box) >= 0.6:
                return True
        return False

    def _person_recently_near(self, t: float, box: Box) -> bool:
        """Was a person (a hand, an arm) at this item a moment ago? Used when the person track
        itself is gone for a few pictures: fast hands are blurred or covered exactly then."""
        horizon = t - self.tuning.holder_memory_s
        for seen_at, pb in reversed(self._recent_people):
            if seen_at < horizon:
                break
            if box.fraction_inside(pb.grown(self.tuning.hold_grow)) >= 0.3:
                return True
        return False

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
            # holder_nested_guard: a hand inside a body is one person, not two: pick the hand
            tracks = {q.id: q for q in self._persons.confirmed()}
            ta, tb = tracks.get(scored[0][1]), tracks.get(scored[1][1])
            if ta is not None and tb is not None:
                kinds = {getattr(ta.detection, "hint", None), getattr(tb.detection, "hint", None)}
                if "hand" in kinds and "hand" not in (kinds - {"hand"}):
                    hand, other = (ta, tb) if getattr(ta.detection, "hint", None) == "hand" else (tb, ta)
                    cx, cy = hand.box.center
                    ob = other.box
                    if ob.x1 <= cx <= ob.x2 and ob.y1 <= cy <= ob.y2:
                        return hand.id
            self.stats["holder_ambiguous"] += 1
            return None
        return scored[0][1]

    def _rel(self) -> float:
        return self._now - (self._started or self._now)

    def _vote(self, seen: list[Track], image: np.ndarray | None) -> None:
        if self._recognize is None:
            return
        self._collect_names()
        todo = []
        for tr in seen:
            if tr.detection is None or tr.extra.get("low_match"):
                continue  # a weak box is good enough to follow a packet, not to name it
            st = self._istate(tr)  # a track is named from its very first confirmed picture
            if st.voter.frames < self.tuning.max_vote_frames:
                if self._usable(tr, st, image, seen, patient=True):
                    todo.append(tr)
                continue
            st.probes += 1  # naming is finished, but the track may jump to another packet
            if st.probes % self.tuning.identity_probe_every == 0 and self._usable(
                tr, st, image, seen, patient=False
            ):
                todo.append(tr)
        if self._pool is not None:
            todo = [tr for tr in todo if self._in_flight[tr.id] < _MAX_IN_FLIGHT]
            if not todo:
                return
            snapshot = image.copy() if image is not None else None
            job = self._pool.submit(self._recognize, [tr.detection for tr in todo], snapshot)
            for tr in todo:
                self._in_flight[tr.id] += 1
            self._pending.append((todo, job, snapshot))
            return
        if not todo:
            return
        ranked = self._recognize([tr.detection for tr in todo], image)
        self._apply_names(todo, ranked, image)

    def _collect_names(self) -> None:
        """Take in the naming answers that have come back since the last picture."""
        waiting = []
        for todo, job, snapshot in self._pending:
            if not job.done():
                waiting.append((todo, job, snapshot))
                continue
            for tr in todo:
                self._in_flight[tr.id] -= 1
                if self._in_flight[tr.id] <= 0:
                    del self._in_flight[tr.id]
            self._apply_names(todo, job.result(), snapshot)  # a failed job raises here, as before
        self._pending = waiting

    def close(self) -> None:
        """Stop the naming helpers; answers still on their way are dropped."""
        if self._pool is not None:
            self._pool.shutdown()
            self._pending.clear()
            self._in_flight.clear()

    def _apply_names(
        self, todo: list[Track], ranked: list[Ranked], image: np.ndarray | None
    ) -> None:
        for tr, r in zip(todo, ranked, strict=True):
            st = tr.extra["it"]
            self._check_identity(tr, st, r)
            if st.voter.frames < self.tuning.max_vote_frames:
                st.voter.add(r)
            if self.trace is not None and tr.detection is not None:
                crop = (
                    tr.detection.crop
                    if tr.detection.crop is not None
                    else _cut(image, tr.detection.box)
                )
                b = tr.box
                self.trace(
                    "vote",
                    {
                        "t": round(self._rel(), 2),
                        "track": tr.id,
                        "box": [round(b.x1, 3), round(b.y1, 3), round(b.x2, 3), round(b.y2, 3)],
                        "top": [[str(k), round(v, 3)] for k, v in r[:3]],
                        "crop": crop,
                    },
                )

    def _usable(
        self,
        tr: Track,
        st: _ItemState,
        image: np.ndarray | None,
        seen: list[Track],
        *,
        patient: bool,
    ) -> bool:
        """Sharp enough and not crowded by other packets: the two conditions for naming from a
        picture."""
        return self._sharp_enough(tr, st, image, patient=patient) and self._alone_enough(
            tr, st, seen, patient=patient
        )

    def _alone_enough(self, tr: Track, st: _ItemState, seen: list[Track], *, patient: bool) -> bool:
        """Is the packet mostly clear of other packets? Where another item's box covers a big part
        of this one, the picture of it contains the neighbour too. Same patience rule as blur."""
        limit = self.tuning.max_crowding
        if limit <= 0 or tr.box.area <= 0:
            return True
        covered = sum(
            tr.box.intersection(o.box)
            for o in seen
            if o is not tr and o.detection is not None and o.detection.role == "item"
        )
        if covered / tr.box.area <= limit:
            st.crowd_skips = 0
            return True
        self.stats["crowded_skipped"] += 1
        if patient:
            st.crowd_skips += 1
            if st.crowd_skips > self.tuning.crowd_patience:
                st.crowd_skips = 0
                self.stats["crowded_used_anyway"] += 1
                return True
        return False

    def _sharp_enough(
        self, tr: Track, st: _ItemState, image: np.ndarray | None, *, patient: bool
    ) -> bool:
        """Is this picture of the packet sharp enough to name it from? A blurred one waits for a
        sharper moment. While a track is being named it waits only `blur_patience` pictures, so a
        packet that is never sharp is still named from what there is; a look that only checks
        whether the track jumped to another packet never uses a blurred picture."""
        limit = self.tuning.min_sharpness
        if limit <= 0 or tr.detection is None:
            return True
        crop = tr.detection.crop if tr.detection.crop is not None else _cut(image, tr.detection.box)
        if crop is None or crop_sharpness(crop) >= limit:
            st.blur_skips = 0
            return True
        self.stats["blurry_skipped"] += 1
        if patient:
            st.blur_skips += 1
            if st.blur_skips > self.tuning.blur_patience:
                st.blur_skips = 0
                self.stats["blurry_used_anyway"] += 1
                return True
        return False

    def _check_identity(self, tr: Track, st: _ItemState, ranked: Ranked) -> None:
        """A track that was one packet and is now plainly another (the box slid from the packet
        that stayed to the one lifted out) must not keep the old name: start naming it afresh."""
        tun = self.tuning
        current = st.voter.decide().guess_sku_id
        top = ranked[0] if ranked else None
        if (
            current is None
            or top is None
            or st.voter.frames < tun.identity_switch_looks
            or top[0] == current
            or top[1] < tun.identity_switch_min_similarity
        ):
            st.contradicted = 0
            return
        st.contradicted += 1
        if st.contradicted < tun.identity_switch_looks:
            return
        st.voter = Voter(tun, self._calibrator)
        st.contradicted = 0
        self.stats["identity_switches"] += 1
        if self.trace is not None:
            self.trace(
                "identity_switch",
                {
                    "t": round(self._rel(), 2),
                    "track": tr.id,
                    "was": str(current),
                    "now": str(top[0]),
                },
            )

    def _item_age_limit(self, tr: Track) -> float:
        """How long a packet may stay out of sight before the tracker gives it up. Longer while it
        is in the basket or in a hand (a hand or a neighbour hides it for a moment): it keeps its
        number and is not taken for a new packet when it shows up again."""
        base = self.tuning.item_max_age_s
        st = tr.extra.get("it")
        if st is None:
            return base
        in_basket = (st.zone is not None and st.zone[0] == "trolley") or st.in_cart is not None
        held = st.holder is not None and tr.last_seen - st.holder_t <= self.tuning.holder_memory_s
        return max(base, _COAST_BASKET_S) if in_basket or held else base

    def _track_name(self, tr: Track) -> UUID | None:
        """The product this track has been named as (only when the camera is sure), else None."""
        st = tr.extra.get("it")
        return None if st is None else st.voter.decide().sku_id

    def _det_name(self, det: Detection) -> UUID | None:
        """The product a detector trained on the products says this box is, else None."""
        ranked = getattr(det, "named", None)
        if not ranked:
            return None
        sku, score = ranked[0]
        return sku if score >= self.tuning.identity_switch_min_similarity else None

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
            if self.trace is not None:
                b, g = tr.box, self._hint(st.voter.decide())
                self.trace(
                    "track",
                    {
                        "t": round(self._rel(), 2),
                        "track": tr.id,
                        "box": [round(b.x1, 3), round(b.y1, 3), round(b.x2, 3), round(b.y2, 3)],
                        "zone": list(st.zone) if st.zone else None,
                        "guess": str(g) if g else None,
                    },
                )
            self._settle_add(t, tr, out)
            self._settle_remove(t, tr, out)
            self._wrong_check(t, tr, st, out)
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

    def _settle_add(self, t: float, tr: Track, out, *, force: bool = False) -> None:
        """An item that first showed up inside the basket is added once it has been looked at for
        a few pictures (or for a moment), not on the very first one, which says nothing yet."""
        st = tr.extra.get("it")
        if st is None or st.pending_add is None:
            return
        t0, index = st.pending_add
        if (
            force
            or st.voter.frames >= self.tuning.add_settle_frames
            or t - t0 >= self.tuning.add_settle_s
        ):
            st.pending_add = None
            self._cart_add(t, tr, st, self.trolleys[index], out)

    def _vanish_facts(self, tr: Track) -> dict:
        """What is known about a packet that is no longer seen: named? held? carried far?"""
        st = tr.extra.get("it")
        zone = self._zone_of(tr.box)
        # inside = it was settled in the basket (and billed); only touching the opening is not
        settled = st is not None and (
            (st.zone is not None and st.zone[0] == "trolley") or st.in_cart is not None
        )
        facts: dict = {
            "inside": settled
            if st is not None
            else bool(zone is not None and zone[0] == "trolley"),
            "guess": None,
            "frames": 0,
            "held": False,
            "carried": False,
            "near": False,
            "far": 0.0,
        }
        if st is None:
            return facts
        d = st.voter.decide()
        facts["guess"], facts["frames"] = d.guess_sku_id, d.frames
        facts["held"] = bool(
            st.holder is not None and tr.last_seen - st.holder_t <= self.tuning.holder_memory_s
        )
        if tr.first_box is not None:
            a, b = tr.first_box, tr.box
            far = ((a.x1 + a.x2 - b.x1 - b.x2) ** 2 + (a.y1 + a.y2 - b.y1 - b.y2) ** 2) ** 0.5 / 2
            facts["far"] = round(far, 3)
            facts["carried"] = far >= self.tuning.vanish_carried > 0
        facts["near"] = self._person_recently_near(tr.last_seen, tr.box)
        return facts

    def _vanish_entry(self, tr: Track) -> list | None:
        """[last seen, product, holder, used] when this is a named packet a person was holding,
        outside the basket; otherwise None."""
        if tr.extra.get("claimed"):
            return None  # it was already shown to be a packet that arrived inside
        f = self._vanish_facts(tr)
        if f["inside"] or f["guess"] is None or f["frames"] < 2:
            return None
        if f["held"] or f["carried"] or f["near"]:
            st = tr.extra["it"]
            return [tr.last_seen, f["guess"], st.holder, False, tr]
        return None

    def _note_vanished(self, tr: Track) -> None:
        """A named packet a person was holding disappeared outside the basket. If one of the same
        product shows up inside it a moment later, the track was only lost on the way in."""
        if self.tuning.vanish_link_s <= 0:
            return
        entry = self._vanish_entry(tr)
        if entry is not None:
            self._vanished.append(entry)
            self._carry_mark(entry)
            try:  # take_guard: a named packet that disappeared where it sat on a rack, with
                st_ = tr.extra.get("it")  # somebody beside it, was taken: report it now
                if st_ is not None and st_.zone is not None and st_.zone[0] == "lane":
                    self.__dict__.setdefault("_takes", []).append((st_.zone[1], tr.last_seen))
            except Exception:
                pass
        if self.trace is not None:
            f = self._vanish_facts(tr)
            self.trace(
                "lost",
                {
                    "t": round(tr.last_seen - (self._started or tr.last_seen), 2),
                    "track": tr.id,
                    "remembered": entry is not None,
                    **{k: (str(v)[:4] if k == "guess" and v else v) for k, v in f.items()},
                },
            )

    def _vanished_near(self, t: float) -> bool:
        """Is there such a packet that has just gone (or is out of sight right now, not yet given
        up on by the tracker)?"""
        window = self.tuning.vanish_link_s
        if window <= 0:
            return False
        if any(not e[3] and -0.5 <= t - e[0] <= window for e in self._vanished):
            return True
        return bool(self._unseen_entries(t))

    def _unseen_entries(self, t: float) -> list[list]:
        """Packets out of sight right now that the tracker has not yet given up on."""
        found = []
        for tr in self._items.confirmed():
            # rescue_same_frame: the new box can be born in the very frame the old one was last seen
            if tr.detection is None and -0.5 <= t - tr.last_seen <= self.tuning.vanish_link_s:
                entry = self._vanish_entry(tr)
                if entry is not None:
                    found.append(entry)
        return found

    def _rescue(
        self, t: float, st: _ItemState, guess: UUID | None, confidence: float = 1.0
    ) -> bool:
        """Is this packet, first seen inside the basket, the one that just vanished outside it?"""
        if st.born_t is None or st.stacked or guess is None or self.tuning.vanish_link_s <= 0:
            return False
        if confidence < self.tuning.vanish_min_confidence:
            self.stats["rescue_not_sure_enough"] += 1
            return False
        if self.trace is not None:
            self.trace(
                "rescue_try",
                {
                    "t": round(st.born_t - (self._started or st.born_t), 2),
                    "guess": str(guess)[:4],
                    "remembered": [
                        [round(e[0] - (self._started or e[0]), 2), str(e[1])[:4], e[3]]
                        for e in [*self._vanished, *self._unseen_entries(st.born_t)]
                    ],
                },
            )
        for e in [*self._vanished, *self._unseen_entries(st.born_t)]:
            if e[3] or e[1] != guess:
                continue
            if -0.5 <= st.born_t - e[0] <= self.tuning.vanish_link_s:
                e[3] = True  # one lost track explains one packet, never two
                self._carry_clear(e[1])
                e[4].extra["claimed"] = True
                if st.holder is None and e[2] is not None:
                    st.holder, st.holder_t = e[2], t
                self.stats["rescued_from_outside"] += 1
                return True
        return False

    def _piece_of_another(self, tr: Track) -> bool:
        """Is this new box a small piece of a bigger packet's box (its leading edge or a crumpled
        part of it)? The bigger box's frame is widened a little, because a packet that is moving
        is a frame ahead of the piece. Only used to spare the cashier a second 'review needed'
        line, and only when the camera cannot name the piece."""
        b = tr.box
        if b.area <= 0:
            return False
        for other in self._items.confirmed():
            if other.id == tr.id or other.detection is None:
                continue
            o = other.box
            if o.area <= 0 or b.area > _PIECE_AREA * o.area:
                continue
            mx, my = _PIECE_MARGIN * o.w, _PIECE_MARGIN * o.h
            w = min(b.x2, o.x2 + mx) - max(b.x1, o.x1 - mx)
            h = min(b.y2, o.y2 + my) - max(b.y1, o.y1 - my)
            if w > 0 and h > 0 and w * h >= _PIECE_INSIDE * b.area:
                return True
        return False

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
        st.fragment = self._piece_of_another(tr)
        h = self._holder_of(tr.box)
        explained = self._vanished_near(t)
        if self.trace is not None:
            self.trace(
                "birth_inside",
                {"t": round(self._rel(), 2), "track": tr.id, "warm": warm, "vanished": explained},
            )
        if warm and not explained:
            # already in the basket at start-up: no add is claimed
            trolley.memory.append([tr.box, t, None, tr.id])
            self.stats["trolley_baseline"] += 1
            return
        # A box that is first seen *inside* the basket was never seen coming in from outside: it
        # may be a packet whose box was lost and found again, one pulled up from under others, or
        # a part of a stack. It is never billed by itself, only shown to the cashier to check.
        if self._inside_settled_item(t, tr):
            self.stats["trolley_stacked"] += 1
            st.stacked = True
            st.review_only = True
            st.pending_add = (t, trolley.index)
            if h is not None:
                st.holder, st.holder_t = h, t
            return
        if h is not None or self._person_recently_near(t, tr.box):
            self.stats["trolley_born_inside"] += 1
            st.born_t = t
            st.review_only = True
            st.pending_add = (t, trolley.index)
            if h is not None:
                st.holder, st.holder_t = h, t
            return
        # appeared with nobody near: never billed, but the cashier is told something is new
        self.stats["trolley_unexplained"] += 1
        if explained:
            st.born_t = t  # rescue_unexplained: it may be the packet that just vanished in a hand
        if self.trace is not None:
            self.trace(
                "unexplained",
                {
                    "t": round(t - (self._started or t), 2),
                    "track": tr.id,
                    "votes": st.voter.summary(),
                    "frames_voted": st.voter.frames,
                },
            )
        st.review_only = True
        st.pending_add = (t, trolley.index)

    # -------------------------------------------------------------------------- zone changes

    def _moved(self, t, tr, st, old, new, warm, out) -> None:
        if new is not None and new[0] == "lane":
            self._carry_clear(st.voter.decide().guess_sku_id)
        if self.trace is not None:
            b = tr.box
            self.trace(
                "zone",
                {
                    "t": round(t - (self._started or t), 2),
                    "track": tr.id,
                    "from": list(old) if old else None,
                    "to": list(new) if new else None,
                    "box": [round(b.x1, 3), round(b.y1, 3), round(b.x2, 3), round(b.y2, 3)],
                    "speed": round(self._speed(tr), 3),
                },
            )
        if old is not None and old[0] == "lane":
            self._leave_lane(t, tr, st, self.lanes[old[1]])
        if old is not None and old[0] == "trolley":
            self._leave_trolley(t, tr, st, self.trolleys[old[1]], out)
        if new is not None and new[0] == "trolley" and st.pending_remove is not None:
            self._cancel_remove(st)
            return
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

    def _wrong_check(self, t, tr, st, out) -> None:
        wp = getattr(st, "wrong_pending", None)
        if wp is None:
            return
        li, t0 = wp
        if t - t0 > 5.0 or st.zone != ("lane", li):
            if self.trace is not None:
                d_ = st.voter.decide()
                self.trace(
                    "wrong_gave_up",
                    {
                        "t": round(t - (self._started or t), 2),
                        "track": tr.id,
                        "looks_like": str(d_.guess_sku_id)[:4] if d_.guess_sku_id else None,
                        "confidence": round(float(d_.confidence), 2),
                        "still_there": st.zone == ("lane", li),
                    },
                )
            st.wrong_pending = None
            return
        lane = self.lanes[li]
        d = st.voter.decide()
        if d.guess_sku_id is None:
            return
        if d.guess_sku_id == lane.cfg.sku_id:
            if d.confidence >= self.tuning.wrong_rack_min_confidence:
                st.wrong_pending = None  # it is on the right rack
            return
        if d.confidence < self.tuning.wrong_rack_min_confidence:
            return
        st.wrong_pending = None
        holder = st.holder if t - st.holder_t < 3.0 else None
        lane.wrong_holder[d.guess_sku_id] = holder
        try:
            person = self._person_by_id(holder)
            uid = self._uuid_for(person) if person is not None else None
            reported = lane.wrong_reported.get(d.guess_sku_id, 0)
            out.append(ev.shelf_sighting(lane.cfg.lane_id, d.guess_sku_id, 1, uid, _dt(t)))
            lane.wrong_reported[d.guess_sku_id] = reported + 1
            self.stats["sightings_late"] += 1
        except Exception:
            pass

    def _enter_lane(self, t, tr, st, lane: _Lane, out) -> None:
        st.wrong_pending = (lane.index, t)  # wrong_wait_guard: look again while it sits there
        d = st.voter.decide()
        if self.trace is not None:  # wrong_trace_guard
            self.trace(
                "arrive",
                {
                    "t": round(t - (self._started or t), 2),
                    "track": tr.id,
                    "on_rack_of": str(lane.cfg.sku_id)[:4],
                    "looks_like": str(d.guess_sku_id)[:4] if d.guess_sku_id else None,
                    "confidence": round(float(d.confidence), 2),
                    "frames": d.frames,
                },
            )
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
            # wrong_now_guard: report a packet put on the wrong rack right away, not only after
            # the rack has been clear of people for a full second (a person standing at the table
            # would hide the rack for as long as they stayed)
            try:
                person = self._person_by_id(holder)
                uid = self._uuid_for(person) if person is not None else None
                reported = lane.wrong_reported.get(d.guess_sku_id, 0)
                out.append(ev.shelf_sighting(lane.cfg.lane_id, d.guess_sku_id, 1, uid, _dt(t)))
                lane.wrong_reported[d.guess_sku_id] = reported + 1
                st.wrong_pending = None  # reported already: no second look needed
                self.stats["sightings_now"] += 1
            except Exception:
                pass

    def _leave_trolley(self, t, tr, st, trolley: _Trolley, out) -> None:
        """An item left the trolley. What it is is decided from the pictures taken now, outside,
        where it is held up and in plain view, not from its long life among the other packets
        (a box sliding from the packet that stays to the one lifted out keeps a wrong name)."""
        trolley.memory = [m for m in trolley.memory if m[3] != tr.id]
        st.pending_remove = (t, trolley.index, st.voter)
        st.leave_box = tr.box
        st.voter = Voter(self.tuning, self._calibrator)
        st.contradicted = 0

    def _settle_remove(self, t: float, tr: Track, out, *, force: bool = False) -> None:
        st = tr.extra.get("it")
        if st is None or st.pending_remove is None:
            return
        t0, index, inside = st.pending_remove
        # stay_guard: a packet that has not really moved is still in the trolley (its box only
        # changed shape or slipped over the edge). It leaves the bill only once it is carried away.
        lb = st.leave_box
        if lb is not None:
            ox, oy = lb.center
            cx, cy = tr.box.center
            moved = ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5
            # stay_guard2: only a packet carried clearly away from where it sat has left
            if moved < max(1.5 * min(tr.box.w, tr.box.h), 0.15):
                if force:
                    st.pending_remove = None
                    st.voter = inside
                    self.stats["remove_stayed_put"] += 1
                return
        if not (
            force
            or st.voter.frames >= self.tuning.add_settle_frames
            or t - t0 >= self.tuning.add_settle_s
        ):
            return
        st.pending_remove = None
        trolley = self.trolleys[index]
        if self._mostly_inside(tr, trolley):
            # its centre slipped over the edge for a moment (a shaking camera, a hand), but the
            # packet itself is still in the basket: it never left. It still counts as being in the
            # basket, so when it really does leave later, that is noticed and judged again
            # (before, it stayed "outside" forever and a real removal was never looked at).
            st.voter = inside
            st.zone = ("trolley", index)
            self.stats["remove_still_inside"] += 1
            return
        d = st.voter.decide()
        if d.sku_id is None and st.voter.frames < 3:
            d = (
                inside.decide()
            )  # hardly seen outside at all: the name it had inside is all there is
        if self.trace is not None:
            di = inside.decide()
            self.trace(
                "remove_try",
                {
                    "t": round(t - (self._started or t), 2),
                    "track": tr.id,
                    "outside": [
                        str(d.guess_sku_id)[:4] if d.guess_sku_id else None,
                        d.confidence,
                        d.frames,
                    ],
                    "inside": [
                        str(di.guess_sku_id)[:4] if di.guess_sku_id else None,
                        di.confidence,
                        di.frames,
                    ],
                    "needs": self.tuning.remove_min_confidence,
                },
            )
        agrees = (
            d.sku_id is not None
            and st.in_cart == index
            and d.sku_id == inside.decide().sku_id
            and d.confidence >= self.tuning.remove_agree_min_confidence
        )
        if d.sku_id is not None and (agrees or d.confidence >= self.tuning.remove_min_confidence):
            out.append(ev.cart_remove(trolley.cfg.trolley_no, d.sku_id, 1, _dt(t)))
            st.in_cart = None
            self.stats["cart_removes"] += 1
        else:
            self.stats["remove_unclear"] += 1

    def _mostly_inside(self, tr: Track, trolley: _Trolley) -> bool:
        poly = self._trolley_poly(trolley)
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        opening = Box(min(xs), min(ys), max(xs), max(ys))
        return tr.box.fraction_inside(opening) >= self.tuning.remove_inside_max

    def _cancel_remove(self, st: _ItemState) -> None:
        """It went back into the trolley before the removal was settled: it never left."""
        if st.pending_remove is not None:
            st.voter = st.pending_remove[2]
            st.pending_remove = None

    def _enter_trolley(self, t, tr, st, trolley: _Trolley, out) -> None:
        if st.in_cart == trolley.index:
            # it was added to this trolley and no removal was ever sent: its box only slipped out
            # for a moment (a hand, a shake) and came back. It is the same packet, not a new one.
            self.stats["reentry_not_added"] += 1
            return
        self._cart_add(t, tr, st, trolley, out)

    def _billed_but_not_in_view(self, trolley: _Trolley, sku: UUID, me: Track) -> bool:
        """Were more packets of this product billed to this trolley than are in view inside it
        right now? Then a packet that just showed up inside, named the same, is most likely one of
        the billed ones seen again under a new track (a hand or a neighbour hid it), not a new one.
        Never used to bill anything; it only stops a second 'review needed' line for it."""
        billed = self.ledger[(int(trolley.cfg.trolley_no), str(sku))]
        if billed <= 0:
            return False
        in_view = 0
        for other in self._items.confirmed():
            if other.id == me.id or other.detection is None:
                continue
            ost = other.extra.get("it")
            if ost is None or ost.zone is None or ost.zone[0] != "trolley":
                continue
            if ost.review_only and not ost.reappeared:
                continue  # a line for the cashier only, it does not stand for a billed packet
            if ost.voter.decide().sku_id == sku:
                in_view += 1
        return billed > in_view

    def _hint(self, d) -> UUID | None:  # type: ignore[no-untyped-def]
        """The product a packet might be, only when the camera is at least a little sure; below
        that it is an unknown item and no name is shown."""
        if d.guess_sku_id is None or d.confidence < self.tuning.review_hint_min_confidence:
            return None
        return d.guess_sku_id

    def _lost_billed_match(self, t: float, tr: Track, trolley: _Trolley, sku: UUID) -> bool:
        """A box first seen inside the basket with the name of a packet that is already BILLED, whose
        own track is gone and whose last place it overlaps: that packet found again (it was hidden
        for longer than the tracker's memory). Re-link it; no bill and no review line."""
        alive = {o.id for o in self._items.confirmed()}
        best = None
        for mem in trolley.memory:
            if mem[2] != sku or mem[3] in alive or mem[3] == tr.id:
                continue
            if t - mem[1] > 20.0:
                continue
            ov = max(
                tr.box.iou(mem[0]),
                tr.box.fraction_inside(mem[0]),
                mem[0].fraction_inside(tr.box),
            )
            if ov < 0.15:
                continue
            if best is None or ov > best[0]:
                best = (ov, mem)
        if best is None:
            return False
        mem = best[1]
        mem[3] = tr.id
        mem[0], mem[1] = tr.box, t
        return True

    def _cart_add(self, t, tr, st, trolley: _Trolley, out) -> None:
        # already_billed_guard: this same packet is already a named line in this trolley, so a
        # second, vaguer add for it must not create a ghost "Not recognised" line
        if any(m[3] == tr.id and m[2] is not None for m in trolley.memory):
            self.stats["add_already_billed"] += 1
            st.in_cart = trolley.index
            return
        st.in_cart = trolley.index
        d = st.voter.decide()
        if st.review_only and self._rescue(t, st, d.guess_sku_id, d.confidence):
            st.review_only = False
        if st.review_only:
            # nobody was seen putting it there, so nothing is charged: the guess goes to the
            # cashier as a line to check, with no product and no confidence
            if d.sku_id is not None and self._lost_billed_match(t, tr, trolley, d.sku_id):
                self.stats["review_suppressed_same_packet"] += 1
                return
            guess = self._hint(d)
            if st.fragment and guess is None:
                # a nameless small piece of a bigger packet: nothing new to check
                self.stats["review_suppressed_fragment"] += 1
                return
            if guess is not None and self._billed_but_not_in_view(trolley, guess, tr):
                # the same product was billed and is not all in view: this is that packet seen
                # again, so the cashier is not shown it a second time (nothing is billed either)
                st.reappeared = True
                trolley.memory.append([tr.box, t, None, tr.id])
                self.stats["review_suppressed_reappeared"] += 1
                return
            if self.trace is not None:
                self.trace(
                    "cart_add",
                    {
                        "t": round(t - (self._started or t), 2),
                        "track": tr.id,
                        "review_only": True,
                        "votes": st.voter.summary(),
                    },
                )
            out.append(ev.cart_add(trolley.cfg.trolley_no, None, 1, 0.0, guess, _dt(t)))
            trolley.memory.append([tr.box, t, None, tr.id])
            self.stats["cart_review_adds"] += 1
            return
        if d.sku_id is not None and self._same_packet_inside(tr, d.sku_id):
            self.stats["add_duplicate_overlap"] += 1
            guess = d.guess_sku_id
            out.append(ev.cart_add(trolley.cfg.trolley_no, None, 1, 0.0, guess, _dt(t)))
            trolley.memory.append([tr.box, t, None, tr.id])
            return
        prior = None
        if st.from_lane is not None and t - st.from_t <= 10.0:
            prior = self.lanes[st.from_lane].cfg.sku_id
        sku, guess, conf = d.sku_id, d.guess_sku_id, d.confidence
        if guess is not None and prior is not None and guess != prior:
            conf *= 0.6  # the picture and the rack disagree: be less sure, never more
            self.stats["add_conflict"] += 1
            if conf < REPORT_FLOOR:
                sku = None
        if sku is None and guess is not None and self._hint(d) is None:
            guess = None  # the picture is too unsure to name a product: show an unknown item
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
        if self.trace is not None:
            self.trace(
                "cart_add",
                {
                    "t": round(t - (self._started or t), 2),
                    "track": tr.id,
                    "track_age_s": round(t - tr.first_ts, 2),
                    "hits": tr.hits,
                    "frames_voted": d.frames,
                    "votes": st.voter.summary(),
                    "confidence": conf,
                    "prior_lane_sku": str(prior) if prior else None,
                },
            )
        out.append(ev.cart_add(trolley.cfg.trolley_no, sku, 1, conf, guess, _dt(t)))
        self._carry_clear(sku)
        trolley.memory.append([tr.box, t, sku, tr.id])
        self.stats["cart_adds"] += 1

    # ---------------------------------------------------------------------------- rack counts

    # carry_guard: who is carrying a packet that went out of sight (pocket, bag) ------------------

    def _carry_mark(self, entry) -> None:
        try:
            pid = entry[2]
            if pid is None:
                pid = self._holder_of(entry[4].box)
            if pid is not None:
                self.__dict__.setdefault("_carry", {})[pid] = {"sku": entry[1], "t": entry[0]}
                self.stats["carry_marked"] += 1
                self._ev_shot("hidden", f"packet gone from view, held by person {pid}")
            else:
                c = entry[4].box.center
                self.__dict__.setdefault("_carry_pending", []).append(
                    {"sku": entry[1], "t": entry[0], "pos": (c[0], c[1])}
                )
                self.stats["carry_pending"] += 1
        except Exception:  # a label must never stop the camera
            pass

    def _ev_shot(self, kind: str, label: str) -> None:
        _save_evidence(kind, getattr(self, "_last_image", None), label)

    def _carry_clear(self, sku) -> None:
        try:
            carry = self.__dict__.get("_carry", {})
            for pid in [k for k, v in carry.items() if v["sku"] == sku]:
                del carry[pid]
            pend = self.__dict__.get("_carry_pending", [])
            pend[:] = [x for x in pend if x["sku"] != sku]
        except Exception:
            pass

    def _trace_people(self, seen, t=None) -> None:
        if self.trace is None:
            return
        try:
            carry = self.__dict__.setdefault("_carry", {})
            pend = self.__dict__.setdefault("_carry_pending", [])
            if t is not None:
                pend[:] = [x for x in pend if t - x["t"] <= 10.0]
                for p in seen:
                    if p.id in carry:
                        continue
                    g = p.box.grown(0.15)
                    for x in list(pend):
                        cx, cy = x["pos"]
                        if g.x1 <= cx <= g.x2 and g.y1 <= cy <= g.y2:
                            carry[p.id] = {"sku": x["sku"], "t": x["t"]}
                            pend.remove(x)
                            self._uuid_for(p)
                            self.stats["carry_adopted"] += 1
                            break
            for hnd in seen:
                if getattr(hnd.detection, "hint", None) != "hand" or hnd.id not in carry:
                    continue
                cx, cy = hnd.box.center
                for body in seen:
                    if body is hnd or getattr(body.detection, "hint", None) == "hand":
                        continue
                    bb = body.box
                    if bb.x1 <= cx <= bb.x2 and bb.y1 <= cy <= bb.y2 and body.id not in carry:
                        carry[body.id] = carry[hnd.id]
                        self._uuid_for(body)
            last = self.__dict__.setdefault("_carry_last", {})  # stick_guard
            ids = {p.id for p in seen}
            if t is not None:
                for p in seen:
                    if p.id in carry:
                        b = p.box
                        last[p.id] = (p.box.center, t, [round(b.x1, 3), round(b.y1, 3), round(b.x2, 3), round(b.y2, 3)])
                for p in seen:
                    if p.id in carry:
                        continue
                    cx, cy = p.box.center
                    best = None
                    for pid, ent in list(last.items()):
                        if pid in ids or pid not in carry or t - ent[1] > 4.0:
                            continue
                        dd = ((ent[0][0] - cx) ** 2 + (ent[0][1] - cy) ** 2) ** 0.5
                        if dd < 0.3 and (best is None or dd < best[0]):
                            best = (dd, pid)
                    if best is not None:
                        carry[p.id] = carry.pop(best[1])
                        last.pop(best[1], None)
                        b = p.box
                        last[p.id] = (p.box.center, t, [round(b.x1, 3), round(b.y1, 3), round(b.x2, 3), round(b.y2, 3)])
                        self._uuid_for(p)
                        self.stats["carry_inherited"] += 1
            for x in pend:
                self.trace(
                    "carry_pending",
                    {"pos": [round(x["pos"][0], 3), round(x["pos"][1], 3)], "sku": str(x["sku"])},
                )
            hold: dict = {}  # hold_guard: who is holding which named packet right now
            if t is not None:
                for it in self._items.confirmed():
                    ist = it.extra.get("it")
                    if (
                        ist is None
                        or it.detection is None
                        or ist.holder is None
                        or t - ist.holder_t > 1.0
                        or ist.in_cart is not None
                        or (ist.zone is not None and ist.zone[0] == "trolley")
                    ):
                        continue
                    # pick_guard: a packet is 'in hand' only once it has really been lifted (moved
                    # away from where it sat, or is moving now), not when a hand is just beside it
                    fb = it.first_box
                    if fb is not None:
                        ax, ay = fb.center
                        bx, by = it.box.center
                        away = ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5
                        if away < max(0.6 * min(it.box.w, it.box.h), 0.04) and self._speed(it) <= self.tuning.rest_speed:
                            continue
                    g = ist.voter.decide().guess_sku_id
                    if g is not None:
                        hold[ist.holder] = g
                        seen_hold = self.__dict__.setdefault("_hold_shot", set())
                        if (ist.holder, g) not in seen_hold:
                            seen_hold.add((ist.holder, g))
                            self._ev_shot("picked", f"person {ist.holder} picked a packet")
                for hnd in seen:
                    if getattr(hnd.detection, "hint", None) == "hand" and hnd.id in hold:
                        cx, cy = hnd.box.center
                        for body in seen:
                            bb = body.box
                            if (
                                body is not hnd
                                and getattr(body.detection, "hint", None) != "hand"
                                and bb.x1 <= cx <= bb.x2
                                and bb.y1 <= cy <= bb.y2
                            ):
                                hold.setdefault(body.id, hold[hnd.id])
            for p in seen:
                c = carry.get(p.id)
                b = p.box
                self.trace(
                    "person",
                    {
                        "id": p.id,
                        "box": [round(b.x1, 3), round(b.y1, 3), round(b.x2, 3), round(b.y2, 3)],
                        "carry": str(c["sku"]) if c else None,
                        "hold": str(hold[p.id]) if p.id in hold else None,
                    },
                )
            if t is not None:
                for pid, c in carry.items():
                    ent = last.get(pid)
                    if pid not in ids and ent is not None and t - ent[1] <= 4.0:
                        self.trace(
                            "person",
                            {"id": pid, "box": ent[2], "carry": str(c["sku"]), "hold": None},
                        )
            for spec, _line in self.lines:
                self.trace(
                    "line",
                    {"which": spec.kind, "p": list(spec.p), "q": list(spec.q)},
                )
        except Exception:
            pass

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
