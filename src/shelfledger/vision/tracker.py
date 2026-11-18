"""Follow boxes from frame to frame and give each a steady number.

Matching uses overlap first and, for small fast things (an item in a hand), how far the centres
moved compared with the box size. Assignment is optimal for the whole frame (Hungarian), not
greedy. A box seen for fewer than `min_hits` frames is "tentative" and never reported, so a one-
frame flicker cannot become a pick or a person.

With `hybrid` switched on (the item tracker uses it) the tracker also takes the best ideas of the
well-known trackers and adds one that only this project can use:

* weak boxes (the idea of ByteTrack): the low-score box of a blurred packet may *continue* a track
  that already exists, but it can never start one, so a fast hand no longer breaks the line;
* an honest memory (the spirit of OC-SORT): while a track is out of sight its speed fades instead
  of running on, the search area grows with the time it has been missing, and when it is found
  again its speed is worked out from where it was last really seen;
* twin boxes: a box that would start a new track but lies almost exactly over a box that is
  already followed (or over a stronger new one) is its twin, not a new packet. A packet that is
  already followed is never dropped for this: a second packet carried in and put right on top of
  the first keeps its own track;
* names: when the camera already says which product a box is, the same name is preferred and is
  found again from further away, and a different name makes a worse match.

Without `hybrid` nothing above is used and the tracker behaves exactly as it always did.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from shelfledger.vision.types import Box, Detection

MAX_DETECTIONS = 300  # per frame; the most confident are kept, so a flood cannot slow the camera
_BIG = 1e6


@dataclass(frozen=True)
class Hybrid:
    """The extra abilities of the item tracker. Every number can be tuned; the defaults were
    chosen to be careful: each of them can only keep or join, never invent, a packet."""

    start_min_score: float  # a box below this may continue a track but never starts one
    low_iou_min: float = 0.30  # a weak box must overlap its track at least this much
    gate_growth: float = 1.5  # the search area grows by this fraction per second of silence
    coast_damping: float = 2.0  # while unseen, speed fades like exp(-damping * seconds)
    reacquire_s: float = 0.25  # after a gap this long, speed is taken from the last real sighting
    dedupe_iou: float = 0.80  # a would-be new box overlapping a followed one this much is a twin
    same_name_gate_boost: float = 1.6  # the search area is this much larger for the same name
    same_name_bonus: float = 0.25  # taken off the match cost when the names agree
    other_name_penalty: float = 0.60  # added to the match cost when the names differ


@dataclass
class Track:
    id: int
    box: Box
    score: float
    first_ts: float
    last_seen: float  # last time a detection matched this track
    hits: int = 1
    vx: float = 0.0
    vy: float = 0.0
    first_box: Box | None = None
    detection: Detection | None = None  # the detection of the current frame, if matched
    extra: dict = field(default_factory=dict)  # for the pipeline's own notes
    damp: float = 0.0  # how fast the speed fades while unseen (per second); 0 = it does not

    def predicted(self, ts: float) -> Box:
        dt = max(0.0, ts - self.last_seen)
        reach = (1.0 - math.exp(-self.damp * dt)) / self.damp if self.damp > 0 else dt
        dx, dy = self.vx * reach, self.vy * reach
        return Box(self.box.x1 + dx, self.box.y1 + dy, self.box.x2 + dx, self.box.y2 + dy)


@dataclass
class Update:
    seen: list[Track]  # confirmed tracks matched to a detection in this frame
    born: list[Track]  # tracks that became confirmed in this frame
    lost: list[Track]  # confirmed tracks removed in this frame


class Tracker:
    def __init__(
        self,
        *,
        iou_min: float,
        gate_diagonals: float,
        max_age_s: float,
        min_hits: int,
        hybrid: Hybrid | None = None,
        age_limit: Callable[[Track], float] | None = None,
        track_name: Callable[[Track], Hashable | None] | None = None,
        det_name: Callable[[Detection], Hashable | None] | None = None,
    ) -> None:
        """`age_limit(track)`: how long this track may stay unseen before it is given up (never
        shorter than `max_age_s`). `track_name` / `det_name`: which product a track / a box is,
        or None when that is not known; only used together with `hybrid`."""
        self._iou_min = iou_min
        self._gate = gate_diagonals
        self._max_age = max_age_s
        self._min_hits = min_hits
        self._hybrid = hybrid
        self._age_limit = age_limit
        self._track_name = track_name
        self._det_name = det_name
        self._det_names: list[Hashable | None] = []
        self._tracks: list[Track] = []
        self._next = 1
        self._last_ts: float | None = None

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    def confirmed(self) -> list[Track]:
        return [t for t in self._tracks if t.hits >= self._min_hits]

    def update(self, ts: float, detections: list[Detection]) -> Update:
        if self._last_ts is not None and ts < self._last_ts:
            ts = self._last_ts  # a clock that stepped back must not run the tracker backwards
        self._last_ts = ts
        if len(detections) > MAX_DETECTIONS:
            detections = sorted(detections, key=lambda d: -d.score)[:MAX_DETECTIONS]
        hy = self._hybrid
        names: list[Hashable | None] = [None] * len(detections)
        if hy is not None and self._det_name is not None:
            names = [self._det_name(d) for d in detections]
        self._det_names = names
        for t in self._tracks:
            t.detection = None
            t.extra.pop("low_match", None)
        strong = [
            i for i, d in enumerate(detections) if hy is None or d.score >= hy.start_min_score
        ]
        weak = [
            i for i, d in enumerate(detections) if hy is not None and d.score < hy.start_min_score
        ]
        pairs = self._assign(ts, detections, list(range(len(self._tracks))), strong, weak=False)
        matched_tracks = {ti for ti, _ in pairs}
        weak_pairs: list[tuple[int, int]] = []
        if weak:
            free = [
                ti
                for ti, t in enumerate(self._tracks)
                if ti not in matched_tracks and t.hits >= self._min_hits
            ]
            weak_pairs = self._assign(ts, detections, free, weak, weak=True)
        matched_tracks |= {ti for ti, _ in weak_pairs}
        matched_dets = {di for _, di in pairs} | {di for _, di in weak_pairs}
        weak_set = set(weak_pairs)
        born: list[Track] = []
        for ti, di in [*pairs, *weak_pairs]:
            t, d = self._tracks[ti], detections[di]
            was_confirmed = t.hits >= self._min_hits
            dt = ts - t.last_seen
            if dt > 1e-6:
                (ox, oy), (nx, ny) = t.box.center, d.box.center
                if hy is not None and dt >= hy.reacquire_s:
                    # found again after a gap: the old speed is a guess, the last sighting is not
                    t.vx, t.vy = (nx - ox) / dt, (ny - oy) / dt
                else:
                    t.vx = 0.5 * t.vx + 0.5 * (nx - ox) / dt
                    t.vy = 0.5 * t.vy + 0.5 * (ny - oy) / dt
            t.box, t.score, t.last_seen, t.detection = d.box, d.score, ts, d
            if (ti, di) in weak_set:
                t.extra["low_match"] = True
            t.hits += 1
            if not was_confirmed and t.hits >= self._min_hits:
                born.append(t)
        survivors: list[Track] = []
        lost: list[Track] = []
        for i, t in enumerate(self._tracks):
            if i in matched_tracks:
                survivors.append(t)
            elif t.hits < self._min_hits:
                continue  # a tentative track that missed a frame is dropped silently
            elif ts - t.last_seen > self._limit(t):
                lost.append(t)
            else:
                survivors.append(t)  # coasting: not seen this frame, not given up on yet
        starts = [di for di in strong if di not in matched_dets]  # a weak box never starts a track
        if hy is not None:
            starts = self._without_twins(detections, starts, matched_dets)
        for di in starts:
            d = detections[di]
            t = Track(
                self._next,
                d.box,
                d.score,
                ts,
                ts,
                first_box=d.box,
                detection=d,
                damp=hy.coast_damping if hy is not None else 0.0,
            )
            self._next += 1
            survivors.append(t)
            if t.hits >= self._min_hits:
                born.append(t)
        self._tracks = survivors
        seen = [t for t in survivors if t.detection is not None and t.hits >= self._min_hits]
        return Update(seen, born, lost)

    def _limit(self, t: Track) -> float:
        """How long this track may stay unseen before it is given up."""
        if self._age_limit is None:
            return self._max_age
        return max(self._max_age, self._age_limit(t))

    def _without_twins(
        self, dets: list[Detection], starts: list[int], followed: set[int]
    ) -> list[int]:
        """Of the boxes that would start a track, drop those that lie almost exactly over a box
        already followed, or over a stronger box that starts one: they are twins of it. Boxes the
        camera has named as different products are never twins. Only starts are filtered; a box
        that continues a track is never dropped."""
        hy = self._hybrid
        if hy is None or hy.dedupe_iou <= 0 or not starts:
            return starts
        names = self._det_names
        keep: list[int] = []
        for i in sorted(starts, key=lambda k: -dets[k].score):
            twin = False
            for j in [*followed, *keep]:
                if dets[j].role != dets[i].role or dets[j].box.iou(dets[i].box) < hy.dedupe_iou:
                    continue
                if names[i] is not None and names[j] is not None and names[i] != names[j]:
                    continue
                twin = True
                break
            if not twin:
                keep.append(i)
        return sorted(keep)

    def _assign(
        self,
        ts: float,
        detections: list[Detection],
        track_idx: list[int],
        det_idx: list[int],
        *,
        weak: bool,
    ) -> list[tuple[int, int]]:
        if not track_idx or not det_idx:
            return []
        hy = self._hybrid
        cost = np.full((len(track_idx), len(det_idx)), _BIG)
        for a, ti in enumerate(track_idx):
            t = self._tracks[ti]
            pred = t.predicted(ts)
            age = max(0.0, ts - t.last_seen)
            t_name = self._track_name(t) if hy is not None and self._track_name else None
            for b, di in enumerate(det_idx):
                d = detections[di]
                iou = max(pred.iou(d.box), t.box.iou(d.box))
                diag = max(1e-6, (t.box.diagonal + d.box.diagonal) / 2)
                (px, py), (dx, dy) = pred.center, d.box.center
                dist = ((px - dx) ** 2 + (py - dy) ** 2) ** 0.5 / diag
                gate, iou_min = self._gate, self._iou_min
                d_name = self._det_names[di] if hy is not None else None
                same = t_name is not None and d_name is not None and t_name == d_name
                other = t_name is not None and d_name is not None and t_name != d_name
                if hy is not None:
                    gate *= 1.0 + hy.gate_growth * age
                    if same:
                        gate *= hy.same_name_gate_boost
                    if weak:  # a weak box has to earn its place: closer and overlapping more
                        iou_min, gate = max(iou_min, hy.low_iou_min), gate * 0.5
                if iou >= iou_min or dist <= gate:
                    c = (1.0 - iou) + 0.5 * dist
                    if hy is not None and same:
                        c = max(0.0, c - hy.same_name_bonus)
                    elif hy is not None and other:
                        c += hy.other_name_penalty
                    cost[a, b] = c
        rows, cols = linear_sum_assignment(cost)
        return [
            (track_idx[int(r)], det_idx[int(c)])
            for r, c in zip(rows, cols, strict=True)
            if cost[r, c] < _BIG
        ]
