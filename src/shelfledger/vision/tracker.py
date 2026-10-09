"""Follow boxes from frame to frame and give each a steady number.

Matching uses overlap first and, for small fast things (an item in a hand), how far the centres
moved compared with the box size. Assignment is optimal for the whole frame (Hungarian), not
greedy. A box seen for fewer than `min_hits` frames is "tentative" and never reported, so a one-
frame flicker cannot become a pick or a person.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from shelfledger.vision.types import Box, Detection

MAX_DETECTIONS = 300  # per frame; the most confident are kept, so a flood cannot slow the camera
_BIG = 1e6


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

    def predicted(self, ts: float) -> Box:
        dt = max(0.0, ts - self.last_seen)
        dx, dy = self.vx * dt, self.vy * dt
        return Box(self.box.x1 + dx, self.box.y1 + dy, self.box.x2 + dx, self.box.y2 + dy)


@dataclass
class Update:
    seen: list[Track]  # confirmed tracks matched to a detection in this frame
    born: list[Track]  # tracks that became confirmed in this frame
    lost: list[Track]  # confirmed tracks removed in this frame


class Tracker:
    def __init__(
        self, *, iou_min: float, gate_diagonals: float, max_age_s: float, min_hits: int
    ) -> None:
        self._iou_min = iou_min
        self._gate = gate_diagonals
        self._max_age = max_age_s
        self._min_hits = min_hits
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
        for t in self._tracks:
            t.detection = None
        pairs = self._assign(ts, detections)
        matched_tracks = {ti for ti, _ in pairs}
        matched_dets = {di for _, di in pairs}
        born: list[Track] = []
        for ti, di in pairs:
            t, d = self._tracks[ti], detections[di]
            was_confirmed = t.hits >= self._min_hits
            dt = ts - t.last_seen
            if dt > 1e-6:
                (ox, oy), (nx, ny) = t.box.center, d.box.center
                t.vx = 0.5 * t.vx + 0.5 * (nx - ox) / dt
                t.vy = 0.5 * t.vy + 0.5 * (ny - oy) / dt
            t.box, t.score, t.last_seen, t.detection = d.box, d.score, ts, d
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
            elif ts - t.last_seen > self._max_age:
                lost.append(t)
            else:
                survivors.append(t)  # coasting: not seen this frame, not given up on yet
        for di, d in enumerate(detections):
            if di not in matched_dets:
                t = Track(self._next, d.box, d.score, ts, ts, first_box=d.box, detection=d)
                self._next += 1
                survivors.append(t)
                if t.hits >= self._min_hits:
                    born.append(t)
        self._tracks = survivors
        seen = [t for t in survivors if t.detection is not None and t.hits >= self._min_hits]
        return Update(seen, born, lost)

    def _assign(self, ts: float, detections: list[Detection]) -> list[tuple[int, int]]:
        if not self._tracks or not detections:
            return []
        cost = np.full((len(self._tracks), len(detections)), _BIG)
        for i, t in enumerate(self._tracks):
            pred = t.predicted(ts)
            for j, d in enumerate(detections):
                iou = max(pred.iou(d.box), t.box.iou(d.box))
                diag = max(1e-6, (t.box.diagonal + d.box.diagonal) / 2)
                (px, py), (dx, dy) = pred.center, d.box.center
                dist = ((px - dx) ** 2 + (py - dy) ** 2) ** 0.5 / diag
                if iou >= self._iou_min or dist <= self._gate:
                    cost[i, j] = (1.0 - iou) + 0.5 * dist
        rows, cols = linear_sum_assignment(cost)
        return [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if cost[r, c] < _BIG]
