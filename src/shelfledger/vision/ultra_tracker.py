"""Ultralytics trackers (BoT-SORT, ByteTrack, TrackTrack) behind ShelfLedger's own Tracker interface.

Why: the item tracker can be swapped for a well-known one WITHOUT touching the billing logic. The
pipeline only needs `update(ts, detections) -> Update(seen, born, lost)`, `.tracks` and `.confirmed()`;
this adapter gives exactly that and fills the same `Track` objects (box, score, hits, speed, the
matched `detection`), so everything built on top of them works unchanged.

Switch (nothing changes unless it is set):
    PowerShell:   $env:SHELFLEDGER_ITEM_TRACKER = "ownlong"
        own        the tracker as it is today (default)
        ownlong    the same tracker with the hybrid abilities on and a 2 s memory (needs no extra package)
        botsort / bytetrack / tracktrack    the well-known ones (need:  pip install ultralytics lapx)
    Memory of the tracker in seconds (default 2.0):   $env:SHELFLEDGER_ITEM_MEMORY_S = "3"
    Back to the original:   Remove-Item Env:SHELFLEDGER_ITEM_TRACKER

Notes (honest limits)
* The camera is fixed, so camera-motion compensation is off ("none"); no appearance (ReID) model is
  used, because the pipeline does not hand pictures to the tracker. BoT-SORT here is therefore
  BoT-SORT without ReID/GMC.
* If the tracker library or its needs (ultralytics + lapx) are missing, or anything goes wrong while
  building it, the ORIGINAL tracker is kept and a clear line is printed. A demo never dies because of this.
* Ultralytics is AGPL-3.0 software; it is only imported when a switch is set.
"""

from __future__ import annotations

import math
import os
import sys
from types import SimpleNamespace

import numpy as np

from shelfledger.vision.tracker import Track, Update
from shelfledger.vision.types import Box, Detection

ENV = "SHELFLEDGER_ITEM_TRACKER"
KINDS = ("botsort", "bytetrack", "tracktrack")
_SCALE = 1000.0  # boxes are 0..1; the trackers like pixel-sized numbers

# One set of careful numbers for all three; the library defaults (e.g. TrackTrack 0.6 / 0.7) would
# throw away most packet boxes, whose scores are often 0.3-0.6.
_COMMON = dict(
    track_high_thresh=0.30,
    track_low_thresh=0.10,
    new_track_thresh=0.30,
    match_thresh=0.9,  # looser than the library's 0.8: after a hide the coasting guess drifts, and a hand moves unevenly
    fuse_score=True,
    gmc_method="none",
    with_reid=False,
    model="auto",
    proximity_thresh=0.5,
    appearance_thresh=0.8,
)
_TRACKTRACK = dict(
    match_thresh=0.9, lost_match_thr=0.95, iou_weight=0.5, reid_weight=0.5, conf_weight=0.1,
    angle_weight=0.05, penalty_p=0.2, penalty_q=0.4, reduce_step=0.05, tai_thr=0.55, min_track_len=3,
)


class _Dets:
    """The few numpy attributes the library reads from a detections object."""

    def __init__(self, conf: np.ndarray, cls: np.ndarray, xywh: np.ndarray) -> None:
        self.conf, self.cls, self.xywh = conf, cls, xywh

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, k) -> "_Dets":
        return _Dets(self.conf[k], self.cls[k], self.xywh[k])

    @property
    def xyxy(self) -> np.ndarray:
        x, y, w, h = self.xywh.T
        return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


def _library(kind: str):
    try:
        import lap  # noqa: F401
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.trackers.byte_tracker import BYTETracker
        from ultralytics.trackers.track_tracker import TRACKTRACK
    except Exception as e:  # ImportError, or torch failing to load
        raise RuntimeError(
            f"the '{kind}' tracker needs the ultralytics package and lapx in THIS python "
            f"({type(e).__name__}: {str(e)[:120]}). Install:  python -m pip install ultralytics lapx"
        ) from e
    return {"botsort": BOTSORT, "bytetrack": BYTETracker, "tracktrack": TRACKTRACK}[kind]


class UltraTracker:
    """Same public surface as shelfledger.vision.tracker.Tracker (as far as the pipeline uses it)."""

    def __init__(self, kind: str, *, min_hits: int, max_age_s: float, assumed_fps: float = 20.0) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown tracker '{kind}', use one of {KINDS}")
        cls = _library(kind)
        import inspect

        takes_rate = "frame_rate" in inspect.signature(cls.__init__).parameters
        # newer ultralytics counts the buffer in frames; older scaled it by frame_rate/30
        buffer = round(30.0 * max_age_s) if takes_rate else round(assumed_fps * max_age_s)
        cfg = dict(_COMMON, tracker_type=kind, track_buffer=max(5, buffer))
        if kind == "tracktrack":
            cfg.update(_TRACKTRACK)
        args = SimpleNamespace(**cfg)
        self._impl = cls(args, frame_rate=int(assumed_fps)) if takes_rate else cls(args)
        self.kind = kind
        self._min_hits = min_hits
        self._registry: dict[int, Track] = {}
        self._last_ts: float | None = None

    @property
    def tracks(self) -> list[Track]:
        return list(self._registry.values())

    def confirmed(self) -> list[Track]:
        return [t for t in self._registry.values() if t.hits >= self._min_hits]

    def update(self, ts: float, detections: list[Detection]) -> Update:
        if self._last_ts is not None and ts < self._last_ts:
            ts = self._last_ts
        self._last_ts = ts
        for t in self._registry.values():
            t.detection = None

        if detections:
            xywh = np.array(
                [[(d.box.x1 + d.box.x2) / 2, (d.box.y1 + d.box.y2) / 2, d.box.x2 - d.box.x1, d.box.y2 - d.box.y1]
                 for d in detections], dtype=np.float32) * _SCALE
            conf = np.array([d.score for d in detections], dtype=np.float32)
            cls = np.zeros(len(detections), dtype=np.float32)
        else:
            xywh = np.zeros((0, 4), np.float32)
            conf = np.zeros(0, np.float32)
            cls = np.zeros(0, np.float32)
        rows = self._impl.update(_Dets(conf, cls, xywh), None)

        born: list[Track] = []
        rows = np.asarray(rows, dtype=np.float32)
        rows = rows.reshape(len(rows), -1) if len(rows) else rows.reshape(0, 8)
        for r in rows:
            x1, y1, x2, y2 = (float(v) / _SCALE for v in r[:4])
            if x2 <= x1 or y2 <= y1:
                continue
            tid, score = int(r[4]), float(r[5])
            if len(r) >= 8:
                di = int(r[7])  # the detection this row came from
            else:  # an older library without that column: take the box with the best overlap
                probe = Box(x1, y1, x2, y2)
                di = max(range(len(detections)), key=lambda j: detections[j].box.iou(probe), default=-1)
            if not 0 <= di < len(detections):
                continue
            det = detections[di]
            box = Box(min(max(x1, 0.0), 1.0), min(max(y1, 0.0), 1.0), min(max(x2, 0.0), 1.0), min(max(y2, 0.0), 1.0))
            t = self._registry.get(tid)
            if t is None:
                t = Track(tid, box, score, ts, ts, first_box=box, detection=det)
                self._registry[tid] = t
                hits_before = 0
            else:
                hits_before = t.hits
                dt = ts - t.last_seen
                if dt > 1e-6:
                    (ox, oy), (nx, ny) = t.box.center, box.center
                    t.vx = 0.5 * t.vx + 0.5 * (nx - ox) / dt
                    t.vy = 0.5 * t.vy + 0.5 * (ny - oy) / dt
                t.box, t.score, t.last_seen, t.detection = box, score, ts, det
                t.hits += 1
            if hits_before < self._min_hits <= t.hits:
                born.append(t)

        # a track the library no longer holds at all is gone (given up on)
        alive = {int(s.track_id) for s in (*self._impl.tracked_stracks, *self._impl.lost_stracks)}
        lost: list[Track] = []
        for tid in list(self._registry):
            if tid not in alive:
                t = self._registry.pop(tid)
                if t.hits >= self._min_hits:
                    lost.append(t)
        seen = [t for t in self._registry.values() if t.detection is not None and t.hits >= self._min_hits]
        return Update(seen, born, lost)


def _memory_s() -> float:
    try:
        return min(10.0, max(0.3, float(os.environ.get("SHELFLEDGER_ITEM_MEMORY_S", "2.0"))))
    except ValueError:
        return 2.0


def swap_item_tracker(own, tuning):
    """Called once by the pipeline: returns `own` unless the environment switch asks for another tracker."""
    kind = os.environ.get(ENV, "own").strip().lower()
    if kind in ("", "own"):
        return own
    memory = _memory_s()
    try:
        if kind == "ownlong":
            # same tracker object, longer memory, hybrid abilities on (they only keep or join, never invent)
            own._max_age = max(own._max_age, memory)
            if getattr(own, "_hybrid", None) is None:
                try:
                    from shelfledger.vision.tracker import Hybrid
                except ImportError:  # an older tracker.py: the longer memory alone is still used
                    print("[item tracker] this tracker.py has no hybrid abilities: longer memory only.", file=sys.stderr)
                else:
                    own._hybrid = Hybrid(start_min_score=getattr(tuning, "item_min_score", 0.35))
            tr = own
        else:
            tr = UltraTracker(kind, min_hits=tuning.min_hits, max_age_s=memory)
    except Exception as e:  # never let the demo die because of an optional tracker
        print(f"[item tracker] could not use '{kind}': {e}\n[item tracker] keeping the original tracker.", file=sys.stderr)
        return own
    print(f"[item tracker] using '{kind}', memory {memory:g} s (set {ENV}=own to go back)", file=sys.stderr)
    return tr


__all__ = ["UltraTracker", "swap_item_tracker", "ENV", "KINDS", "math"]
