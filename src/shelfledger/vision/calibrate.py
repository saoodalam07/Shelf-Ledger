"""Turning a raw recognition score into an honest probability.

The cart service decides whether to bill a line by itself from the confidence the camera sends
(0.85 and up counts without anyone looking). That number must therefore mean what it says: of all
the lines sent with 0.9, about 90 in 100 must be right. A raw score does not do that. The
calibrator learns the true hit rate from labelled examples (pool-adjacent-violators, the standard
monotone fit), so a higher score never maps to a lower confidence.

Without a calibrator the pipeline caps confidence below the "counts by itself" level: an
uncalibrated camera never bills anything without the cashier looking.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np

MAX_CONFIDENCE = 0.99  # never 1.0: no camera is ever certain
_MAX_FILE_BYTES = 256 * 1024


class CalibrationError(ValueError):
    pass


class Calibrator:
    """A monotone step-free curve through (raw score, hit rate) points."""

    def __init__(self, xs: Sequence[float], ys: Sequence[float]) -> None:
        if len(xs) != len(ys) or not 2 <= len(xs) <= 4096:
            raise CalibrationError("A calibrator needs between 2 and 4096 points.")
        x = np.asarray(xs, dtype=np.float64)
        y = np.asarray(ys, dtype=np.float64)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise CalibrationError("Calibration points must be numbers.")
        if (np.diff(x) <= 0).any() or (np.diff(y) < 0).any():
            raise CalibrationError("Points must rise: strictly in score, never down in rate.")
        if (y < 0).any() or (y > 1).any() or (x < 0).any() or (x > 1).any():
            raise CalibrationError("Scores and rates must be between 0 and 1.")
        self.xs, self.ys = x, y

    def __call__(self, raw: float) -> float:
        if not isinstance(raw, int | float) or not math.isfinite(raw):
            return 0.0
        value = float(np.interp(min(1.0, max(0.0, raw)), self.xs, self.ys))
        return min(MAX_CONFIDENCE, max(0.0, value))

    # ----------------------------------------------------------------------- fitting
    @classmethod
    def fit(cls, raw: Sequence[float], correct: Sequence[bool], *, min_bucket: int = 20):
        """Fit on labelled results. `min_bucket` stops a few lucky examples from claiming a high
        hit rate: neighbouring points are merged until each holds at least that many examples."""
        r = np.asarray(raw, dtype=np.float64)
        c = np.asarray(correct, dtype=np.float64)
        if len(r) != len(c) or len(r) < 2 * min_bucket:
            raise CalibrationError("Not enough labelled examples to calibrate.")
        if not np.isfinite(r).all() or ((c != 0) & (c != 1)).any():
            raise CalibrationError("Raw scores must be numbers and labels true or false.")
        order = np.argsort(r, kind="stable")
        r, c = r[order], c[order]
        # blocks of (sum correct, count, sum raw), merged by pool-adjacent-violators
        blocks: list[list[float]] = []
        for i in range(0, len(r), min_bucket):
            hi = min(len(r), i + min_bucket)
            if len(r) - hi < min_bucket:
                hi = len(r)
            blocks.append([c[i:hi].sum(), hi - i, r[i:hi].sum()])
            if hi == len(r):
                break
        merged: list[list[float]] = []
        for b in blocks:
            merged.append(b)
            while (
                len(merged) >= 2 and merged[-2][0] / merged[-2][1] > merged[-1][0] / merged[-1][1]
            ):
                top = merged.pop()
                merged[-1] = [
                    merged[-1][0] + top[0],
                    merged[-1][1] + top[1],
                    merged[-1][2] + top[2],
                ]
        xs = [b[2] / b[1] for b in merged]
        ys = [b[0] / b[1] for b in merged]
        # a hit rate of 100% in a finite sample is not certainty: Laplace-style shrink
        ys = [(y * n + 1.0) / (n + 2.0) for y, n in zip(ys, (b[1] for b in merged), strict=True)]
        # make xs strictly increasing and the curve flat outside the data
        clean_x: list[float] = []
        clean_y: list[float] = []
        for x, y in zip(xs, ys, strict=True):
            if clean_x and x <= clean_x[-1]:
                clean_y[-1] = max(clean_y[-1], y)
                continue
            clean_x.append(x)
            clean_y.append(max(y, clean_y[-1]) if clean_y else y)
        if len(clean_x) == 1:
            clean_x = [0.0, 1.0]  # every example scored alike: one flat hit rate for all
            clean_y = [clean_y[0], clean_y[0]]
        else:
            if clean_x[0] > 0.0:
                clean_x.insert(0, 0.0)
                clean_y.insert(0, clean_y[0])
            if clean_x[-1] < 1.0:
                clean_x.append(1.0)
                clean_y.append(clean_y[-1])
        return cls(clean_x, clean_y)

    # ------------------------------------------------------------------------- files
    def to_json(self) -> str:
        return json.dumps({"version": 1, "x": self.xs.tolist(), "y": self.ys.tolist()})

    @classmethod
    def from_json(cls, text: str) -> Calibrator:
        try:
            data = json.loads(text, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
            if set(data) != {"version", "x", "y"} or data["version"] != 1:
                raise ValueError
            return cls(data["x"], data["y"])
        except (ValueError, TypeError, KeyError, RecursionError):
            raise CalibrationError("The calibration file is not valid.") from None

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Calibrator:
        p = Path(path)
        try:
            if p.stat().st_size > _MAX_FILE_BYTES:
                raise CalibrationError("The calibration file is too large.")
            return cls.from_json(p.read_text(encoding="utf-8"))
        except OSError:
            raise CalibrationError("The calibration file cannot be read.") from None
        except UnicodeDecodeError:
            raise CalibrationError("The calibration file is not text.") from None


def expected_calibration_error(
    confidence: Sequence[float], correct: Sequence[bool], bins: int = 10
) -> float:
    """Average gap between what the camera claimed and how often it was right (0 is perfect)."""
    conf = np.asarray(confidence, dtype=np.float64)
    hit = np.asarray(correct, dtype=np.float64)
    if len(conf) == 0:
        return 0.0
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        sel = idx == b
        if sel.any():
            total += sel.sum() / len(conf) * abs(conf[sel].mean() - hit[sel].mean())
    return float(total)
