"""Plain data the vision pipeline passes around. No images are kept in these objects beyond the
frame being processed, and nothing here identifies a person: a person is a box and a number."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

import numpy as np

Role = Literal["person", "item", "trolley"]


@dataclass(frozen=True)
class Box:
    """A rectangle in normalised picture coordinates (0..1 on both axes), so every setting is
    independent of the camera's resolution."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        for v in (self.x1, self.y1, self.x2, self.y2):
            if not math.isfinite(v):
                raise ValueError("Box coordinates must be finite numbers.")
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("Box corners are the wrong way round.")

    @property
    def w(self) -> float:
        return self.x2 - self.x1

    @property
    def h(self) -> float:
        return self.y2 - self.y1

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def diagonal(self) -> float:
        return math.hypot(self.w, self.h)

    def intersection(self, other: Box) -> float:
        w = min(self.x2, other.x2) - max(self.x1, other.x1)
        h = min(self.y2, other.y2) - max(self.y1, other.y1)
        return w * h if w > 0 and h > 0 else 0.0

    def iou(self, other: Box) -> float:
        inter = self.intersection(other)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0

    def fraction_inside(self, other: Box) -> float:
        """How much of this box lies inside the other (0..1)."""
        return self.intersection(other) / self.area if self.area > 0 else 0.0

    def grown(self, by: float) -> Box:
        """Same box, `by` (a fraction of its own size) larger on every side."""
        dx, dy = self.w * by, self.h * by
        return Box(self.x1 - dx, self.y1 - dy, self.x2 + dx, self.y2 + dy)

    def clipped(self) -> Box:
        c = lambda v: min(1.0, max(0.0, v))  # noqa: E731
        return Box(c(self.x1), c(self.y1), c(self.x2), c(self.y2))


@dataclass(frozen=True)
class Detection:
    """One thing the detector found. `crop` (a small picture of an item, BGR uint8) may be given
    by the detector; otherwise the pipeline cuts it from the frame."""

    box: Box
    role: Role
    score: float
    crop: np.ndarray | None = None
    # A detector trained on the products themselves says which product it is, as (product ID,
    # probability) pairs, best first. Empty for a detector that only finds "an item".
    named: tuple[tuple[UUID, float], ...] = ()
    # free for the caller (scripted tests; a ready-made look-alike vector for a person)
    hint: object | None = None


@dataclass(frozen=True)
class TimedFrame:
    ts: datetime  # timezone-aware, from the camera's clock
    image: np.ndarray | None  # BGR uint8, height x width x 3. None only in scripted tests.
