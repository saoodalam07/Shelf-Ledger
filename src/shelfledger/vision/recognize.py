"""Naming a product from pictures of it.

One frame is weak evidence (a hand covers half the packet, the light flickers). So a tracked item
collects what every frame says, and the decision is made from all of them: which product won, how
often, how close the match was and how far ahead of the runner-up. That score is then calibrated
(see calibrate.py) into the confidence the cart service reads.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from uuid import UUID

import numpy as np

from shelfledger.vision.calibrate import Calibrator
from shelfledger.vision.config import Tuning
from shelfledger.vision.embed import Embedder
from shelfledger.vision.gallery import Gallery

Ranked = tuple[tuple[UUID, float], ...]

# Below this the cart service treats a line as "Unknown" and asks the cashier to pick the product.
REPORT_FLOOR = 0.30


class Recognizer:
    """Pictures in, ranked products out (best match per product, highest first)."""

    def __init__(self, embedder: Embedder, gallery: Gallery, top: int = 5) -> None:
        if gallery.embedder_name != embedder.name or gallery.dim != embedder.dim:
            raise ValueError("The gallery was built with a different embedder.")
        self._embedder, self._gallery, self._top = embedder, gallery, top

    def recognize(self, crops: Sequence[np.ndarray]) -> list[Ranked]:
        if not crops:
            return []
        vectors = self._embedder.embed(crops)
        return [tuple(self._gallery.match(v, self._top)) for v in vectors]


@dataclass(frozen=True)
class Decision:
    sku_id: UUID | None  # set only when confident enough for the cart to name the line
    guess_sku_id: UUID | None  # the best guess, always given when there is one
    confidence: float  # calibrated, 0..0.99
    raw: float
    frames: int


@dataclass
class _Tally:
    votes: int = 0
    sim_sum: float = 0.0
    margin_sum: float = 0.0


@dataclass
class Voter:
    """Collects the frames of one tracked item. Memory stays tiny: running sums, never pictures."""

    tuning: Tuning
    calibrator: Calibrator | None = None
    frames: int = 0
    _tally: dict[UUID, _Tally] = field(default_factory=dict)

    def add(self, ranked: Ranked) -> None:
        self.frames += 1
        if not ranked:
            return
        sku, sim = ranked[0]
        if sim < self.tuning.min_similarity:
            return  # too unlike anything we know: counts as a frame that said "don't know"
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        t = self._tally.setdefault(sku, _Tally())
        t.votes += 1
        t.sim_sum += sim
        t.margin_sum += max(0.0, sim - second)

    def raw_score(self) -> tuple[UUID | None, float]:
        if not self._tally or self.frames == 0:
            return None, 0.0
        sku = max(self._tally, key=lambda s: (self._tally[s].sim_sum, str(s)))
        t = self._tally[sku]
        share = t.votes / self.frames
        mean_sim = t.sim_sum / t.votes
        margin_factor = min(1.0, (t.margin_sum / t.votes) / self.tuning.margin_ref)
        count_factor = 0.5 + 0.5 * min(1.0, t.votes / self.tuning.full_votes)
        return sku, max(0.0, min(1.0, mean_sim * share * margin_factor * count_factor))

    def decide(self) -> Decision:
        sku, raw = self.raw_score()
        if sku is None:
            return Decision(None, None, 0.0, 0.0, self.frames)
        if self.calibrator is not None:
            confidence = self.calibrator(raw)
        else:
            confidence = min(raw, self.tuning.uncalibrated_cap)
        named = sku if confidence >= REPORT_FLOOR else None
        return Decision(named, sku, round(confidence, 4), raw, self.frames)
