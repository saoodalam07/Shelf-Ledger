"""Naming a product from pictures of it.

One frame is weak evidence (a hand covers half the packet, the light flickers). So a tracked item
collects what every frame says, and the decision is made from all of them: which product won, how
often, how close the match was and how far ahead of the runner-up. That score is then calibrated
(see calibrate.py) into the confidence the cart service reads.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from time import perf_counter
from uuid import UUID

import numpy as np

from shelfledger.vision.calibrate import Calibrator
from shelfledger.vision.checks import Check
from shelfledger.vision.config import Tuning
from shelfledger.vision.embed import Embedder
from shelfledger.vision.gallery import Gallery

Ranked = tuple[tuple[UUID, float], ...]

# Below this the cart service treats a line as "Unknown" and asks the cashier to pick the product.
REPORT_FLOOR = 0.30


class Recognizer:
    """Pictures in, ranked products out (best match per product, highest first).

    `checks` are optional second opinions (see checks.py). One that points at a different product
    than the gallery's best match makes that picture count as "don't know" (all its similarities
    are halved, which is below any usable match). With no checks the answer is the gallery's."""

    def __init__(
        self, embedder: Embedder, gallery: Gallery, top: int = 5, checks: Sequence[Check] = ()
    ) -> None:
        if gallery.embedder_name != embedder.name or gallery.dim != embedder.dim:
            raise ValueError("The gallery was built with a different embedder.")
        self._embedder, self._gallery, self._top = embedder, gallery, top
        self._checks = tuple(checks)
        self.stats: Counter[str] = Counter()
        self.timing: Counter[str] = Counter()  # microseconds spent, per part (for diagnosis)

    def recognize(self, crops: Sequence[np.ndarray]) -> list[Ranked]:
        if not crops:
            return []
        t0 = perf_counter()
        vectors = self._embedder.embed(crops)
        self.timing["embed"] += int((perf_counter() - t0) * 1e6)
        self.timing["embed_calls"] += 1
        out: list[Ranked] = []
        for crop, v in zip(crops, vectors, strict=True):
            ranked = tuple(self._gallery.match(v, self._top))
            for check in self._checks:
                t1 = perf_counter()
                said = check.opinion(crop, v) if ranked else None
                self.timing[check.name] += int((perf_counter() - t1) * 1e6)
                if said is None:
                    self.stats[f"{check.name}_no_opinion"] += 1
                elif said == ranked[0][0]:
                    self.stats[f"{check.name}_agrees"] += 1
                else:
                    self.stats[f"{check.name}_disagrees"] += 1
                    ranked = tuple((sku, sim * 0.5) for sku, sim in ranked)
                    break
            out.append(ranked)
        return out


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

    def summary(self) -> dict[str, list[float]]:
        """For diagnostics: per product, [votes, mean similarity] over this item's frames."""
        return {
            str(k): [t.votes, round(t.sim_sum / t.votes, 3)]
            for k, t in self._tally.items()
            if t.votes
        }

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
