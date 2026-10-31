"""Measuring how good the camera is, on your own pictures and your own recorded scenes.

Two questions matter, and they are different:

1. Does it name the product right, and is its confidence honest?
   (recognition: accuracy, how often it bills by itself, how often it is wrong when it does,
   calibration error, which products get mixed up, whether it refuses products it never saw)
2. Does it report the right things at the right time?
   (events: for each kind, how many were right, missed or invented, and how many lines were
   wrongly billed without anyone looking: the number that must stay at zero)

Nothing here claims an accuracy by itself. It reports what it measured on what you gave it.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import cv2

from shelfledger.vision.calibrate import Calibrator, expected_calibration_error
from shelfledger.vision.config import Tuning
from shelfledger.vision.recognize import REPORT_FLOOR, Ranked, Recognizer, Voter


class EvalDataError(ValueError):
    """A truth or result file that cannot be read; the message names the line, never its text."""


AUTO_BILL_CONFIDENCE = 0.85  # what the cart service counts without a cashier looking
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
MAX_IMAGES_PER_FOLDER = 5000


# ------------------------------------------------------------------------------ recognition


@dataclass(frozen=True)
class Track:
    """One item seen over several frames. `truth` is None for a product that was never enrolled."""

    truth: UUID | None
    frames: tuple[Ranked, ...]


@dataclass
class RecognitionReport:
    tracks: int = 0
    known: int = 0
    unknown: int = 0
    top1_accuracy: float = 0.0
    auto_rate: float = 0.0
    wrong_when_auto: float = 0.0
    wrong_auto_count: int = 0
    review_rate: float = 0.0
    unknown_named_rate: float = 0.0
    unknown_auto_count: int = 0
    calibration_error: float = 0.0
    confusions: list[tuple[str, str, int]] = field(default_factory=list)
    worst_products: list[tuple[str, float, int]] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def decide_tracks(
    tracks: Sequence[Track], tuning: Tuning, calibrator: Calibrator | None
) -> list[tuple[Track, UUID | None, float, float]]:
    out = []
    for track in tracks:
        voter = Voter(tuning, calibrator)
        for ranked in track.frames:
            voter.add(ranked)
        decision = voter.decide()
        out.append((track, decision.guess_sku_id, decision.confidence, decision.raw))
    return out


def evaluate_recognition(
    tracks: Sequence[Track],
    tuning: Tuning | None = None,
    calibrator: Calibrator | None = None,
) -> RecognitionReport:
    tuning = tuning or Tuning()
    decided = decide_tracks(tracks, tuning, calibrator)
    rep = RecognitionReport(tracks=len(decided))
    if not decided:
        return rep
    right = auto = wrong_auto = unk_named = unk_auto = 0
    conf: list[float] = []
    hit: list[bool] = []
    confusions: Counter[tuple[str, str]] = Counter()
    per_sku: dict[UUID, list[bool]] = {}
    for track, guess, confidence, _raw in decided:
        if track.truth is None:
            rep.unknown += 1
            named = guess is not None and confidence >= REPORT_FLOOR
            unk_named += named
            if confidence >= AUTO_BILL_CONFIDENCE and guess is not None:
                unk_auto += 1
            if guess is not None:  # a name was given for a product we do not know: a miss
                conf.append(confidence)
                hit.append(False)
            continue
        rep.known += 1
        correct = guess == track.truth
        right += correct
        per_sku.setdefault(track.truth, []).append(correct)
        if not correct:
            confusions[(str(track.truth), str(guess) if guess else "unknown")] += 1
        is_auto = confidence >= AUTO_BILL_CONFIDENCE and guess is not None
        auto += is_auto
        wrong_auto += is_auto and not correct
        if guess is not None:
            conf.append(confidence)
            hit.append(correct)
    rep.top1_accuracy = right / rep.known if rep.known else 0.0
    rep.auto_rate = (auto + unk_auto) / rep.tracks
    rep.wrong_auto_count = wrong_auto
    rep.wrong_when_auto = wrong_auto / auto if auto else 0.0
    rep.review_rate = 1.0 - rep.auto_rate
    rep.unknown_named_rate = unk_named / rep.unknown if rep.unknown else 0.0
    rep.unknown_auto_count = unk_auto
    rep.calibration_error = expected_calibration_error(conf, hit)
    rep.confusions = [(a, b, n) for (a, b), n in confusions.most_common(10)]
    worst = sorted(
        ((str(s), sum(v) / len(v), len(v)) for s, v in per_sku.items()), key=lambda r: r[1]
    )
    rep.worst_products = worst[:10]
    return rep


def fit_calibrator(
    tracks: Sequence[Track], tuning: Tuning | None = None, *, min_bucket: int = 20
) -> Calibrator:
    """Learn the true hit rate for each raw score from labelled tracks. An unknown product that
    gets named counts as a miss, so the curve also learns to distrust look-alike matches."""
    tuning = tuning or Tuning()
    raw: list[float] = []
    correct: list[bool] = []
    for track, guess, _conf, score in decide_tracks(tracks, tuning, None):
        if guess is None:
            continue
        raw.append(score)
        correct.append(guess == track.truth)
    return Calibrator.fit(raw, correct, min_bucket=min_bucket)


def photo_paths(folder: Path) -> list[Path]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    return paths[:MAX_IMAGES_PER_FOLDER]


def read_photo(path: Path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return image if image is not None and image.size else None


def make_tracks(
    root: Path,
    recognizer: Recognizer,
    *,
    frames_per_track: int = 5,
    tracks_per_product: int = 50,
    seed: int = 0,
) -> list[Track]:
    """Photos in root/<sku-uuid>/*.png (and root/_unknown/ for products that are not enrolled).
    Each track is `frames_per_track` photos of one product drawn at random, standing in for the
    frames of one item moving through the shop."""
    rng = random.Random(seed)
    tracks: list[Track] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        truth: UUID | None
        if folder.name == "_unknown":
            truth = None
        else:
            try:
                truth = UUID(folder.name)
            except ValueError:
                continue
        paths = photo_paths(folder)
        images = [im for im in (read_photo(p) for p in paths) if im is not None]
        if not images:
            continue
        ranked = recognizer.recognize(images)
        for _ in range(tracks_per_product):
            picks = [rng.choice(ranked) for _ in range(frames_per_track)]
            tracks.append(Track(truth, tuple(picks)))
    return tracks


def wrong_photos(root: Path, recognizer: Recognizer) -> tuple[list[dict], dict[UUID, int]]:
    """Every photo (one at a time, no voting) whose best match is not its own product.
    Returns the wrong ones (path, truth, guess, similarity to the guess and to the truth) and how
    many photos each product had in all. Folders as in `make_tracks`; `_unknown` is skipped."""
    wrong: list[dict] = []
    totals: dict[UUID, int] = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            truth = UUID(folder.name)
        except ValueError:
            continue
        images = [(p, read_photo(p)) for p in photo_paths(folder)]
        images = [(p, im) for p, im in images if im is not None]
        totals[truth] = len(images)
        ranked = recognizer.recognize([im for _p, im in images])
        for (path, _im), candidates in zip(images, ranked, strict=True):
            if not candidates or candidates[0][0] == truth:
                continue
            own = next((sim for sku, sim in candidates if sku == truth), None)
            wrong.append(
                {
                    "path": path,
                    "truth": truth,
                    "guess": candidates[0][0],
                    "guess_similarity": candidates[0][1],
                    "truth_similarity": own,
                }
            )
    return wrong, totals


# --------------------------------------------------------------------------------- events


@dataclass(frozen=True)
class Fact:
    """One thing that happened (truth) or was reported (predicted). `t` is seconds from start."""

    t: float
    type: str
    key: tuple
    confidence: float | None = None


def _key(payload: dict) -> tuple:
    kind = payload.get("type")
    if kind == "cart_add":
        return (payload.get("trolley_no"), payload.get("sku_id") or payload.get("guess_sku_id"))
    if kind == "cart_remove":
        return (payload.get("trolley_no"), payload.get("sku_id"))
    if kind == "put_back":
        return (payload.get("lane_id"),)
    if kind == "shelf_count":
        return (payload.get("lane_id"), payload.get("count_after") - payload.get("count_before"))
    if kind in ("shelf_sighting", "shelf_gone"):
        return (payload.get("found_lane_id"), payload.get("sku_id"))
    if kind == "line_crossing":
        return (payload.get("line"), payload.get("direction"))
    return ()


EVENT_TYPES = (
    "cart_add",
    "cart_remove",
    "put_back",
    "shelf_count",
    "shelf_sighting",
    "shelf_gone",
    "line_crossing",
)


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return float(value)


def _fact_from_row(row: object, n: int) -> Fact | None:
    if not isinstance(row, dict):
        raise EvalDataError(f"Line {n}: expected a JSON object.")
    payload = row.get("payload", row)
    if not isinstance(payload, dict):
        raise EvalDataError(f"Line {n}: 'payload' must be an object.")
    kind = payload.get("type")
    if kind not in EVENT_TYPES:
        return None
    t = _number(row.get("t"))
    if t is None:
        raise EvalDataError(f"Line {n}: 't' (seconds) is missing or not a finite number.")
    confidence = payload.get("confidence")
    if confidence is not None:
        confidence = _number(confidence)
        if confidence is None or not 0.0 <= confidence <= 1.0:
            raise EvalDataError(f"Line {n}: 'confidence' must be a number from 0 to 1.")
    if kind == "shelf_count" and not all(
        isinstance(payload.get(k), int) and not isinstance(payload.get(k), bool)
        for k in ("count_before", "count_after")
    ):
        raise EvalDataError(f"Line {n}: shelf_count needs whole-number counts.")
    return Fact(t, kind, _key(payload), confidence)


def facts_from_jsonl(path: Path, *, limit: int = 1_000_000) -> list[Fact]:
    """Lines like {"t": 12.5, "payload": {...}} (what `run --out` writes), or a payload with "t".
    A bad line stops the read with its line number: a silently skipped fact would make the
    score look better than it is."""
    facts: list[Fact] = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for n, line in enumerate(handle, start=1):
            if n > limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                raise EvalDataError(f"Line {n}: not valid JSON.") from None
            fact = _fact_from_row(row, n)
            if fact is not None:
                facts.append(fact)
    return facts


@dataclass
class EventScore:
    right: int = 0
    missed: int = 0
    invented: int = 0

    @property
    def precision(self) -> float:
        d = self.right + self.invented
        return self.right / d if d else 1.0

    @property
    def recall(self) -> float:
        d = self.right + self.missed
        return self.right / d if d else 1.0


@dataclass
class EventReport:
    by_type: dict[str, EventScore]
    # confident (0.85+) cart_adds with no matching real add: the wrong product, a double, or
    # nothing at all. Each one puts a line on a bill with nobody looking.
    wrong_auto_bills: int

    def as_dict(self) -> dict:
        return {
            "by_type": {
                k: {
                    "right": v.right,
                    "missed": v.missed,
                    "invented": v.invented,
                    "precision": round(v.precision, 4),
                    "recall": round(v.recall, 4),
                }
                for k, v in self.by_type.items()
            },
            "wrong_auto_bills": self.wrong_auto_bills,
        }


def compare_events(
    truth: Sequence[Fact], predicted: Sequence[Fact], *, tolerance_s: float = 3.0
) -> EventReport:
    """Pair every predicted event with the nearest unused true event of the same kind and key
    within `tolerance_s`. Anything left over is a miss or an invention."""
    scores = {t: EventScore() for t in EVENT_TYPES}
    wrong_auto = 0
    for kind in EVENT_TYPES:
        want = sorted((f for f in truth if f.type == kind), key=lambda f: f.t)
        got = sorted((f for f in predicted if f.type == kind), key=lambda f: f.t)
        used = [False] * len(want)
        for g in got:
            best = None
            for i, w in enumerate(want):
                if used[i] or w.key != g.key or abs(w.t - g.t) > tolerance_s:
                    continue
                if best is None or abs(w.t - g.t) < abs(want[best].t - g.t):
                    best = i
            if best is None:
                scores[kind].invented += 1
                if kind == "cart_add" and (g.confidence or 0.0) >= AUTO_BILL_CONFIDENCE:
                    wrong_auto += 1
            else:
                used[best] = True
                scores[kind].right += 1
        scores[kind].missed += used.count(False)
    return EventReport(scores, wrong_auto)
