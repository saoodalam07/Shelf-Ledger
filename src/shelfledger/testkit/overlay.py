"""Draw what the camera side thought on the video's own pictures.

A trace (`shelfledger-vision run --trace-dir`) says which tracked item was where and what it was
called. Numbers alone do not show a basket edge cutting through a packet or a hand holding the
wrong thing, so this lays the zones and the tracked boxes over the real pictures, a few per
second, packed into contact sheets a person can look through in a minute."""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from shelfledger.testkit.common import KitError
from shelfledger.testkit.video import _open
from shelfledger.vision.config import load_config

TILE_W = 640
PER_SHEET = 6
ZONE_COLOUR = (0, 200, 0)
BOX_COLOUR = (0, 0, 255)


def read_tracks(trace: Path) -> list[dict]:
    """The per-frame track rows of a trace file (other kinds of row are skipped)."""
    try:
        text = Path(trace).read_text(encoding="utf-8")
    except OSError:
        raise KitError(f"{Path(trace).name} cannot be read.") from None
    rows: list[dict] = []
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise KitError(f"Line {n} of {Path(trace).name} is not valid JSON.") from None
        if isinstance(row, dict) and row.get("kind") == "track":
            rows.append(row)
    if not rows:
        raise KitError("The trace has no track rows: run again with the newest code.")
    return rows


def read_baskets(trace: Path) -> dict[int, list[tuple[int, list[tuple[float, float]]]]]:
    """The live trolley openings of a trace: a tenth of a second -> [(trolley number, polygon)].
    Older traces have none; then only the drawn openings are shown."""
    found: dict[int, list[tuple[int, list[tuple[float, float]]]]] = {}
    try:
        text = Path(trace).read_text(encoding="utf-8")
    except OSError:
        return found
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("kind") == "basket":
            try:
                poly = [(float(x), float(y)) for x, y in row["poly"]]
                found.setdefault(round(float(row["t"]) * 10), []).append(
                    (int(row["trolley"]), poly)
                )
            except (KeyError, TypeError, ValueError):
                continue
    return found


def draw(
    image: np.ndarray,
    zones: list[tuple[str, list[tuple[float, float]]]],
    tracks: list[dict],
    names: dict[str, str],
    caption: str,
) -> np.ndarray:
    """One picture with the zones (green) and the tracked boxes (red, with id, zone and guess)."""
    h, w = image.shape[:2]
    out = image.copy()
    for label, poly in zones:
        pts = np.array([[x * w, y * h] for x, y in poly], np.int32)
        cv2.polylines(out, [pts], True, ZONE_COLOUR, 2)
        cv2.putText(out, label, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ZONE_COLOUR, 2)
    for row in tracks:
        x1, y1, x2, y2 = row["box"]
        p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
        cv2.rectangle(out, p1, p2, BOX_COLOUR, 2)
        zone = row.get("zone")
        where = "-" if not zone else f"{zone[0][0]}{zone[1]}"
        guess = names.get(row.get("guess") or "", "?")
        text = f"#{row['track']} {where} {guess}"
        cv2.putText(out, text, (p1[0], max(14, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    BOX_COLOUR, 2)  # fmt: skip
    cv2.rectangle(out, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(out, caption, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    scale = TILE_W / w
    return cv2.resize(out, (TILE_W, max(1, int(h * scale))))


def make_overlay(
    video: str | Path,
    config: str | Path,
    trace: str | Path,
    out: str | Path,
    *,
    names: dict[str, str] | None = None,
    every: float = 1.0,
    start: float = 0.0,
    end: float | None = None,
) -> list[Path]:
    """Write sheet-N.jpg files into `out` (6 pictures each). Returns their paths."""
    if not isinstance(every, int | float) or not math.isfinite(every) or every < 0.1:
        raise KitError("--every must be 0.1 seconds or more.")
    cfg = load_config(config)
    zones = [(f"rack{i}", [tuple(p) for p in z.polygon]) for i, z in enumerate(cfg.lanes)]
    zones += [(f"trolley{i}", [tuple(p) for p in z.polygon]) for i, z in enumerate(cfg.trolleys)]
    rows = read_tracks(Path(trace))
    baskets = read_baskets(Path(trace))
    last = max(r["t"] for r in rows)
    stop = last if end is None else min(end, last)
    by_time: dict[int, list[dict]] = {}
    for r in rows:
        by_time.setdefault(round(r["t"] * 10), []).append(r)  # a tenth of a second per bucket
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = _open(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    tiles: list[np.ndarray] = []
    paths: list[Path] = []
    try:
        t = max(0.0, start)
        while t <= stop + 1e-9:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                near = by_time.get(round(t * 10), [])
                live = {n: p for n, p in baskets.get(round(t * 10), [])}
                shown = [
                    (f"{label}-live", live[int(label[7:])])
                    if label.startswith("trolley") and int(label[7:]) in live
                    else (label, poly)
                    for label, poly in zones
                ]
                tiles.append(draw(frame, shown, near, names or {}, f"t = {t:.1f} s"))
                if len(tiles) == PER_SHEET:
                    paths.append(_write(out_dir, len(paths) + 1, tiles))
                    tiles = []
            t += every
        if tiles:
            paths.append(_write(out_dir, len(paths) + 1, tiles))
    finally:
        cap.release()
    if not paths:
        raise KitError("No pictures could be read from the video in that time range.")
    return paths


def _write(folder: Path, number: int, tiles: list[np.ndarray], prefix: str = "sheet") -> Path:
    h = max(t.shape[0] for t in tiles)
    padded = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    while len(padded) % 2:
        padded.append(np.zeros_like(padded[0]))
    rows = [np.hstack(padded[i : i + 2]) for i in range(0, len(padded), 2)]
    path = folder / f"{prefix}-{number}.jpg"
    if not cv2.imwrite(str(path), np.vstack(rows)):
        raise KitError(f"{path.name} could not be written.")
    return path
