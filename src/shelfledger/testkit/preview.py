"""Draw the labelled boxes on the pictures so a person can look at them.

Auto-labelling makes mistakes (a box on the table edge, a missed packet). Looking at the
boxes costs a few minutes; training on wrong ones costs hours and a model that looks fine.
The pictures are packed into contact sheets so a few files cover the whole dataset."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from shelfledger.testkit.training import (
    PICTURE_SUFFIXES,
    TrainingDataError,
    label_path,
    read_class_names,
)

TILE_W, TILE_H = 480, 360
COLOURS = [(0, 160, 0), (200, 80, 0), (0, 0, 220), (160, 0, 160)]  # BGR, one per class number


def _boxes(label: Path, count: int) -> list[tuple[int, float, float, float, float]]:
    if not label.is_file():
        return []
    rows = []
    for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            klass = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if 0 <= klass < count:
            rows.append((klass, x, y, w, h))
    return rows


def draw_tile(picture: Path, names: list[str], caption: str) -> np.ndarray:
    data = np.fromfile(str(picture), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise TrainingDataError(f"{picture.name}: the picture cannot be read")
    scale = min(TILE_W / image.shape[1], TILE_H / image.shape[0])
    width, height = max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))
    image = cv2.resize(image, (width, height))
    for klass, x, y, w, h in _boxes(label_path(picture), len(names)):
        x1, y1 = int((x - w / 2) * width), int((y - h / 2) * height)
        x2, y2 = int((x + w / 2) * width), int((y + h / 2) * height)
        colour = COLOURS[klass % len(COLOURS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), colour, 3)
        cv2.putText(
            image, names[klass], (x1 + 4, max(18, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            colour, 2, cv2.LINE_AA,
        )  # fmt: skip
    tile = np.full((TILE_H + 24, TILE_W, 3), 255, np.uint8)
    tile[:height, :width] = image
    cv2.putText(
        tile, caption, (4, TILE_H + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA
    )
    return tile


def make_sheets(folder: str | Path, out: str | Path, per_sheet: int = 12, columns: int = 3) -> int:
    """Write sheet-1.jpg, sheet-2.jpg ... into `out`. Returns the number of sheets."""
    base = Path(folder)
    yaml_path = base / "data.yaml"
    if not yaml_path.is_file():
        raise TrainingDataError("No data.yaml in the dataset folder.")
    names = read_class_names(yaml_path.read_text(encoding="utf-8"))
    pictures = sorted(
        p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in PICTURE_SUFFIXES
    )
    if not pictures:
        raise TrainingDataError("No pictures (.jpg .png .bmp) in the dataset folder.")
    if per_sheet < 1 or columns < 1:
        raise TrainingDataError("per_sheet and columns must be 1 or more.")
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    sheets = 0
    for start in range(0, len(pictures), per_sheet):
        tiles = [
            draw_tile(p, names, f"{p.relative_to(base).parts[0]}/{p.name[:40]}")
            for p in pictures[start : start + per_sheet]
        ]
        while len(tiles) % columns:
            tiles.append(np.full_like(tiles[0], 255))
        rows = [np.hstack(tiles[i : i + columns]) for i in range(0, len(tiles), columns)]
        sheets += 1
        ok, encoded = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:  # pragma: no cover
            raise TrainingDataError("Could not write a sheet.")
        encoded.tofile(str(target / f"sheet-{sheets}.jpg"))
    return sheets
