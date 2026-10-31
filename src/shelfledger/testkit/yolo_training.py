"""Helpers for training a YOLO26 detector that finds packets, baskets and people.

Plain Python only: the Colab notebook carries a copy of this file (after `training.py`, whose
helpers it uses), and the tests run it here.

This detector does not name the product. It finds a packet ("item"), the basket ("trolley") and
people. Naming the product is the job of a separate recognition step (Gemini Embedding 2 or a
local model), which looks at the cut-out picture of the packet. So the dataset made for the
product detector (one class per product) is turned into three classes: every product becomes
"item".
"""

from __future__ import annotations

import shutil
from pathlib import Path

from shelfledger.testkit.training import (
    PICTURE_SUFFIXES,
    TrainingDataError,
    sha256_file,
)

ITEM, TROLLEY, PERSON = "item", "trolley", "person"
CLASSES = (ITEM, TROLLEY, PERSON)  # the order the trained file uses
SPECIAL = (TROLLEY, PERSON)


def class_map(names: list[str]) -> dict[int, int]:
    """Old class number -> new class number (0 item, 1 trolley, 2 person)."""
    if len(set(names)) != len(names):
        raise TrainingDataError("A class name is listed twice.")
    missing = [n for n in SPECIAL if n not in names]
    if missing:
        raise TrainingDataError(f"The dataset has no '{missing[0]}' class.")
    if not [n for n in names if n not in SPECIAL]:
        raise TrainingDataError("The dataset has no product class.")
    return {i: CLASSES.index(n if n in SPECIAL else ITEM) for i, n in enumerate(names)}


def merge_products_to_item(src: str | Path, dst: str | Path, names: list[str]) -> dict:
    """Copy `src` (YOLO folders: <split>/images and <split>/labels) to `dst` with the product
    classes merged into "item". Returns the number of pictures and boxes per class, per split."""
    mapping = class_map(names)
    root, out = Path(src), Path(dst)
    if out.exists():
        shutil.rmtree(out)
    counts: dict[str, dict] = {}
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        images = split_dir / "images"
        if not images.is_dir():
            continue
        (out / split_dir.name / "images").mkdir(parents=True)
        (out / split_dir.name / "labels").mkdir(parents=True)
        info = {"pictures": 0, **{c: 0 for c in CLASSES}}
        for pic in sorted(images.iterdir()):
            if pic.suffix.lower() not in PICTURE_SUFFIXES:
                continue
            lines_out = []
            label = split_dir / "labels" / (pic.stem + ".txt")
            if label.is_file():
                for line in label.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    if not parts[0].isdigit() or int(parts[0]) not in mapping:
                        raise TrainingDataError(f"{label.name}: an unknown class number.")
                    new = mapping[int(parts[0])]
                    info[CLASSES[new]] += 1
                    lines_out.append(" ".join([str(new), *parts[1:]]))
            shutil.copyfile(pic, out / split_dir.name / "images" / pic.name)
            (out / split_dir.name / "labels" / (pic.stem + ".txt")).write_text(
                "\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8"
            )
            info["pictures"] += 1
        counts[split_dir.name] = info
    if not counts:
        raise TrainingDataError("No <split>/images folders found in the dataset.")
    return counts


def add_dataset(
    src: str | Path, dst: str | Path, names: list[str], counts: dict, prefix: str = "x_"
) -> dict:
    """Add a second labelled dataset (YOLO folders, any class order) to the three-class folder
    made by `merge_products_to_item`. Its `train` pictures join `train`; its `valid` and `test`
    pictures join `valid`. File names get `prefix`, so nothing overwrites anything. `counts` is
    updated and returned."""
    mapping = class_map(names)
    root, out = Path(src), Path(dst)
    for split_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        images = split_dir / "images"
        if not images.is_dir():
            continue
        target = "train" if split_dir.name == "train" else "valid"
        if target == "valid" and "valid" not in counts and "val" in counts:
            target = "val"
        (out / target / "images").mkdir(parents=True, exist_ok=True)
        (out / target / "labels").mkdir(parents=True, exist_ok=True)
        info = counts.setdefault(target, {"pictures": 0, **{c: 0 for c in CLASSES}})
        for pic in sorted(images.iterdir()):
            if pic.suffix.lower() not in PICTURE_SUFFIXES:
                continue
            label = split_dir / "labels" / (pic.stem + ".txt")
            lines_out = []
            if label.is_file():
                for line in label.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if not parts:
                        continue
                    if not parts[0].isdigit() or int(parts[0]) not in mapping:
                        raise TrainingDataError(f"{label.name}: an unknown class number.")
                    new = mapping[int(parts[0])]
                    info[CLASSES[new]] += 1
                    lines_out.append(" ".join([str(new), *parts[1:]]))
            stem = f"{prefix}{split_dir.name}_{pic.stem}"
            shutil.copyfile(pic, out / target / "images" / (stem + pic.suffix))
            (out / target / "labels" / (stem + ".txt")).write_text(
                "\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8"
            )
            info["pictures"] += 1
    return counts


def write_data_yaml(dst: str | Path, counts: dict) -> Path:
    """The data.yaml YOLO reads, for a folder made by `merge_products_to_item`."""
    root = Path(dst)
    train = next((s for s in ("train",) if s in counts), None)
    val = next((s for s in ("valid", "val") if s in counts), None)
    if train is None or val is None:
        raise TrainingDataError("The dataset needs a train and a valid (or val) folder.")
    text = f"path: {root.as_posix()}\ntrain: {train}/images\nval: {val}/images\nnames:\n" + "".join(
        f"  {i}: {n}\n" for i, n in enumerate(CLASSES)
    )
    path = root / "data.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def output_layout(shape: tuple[int, ...]) -> str:
    """The `--detector-layout` for an exported YOLO file, from the shape of its output.
    YOLO26 exports 'end to end': (1, N, 6) rows of x1, y1, x2, y2, score, class."""
    if len(shape) == 3 and shape[0] == 1 and shape[2] == 6:
        return "xyxy"
    if len(shape) == 3 and shape[0] == 1 and (shape[1] == 4 + len(CLASSES) or shape[2] == 4 + 3):
        return "yolo"
    raise TrainingDataError(f"An output shape this kit does not know: {tuple(shape)}.")


def yolo_run_options(onnx_path: str | Path, size: int, layout: str) -> str:
    """The detector options for `shelfledger-vision run`, for the exported YOLO26 file."""
    if layout not in ("xyxy", "yolo"):
        raise TrainingDataError("The layout must be xyxy or yolo.")
    classes = ",".join(f"{i}={n}" for i, n in enumerate(CLASSES))
    return (
        f"--detector {Path(onnx_path).name} --detector-sha256 {sha256_file(onnx_path)} "
        f"--classes {classes} --detector-layout {layout} --detector-size {size}x{size}"
    )


def check_export(
    onnx_path: str | Path,
    dataset: str | Path,
    split: str = "valid",
    *,
    limit: int = 80,
    size: int = 640,
    score_min: float = 0.25,
) -> dict:
    """Run the exported file the way the camera side does (the picture kept in proportion, grey
    around it) on labelled pictures, and count the labelled boxes it finds with the right class.
    This proves the file, its box layout and its class order, not only the training numbers."""
    import cv2
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    total = {c: 0 for c in CLASSES}
    found = dict(total)
    wrong_class = 0
    shape: list[int] = []
    root = Path(dataset) / split
    for pic in sorted((root / "images").iterdir())[:limit]:
        if pic.suffix.lower() not in PICTURE_SUFFIXES:
            continue
        image = cv2.imread(str(pic))
        label = root / "labels" / (pic.stem + ".txt")
        if image is None or not label.is_file():
            continue
        h, w = image.shape[:2]
        scale = min(size / w, size / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        pad_x, pad_y = (size - nw) // 2, (size - nh) // 2
        canvas = np.full((size, size, 3), 114, np.uint8)
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = cv2.resize(image, (nw, nh))
        tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        out = session.run(None, {input_name: tensor.astype(np.float32) / 255.0})[0]
        shape = list(out.shape)
        if output_layout(tuple(out.shape)) != "xyxy":
            raise TrainingDataError("check_export reads the end-to-end (N, 6) layout only.")
        rows = out[0][out[0][:, 4] >= score_min]
        for line in label.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            cls, cx, cy, bw, bh = int(parts[0]), *(float(v) for v in parts[1:])
            want = (
                (cx - bw / 2) * w * scale + pad_x,
                (cy - bh / 2) * h * scale + pad_y,
                (cx + bw / 2) * w * scale + pad_x,
                (cy + bh / 2) * h * scale + pad_y,
            )
            total[CLASSES[cls]] += 1
            best, best_iou = None, 0.0
            for row in rows:
                ix = min(row[2], want[2]) - max(row[0], want[0])
                iy = min(row[3], want[3]) - max(row[1], want[1])
                if ix <= 0 or iy <= 0:
                    continue
                inter = ix * iy
                union = (
                    (row[2] - row[0]) * (row[3] - row[1])
                    + (want[2] - want[0]) * (want[3] - want[1])
                    - inter
                )
                if inter / union > best_iou:
                    best, best_iou = row, inter / union
            if best is not None and best_iou >= 0.5:
                if int(best[5]) == cls:
                    found[CLASSES[cls]] += 1
                else:
                    wrong_class += 1
    return {"found": found, "total": total, "wrong_class": wrong_class, "output_shape": shape}
