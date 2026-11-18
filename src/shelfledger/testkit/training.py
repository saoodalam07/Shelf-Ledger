"""Helpers for training the detector. Plain Python only (no numpy, no torch): the Colab notebook
carries a copy of this very file, and the tests run it here.

The detector is the model that finds people and items in a picture. It has two classes,
"person" and "item", and may have a third, "trolley" (the basket or trolley the items go into,
so the camera side does not depend on a hand-drawn opening). It is trained on boxes you draw
on your own pictures; these helpers check that the pictures and boxes are sound before hours
of training are spent, and make the `shelfledger-vision run` options that match the trained model.
"""

from __future__ import annotations

import hashlib
import math
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

CLASS_NAMES = ("person", "item")
OPTIONAL_CLASS_NAMES = ("trolley",)
PICTURE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
MIN_BOXES_PER_CLASS = 50  # below this a trained model is mostly luck
MAX_PICTURES = 50_000
MAX_LABEL_BYTES = 1024 * 1024
MAX_PROBLEMS = 30


class TrainingDataError(ValueError):
    """Something in the pictures, boxes or class list that has to be fixed first."""


# ------------------------------------------------------------------------------ class names


def read_class_names(yaml_text: str) -> list[str]:
    """The class names from a dataset's data.yaml, in class-number order. Understands
    `names: [a, b]`, `names: {0: a, 1: b}` and the dash list form."""
    try:
        import yaml
    except ImportError:  # pragma: no cover
        raise TrainingDataError("PyYAML is needed to read data.yaml: pip install pyyaml") from None
    try:
        data = yaml.safe_load(yaml_text)
    except yaml.YAMLError:
        raise TrainingDataError("data.yaml is not valid YAML.") from None
    names = data.get("names") if isinstance(data, dict) else None
    if isinstance(names, dict):
        try:
            ordered = [names[i] for i in range(len(names))]
        except KeyError:
            raise TrainingDataError("The class numbers in data.yaml must run 0, 1, 2...") from None
        names = ordered
    if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
        raise TrainingDataError("data.yaml has no usable list of class names.")
    return [n.strip() for n in names]


def classes_arg(names: list[str]) -> str:
    """The `--classes` text for `shelfledger-vision run`, from the dataset's class order.
    Different labelling tools number the classes differently (some sort them alphabetically, so
    item is 0 and person is 1); the model follows the dataset, so the run options must too."""
    wanted = set(CLASS_NAMES)
    if len(set(names)) != len(names) or not wanted <= set(names) <= wanted | set(
        OPTIONAL_CLASS_NAMES
    ):
        raise TrainingDataError(
            f"The classes must be exactly {' and '.join(CLASS_NAMES)} (and optionally "
            f"{' and '.join(OPTIONAL_CLASS_NAMES)}); the dataset has "
            f"{', '.join(names) or 'none'}. Rename, merge or remove the others in your "
            "labelling tool."
        )
    return ",".join(f"{i}={name}" for i, name in enumerate(names))


# ---------------------------------------------------------------------------- the dataset


@dataclass
class DatasetReport:
    pictures: int = 0
    without_label_file: int = 0
    empty_label_files: int = 0  # a picture with no box at all: fine for a few, a mistake for many
    boxes: Counter[str] = field(default_factory=Counter)
    per_split: dict[str, int] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "pictures": self.pictures,
            "pictures_per_split": self.per_split,
            "boxes_per_class": dict(self.boxes),
            "pictures_without_label_file": self.without_label_file,
            "pictures_with_no_boxes": self.empty_label_files,
            "problems": self.problems,
            "warnings": self.warnings,
        }


def label_path(picture: Path) -> Path:
    """images/x.jpg -> labels/x.txt (the folder named `images` is swapped for `labels`)."""
    parts = list(picture.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return picture.with_suffix(".txt")


def _split_of(root: Path, picture: Path) -> str:
    for part in picture.relative_to(root).parts[:-1]:
        if part in ("train", "valid", "val", "test"):
            return "val" if part == "valid" else part
    return "train"


def _check_label_file(path: Path, names: list[str], report: DatasetReport, shown: str) -> int:
    """Count the boxes in one label file and record what is wrong with it. Returns the count."""
    try:
        if path.stat().st_size > MAX_LABEL_BYTES:
            report.problems.append(f"{shown}: the label file is too large")
            return 0
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        report.problems.append(f"{shown}: the label file cannot be read")
        return 0
    count = 0
    for number, line in enumerate(text.splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        where = f"{shown} line {number}"
        if len(parts) != 5:
            report.problems.append(
                f"{where}: expected 5 numbers (class, x, y, width, height); outlines/polygons "
                "are not boxes, export as boxes"
            )
            continue
        try:
            klass = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            report.problems.append(f"{where}: not numbers")
            continue
        if not 0 <= klass < len(names):
            report.problems.append(f"{where}: class number {klass} is not in the class list")
            continue
        if not all(math.isfinite(v) for v in (x, y, w, h)) or not (
            0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1
        ):
            report.problems.append(f"{where}: the box is outside the picture or has no size")
            continue
        if x - w / 2 < -0.01 or x + w / 2 > 1.01 or y - h / 2 < -0.01 or y + h / 2 > 1.01:
            report.problems.append(f"{where}: the box sticks out of the picture")
            continue
        report.boxes[names[klass]] += 1
        count += 1
    return count


def add_person_class(folder: str | Path) -> list[str]:
    """For a dataset labelled with `item` only: add `person` to data.yaml as the next class
    number. The item boxes keep their number, so no label file changes. The people boxes
    come later (the notebook adds them). Returns the new class list."""
    yaml_path = Path(folder) / "data.yaml"
    if not yaml_path.is_file():
        raise TrainingDataError("No data.yaml in the dataset folder.")
    names = read_class_names(yaml_path.read_text(encoding="utf-8"))
    if names != ["item"]:
        raise TrainingDataError(
            f"This only fits a dataset whose one class is 'item'; the dataset has "
            f"{', '.join(names)}."
        )
    try:
        import yaml
    except ImportError:  # pragma: no cover
        raise TrainingDataError("PyYAML is needed to read data.yaml: pip install pyyaml") from None
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    data["names"] = ["item", "person"]
    data["nc"] = 2
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return ["item", "person"]


def check_dataset(
    root: str | Path, names: list[str] | None = None, *, people_later: bool = False
) -> DatasetReport:
    """Check a YOLO-format dataset folder: pictures, a box file for each, sane boxes, both
    classes present in enough numbers, and no picture shared between training and checking.
    `people_later` lets a dataset with no person boxes yet pass (they are added afterwards)."""
    base = Path(root)
    if not base.is_dir():
        raise TrainingDataError("The dataset folder was not found.")
    if names is None:
        yaml_path = base / "data.yaml"
        if not yaml_path.is_file():
            raise TrainingDataError("No data.yaml in the dataset folder.")
        names = read_class_names(yaml_path.read_text(encoding="utf-8"))
    classes_arg(names)  # raises with a clear message when the classes are wrong
    report = DatasetReport()
    pictures = sorted(
        p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in PICTURE_SUFFIXES
    )
    if len(pictures) > MAX_PICTURES:
        raise TrainingDataError(f"More than {MAX_PICTURES} pictures.")
    if not pictures:
        raise TrainingDataError("No pictures (.jpg .png .bmp) in the dataset folder.")
    where_seen: dict[str, set[str]] = {}
    for picture in pictures:
        shown = picture.relative_to(base).as_posix()
        split = _split_of(base, picture)
        report.pictures += 1
        report.per_split[split] = report.per_split.get(split, 0) + 1
        try:
            digest = hashlib.sha256(picture.read_bytes()).hexdigest()
        except OSError:
            report.problems.append(f"{shown}: the picture cannot be read")
            continue
        where_seen.setdefault(digest, set()).add(split)
        label = label_path(picture)
        if not label.is_file():
            report.without_label_file += 1
            continue
        if _check_label_file(label, names, report, label.relative_to(base).as_posix()) == 0:
            report.empty_label_files += 1
    shared = sum(1 for splits in where_seen.values() if len(splits) > 1)
    if shared:
        report.problems.append(
            f"{shared} picture(s) are in more than one of train/val/test: the model would be "
            "checked on pictures it learned from, which makes it look better than it is"
        )
    if report.without_label_file:
        report.warnings.append(
            f"{report.without_label_file} picture(s) have no label file; they count as empty "
            "pictures (no people, no items). Fine for a few; label them if they show something."
        )
    if report.empty_label_files > report.pictures * 0.3:
        report.warnings.append("More than 30% of the pictures have no boxes at all.")
    for name in CLASS_NAMES:
        if name == "person" and people_later and report.boxes[name] == 0:
            report.warnings.append(
                "No 'person' boxes yet; add them (the notebook can) and check again."
            )
        elif report.boxes[name] == 0:
            report.problems.append(f"No '{name}' boxes at all")
        elif report.boxes[name] < MIN_BOXES_PER_CLASS:
            report.warnings.append(
                f"Only {report.boxes[name]} '{name}' boxes; aim for {MIN_BOXES_PER_CLASS} or more"
            )
    for name in OPTIONAL_CLASS_NAMES:
        if name in names and 0 < report.boxes[name] < MIN_BOXES_PER_CLASS:
            report.warnings.append(
                f"Only {report.boxes[name]} '{name}' boxes; aim for {MIN_BOXES_PER_CLASS} or more"
            )
        elif name in names and report.boxes[name] == 0:
            report.warnings.append(f"The '{name}' class has no boxes at all.")
    if "val" not in report.per_split:
        report.warnings.append(
            "No validation pictures: the model cannot be checked on pictures it did not learn from."
        )
    if len(report.problems) > MAX_PROBLEMS:
        extra = len(report.problems) - MAX_PROBLEMS
        report.problems = [*report.problems[:MAX_PROBLEMS], f"...and {extra} more"]
    return report


def split_dataset(
    source: str | Path, dest: str | Path, *, val_fraction: float = 0.2, seed: int = 0
) -> dict[str, int]:
    """source/images + source/labels  ->  dest/images/{train,val} + dest/labels/{train,val} and a
    data.yaml. The same picture is never in both parts."""
    src, dst = Path(source), Path(dest)
    if not 0.05 <= val_fraction <= 0.5:
        raise TrainingDataError("val_fraction must be from 0.05 to 0.5.")
    images = src / "images"
    if not images.is_dir():
        raise TrainingDataError("Expected a folder named images next to a folder named labels.")
    if dst.exists() and any(dst.iterdir()):
        raise TrainingDataError("The destination folder is not empty.")
    pictures = sorted(p for p in images.iterdir() if p.suffix.lower() in PICTURE_SUFFIXES)
    # identical pictures go together, so a duplicate cannot leak across the split
    groups: dict[str, list[Path]] = {}
    for p in pictures:
        groups.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(p)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = min(max(1, round(len(keys) * val_fraction)), max(0, len(keys) - 1))
    parts = {"val": keys[:n_val], "train": keys[n_val:]}
    counts = {"train": 0, "val": 0}
    for split, chosen in parts.items():
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for key in chosen:
            for p in groups[key]:
                shutil.copyfile(p, dst / "images" / split / p.name)
                label = src / "labels" / (p.stem + ".txt")
                target = dst / "labels" / split / (p.stem + ".txt")
                if label.is_file():
                    shutil.copyfile(label, target)
                counts[split] += 1
    write_data_yaml(dst, list(CLASS_NAMES))
    return counts


def write_data_yaml(dest: str | Path, names: list[str]) -> Path:
    classes_arg(names)
    path = Path(dest) / "data.yaml"
    lines = [f"path: {Path(dest).resolve().as_posix()}", "train: images/train", "val: images/val"]
    lines += ["names:", *[f"  {i}: {n}" for i, n in enumerate(names)]]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def prepare_yaml(dataset: str | Path) -> Path:
    """Write ultralytics.yaml for a dataset that came from a labelling tool, with full folder
    paths (the tools write paths such as ../train/images that only work from one place) and the
    class order of the original data.yaml, which the trained model will follow."""
    base = Path(dataset).resolve()
    source = base / "data.yaml"
    if not source.is_file():
        raise TrainingDataError("No data.yaml in the dataset folder.")
    names = read_class_names(source.read_text(encoding="utf-8"))
    classes_arg(names)
    for train, valid in (
        ("train/images", "valid/images"),
        ("train/images", "val/images"),
        ("images/train", "images/val"),
    ):
        if (base / train).is_dir() and (base / valid).is_dir():
            break
    else:
        raise TrainingDataError(
            "Expected the folders train/images and valid/images (or images/train and images/val)."
        )
    lines = [f"train: {(base / train).as_posix()}", f"val: {(base / valid).as_posix()}", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    path = base / "ultralytics.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------- people found for you


def _iou_xywh(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def merge_person_boxes(
    label_text: str,
    found: list[tuple[float, float, float, float]],
    person_class: int,
    *,
    same_iou: float = 0.5,
) -> str:
    """Add people a ready-made model found to a picture's label file. Your own lines are never
    changed or removed; a found person is skipped when you already boxed that person."""
    own: list[tuple[float, float, float, float]] = []
    for line in label_text.splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] == str(person_class):
            try:
                own.append(tuple(float(v) for v in parts[1:]))  # type: ignore[arg-type]
            except ValueError:
                continue
    lines = [ln for ln in label_text.splitlines() if ln.strip()]
    for box in found:
        x, y, w, h = box
        if not all(math.isfinite(v) for v in box) or w <= 0 or h <= 0:
            continue
        if any(_iou_xywh(box, mine) >= same_iou for mine in own):
            continue
        lines.append(f"{person_class} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        own.append(box)
    return "\n".join(lines) + ("\n" if lines else "")


# ------------------------------------------------------------------- after training


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_options(onnx_path: str | Path, names: list[str], imgsz: int = 640) -> str:
    """The detector options for `shelfledger-vision run`, for the model just trained."""
    return (
        f"--detector {Path(onnx_path).name} --detector-sha256 {sha256_file(onnx_path)} "
        f"--classes {classes_arg(names)} --detector-layout yolo --detector-size {imgsz}x{imgsz}"
    )


# ------------------------------------------------------------------ RF-DETR (detr layout)


def column_map(
    pairs: list[tuple[int, int]],
    names: list[str],
    *,
    min_seen: int = 5,
    agree: float = 0.9,
    validate: bool = True,
) -> dict[int, str]:
    """Which score column of an exported RF-DETR model belongs to which class.

    `pairs` is (class number in the labels, column that scored highest) for boxes the model drew
    on top of boxes you labelled. An RF-DETR model has a spare first column, so the column of a
    class is not always its class number; this finds out instead of assuming. It refuses when a
    class was seen too few times, or the model is not clear about which column is meant.
    `validate=False` skips the check that the names are person/item/trolley (a detector trained
    on the products themselves has one class per product)."""
    if validate:
        classes_arg(names)
    seen: dict[int, dict[int, int]] = {}
    for cls, col in pairs:
        seen.setdefault(cls, {})
        seen[cls][col] = seen[cls].get(col, 0) + 1
    out: dict[int, str] = {}
    for cls, name in enumerate(names):
        counts = seen.get(cls, {})
        total = sum(counts.values())
        if total < min_seen:
            raise TrainingDataError(
                f"Class '{name}' was matched only {total} times; need at least {min_seen} to "
                "tell which column it is. Train longer or lower the score limit."
            )
        col, best = max(counts.items(), key=lambda kv: kv[1])
        if best / total < agree:
            raise TrainingDataError(
                f"The model is unclear which column means '{name}' ({counts}). Do not use it."
            )
        if col in out:
            raise TrainingDataError("Two classes landed on the same column. Do not use it.")
        out[col] = name
    return out


def detr_classes_arg(columns: dict[int, str]) -> str:
    return ",".join(f"{c}={columns[c]}" for c in sorted(columns))


def detr_run_options(onnx_path: str | Path, columns: dict[int, str], size: int) -> str:
    """The detector options for `shelfledger-vision run`, for an exported RF-DETR model."""
    return (
        f"--detector {Path(onnx_path).name} --detector-sha256 {sha256_file(onnx_path)} "
        f"--classes {detr_classes_arg(columns)} --detector-layout detr "
        f"--detector-size {size}x{size}"
    )
