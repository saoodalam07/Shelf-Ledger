"""Helpers for training a detector on the products themselves (one class per product).

Plain Python only: the Colab notebook carries a copy of this file (after `training.py`, whose
helpers it uses), and the tests run it here.

The classes are the short names of the products ("nimcos-salty-sticks"), then "trolley" (the
basket) and "person". The trained detector says which product a packet is from a single picture,
so `shelfledger-vision run` needs no gallery and no recognition model: it is given
`--product-classes` instead.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from shelfledger.testkit.training import (
    MAX_PICTURES,
    MIN_BOXES_PER_CLASS,
    PICTURE_SUFFIXES,
    DatasetReport,
    TrainingDataError,
    _check_label_file,
    _split_of,
    label_path,
    read_class_names,
    sha256_file,
)

SPECIAL = ("trolley", "person")
_SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def split_names(names: list[str]) -> tuple[list[str], list[str]]:
    """(the product classes, the other classes) of a class list, checking it is usable."""
    if len(set(names)) != len(names):
        raise TrainingDataError("A class name is listed twice.")
    products = [n for n in names if n not in SPECIAL]
    if not products:
        raise TrainingDataError("No product classes: the classes must include the products.")
    if "trolley" not in names:
        raise TrainingDataError("The classes must include 'trolley' (the basket).")
    bad = [n for n in products if not _SLUG.match(n)]
    if bad:
        raise TrainingDataError(
            f"Product class names must be short names like 'nimcos-salty-sticks': {', '.join(bad)}"
        )
    return products, [n for n in names if n in SPECIAL]


def check_product_dataset(root: str | Path, names: list[str] | None = None) -> DatasetReport:
    """Check a YOLO-format folder of labelled pictures: every product and the basket have boxes,
    boxes are sane, and no picture is in both training and checking."""
    base = Path(root)
    if not base.is_dir():
        raise TrainingDataError("The dataset folder was not found.")
    if names is None:
        yaml_path = base / "data.yaml"
        if not yaml_path.is_file():
            raise TrainingDataError("No data.yaml in the dataset folder.")
        names = read_class_names(yaml_path.read_text(encoding="utf-8"))
    products, _ = split_names(names)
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
            "checked on pictures it learned from"
        )
    for name in [*products, "trolley"]:
        if report.boxes[name] == 0:
            report.problems.append(f"No '{name}' boxes at all")
        elif report.boxes[name] < MIN_BOXES_PER_CLASS:
            report.warnings.append(
                f"Only {report.boxes[name]} '{name}' boxes; aim for {MIN_BOXES_PER_CLASS} or more"
            )
    if "val" not in report.per_split:
        report.warnings.append("No validation pictures: the model cannot be checked.")
    return report


def product_run_options(onnx_path: str | Path, columns: dict[int, str], size: int) -> str:
    """The detector options for `shelfledger-vision run`, for an exported product detector.
    `columns` maps each score column of the file to its class name."""
    products = {c: n for c, n in columns.items() if n not in SPECIAL}
    others = {c: n for c, n in columns.items() if n in SPECIAL}
    if not products or "trolley" not in others.values():
        raise TrainingDataError("The columns need at least one product and the trolley.")
    classes = ",".join(f"{c}={others[c]}" for c in sorted(others))
    named = ",".join(f"{c}={products[c]}" for c in sorted(products))
    return (
        f"--detector {Path(onnx_path).name} --detector-sha256 {sha256_file(onnx_path)} "
        f"--classes {classes} --product-classes {named} --detector-layout detr "
        f"--detector-size {size}x{size}"
    )
