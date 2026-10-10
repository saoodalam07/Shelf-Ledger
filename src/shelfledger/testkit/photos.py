"""Your photos, sorted into the folders `enroll` and `eval-recognition` read.

You photograph into folders named after the products ("Dairy Milk"). The camera side wants
folders named after the product IDs. This copies one into the other, and it does not hide
problems: a photo it cannot use is counted and named in the report, because a photo that is
silently missing makes a product look worse (or better) than it is.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np

from shelfledger.testkit.common import KitError
from shelfledger.vision.evalkit import IMAGE_SUFFIXES, MAX_IMAGES_PER_FOLDER

UNUSABLE_SUFFIXES = {".heic", ".heif", ".webp", ".tif", ".tiff", ".dng", ".gif"}
MAX_PHOTO_BYTES = 40 * 1024 * 1024
MIN_PHOTO_SIDE = 64
UNKNOWN_FOLDER = "_unknown"
FEW_PHOTOS = 10


@dataclass
class OrganizeReport:
    copied: dict[str, int] = field(default_factory=dict)  # product -> photos now in its folder
    duplicates: int = 0  # the same photo twice in one product: kept once
    unsupported: dict[str, int] = field(default_factory=dict)  # file ending -> how many
    unreadable: list[str] = field(default_factory=list)  # file names
    no_photos: list[str] = field(default_factory=list)  # products that got no photos
    ignored_folders: list[str] = field(default_factory=list)  # folders that match no product
    too_few: list[str] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        return not (self.unsupported or self.unreadable or self.ignored_folders)

    def as_dict(self) -> dict:
        return {
            "photos_per_product": self.copied,
            "duplicates_skipped": self.duplicates,
            "not_usable_by_ending": self.unsupported,
            "unreadable_files": self.unreadable[:20],
            "products_without_photos": self.no_photos,
            "folders_matching_no_product": self.ignored_folders,
            f"products_with_fewer_than_{FEW_PHOTOS}_photos": self.too_few,
        }


def _decodes(data: bytes) -> bool:
    if len(data) > MAX_PHOTO_BYTES:
        return False
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3:
        return False
    return min(image.shape[:2]) >= MIN_PHOTO_SIDE


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def organize_photos(
    source: str | Path, products: dict[str, UUID], out: str | Path
) -> OrganizeReport:
    """source/<product name>/*.jpg  ->  out/<product id>/<picture-hash>.jpg

    Files are named after their own contents, so running it again changes nothing and the same
    photo can never be counted twice. A folder `_unknown` (products that are NOT enrolled) is
    copied as `_unknown`."""
    src, dst = Path(source), Path(out)
    if not src.is_dir():
        raise KitError(f"The photo folder {src.name} was not found.")
    if src.resolve() == dst.resolve() or dst.resolve().is_relative_to(src.resolve()):
        raise KitError("The output folder must be a different folder, outside the photo folder.")
    by_key = {name.casefold(): (name, sku) for name, sku in products.items()}
    report = OrganizeReport()
    seen: set[str] = set()
    for folder in sorted(p for p in src.iterdir() if p.is_dir()):
        if folder.name == UNKNOWN_FOLDER:
            label, target_name = UNKNOWN_FOLDER, UNKNOWN_FOLDER
        elif folder.name.casefold() in by_key:
            label, sku = by_key[folder.name.casefold()]
            target_name = str(sku)
        else:
            report.ignored_folders.append(folder.name)
            continue
        seen.add(label)
        target = dst / target_name
        files = sorted(p for p in folder.iterdir() if p.is_file())[:MAX_IMAGES_PER_FOLDER]
        kept: set[str] = set()
        for path in files:
            suffix = path.suffix.lower()
            if suffix in UNUSABLE_SUFFIXES:
                report.unsupported[suffix] = report.unsupported.get(suffix, 0) + 1
                continue
            if suffix not in IMAGE_SUFFIXES:
                continue  # not a picture at all (a note, Thumbs.db): nothing to report
            try:
                data = path.read_bytes()
            except OSError:
                report.unreadable.append(path.name)
                continue
            if not _decodes(data):
                report.unreadable.append(path.name)
                continue
            name = _digest(data) + (".jpg" if suffix == ".jpeg" else suffix)
            if name in kept:
                report.duplicates += 1
                continue
            kept.add(name)
            target.mkdir(parents=True, exist_ok=True)
            file = target / name
            if not file.exists():
                file.write_bytes(data)
        total = len([p for p in target.iterdir() if p.is_file()]) if target.is_dir() else 0
        report.copied[label] = total
        if total == 0:
            report.no_photos.append(label)
        elif total < FEW_PHOTOS and label != UNKNOWN_FOLDER:
            report.too_few.append(label)
    for name in products:
        if name not in seen:
            report.no_photos.append(name)
            report.copied.setdefault(name, 0)
    return report


def find_shared_photos(a: str | Path, b: str | Path) -> list[tuple[str, str]]:
    """Photos that are in BOTH sets (same product, same picture). Measuring a gallery on the
    photos it was built from makes it look far better than it is. Returns (folder, file)."""
    root_a, root_b = Path(a), Path(b)
    for root in (root_a, root_b):
        if not root.is_dir():
            raise KitError(f"The folder {root.name} was not found.")
    shared: list[tuple[str, str]] = []
    for folder in sorted(p for p in root_a.iterdir() if p.is_dir()):
        other = root_b / folder.name
        if not other.is_dir():
            continue
        theirs = {p.name for p in other.iterdir() if p.is_file()}
        shared += [(folder.name, p.name) for p in sorted(folder.iterdir()) if p.name in theirs]
    return shared
