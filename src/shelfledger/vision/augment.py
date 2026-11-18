"""Make extra training pictures that look like what the camera really sees.

A packet photographed from close by is sharp and large; on the shelf it is small, soft and often
tilted. If the gallery only holds the close pictures, two red packets that look alike on the
shelf can be mixed up. So each enrolment picture also yields a few copies that are shrunk and
enlarged again (distance), turned a little, and made lighter or darker. The copies come from a
seeded generator, so the same pictures always give the same gallery."""

from __future__ import annotations

import cv2
import numpy as np

SCALE_RANGE = (0.25, 1.0)  # share of the original size it is shrunk to before enlarging again
TURN_DEGREES = 20.0
LIGHT_RANGE = (0.75, 1.25)


def augment(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One altered copy of an 8-bit colour picture (same size)."""
    h, w = image.shape[:2]
    out = image
    scale = float(rng.uniform(*SCALE_RANGE))
    sw, sh = max(8, round(w * scale)), max(8, round(h * scale))
    out = cv2.resize(out, (sw, sh), interpolation=cv2.INTER_AREA)
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
    angle = float(rng.uniform(-TURN_DEGREES, TURN_DEGREES))
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    out = cv2.warpAffine(out, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    gain = float(rng.uniform(*LIGHT_RANGE))
    shift = float(rng.uniform(-20.0, 20.0))
    return np.clip(out.astype(np.float32) * gain + shift, 0, 255).astype(np.uint8)


def augmented(image: np.ndarray, count: int, seed: int) -> list[np.ndarray]:
    """`count` copies; the same (image, count, seed) always gives the same copies."""
    rng = np.random.default_rng(seed)
    return [augment(image, rng) for _ in range(count)]
