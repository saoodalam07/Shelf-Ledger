"""Turning a picture of an item into a short list of numbers (an "embedding") so that pictures of
the same product land close together. Two embedders ship:

* ColorGridEmbedder: no model file needed. Colours and edge directions in a 4 x 4 grid. A fair
  baseline for packets with distinct packaging, and what the tests use.
* OnnxEmbedder: any image-embedding network exported to ONNX (the file is pinned by its SHA-256 so
  a swapped model is refused). Use this for look-alike products.

Both return unit-length vectors, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

log = logging.getLogger(__name__)

MAX_CROP_SIDE = 4096
MIN_CROP_SIDE = 4
MAX_MODEL_BYTES = 512 * 1024 * 1024


class EmbedError(ValueError):
    pass


def check_crop(crop: object) -> np.ndarray:
    if not isinstance(crop, np.ndarray) or crop.dtype != np.uint8 or crop.ndim != 3:
        raise EmbedError("A crop must be an 8-bit colour picture (height x width x 3).")
    h, w, c = crop.shape
    if c != 3 or not (MIN_CROP_SIDE <= h <= MAX_CROP_SIDE and MIN_CROP_SIDE <= w <= MAX_CROP_SIDE):
        raise EmbedError("The crop has an unusable size.")
    return crop


def unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype(np.float32)


def onnx_providers(gpu: bool) -> list[str]:
    """The onnxruntime providers to try, best first. With `gpu` the NVIDIA card (CUDA) is tried
    first, then DirectML (any Windows GPU), and the processor is always the last resort, so a
    machine without a usable card still runs, only slower."""
    if not gpu:
        return ["CPUExecutionProvider"]
    import onnxruntime as ort

    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:  # newer onnxruntime-gpu: finds the CUDA files installed by pip
        try:
            preload()
        except Exception:  # noqa: BLE001 - a missing file is reported by the session below
            log.debug("preload_dlls failed", exc_info=True)
    have = set(ort.get_available_providers())
    chosen = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in have]
    return [*chosen, "CPUExecutionProvider"]


def make_session(path: Path, *, gpu: bool, what: str):
    """An onnxruntime session; says in the log where it really runs when a GPU was asked for."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    session = ort.InferenceSession(str(path), sess_options=opts, providers=onnx_providers(gpu))
    if gpu:
        used = session.get_providers()[0]
        if used == "CPUExecutionProvider":
            log.warning(
                "%s: a GPU was asked for but is not usable here, it runs on the processor "
                "(see the GPU setup steps)",
                what,
            )
        else:
            log.info("%s runs on %s", what, used)
    return session


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray: ...


class ColorGridEmbedder:
    name = "colorgrid-v1"
    _SIDE = 64
    _GRID = 4
    _HUE_BINS = 12
    _NEUTRAL_BINS = 4
    _ORIENT_BINS = 6
    _PER_CELL = _HUE_BINS * 2 + _NEUTRAL_BINS + _ORIENT_BINS
    dim = _GRID * _GRID * _PER_CELL

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        out = np.zeros((len(crops), self.dim), dtype=np.float32)
        for i, crop in enumerate(crops):
            out[i] = self._one(check_crop(crop))
        return unit(out)

    def _one(self, crop: np.ndarray) -> np.ndarray:
        img = cv2.resize(crop, (self._SIDE, self._SIDE), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.hypot(gx, gy)
        ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) / 180.0  # unsigned direction, 0..1
        h = hsv[..., 0].astype(np.float32) / 180.0
        s = hsv[..., 1]
        v = hsv[..., 2]
        chromatic = s >= 48
        hue_bin = np.minimum((h * self._HUE_BINS).astype(np.int32), self._HUE_BINS - 1)
        sat_bin = (s >= 140).astype(np.int32)
        color_idx = np.where(chromatic, hue_bin * 2 + sat_bin, -1)
        neutral_idx = np.where(
            ~chromatic,
            self._HUE_BINS * 2 + np.minimum((v.astype(np.int32) * self._NEUTRAL_BINS) // 256, 3),
            -1,
        )
        bin_idx = np.where(chromatic, color_idx, neutral_idx)
        ori_idx = (
            self._HUE_BINS * 2
            + self._NEUTRAL_BINS
            + np.minimum((ang * self._ORIENT_BINS).astype(np.int32), self._ORIENT_BINS - 1)
        )
        cell = self._SIDE // self._GRID
        feats = np.zeros((self._GRID, self._GRID, self._PER_CELL), dtype=np.float32)
        for gy_i in range(self._GRID):
            for gx_i in range(self._GRID):
                ys = slice(gy_i * cell, (gy_i + 1) * cell)
                xs = slice(gx_i * cell, (gx_i + 1) * cell)
                feats[gy_i, gx_i] = np.bincount(
                    bin_idx[ys, xs].ravel(), minlength=self._PER_CELL
                ).astype(np.float32)[: self._PER_CELL]
                feats[gy_i, gx_i] /= cell * cell
                ori = np.bincount(
                    ori_idx[ys, xs].ravel(),
                    weights=mag[ys, xs].ravel(),
                    minlength=self._PER_CELL,
                ).astype(np.float32)[: self._PER_CELL]
                total = float(ori.sum())
                if total > 0:
                    feats[gy_i, gx_i] += 0.5 * ori / total
        return np.sqrt(feats.reshape(-1))  # Hellinger: stops one big colour swamping the rest


def file_sha256(path: Path, limit: int = MAX_MODEL_BYTES) -> str:
    size = path.stat().st_size
    if size > limit:
        raise EmbedError("The model file is too large.")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fit(crop: np.ndarray, size: int, pad_square: bool) -> np.ndarray:
    """The crop at size x size. Stretching squeezes a tall, narrow packet into a square, and how
    much depends on its shape in the picture; padding keeps its proportions (grey around it)."""
    if not pad_square:
        return cv2.resize(crop, (size, size))
    h, w = crop.shape[:2]
    scale = size / max(h, w)
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv2.resize(
        crop, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    )
    canvas = np.full((size, size, 3), 124, np.uint8)  # about the ImageNet mean colour
    y, x = (size - nh) // 2, (size - nw) // 2
    canvas[y : y + nh, x : x + nw] = small
    return canvas


class OnnxEmbedder:
    """An image-embedding network in ONNX form. `sha256` is required: a model file that is not
    the one you pinned is never loaded. Input is one RGB picture resized to `size` x `size`,
    scaled to 0..1 and normalised with `mean` and `std`; output is the first output flattened."""

    def __init__(
        self,
        path: str | Path,
        *,
        sha256: str,
        size: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        name: str | None = None,
        batch: int = 16,
        pad_square: bool = False,
        gpu: bool = False,
    ) -> None:
        p = Path(path)
        if file_sha256(p) != sha256.lower():
            raise EmbedError("The model file does not match its pinned SHA-256.")
        if not 16 <= size <= 1024 or not 1 <= batch <= 64:
            raise EmbedError("Unusable model size or batch.")
        self._session = make_session(p, gpu=gpu, what="the recognition model")
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise EmbedError("The embedding model must have exactly one input.")
        self._input = inputs[0].name
        self._size = size
        self._mean = np.array(mean, dtype=np.float32).reshape(1, 3, 1, 1)
        self._std = np.array(std, dtype=np.float32).reshape(1, 3, 1, 1)
        self._batch = batch
        self._pad = pad_square
        # a gallery made one way must never be read the other way, so the way is in the name
        self.name = name or f"onnx-{sha256[:12]}" + ("-pad" if pad_square else "")
        probe = self._run(np.zeros((1, 3, size, size), dtype=np.float32))
        self.dim = int(probe.shape[1])

    def _run(self, tensor: np.ndarray) -> np.ndarray:
        out = self._session.run(None, {self._input: tensor})[0]
        out = np.asarray(out, dtype=np.float32).reshape(tensor.shape[0], -1)
        if not np.isfinite(out).all():
            raise EmbedError("The model produced a non-number.")
        return out

    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), dtype=np.float32)
        parts = []
        for start in range(0, len(crops), self._batch):
            chunk = []
            for crop in crops[start : start + self._batch]:
                img = _fit(check_crop(crop), self._size, self._pad)
                chunk.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).transpose(2, 0, 1))
            tensor = (np.stack(chunk).astype(np.float32) / 255.0 - self._mean) / self._std
            parts.append(self._run(tensor))
        return unit(np.concatenate(parts))
