"""Finding people and items in a picture.

The detector is a model you supply (ONNX), trained on your own shelves and packets. ShelfLedger
does not ship one: how well a shop's items are found depends on that shop's pictures, and
`shelfledger-vision eval` measures it. The file is pinned by SHA-256 so a swapped model is never
loaded. Two common output layouts are understood:

* "yolo": output (1, 4 + C, N) or (1, N, 4 + C): centre-x, centre-y, width, height, then one
  score per class (YOLOv8 style, no separate objectness).
* "xyxy": output (1, N, 6): x1, y1, x2, y2, score, class (already de-duplicated, RT-DETR/YOLOv10).

Boxes come out normalised (0..1) so nothing downstream depends on the camera's resolution.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Protocol

import cv2
import numpy as np

from shelfledger.vision.embed import EmbedError, file_sha256
from shelfledger.vision.types import Box, Detection, Role

MAX_IMAGE_PIXELS = 40_000_000
MAX_DETECTIONS = 300


class Detector(Protocol):
    def detect(self, image: np.ndarray) -> list[Detection]: ...


def check_image(image: object) -> np.ndarray:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise EmbedError("A frame must be an 8-bit colour picture (height x width x 3).")
    h, w = image.shape[:2]
    if h < 16 or w < 16 or h * w > MAX_IMAGE_PIXELS:
        raise EmbedError("The frame has an unusable size.")
    return image


def nms(boxes: np.ndarray, scores: np.ndarray, iou_max: float) -> list[int]:
    """Keep the best box, drop the ones that overlap it too much, repeat."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = rest[iou <= iou_max]
    return keep


class OnnxDetector:
    def __init__(
        self,
        path: str | Path,
        *,
        sha256: str,
        classes: Mapping[int, Role],
        layout: Literal["yolo", "xyxy"] = "yolo",
        num_classes: int | None = None,
        size: tuple[int, int] = (640, 640),
        score_min: float = 0.25,
        nms_iou: float = 0.5,
    ) -> None:
        import onnxruntime as ort

        p = Path(path)
        if file_sha256(p) != sha256.lower():
            raise EmbedError("The model file does not match its pinned SHA-256.")
        if not classes or any(r not in ("person", "item") for r in classes.values()):
            raise EmbedError("classes must map class numbers to 'person' or 'item'.")
        if not (0.0 < score_min < 1.0 and 0.0 < nms_iou < 1.0):
            raise EmbedError("Unusable thresholds.")
        if not all(16 <= s <= 4096 for s in size):
            raise EmbedError("Unusable model input size.")
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(p), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise EmbedError("The detector must have exactly one input.")
        self._input = inputs[0].name
        self._classes = dict(classes)
        self._layout = layout
        self._num_classes = num_classes if num_classes is not None else max(classes) + 1
        self._w, self._h = size
        self._score_min, self._nms_iou = score_min, nms_iou

    # ----------------------------------------------------------------------------- the picture
    def _prepare(self, image: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = image.shape[:2]
        scale = min(self._w / w, self._h / h)
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self._h, self._w, 3), 114, dtype=np.uint8)
        pad_x, pad_y = (self._w - nw) // 2, (self._h - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        tensor = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        return tensor.astype(np.float32) / 255.0, scale, float(pad_x), float(pad_y)

    def detect(self, image: np.ndarray) -> list[Detection]:
        image = check_image(image)
        h, w = image.shape[:2]
        tensor, scale, pad_x, pad_y = self._prepare(image)
        raw = np.asarray(self._session.run(None, {self._input: tensor})[0], dtype=np.float32)
        if not np.isfinite(raw).all():
            raise EmbedError("The detector produced a non-number.")
        boxes, scores, labels = self._decode(raw)
        if len(boxes) == 0:
            return []
        # back to the original picture, then to 0..1
        boxes = boxes.copy()
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale / w
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale / h
        boxes = np.clip(boxes, 0.0, 1.0)
        keep_mask = (boxes[:, 2] - boxes[:, 0] > 1e-4) & (boxes[:, 3] - boxes[:, 1] > 1e-4)
        boxes, scores, labels = boxes[keep_mask], scores[keep_mask], labels[keep_mask]
        found: list[Detection] = []
        for role in ("person", "item"):
            sel = np.array([self._classes.get(int(c)) == role for c in labels], dtype=bool)
            if not sel.any():
                continue
            b, s = boxes[sel], scores[sel]
            for i in nms(b, s, self._nms_iou):
                found.append(Detection(Box(*(float(v) for v in b[i])), role, float(min(1.0, s[i]))))
        found.sort(key=lambda d: -d.score)
        return found[:MAX_DETECTIONS]

    # -------------------------------------------------------------------------------- decoding
    def _decode(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        empty = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))
        if raw.ndim != 3 or raw.shape[0] != 1:
            raise EmbedError("Unexpected detector output shape.")
        out = raw[0]
        if self._layout == "xyxy":
            if out.shape[1] != 6:
                raise EmbedError("Unexpected detector output shape.")
            keep = out[:, 4] >= self._score_min
            out = out[keep]
            if len(out) == 0:
                return empty
            return out[:, :4], out[:, 4], out[:, 5].astype(np.int64)
        width = 4 + self._num_classes
        if out.shape[0] == width:
            out = out.T
        elif out.shape[1] != width:
            raise EmbedError("Unexpected detector output shape.")
        cls_scores = out[:, 4:]
        labels = cls_scores.argmax(axis=1)
        scores = cls_scores.max(axis=1)
        keep = scores >= self._score_min
        if not keep.any():
            return empty
        out, labels, scores = out[keep], labels[keep], scores[keep]
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        return boxes, scores, labels.astype(np.int64)
