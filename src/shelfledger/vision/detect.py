"""Finding people and items in a picture.

The detector is a model you supply (ONNX), trained on your own shelves and packets. ShelfLedger
does not ship one: how well a shop's items are found depends on that shop's pictures, and
`shelfledger-vision eval` measures it. The file is pinned by SHA-256 so a swapped model is never
loaded. Two common output layouts are understood:

* "yolo": output (1, 4 + C, N) or (1, N, 4 + C): centre-x, centre-y, width, height, then one
  score per class (YOLOv8 style, no separate objectness).
* "xyxy": output (1, N, 6): x1, y1, x2, y2, score, class (already de-duplicated, RT-DETR/YOLOv10).
* "detr": RF-DETR exported with `model.export()`: two outputs, `dets` (1, N, 4) centre-x,
  centre-y, width, height already 0..1, and `labels` (1, N, C) raw class scores (sigmoid is
  applied here). The picture is squashed to the model's square size and normalised with the
  ImageNet mean and spread, exactly as RF-DETR does. `--classes` names the score *columns*; the
  training notebook prints the right ones.

A "detr" detector can also be trained on the products themselves (one class per product). Pass
`products` (score column -> product ID) and every item it finds carries the product's name, a
probability for each product, from that single picture.

Boxes come out normalised (0..1) so nothing downstream depends on the camera's resolution.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Protocol
from uuid import UUID

import cv2
import numpy as np

from shelfledger.vision.embed import EmbedError, file_sha256, make_session
from shelfledger.vision.types import Box, Detection, Role

MAX_IMAGE_PIXELS = 40_000_000
MAX_DETECTIONS = 300
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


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


def nms(
    boxes: np.ndarray, scores: np.ndarray, iou_max: float, contain_max: float = 1.0
) -> list[int]:
    """Keep the best box, drop the ones that overlap it too much, repeat. A box that lies mostly
    inside a better one (more than `contain_max` of its own area) is also dropped: a detector
    often draws a second, smaller box on part of the same packet, and that must not become a
    second item. The default 1.0 turns that rule off."""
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
        inside = inter / np.maximum(np.minimum(area_i, area_r), 1e-9)
        order = rest[(iou <= iou_max) & (inside <= contain_max)]
    return keep


class OnnxDetector:
    def __init__(
        self,
        path: str | Path,
        *,
        sha256: str,
        classes: Mapping[int, Role],
        layout: Literal["yolo", "xyxy", "detr"] = "yolo",
        num_classes: int | None = None,
        size: tuple[int, int] = (640, 640),
        score_min: float = 0.25,
        nms_iou: float = 0.5,
        item_contain_max: float = 0.8,
        products: Mapping[int, UUID] | None = None,
        name_min_score: float = 0.0,
        gpu: bool = False,
    ) -> None:
        p = Path(path)
        if file_sha256(p) != sha256.lower():
            raise EmbedError("The model file does not match its pinned SHA-256.")
        if not classes or any(r not in ("person", "item", "trolley") for r in classes.values()):
            raise EmbedError("classes must map class numbers to 'person', 'item' or 'trolley'.")
        if not (0.0 < score_min < 1.0 and 0.0 < nms_iou < 1.0 and 0.0 < item_contain_max <= 1.0):
            raise EmbedError("Unusable thresholds.")
        if not all(16 <= s <= 4096 for s in size):
            raise EmbedError("Unusable model input size.")
        self._session = make_session(p, gpu=gpu, what="the detector")
        inputs = self._session.get_inputs()
        if len(inputs) != 1:
            raise EmbedError("The detector must have exactly one input.")
        self._input = inputs[0].name
        self._output_names = [o.name for o in self._session.get_outputs()]
        self._classes = dict(classes)
        self._products = dict(products or {})
        if self._products:
            if layout not in ("detr", "xyxy"):
                raise EmbedError("Product classes need the detr or xyxy layout.")
            if any(classes.get(c) != "item" for c in self._products):
                raise EmbedError("Every product class must be an item class.")
            if len(set(self._products.values())) != len(self._products):
                raise EmbedError("Two classes name the same product.")
        self._name_min = name_min_score
        self._layout = layout
        self._num_classes = num_classes if num_classes is not None else max(classes) + 1
        self._w, self._h = size
        self._score_min, self._nms_iou = score_min, nms_iou
        self._item_contain = item_contain_max

    # ----------------------------------------------------------------------------- the picture
    def _prepare(self, image: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        if self._layout == "detr":
            squashed = cv2.resize(image, (self._w, self._h), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(squashed, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
            return rgb.transpose(2, 0, 1)[None].astype(np.float32), 1.0, 0.0, 0.0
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
        outputs = [
            np.asarray(o, dtype=np.float32) for o in self._session.run(None, {self._input: tensor})
        ]
        if not all(np.isfinite(o).all() for o in outputs):
            raise EmbedError("The detector produced a non-number.")
        probs: np.ndarray | None = None
        if self._layout == "detr":
            boxes, scores, labels, probs = self._decode_detr(outputs)
        else:
            boxes, scores, labels = self._decode(outputs[0])
        if len(boxes) == 0:
            return []
        boxes = boxes.copy()
        if self._layout != "detr":
            # back to the original picture, then to 0..1
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - pad_x) / scale / w
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - pad_y) / scale / h
        boxes = np.clip(boxes, 0.0, 1.0)
        keep_mask = (boxes[:, 2] - boxes[:, 0] > 1e-4) & (boxes[:, 3] - boxes[:, 1] > 1e-4)
        boxes, scores, labels = boxes[keep_mask], scores[keep_mask], labels[keep_mask]
        if probs is not None:
            probs = probs[keep_mask]
        found: list[Detection] = []
        for role in ("person", "item", "trolley"):
            sel = np.array([self._classes.get(int(c)) == role for c in labels], dtype=bool)
            if not sel.any():
                continue
            b, s, lab = boxes[sel], scores[sel], labels[sel]
            pr = probs[sel] if probs is not None else None
            contain = self._item_contain if role == "item" else 1.0
            for i in nms(b, s, self._nms_iou, contain):
                named = ()
                if role == "item":
                    named = self._names_of(pr[i]) if pr is not None else self._winner(lab[i], s[i])
                found.append(
                    Detection(
                        Box(*(float(v) for v in b[i])), role, float(min(1.0, s[i])), named=named
                    )
                )
        found.sort(key=lambda d: -d.score)
        return found[:MAX_DETECTIONS]

    def _winner(self, label: int, score: float) -> tuple[tuple[UUID, float], ...]:
        """For a detector that only gives the winning class: that class's product, with the
        box's own score."""
        sku = self._products.get(int(label))
        if sku is None or score < self._name_min:
            return ()  # not sure which product: say nothing, so it shows as an unknown item
        return ((sku, float(min(1.0, score))),)

    def _names_of(self, row: np.ndarray) -> tuple[tuple[UUID, float], ...]:
        """The probability of each product for one box, best first (tiny ones left out)."""
        if not self._products:
            return ()
        columns = sorted(self._classes)
        pairs = [
            (self._products[c], float(row[columns.index(c)]))
            for c in sorted(self._products)
            if row[columns.index(c)] >= 0.02
        ]
        pairs.sort(key=lambda kv: (-kv[1], str(kv[0])))
        return tuple(pairs)

    # -------------------------------------------------------------------------------- decoding
    def _decode_detr(
        self, outputs: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        empty = (
            np.zeros((0, 4), np.float32),
            np.zeros(0, np.float32),
            np.zeros(0, np.int64),
            np.zeros((0, 0), np.float32),
        )
        by_name = dict(zip(self._output_names, outputs, strict=False))
        if "dets" in by_name and "labels" in by_name:
            dets, logits = by_name["dets"], by_name["labels"]
        elif len(outputs) == 2:
            dets, logits = outputs
        else:
            raise EmbedError("An RF-DETR model has two outputs: dets and labels.")
        if (
            dets.ndim != 3
            or dets.shape[0] != 1
            or dets.shape[2] != 4
            or logits.ndim != 3
            or logits.shape[:2] != dets.shape[:2]
        ):
            raise EmbedError("Unexpected detector output shape.")
        if logits.shape[2] <= max(self._classes):
            raise EmbedError("The detector has fewer classes than --classes asks for.")
        columns = np.array(sorted(self._classes), dtype=np.int64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[0][:, columns], -60.0, 60.0)))
        best = probs.argmax(axis=1)
        scores = probs[np.arange(len(best)), best]
        labels = columns[best]
        keep = scores >= self._score_min
        if not keep.any():
            return empty
        d, scores, labels, probs = dets[0][keep], scores[keep], labels[keep], probs[keep]
        cx, cy, bw, bh = d[:, 0], d[:, 1], d[:, 2], d[:, 3]
        boxes = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
        return boxes, scores, labels.astype(np.int64), probs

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
