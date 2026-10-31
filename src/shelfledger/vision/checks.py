"""Helpers that give a second opinion on the name a packet got, without changing how it is named.

The main way (a picture's numbers matched against the gallery) stays exactly as it is. A helper
only looks at the same picture and either has no opinion, agrees, or points at another product.
When a helper points at another product, that one picture counts as "don't know": the packet is
not named from it, so it can only end up in review. A helper can never invent a name or add a
charge. If a helper cannot work (a missing library, too little data) it is simply left out.

* `TextCheck`    reads the words printed on the packet and compares them with the product names.
* `LookCheck`    a small second recogniser trained on the gallery's own pictures.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from difflib import SequenceMatcher
from typing import Protocol
from uuid import UUID

import numpy as np

log = logging.getLogger("shelfledger.vision.checks")

Reader = Callable[[np.ndarray], list[str]]


class CheckError(RuntimeError):
    pass


class Check(Protocol):
    name: str

    def opinion(self, crop: np.ndarray, vector: np.ndarray) -> UUID | None:
        """The product this helper thinks it is, or None when it cannot tell."""
        ...


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"[^a-z0-9]+", text.lower()) if w]


def product_words(names: Mapping[UUID, str], *, min_len: int = 4) -> dict[UUID, list[str]]:
    """Words worth looking for on the packet. A word that two products share tells nothing, so it
    is dropped."""
    found = {sku: [w for w in _words(name) if len(w) >= min_len] for sku, name in names.items()}
    count: dict[str, int] = {}
    for words in found.values():
        for w in set(words):
            count[w] = count.get(w, 0) + 1
    return {sku: [w for w in words if count[w] == 1] for sku, words in found.items()}


class TextCheck:
    """Reads the packet's printed words. Unreadable text is not a disagreement: it says nothing.
    Only when readable words clearly belong to exactly one product does it give an opinion."""

    name = "text"

    def __init__(
        self,
        reader: Reader,
        words: Mapping[UUID, Sequence[str]],
        *,
        ratio: float = 0.8,
        every: int = 1,
    ) -> None:
        if not 0.5 <= ratio <= 1.0 or every < 1:
            raise CheckError("Unusable text-check settings.")
        self._reader = reader
        self._words = {s: [w for w in ws if w] for s, ws in words.items() if ws}
        if not self._words:
            raise CheckError("No product has a word the text check could look for.")
        self._ratio, self._every, self._calls = ratio, every, 0

    def opinion(self, crop: np.ndarray, vector: np.ndarray) -> UUID | None:
        self._calls += 1
        if (self._calls - 1) % self._every:
            return None  # reading is slow: only every few pictures
        try:
            seen = [w for line in self._reader(crop) for w in _words(line) if len(w) >= 3]
        except Exception as err:  # noqa: BLE001 - a helper must never stop the camera
            log.warning("The text reader failed (%s); skipping this picture.", type(err).__name__)
            return None
        hits = {
            sku
            for sku, wanted in self._words.items()
            for w in seen
            for target in wanted
            if SequenceMatcher(None, w, target).ratio() >= self._ratio
        }
        return next(iter(hits)) if len(hits) == 1 else None


def _on_gpu(engine) -> bool:  # type: ignore[no-untyped-def]
    """True only when the reader's own session really holds the graphics card."""
    try:
        session = engine.text_det.infer.session
        return "CUDAExecutionProvider" in session.get_providers()
    except Exception:  # noqa: BLE001 - cannot look inside: do not claim the graphics card
        return False


def _gpu_engine(factory):  # type: ignore[no-untyped-def]
    """The text reader on the graphics card when this machine can do that, else None."""
    try:
        import onnxruntime  # type: ignore[import-not-found]

        if "CUDAExecutionProvider" not in onnxruntime.get_available_providers():
            return None
        engine = factory(det_use_cuda=True, cls_use_cuda=True, rec_use_cuda=True)
        if _on_gpu(engine):
            log.info("the text reader runs on the graphics card")
            return engine
        log.info("the text reader could not get the graphics card, it runs on the processor")
        return engine
    except Exception:  # noqa: BLE001 - any trouble means: use the processor instead
        log.info("the text reader runs on the processor")
        return None


def rapid_reader() -> Reader:
    """The text reader (RapidOCR, on this machine). Raises CheckError if it is not installed."""
    try:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore[import-not-found]
    except ImportError as err:
        raise CheckError("pip install rapidocr-onnxruntime") from err
    engine = _gpu_engine(RapidOCR) or RapidOCR()

    def read(crop: np.ndarray) -> list[str]:
        result, _ = engine(crop)
        return [str(item[1]) for item in (result or [])]

    return read


class LookCheck:
    """A second recogniser: softmax regression on the gallery's own vectors. It sees every picture
    of a product at once, where the gallery only keeps the single closest one."""

    name = "look"

    def __init__(
        self, weights: np.ndarray, bias: np.ndarray, skus: Sequence[UUID], *, min_prob: float = 0.9
    ) -> None:
        if weights.ndim != 2 or weights.shape[0] != len(skus) or bias.shape != (len(skus),):
            raise CheckError("The look-check weights do not fit.")
        if not 0.5 <= min_prob < 1.0:
            raise CheckError("Unusable look-check threshold.")
        self._w, self._b, self._skus, self._min = weights, bias, list(skus), min_prob

    @classmethod
    def train(
        cls,
        vectors: np.ndarray,
        labels: Sequence[UUID],
        *,
        min_prob: float = 0.9,
        steps: int = 300,
        rate: float = 2.0,
        l2: float = 1e-3,
    ) -> LookCheck:
        skus = sorted(set(labels), key=str)
        if len(skus) < 2 or len(vectors) < 2 * len(skus):
            raise CheckError("Too few pictures to train the look check.")
        x = np.asarray(vectors, dtype=np.float64)
        y = np.array([skus.index(s) for s in labels])
        onehot = np.eye(len(skus))[y]
        w = np.zeros((len(skus), x.shape[1]))
        b = np.zeros(len(skus))
        for _ in range(steps):
            z = x @ w.T + b
            z -= z.max(axis=1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(axis=1, keepdims=True)
            g = (p - onehot) / len(x)
            w -= rate * (g.T @ x + l2 * w)
            b -= rate * g.sum(axis=0)
        return cls(w, b, skus, min_prob=min_prob)

    def opinion(self, crop: np.ndarray, vector: np.ndarray) -> UUID | None:
        z = self._w @ np.asarray(vector, dtype=np.float64) + self._b
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        best = int(p.argmax())
        return self._skus[best] if p[best] >= self._min else None
