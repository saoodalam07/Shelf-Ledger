"""The reference pictures of every product, as embeddings.

A gallery is built once from labelled photos (`shelfledger-vision enroll`), saved as a plain
numpy file (never pickled) with a SHA-256 next to it, and loaded by the camera. Changing it means
changing what gets billed, so a gallery whose digest does not match is refused.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import UUID

import numpy as np

MAX_EXEMPLARS = 200_000
MAX_FILE_BYTES = 1024 * 1024 * 1024
_FORMAT = 1


class GalleryError(ValueError):
    pass


class Gallery:
    def __init__(self, embedder_name: str, dim: int) -> None:
        if dim < 1 or dim > 8192:
            raise GalleryError("Unusable embedding size.")
        self.embedder_name = embedder_name
        self.dim = dim
        self._emb: list[np.ndarray] = []
        self._sku: list[UUID] = []
        self._matrix: np.ndarray | None = None
        self._groups: list[tuple[UUID, np.ndarray]] = []

    # -------------------------------------------------------------------------- building
    def add(self, sku_id: UUID, embeddings: np.ndarray) -> None:
        arr = np.atleast_2d(np.asarray(embeddings, dtype=np.float32))
        if arr.ndim != 2 or arr.shape[1] != self.dim or not np.isfinite(arr).all():
            raise GalleryError("Embeddings do not fit this gallery.")
        if len(self._sku) + len(arr) > MAX_EXEMPLARS:
            raise GalleryError("The gallery is full.")
        norms = np.linalg.norm(arr, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise GalleryError("Embeddings must have length 1.")
        for row in arr:
            self._emb.append(row)
            self._sku.append(sku_id)
        self._matrix = None

    def __len__(self) -> int:
        return len(self._sku)

    def skus(self) -> list[UUID]:
        return sorted(set(self._sku), key=str)

    def exemplars(self) -> tuple[np.ndarray, list[UUID]]:
        """Every stored vector with the product it belongs to (for training a second look)."""
        matrix = np.stack(self._emb) if self._emb else np.zeros((0, self.dim), np.float32)
        return matrix, list(self._sku)

    def counts(self) -> dict[UUID, int]:
        out: dict[UUID, int] = {}
        for s in self._sku:
            out[s] = out.get(s, 0) + 1
        return out

    # -------------------------------------------------------------------------- matching
    def _prepare(self) -> None:
        if self._matrix is not None:
            return
        self._matrix = np.stack(self._emb) if self._emb else np.zeros((0, self.dim), np.float32)
        order: dict[UUID, list[int]] = {}
        for i, s in enumerate(self._sku):
            order.setdefault(s, []).append(i)
        self._groups = [(s, np.array(ix)) for s, ix in order.items()]

    def match(self, embedding: np.ndarray, top: int = 5) -> list[tuple[UUID, float]]:
        """Best similarity per product (the closest exemplar of each), highest first."""
        self._prepare()
        assert self._matrix is not None
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.shape[0] != self.dim or not np.isfinite(vec).all():
            raise GalleryError("The embedding does not fit this gallery.")
        if not self._groups:
            return []
        sims = self._matrix @ vec
        ranked = [(s, float(sims[ix].max())) for s, ix in self._groups]
        ranked.sort(key=lambda t: (-t[1], str(t[0])))
        return ranked[:top]

    # ------------------------------------------------------------------------------ files
    def save(self, path: str | Path) -> str:
        """Write the gallery and its digest file. Returns the digest (pin it in the settings)."""
        p = Path(path)
        meta = json.dumps({"format": _FORMAT, "embedder": self.embedder_name, "dim": self.dim})
        matrix = np.stack(self._emb) if self._emb else np.zeros((0, self.dim), np.float32)
        tmp = p.with_name(p.name + ".tmp")
        with tmp.open("wb") as handle:
            np.savez_compressed(
                handle,
                emb=matrix.astype(np.float32),
                sku=np.array([str(s) for s in self._sku], dtype="<U36"),
                meta=np.array(meta),
            )
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        tmp.replace(p)
        p.with_name(p.name + ".sha256").write_text(digest + "\n", encoding="ascii")
        return digest

    @classmethod
    def load(
        cls, path: str | Path, *, sha256: str | None = None, embedder_name: str | None = None
    ) -> Gallery:
        p = Path(path)
        try:
            if p.stat().st_size > MAX_FILE_BYTES:
                raise GalleryError("The gallery file is too large.")
            raw = p.read_bytes()
        except OSError:
            raise GalleryError("The gallery file cannot be read.") from None
        digest = hashlib.sha256(raw).hexdigest()
        expected = sha256
        if expected is None:
            side = p.with_name(p.name + ".sha256")
            if side.exists():
                expected = side.read_text(encoding="ascii").strip()
        if expected is None:
            raise GalleryError("No SHA-256 to check the gallery against.")
        if digest != expected.lower():
            raise GalleryError("The gallery file does not match its SHA-256.")
        try:
            import io

            with np.load(io.BytesIO(raw), allow_pickle=False) as data:
                emb = np.asarray(data["emb"], dtype=np.float32)
                skus = [UUID(str(s)) for s in data["sku"]]
                meta = json.loads(str(data["meta"]))
        except (ValueError, KeyError, OSError):
            raise GalleryError("The gallery file is damaged.") from None
        if meta.get("format") != _FORMAT:
            raise GalleryError("Unknown gallery format.")
        if embedder_name is not None and meta.get("embedder") != embedder_name:
            raise GalleryError("The gallery was built with a different embedder.")
        gallery = cls(str(meta["embedder"]), int(meta["dim"]))
        if len(skus) != len(emb) or (len(emb) and emb.shape[1] != gallery.dim):
            raise GalleryError("The gallery file is damaged.")
        if len(emb):
            gallery.add_unchecked(skus, emb)
        return gallery

    def add_unchecked(self, skus: list[UUID], emb: np.ndarray) -> None:
        if not np.isfinite(emb).all() or not np.allclose(np.linalg.norm(emb, axis=1), 1.0, 1e-3):
            raise GalleryError("The gallery file is damaged.")
        if len(skus) > MAX_EXEMPLARS:
            raise GalleryError("The gallery is full.")
        self._sku.extend(skus)
        self._emb.extend(list(emb))
        self._matrix = None
