"""Gemini Embedding 2 as a product embedder (Google's servers, over the internet).

It plugs in where the ONNX embedder does: a picture of a packet in, a unit-length vector out, so
the gallery, the voting and the confidence work as before. Three things are different from a model
that runs on this machine, and the code is written around them:

* It needs the internet and a key. The key is read from the environment variable GEMINI_API_KEY,
  or from a `.env` file in the folder the command runs from. It is sent only in a request header
  and never printed, logged or put in an error message.
* A call takes a fraction of a second, so the pictures of one moment are sent at the same time.
* The internet can fail. While running (`fail_soft`) a failed call gives an all-zero vector,
  which matches nothing: the packet stays "unknown" and goes to the cashier for review, it is
  never named wrongly. After a few failures in a row it stops asking for a few seconds so the
  camera does not stall waiting. When building the gallery a failure is an error instead.

Only the small, padded picture of the packet is sent, not the whole camera frame.
"""

from __future__ import annotations

import base64
import json
import logging
import os
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from shelfledger.vision.embed import EmbedError, _fit, check_crop, unit

log = logging.getLogger(__name__)

ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent"
HOST = "generativelanguage.googleapis.com"
KEY_NAME = "GEMINI_API_KEY"
SIDE = 256  # the packet picture is sent at this size: faster and cheaper, plenty to tell packets
MIN_DIM, MAX_DIM = 128, 3072
MAX_RESPONSE_BYTES = 4_000_000
_RETRY_CODES = {429, 500, 502, 503, 504}

Post = Callable[[dict, str, float], dict]


def read_api_key(env_file: str | Path = ".env") -> str:
    """The key from the environment, else from the `.env` file. Never returns or shows a blank."""
    value = os.environ.get(KEY_NAME, "").strip()
    if not value:
        path = Path(env_file)
        try:
            lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        except OSError:
            lines = []
        for line in lines:
            name, sep, rest = line.strip().partition("=")
            if sep and name.strip() == KEY_NAME:
                value = rest.strip().strip("'\"").strip()
    if not value:
        raise EmbedError(
            f"No {KEY_NAME} found. Put it in a .env file in the folder you run the command from "
            f"({KEY_NAME}=...), or set it in the environment."
        )
    return value


_real_getaddrinfo = socket.getaddrinfo
_ipv4_first_installed = False


def _ipv4_first(host, *args, **kwargs):  # type: ignore[no-untyped-def]
    """Addresses for Google's host with the IPv4 ones first.

    On some home connections IPv6 is half broken: Python tries it first and waits for the full
    timeout on every call. IPv6 is still tried afterwards, so nothing is lost where it works.
    """
    found = _real_getaddrinfo(host, *args, **kwargs)
    if host != HOST:
        return found
    return sorted(found, key=lambda item: item[0] != socket.AF_INET)


def _prefer_ipv4_for_gemini() -> None:
    global _ipv4_first_installed  # noqa: PLW0603
    if not _ipv4_first_installed:
        socket.getaddrinfo = _ipv4_first  # type: ignore[assignment]
        _ipv4_first_installed = True


def _http_post(body: dict, key: str, timeout: float) -> dict:
    _prefer_ipv4_for_gemini()
    request = urllib.request.Request(  # noqa: S310 - the address is the fixed https one above
        ENDPOINT,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "x-goog-api-key": key},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read(MAX_RESPONSE_BYTES))


def vector_of(data: object, dim: int) -> np.ndarray:
    """The vector out of an answer. Both shapes Google uses are understood."""
    values = None
    if isinstance(data, dict):
        one = data.get("embedding")
        many = data.get("embeddings")
        if isinstance(one, dict):
            values = one.get("values")
        elif isinstance(many, list) and many and isinstance(many[0], dict):
            values = many[0].get("values")
    if not isinstance(values, list) or len(values) != dim:
        raise EmbedError("Gemini gave an answer in an unexpected shape.")
    vector = np.asarray(values, dtype=np.float32)
    if not np.isfinite(vector).all():
        raise EmbedError("Gemini gave a non-number.")
    return vector


class GeminiEmbedder:
    def __init__(
        self,
        *,
        dim: int = 768,
        api_key: str | None = None,
        fail_soft: bool = False,
        post: Post | None = None,
        timeout: float = 6.0,
        retries: int = 2,
        workers: int = 4,
        pause_s: float = 5.0,
        breaker_after: int = 3,
        rate_patience: int | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not MIN_DIM <= dim <= MAX_DIM:
            raise EmbedError(f"The size must be between {MIN_DIM} and {MAX_DIM}.")
        if not (0.5 <= timeout <= 60.0 and 0 <= retries <= 5 and 1 <= workers <= 16):
            raise EmbedError("Unusable timeout, retries or workers.")
        self.dim = dim
        # a gallery made one way must never be read the other way, so the way is in the name
        self.name = f"gemini-embedding-2-{dim}-pad"
        self._key = api_key if api_key is not None else read_api_key()
        self._post: Post = post or _http_post
        self._soft = fail_soft
        self._timeout, self._retries, self._workers = timeout, retries, workers
        self._pause_s, self._breaker_after = pause_s, breaker_after
        # "slow down" answers (429): while running, give up fast so the camera never stalls; while
        # building the gallery, be patient and slow down on our own until Google is happy
        self._rate_patience = (
            rate_patience if rate_patience is not None else (1 if fail_soft else 8)
        )
        self._sleep = sleep
        self._gap = 0.0  # seconds kept between calls: grows after a 429, shrinks on success
        self._next_start = 0.0
        self._lock = threading.Lock()
        self._in_a_row = 0
        self._open_until = 0.0
        self._last_warning = 0.0
        self.calls = 0
        self.failures = 0

    # ------------------------------------------------------------------------------- one call
    def _wait_turn(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_start)
            self._next_start = start + self._gap
        if start > now:
            self._sleep(start - now)

    def _slow_down(self, err: urllib.error.HTTPError) -> float:
        """Make the gap between calls longer; returns how long to wait before asking again."""
        with self._lock:
            self._gap = min(max(self._gap * 2, 1.0), 12.0)
            gap = self._gap
        try:
            asked = float(str(err.headers.get("Retry-After", "")).strip())
        except (AttributeError, TypeError, ValueError):
            asked = 0.0
        return min(max(asked, gap), 30.0)

    @staticmethod
    def _why(err: urllib.error.HTTPError) -> str:
        """Google's own words for a refusal (they never hold the key), shortened."""
        try:
            text = json.loads(err.read(4000))["error"]["message"]
            return " ".join(str(text).split())[:200]
        except (AttributeError, OSError, ValueError, KeyError, TypeError):
            return ""

    def _request(self, jpeg: bytes) -> np.ndarray:
        body = {
            "content": {
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64.b64encode(jpeg).decode("ascii"),
                        }
                    }
                ]
            },
            "output_dimensionality": self.dim,
        }
        reason = "unknown"
        busy = 0
        attempt = 0
        while attempt <= self._retries:
            self._wait_turn()
            try:
                with self._lock:
                    self.calls += 1
                vector = vector_of(self._post(body, self._key, self._timeout), self.dim)
                with self._lock:
                    self._gap *= 0.9 if self._gap > 0.05 else 0.0
                return vector
            except urllib.error.HTTPError as err:
                reason = f"HTTP {err.code}"
                if err.code == 429:
                    why = self._why(err)
                    reason += f": {why}" if why else ""
                    if busy >= self._rate_patience:
                        break
                    busy += 1
                    self._sleep(self._slow_down(err))
                    continue
                if err.code not in _RETRY_CODES:
                    break
            except (urllib.error.URLError, TimeoutError, OSError):
                reason = "no connection"
            except (ValueError, KeyError):
                reason = "unreadable answer"
                break
            attempt += 1
            if attempt <= self._retries:
                self._sleep(0.25 * attempt)
        raise EmbedError(f"Gemini did not answer ({reason}).")

    def _one(self, jpeg: bytes) -> np.ndarray | None:
        try:
            vector = self._request(jpeg)
        except EmbedError as err:
            self._failed(str(err))
            if not self._soft:
                raise
            return None
        with self._lock:
            self._in_a_row = 0
        return vector

    def _failed(self, why: str) -> None:
        with self._lock:
            self.failures += 1
            self._in_a_row += 1
            if self._in_a_row >= self._breaker_after:
                self._open_until = time.monotonic() + self._pause_s
                self._in_a_row = 0
            now = time.monotonic()
            if now - self._last_warning >= 10.0:
                self._last_warning = now
                log.warning("%s Packets stay unnamed (sent for review) until it answers.", why)

    # ------------------------------------------------------------------------------- many
    def embed(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.zeros((0, self.dim), dtype=np.float32)
        pictures = []
        for crop in crops:
            fitted = _fit(check_crop(crop), SIDE, True)
            ok, jpeg = cv2.imencode(".jpg", fitted, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise EmbedError("A crop could not be prepared.")
            pictures.append(jpeg.tobytes())
        out = np.zeros((len(pictures), self.dim), dtype=np.float32)
        if self._soft and time.monotonic() < self._open_until:
            return out  # asked a moment ago and it did not answer: do not stall the camera again
        if len(pictures) == 1:
            results = [self._one(pictures[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(self._workers, len(pictures))) as pool:
                results = list(pool.map(self._one, pictures))
        for i, vector in enumerate(results):
            if vector is not None:
                out[i] = vector
        return unit(out)
