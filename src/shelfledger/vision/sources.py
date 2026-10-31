"""Where the pictures come from: a camera, a network stream, or a recorded file.

A stream address can contain a password (rtsp://user:pass@host/...). It is never printed or put
in an error message; `redact_url` is used everywhere it could be shown.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np

from shelfledger.vision.detect import check_image
from shelfledger.vision.embed import EmbedError
from shelfledger.vision.types import TimedFrame

ALLOWED_SCHEMES = {"rtsp", "rtsps", "http", "https"}
MAX_FPS = 60.0


class SourceError(ValueError):
    pass


def redact_url(url: str) -> str:
    """The address with any user name and password replaced by '***'."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "<unreadable address>"
    if parts.username is None and parts.password is None:
        return url
    host = parts.hostname or ""
    if parts.port:
        host += f":{parts.port}"
    return urlunsplit((parts.scheme, f"***@{host}", parts.path, parts.query, parts.fragment))


@dataclass(frozen=True)
class SourceSpec:
    kind: str  # "camera" | "file" | "stream"
    target: str | int

    @classmethod
    def parse(cls, text: str) -> SourceSpec:
        text = text.strip()
        if text.startswith("camera:"):
            number = text.split(":", 1)[1]
            if not number.isdigit() or int(number) > 9:
                raise SourceError("camera:N needs a camera number from 0 to 9.")
            return cls("camera", int(number))
        if "://" in text:
            scheme = text.split("://", 1)[0].lower()
            if scheme not in ALLOWED_SCHEMES:
                raise SourceError("Only rtsp, rtsps, http and https streams are allowed.")
            return cls("stream", text)
        path = Path(text)
        if not path.is_file():
            raise SourceError("That video file does not exist.")
        return cls("file", str(path))

    def label(self) -> str:
        return redact_url(self.target) if isinstance(self.target, str) else f"camera:{self.target}"


class ListSource:
    """Frames already in memory (tests, and the evaluation of recorded scenes)."""

    def __init__(self, frames: Iterable[TimedFrame]) -> None:
        self._frames = list(frames)

    def __iter__(self) -> Iterator[TimedFrame]:
        return iter(self._frames)

    def close(self) -> None:
        pass


class CaptureSource:
    """A camera, a stream or a file, read with OpenCV.

    For a file the time of each frame is `start` plus its position in the video, so a recording
    can be replayed as if it had just happened. For a live camera it is the clock. `max_fps`
    thins the stream so a slow machine keeps up instead of falling behind."""

    def __init__(
        self,
        spec: SourceSpec,
        *,
        start: datetime | None = None,
        max_fps: float | None = None,
        clock=lambda: datetime.now(UTC),
    ) -> None:
        if max_fps is not None and not 0.1 <= max_fps <= MAX_FPS:
            raise SourceError("max_fps is out of range.")
        self._spec, self._max_fps, self._clock = spec, max_fps, clock
        self._start = start or clock()
        if self._start.tzinfo is None:
            raise SourceError("start needs a time zone.")
        self._cap = cv2.VideoCapture(spec.target)
        if not self._cap.isOpened():
            self._cap.release()
            raise SourceError(f"Could not open {spec.label()}.")

    def __iter__(self) -> Iterator[TimedFrame]:
        if self._spec.kind == "file":
            yield from self._iter_file()
        else:
            yield from self._iter_live()

    def _iter_file(self) -> Iterator[TimedFrame]:
        last_emit = -1e9
        index = 0
        fps = self._cap.get(cv2.CAP_PROP_FPS) or 0.0
        while True:
            ok, frame = self._cap.read()
            if not ok:
                return
            pos_ms = self._cap.get(cv2.CAP_PROP_POS_MSEC)
            offset = pos_ms / 1000.0 if pos_ms > 0 else (index / fps if fps > 0 else 0.0)
            moment = self._start + timedelta(seconds=offset)
            index += 1
            if self._max_fps and offset - last_emit < 1.0 / self._max_fps - 1e-9:
                continue
            last_emit = offset
            try:
                yield TimedFrame(moment, check_image(frame))
            except EmbedError:
                continue  # a damaged or absurd frame is skipped, never fatal

    def _iter_live(self) -> Iterator[TimedFrame]:
        """A camera or stream keeps sending pictures while the program is busy. Reading them one
        by one would fall further and further behind (the basket would be seen seconds late),
        so a helper thread reads all the time and keeps only the newest picture; this loop
        always takes the newest one that it has not seen yet."""
        latest: dict = {"frame": None, "moment": None, "n": 0, "done": False}
        cond = threading.Condition()
        stop = threading.Event()
        self._stop = stop

        def reader() -> None:
            while not stop.is_set():
                ok, frame = self._cap.read()
                with cond:
                    if not ok:
                        latest["done"] = True
                        cond.notify_all()
                        return
                    latest["frame"], latest["moment"] = frame, self._clock()
                    latest["n"] += 1
                    cond.notify_all()

        thread = threading.Thread(target=reader, name="shelfledger-reader", daemon=True)
        self._thread = thread
        thread.start()
        seen = 0
        last_emit = -1e9
        while True:
            with cond:
                while latest["n"] == seen and not latest["done"]:
                    cond.wait(0.5)
                if latest["n"] == seen:
                    return
                frame, moment, seen = latest["frame"], latest["moment"], latest["n"]
            now = time.monotonic()
            if self._max_fps and now - last_emit < 1.0 / self._max_fps - 1e-9:
                time.sleep(max(0.0, 1.0 / self._max_fps - (now - last_emit)))
                continue
            last_emit = time.monotonic()
            try:
                yield TimedFrame(moment, check_image(frame))
            except EmbedError:
                continue  # a damaged or absurd frame is skipped, never fatal

    def close(self) -> None:
        stop = getattr(self, "_stop", None)
        if stop is not None:
            stop.set()
            thread = getattr(self, "_thread", None)
            if thread is not None and thread is not threading.current_thread():
                thread.join(2.0)
        self._cap.release()


def synthetic_frame(width: int = 320, height: int = 240, shade: int = 0) -> np.ndarray:
    return np.full((height, width, 3), shade, dtype=np.uint8)
