"""Is this phone video usable, and a still frame from it to draw zones on.

The frame comes from the same decoder `shelfledger-vision run` uses, so a zone drawn on it lands
in the same place when the video is replayed. (A phone held upright stores the picture sideways
and a rotation note; OpenCV applies the note, in both places.)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2

from shelfledger.testkit.common import KitError

OPEN_HINT = (
    "Could not read pictures from {name}. On an iPhone, set Settings > Camera > Formats > "
    "Most Compatible and record again, or copy the original file (not a messages or WhatsApp "
    "copy) to the computer. A video that plays on the phone can still use a format this "
    "computer cannot read."
)
MAX_SEEK_FRAMES = 40_000
FRAME_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int  # 0 when the file does not say
    seconds: float  # 0.0 when unknown
    codec: str

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 2),
            "frames": self.frames,
            "seconds": round(self.seconds, 2),
            "codec": self.codec,
        }


def _open(path: str | Path) -> cv2.VideoCapture:
    p = Path(path)
    if not p.is_file():
        raise KitError(f"The video file {p.name} was not found.")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise KitError(OPEN_HINT.format(name=p.name))
    return cap


def _fourcc(cap: cv2.VideoCapture) -> str:
    code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    text = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return text if text.isprintable() and text.strip() else "unknown"


def inspect_video(path: str | Path) -> VideoInfo:
    cap = _open(path)
    try:
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise KitError(OPEN_HINT.format(name=Path(path).name))
        height, width = frame.shape[:2]
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = fps if math.isfinite(fps) and fps > 0 else 0.0
        count = count if count > 0 else 0
        seconds = count / fps if fps and count else 0.0
        return VideoInfo(width, height, fps, count, seconds, _fourcc(cap))
    finally:
        cap.release()


def video_warnings(info: VideoInfo) -> list[str]:
    """Plain advice, strongest first. An empty list means nothing to worry about."""
    out: list[str] = []
    if info.height > info.width:
        out.append(
            "The video is upright (portrait). Hold the phone sideways (landscape) so the rack, "
            "the trolley and the door fit in the picture."
        )
    if min(info.width, info.height) < 480:
        out.append("The picture is small. Record in 1080p so small packets stay visible.")
    if info.fps == 0.0:
        out.append("The frame rate is not stored in the file. Record at 30 frames per second.")
    elif info.fps < 15.0:
        out.append(
            f"Only {info.fps:.0f} frames per second: movements are tracked by time, and a slow "
            "video misses quick hand movements. Record at 30."
        )
    if info.seconds == 0.0:
        out.append("The length is not stored in the file.")
    return out


def _encode(frame, suffix: str) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, 92] if suffix in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(suffix, frame, params)
    if not ok:
        raise KitError("Could not make the picture file.")
    return buf.tobytes()


def grab_frame(path: str | Path, at_seconds: float, out: str | Path) -> tuple[int, int]:
    """Save the picture at `at_seconds` as a .jpg or .png. Returns (width, height)."""
    out_path = Path(out)
    suffix = out_path.suffix.lower()
    if suffix not in FRAME_SUFFIXES:
        raise KitError("The picture file must end in .jpg, .jpeg or .png.")
    if not isinstance(at_seconds, int | float) or not math.isfinite(at_seconds) or at_seconds < 0:
        raise KitError("--at must be a number of seconds, 0 or more.")
    info = inspect_video(path)
    if info.seconds and at_seconds > info.seconds:
        raise KitError(f"The video is only {info.seconds:.1f} seconds long.")
    cap = _open(path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, at_seconds * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            # some files cannot jump: read forward from the start instead
            cap.release()
            cap = _open(path)
            wanted = int(at_seconds * (info.fps or 30.0))
            frame = None
            for _ in range(min(wanted, MAX_SEEK_FRAMES) + 1):
                ok, got = cap.read()
                if not ok:
                    break
                frame = got
            if frame is None:
                raise KitError("There is no picture at that time.")
    finally:
        cap.release()
    height, width = frame.shape[:2]
    try:
        out_path.write_bytes(_encode(frame, suffix))
    except OSError:
        raise KitError(f"Could not write {out_path.name}.") from None
    return width, height
