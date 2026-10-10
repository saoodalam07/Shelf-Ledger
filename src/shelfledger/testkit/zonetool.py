"""Make the zone tool: one web page with your video frame inside it.

The page is a single file that works offline: double-click it. It holds the picture and the
product list, lets you draw racks, the trolley and the lines with the mouse, and saves the camera
settings (camera-config.json). Nothing is uploaded anywhere.
"""

from __future__ import annotations

import base64
import json
from importlib import resources
from pathlib import Path
from uuid import UUID, uuid4

import cv2
import numpy as np

from shelfledger.testkit.common import KitError, write_text_atomic

MARKER = "__SEED__"
MAX_FRAME_BYTES = 40 * 1024 * 1024
MAX_SIDE = 1600
MIN_SIDE = 64


def _template() -> str:
    return (resources.files("shelfledger.testkit") / "static" / "zone_tool.html").read_text(
        encoding="utf-8"
    )


def _safe_json(data: object) -> str:
    """JSON that can sit inside a <script> tag: nothing in it can close the tag."""
    text = json.dumps(data, ensure_ascii=True, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def frame_data_url(frame: str | Path) -> tuple[str, int, int]:
    """The picture as a small JPEG data address. Returns (address, width, height)."""
    p = Path(frame)
    try:
        if p.stat().st_size > MAX_FRAME_BYTES:
            raise KitError("The picture file is too large.")
        raw = p.read_bytes()
    except FileNotFoundError:
        raise KitError(f"The picture {p.name} was not found.") from None
    except OSError:
        raise KitError(f"The picture {p.name} cannot be read.") from None
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or min(image.shape[:2]) < MIN_SIDE:
        raise KitError(f"{p.name} is not a usable picture (.jpg or .png).")
    height, width = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(width, height))
    if scale < 1.0:  # the zones are saved as fractions of the picture, so a smaller copy is fine
        image = cv2.resize(
            image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise KitError("Could not prepare the picture.")
    url = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
    return url, width, height


def build_zone_tool(
    frame: str | Path,
    out: str | Path,
    products: dict[str, UUID] | None = None,
    device_id: UUID | None = None,
) -> Path:
    url, _, _ = frame_data_url(frame)
    seed = {
        "frame": url,
        "device_id": str(device_id or uuid4()),
        "products": [{"name": n, "sku_id": str(u)} for n, u in (products or {}).items()],
    }
    template = _template()
    if template.count(MARKER) != 1:  # pragma: no cover - a packaging mistake
        raise KitError("The zone tool page is damaged.")
    path = Path(out)
    write_text_atomic(path, template.replace(MARKER, _safe_json(seed)))
    return path
