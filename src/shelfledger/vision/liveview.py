"""A window for watching the camera work: names on the packets, and the cart with prices.

Used by `shelfledger-vision run --show`. It only draws what the pipeline already decided; it
never changes a decision and sends nothing anywhere. The cart on screen is built from the same
events that would be sent: a packet the camera could not name is shown as "review needed", never
as a product.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

MAX_PRICE_FILE_BYTES = 64 * 1024
MAX_PRICE = 1_000_000.0

_GREEN = (80, 200, 80)
_YELLOW = (60, 210, 230)
_ORANGE = (40, 140, 255)
_GREY = (170, 170, 170)
_WHITE = (240, 240, 240)
_PANEL = (32, 32, 36)
_FONT = cv2.FONT_HERSHEY_SIMPLEX

# One colour per product, so a packet keeps its colour from the rack to the basket (BGR).
_PRODUCT_COLOURS = {
    "sooper": (50, 50, 235),  # red
    "nimcos": (40, 210, 245),  # yellow
    "chocolatto": (30, 90, 150),  # brown
}
_PALETTE = [(235, 140, 40), (190, 70, 190), (110, 200, 60), (60, 120, 240), (200, 200, 60)]
_TRAIL_POINT_GAP = 0.004  # picture widths: a new point only after the packet moved this much
_TRAIL_MAX_POINTS = 400
_TRAIL_FORGET_FRAMES = 25  # a packet that vanished outside the basket loses its line after this
_MAX_TRAILS = 80


class PriceError(ValueError):
    pass


def load_prices(path: str | Path) -> dict[str, float]:
    """prices.json: {"Product name": 120, ...}. The name must be one of products.json."""
    p = Path(path)
    try:
        if p.stat().st_size > MAX_PRICE_FILE_BYTES:
            raise PriceError(f"{p.name} is too large.")
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise PriceError(f"{p.name} was not found.") from None
    except (OSError, ValueError):
        raise PriceError(f"{p.name} cannot be read as JSON.") from None
    if not isinstance(data, dict):
        raise PriceError(f'{p.name} must look like {{"Product name": 120}}.')
    out: dict[str, float] = {}
    for name, price in data.items():
        if isinstance(price, bool) or not isinstance(price, int | float):
            raise PriceError(f'The price of "{name}" must be a number.')
        if not 0 <= price <= MAX_PRICE:
            raise PriceError(f'The price of "{name}" is out of range.')
        out[str(name).casefold()] = float(price)
    return out


def _money(value: float) -> str:
    return f"Rs {value:,.0f}" if float(value).is_integer() else f"Rs {value:,.2f}"


class LiveView:
    def __init__(
        self,
        names: dict[str, str],
        prices: dict[str, float] | None = None,
        *,
        height: int = 540,
        panel_width: int = 440,
        window: str = "ShelfLedger live (q to stop)",
    ) -> None:
        """names: product ID -> name. prices: product ID -> price."""
        self._names = dict(names)
        self._prices = dict(prices or {})
        self._height, self._panel_w, self._window = height, panel_width, window
        self._image: np.ndarray | None = None
        self._tracks: list[dict] = []
        self._basket: list[list[float]] = []
        self.cart: dict[str, int] = {}
        self.reviews: list[str | None] = []
        self._last = ""
        self._trails: dict[int, dict] = {}
        self._numbers: dict[str, int] = {}  # product -> how many packets of it were named so far
        self._frame = 0

    # ----------------------------------------------------------------- what the camera decided

    def begin(self, image: np.ndarray) -> None:
        """A new picture is about to be processed."""
        self._image = image
        self._tracks = []
        self._people = []
        self._lines = []
        self._pending = []
        self._frame += 1
        self._prune()

    def on_trace(self, kind: str, info: dict) -> None:
        if kind == "track":
            self._tracks.append(
                {
                    "id": info.get("track"),
                    "box": info["box"],
                    "zone": info.get("zone"),
                    "guess": info.get("guess"),
                }
            )
            if info.get("track") is not None:
                self._note_track(info["track"], info)
        elif kind == "basket":
            self._basket = info["poly"]
        elif kind == "person":
            self._note_person(info)
        elif kind == "line":
            self._lines.append(info)
        elif kind == "carry_pending":
            self._pending.append(info)

    def on_event(self, event) -> None:
        body = event.payload
        kind = body.get("type")
        if kind == "cart_add":
            qty = int(body.get("quantity", 1))
            sku = body.get("sku_id")
            if sku:
                self.cart[sku] = self.cart.get(sku, 0) + qty
                self._last = f"ADDED {self._name(sku)}"
            else:
                self.reviews.append(body.get("guess_sku_id"))
                self._last = "REVIEW NEEDED (could not name it)"
        elif kind == "cart_remove":
            sku = body.get("sku_id")
            left = self.cart.get(sku, 0) - int(body.get("quantity", 1))
            if left > 0:
                self.cart[sku] = left
            else:
                self.cart.pop(sku, None)
            self._last = f"REMOVED {self._name(sku)}"

    # ------------------------------------------------------------------------------ the lines

    def _note_track(self, tid: int, info: dict) -> None:
        """Remember where this packet has been: its line starts where it was first seen (the rack
        it was taken from) and follows it to the basket."""
        b, zone = info["box"], info.get("zone")
        point = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
        trail = self._trails.get(tid)
        if trail is None:
            origin = None
            if zone and zone[0] == "lane":
                origin = f"rack {int(zone[1]) + 1}"
            elif zone and zone[0] == "trolley":
                origin = "basket"
            trail = self._trails[tid] = {
                "start": point,
                "points": [point],
                "origin": origin,
                "numbers": {},
                "guess": None,
                "zone": None,
                "box": b,
                "last_frame": self._frame,
            }
        last = trail["points"][-1]
        if abs(point[0] - last[0]) + abs(point[1] - last[1]) >= _TRAIL_POINT_GAP:
            trail["points"].append(point)
            del trail["points"][:-_TRAIL_MAX_POINTS]
        sku = info.get("guess")
        if sku and sku not in trail["numbers"]:
            self._numbers[sku] = self._numbers.get(sku, 0) + 1
            trail["numbers"][sku] = self._numbers[sku]
        trail["guess"], trail["zone"] = sku, zone
        trail["box"], trail["last_frame"] = b, self._frame

    def _ghosts(self) -> set[int]:
        """Packets that were named, went into the basket, were billed and are out of sight now
        (something covers them): the screen still shows them as being in the basket. There are
        never more of a product than the cart holds."""
        by_sku: dict[str, list[tuple[int, int]]] = {}
        for tid, t in self._trails.items():
            sku = t["guess"]
            if (
                t["last_frame"] < self._frame
                and t["zone"]
                and t["zone"][0] == "trolley"
                and sku
                and self.cart.get(sku, 0) > 0
            ):
                by_sku.setdefault(sku, []).append((t["last_frame"], tid))
        out: set[int] = set()
        for sku, rows in by_sku.items():
            rows.sort(reverse=True)  # the newest first
            out.update(tid for _frame, tid in rows[: self.cart[sku]])
        return out

    def _prune(self) -> None:
        keep = self._ghosts()
        for tid in [
            tid
            for tid, t in self._trails.items()
            if tid not in keep and self._frame - t["last_frame"] > _TRAIL_FORGET_FRAMES
        ]:
            del self._trails[tid]
        if len(self._trails) > _MAX_TRAILS:
            for tid in sorted(self._trails, key=lambda k: self._trails[k]["last_frame"])[
                : len(self._trails) - _MAX_TRAILS
            ]:
                if tid not in keep:
                    del self._trails[tid]

    def _colour(self, sku: str | None) -> tuple[int, int, int]:
        if not sku:
            return _GREY
        name = self._name(sku).casefold()
        for key, colour in _PRODUCT_COLOURS.items():
            if key in name:
                return colour
        order = sorted(self._names)
        return _PALETTE[(order.index(sku) if sku in order else 0) % len(_PALETTE)]

    def _label(self, sku: str, trail: dict | None) -> str:
        number = trail["numbers"].get(sku) if trail else None
        return f"{self._name(sku)} {number}" if number else self._name(sku)

    # ------------------------------------------------------------------------------ the picture

    def _name(self, sku: str | None) -> str:
        return self._names.get(str(sku), "?") if sku else "?"

    def total(self) -> tuple[float, int]:
        """The sum of the priced lines, and how many cart lines have no price."""
        total, unpriced = 0.0, 0
        for sku, qty in self.cart.items():
            if sku in self._prices:
                total += self._prices[sku] * qty
            else:
                unpriced += 1
        return total, unpriced

    def render_image(self) -> np.ndarray:
        h = self._height
        if self._image is None:
            left = np.zeros((h, int(h * 16 / 9), 3), np.uint8)
        else:
            ih, iw = self._image.shape[:2]
            left = cv2.resize(self._image, (max(1, round(iw * h / ih)), h))
        w = left.shape[1]
        self._draw_basket(left, w, h)
        ghosts = self._ghosts()
        for tid, trail in self._trails.items():
            self._draw_trail(left, trail, tid in ghosts, w, h)
        self._draw_people_lines(left, w, h)  # ui_guard: people under, packets on top
        for t in self._tracks:
            self._draw_track(left, t, w, h)
        panel = self._draw_panel(h)
        return np.hstack([left, panel])

    def _note_person(self, info: dict) -> None:
        store = self.__dict__.setdefault("_pstore", {})
        old = store.get(info["id"])
        box = list(info["box"])
        if old is not None:
            box = [0.6 * o + 0.4 * n for o, n in zip(old["box"], box)]
        store[info["id"]] = {
            "id": info["id"],
            "box": box,
            "carry": info.get("carry"),
            "hold": info.get("hold"),
            "frame": self._frame,
        }

    def _live_people(self) -> list:
        store = self.__dict__.setdefault("_pstore", {})
        for k in [
            k
            for k, v in store.items()
            if self._frame - v["frame"] > (60 if (v.get("carry") or v.get("hold")) else 8)
        ]:
            del store[k]
        return list(store.values())

    def _draw_people_lines(self, img: np.ndarray, w: int, h: int) -> None:
        """carry_guard: exit/billing lines, and a box on every person; a person who picked up a
        packet that then went out of sight is labelled with it until it is seen again."""
        for ln in getattr(self, "_lines", []):
            a = (int(ln["p"][0] * w), int(ln["p"][1] * h))
            b = (int(ln["q"][0] * w), int(ln["q"][1] * h))
            colour = (0, 0, 255) if ln["which"] == "exit" else (255, 160, 0)
            cv2.line(img, a, b, colour, 3, cv2.LINE_AA)
            cv2.putText(img, ln["which"].upper() + " LINE", (a[0], max(14, a[1] - 8)), _FONT, 0.55, colour, 2, cv2.LINE_AA)
        for x in getattr(self, "_pending", []):
            cx, cy = int(x["pos"][0] * w), int(x["pos"][1] * h)
            cv2.circle(img, (cx, cy), 18, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"HIDDEN: {self._name(x['sku'])}", (cx + 22, cy), _FONT, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        for p in self._live_people():
            x1, y1, x2, y2 = (int(v) for v in (p["box"][0] * w, p["box"][1] * h, p["box"][2] * w, p["box"][3] * h))
            carry = p.get("carry")
            hold = p.get("hold")
            if not (carry or hold):
                cv2.rectangle(img, (x1, y1), (x2, y2), (200, 200, 90), 1)
                continue
            colour = (0, 0, 255) if carry else (0, 165, 255)
            label = (f"CARRYING {self._name(carry)}" if carry else f"HOLDING {self._name(hold)}")
            cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
            (tw, th), _ = cv2.getTextSize(label, _FONT, 0.5, 1)
            top = min(max(0, y1 - th - 8), max(0, h - th - 10))
            cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + 8), colour, -1)
            cv2.putText(img, label, (x1 + 4, top + th + 2), _FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    def _draw_basket(self, img: np.ndarray, w: int, h: int) -> None:
        if len(self._basket) >= 3:
            pts = np.array([[x * w, y * h] for x, y in self._basket], np.int32)
            cv2.polylines(img, [pts], True, _ORANGE, 2)

    def _draw_trail(self, img: np.ndarray, trail: dict, ghost: bool, w: int, h: int) -> None:
        """The packet's line, in its product's colour, from where it was first seen to where it is
        now. A packet that is out of sight inside the basket keeps its line and a filled marker."""
        colour = self._colour(trail["guess"])
        pts = np.array([[x * w, y * h] for x, y in trail["points"]], np.int32)
        if len(pts) >= 2:
            cv2.polylines(img, [pts], False, colour, 3, cv2.LINE_AA)
        sx, sy = int(trail["start"][0] * w), int(trail["start"][1] * h)
        cv2.circle(img, (sx, sy), 7, colour, 2, cv2.LINE_AA)
        if trail["origin"]:
            cv2.putText(img, trail["origin"], (sx + 9, sy - 6), _FONT, 0.5, colour, 1, cv2.LINE_AA)
        if ghost:
            ex, ey = int(trail["points"][-1][0] * w), int(trail["points"][-1][1] * h)
            cv2.circle(img, (ex, ey), 11, colour, -1, cv2.LINE_AA)
            cv2.circle(img, (ex, ey), 11, (0, 0, 0), 1, cv2.LINE_AA)
            label = f"{self._label(trail['guess'], trail)} (in basket)"
            cv2.putText(img, label, (ex + 14, ey + 5), _FONT, 0.55, colour, 2, cv2.LINE_AA)

    def _draw_track(self, img: np.ndarray, t: dict, w: int, h: int) -> None:
        x1, y1, x2, y2 = (
            int(v) for v in (t["box"][0] * w, t["box"][1] * h, t["box"][2] * w, t["box"][3] * h)
        )
        zone = t["zone"][0] if t["zone"] else None
        if t["guess"] is None:
            colour, label = _GREY, "identifying..."
        else:
            name = self._label(t["guess"], self._trails.get(t.get("id")))
            colour = self._colour(t["guess"])
            if zone == "trolley":
                label = f"{name} (in basket)"
            elif zone == "lane":
                label = name
            else:
                label = f"{name} (in hand)"
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 2)
        (tw, th), _ = cv2.getTextSize(label, _FONT, 0.6, 2)
        top = max(0, y1 - th - 8)
        cv2.rectangle(img, (x1, top), (x1 + tw + 8, top + th + 8), colour, -1)
        cv2.putText(img, label, (x1 + 4, top + th + 2), _FONT, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

    def _draw_panel(self, h: int) -> np.ndarray:
        panel = np.full((h, self._panel_w, 3), _PANEL, np.uint8)
        y = 40
        cv2.putText(panel, "CART", (16, y), _FONT, 1.0, _WHITE, 2, cv2.LINE_AA)
        y += 14
        cv2.line(panel, (16, y), (self._panel_w - 16, y), _GREY, 1)
        y += 34
        if not self.cart and not self.reviews:
            cv2.putText(panel, "empty", (16, y), _FONT, 0.7, _GREY, 1, cv2.LINE_AA)
        for sku, qty in self.cart.items():
            name = self._name(sku)[:20]
            cv2.rectangle(panel, (16, y - 13), (30, y + 1), self._colour(sku), -1)
            cv2.putText(panel, f"{name} x{qty}", (38, y), _FONT, 0.65, _WHITE, 1, cv2.LINE_AA)
            price = self._prices.get(sku)
            text = _money(price * qty) if price is not None else "no price"
            (tw, _), _ = cv2.getTextSize(text, _FONT, 0.65, 1)
            cv2.putText(
                panel,
                text,
                (self._panel_w - 16 - tw, y),
                _FONT,
                0.65,
                _GREEN if price is not None else _ORANGE,
                1,
                cv2.LINE_AA,
            )
            y += 32
        for guess in self.reviews:
            maybe = f"maybe {self._name(guess)}" if guess else "unknown packet"
            cv2.putText(
                panel, f"REVIEW: {maybe}"[:34], (16, y), _FONT, 0.6, _ORANGE, 1, cv2.LINE_AA
            )
            y += 30
        total, unpriced = self.total()
        cv2.line(panel, (16, h - 86), (self._panel_w - 16, h - 86), _GREY, 1)
        text = f"TOTAL {_money(total)}"
        cv2.putText(panel, text, (16, h - 52), _FONT, 0.95, _WHITE, 2, cv2.LINE_AA)
        if unpriced:
            cv2.putText(
                panel,
                f"+ {unpriced} line(s) without a price",
                (16, h - 28),
                _FONT,
                0.5,
                _ORANGE,
                1,
                cv2.LINE_AA,
            )
        elif self._last:
            cv2.putText(panel, self._last[:40], (16, h - 28), _FONT, 0.5, _GREY, 1, cv2.LINE_AA)
        return panel

    # ------------------------------------------------------------------------------ the window

    def show(self) -> bool:
        """Draw it. False when the person closed the window or pressed q or Esc."""
        if self._image is None:
            return True
        cv2.imshow(self._window, self.render_image())
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            return False
        try:
            return cv2.getWindowProperty(self._window, cv2.WND_PROP_VISIBLE) >= 1
        except cv2.error:
            return False

    def hold(self, seconds: float) -> None:
        """Keep the window up for a moment after the video ends, so the last decisions (a removal
        is only sent once nothing contradicts it) can be seen on the cart."""
        end = time.monotonic() + seconds
        while time.monotonic() < end and self.show():
            pass

    def close(self) -> None:
        try:
            cv2.destroyWindow(self._window)
        except cv2.error:
            pass
