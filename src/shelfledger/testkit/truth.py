"""The truth file: what really happened in a test video, so the camera's reports can be marked.

You watch your own video and write one row per thing that happened, in a spreadsheet (a .csv file
that Excel opens). This turns the rows into the file `shelfledger-vision eval-events` reads, using
product names instead of IDs. It does not guess: a row it cannot understand stops the whole thing
with the row number, because a row that is silently dropped would make the camera look better
than it is.
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
from uuid import UUID

from shelfledger.testkit.common import KitError, write_text_atomic
from shelfledger.testkit.products import find_product
from shelfledger.vision.config import CameraConfig
from shelfledger.vision.evalkit import EVENT_TYPES, EvalDataError, facts_from_jsonl

MAX_ROWS = 5000
MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_PROBLEMS = 20
MAX_SECONDS = 24 * 3600.0
MAX_COUNT = 1000

COLUMNS = ("time", "event", "product", "rack", "trolley", "line", "direction", "before", "after")
OPTIONAL_COLUMNS = ("note",)
# what each event needs (and nothing else): a filled cell that the event does not use means the
# row is shifted or mistyped
NEEDS: dict[str, tuple[str, ...]] = {
    "cart_add": ("product", "trolley"),
    "cart_remove": ("product", "trolley"),
    "put_back": ("rack",),
    "shelf_sighting": ("product", "rack"),
    "shelf_gone": ("product", "rack"),
    "shelf_count": ("rack", "before", "after"),
    "line_crossing": ("line", "direction"),
}
MEANING = {
    "cart_add": "a product went into a trolley",
    "cart_remove": "a product was taken out of a trolley",
    "put_back": "a product was put back on its own rack",
    "shelf_sighting": "a product was left on a rack (its own, or another one: a wrong rack)",
    "shelf_gone": "a product that was on a rack is no longer there",
    "shelf_count": "the number of items on a rack changed",
    "line_crossing": "a person crossed the billing or exit line",
}
assert set(NEEDS) == set(EVENT_TYPES) and set(MEANING) == set(EVENT_TYPES)


def parse_time(text: str) -> float:
    """Seconds from the start of the video: 83.5, 1:23, 1:23.5 or 0:01:23."""
    raw = text.strip()
    if not raw:
        raise KitError("the time is empty")
    parts = raw.split(":")
    if len(parts) > 3:
        raise KitError(f'the time "{raw}" is not seconds or minutes:seconds')
    try:
        numbers = [float(p) for p in parts]
    except ValueError:
        raise KitError(f'the time "{raw}" is not seconds or minutes:seconds') from None
    if not all(math.isfinite(n) and n >= 0 for n in numbers):
        raise KitError(f'the time "{raw}" is not seconds or minutes:seconds')
    if any(n >= 60 for n in numbers[1:]):
        raise KitError(f'the time "{raw}" has 60 or more minutes or seconds in a part')
    seconds = 0.0
    for n in numbers:
        seconds = seconds * 60 + n
    if seconds > MAX_SECONDS:
        raise KitError("the time is more than 24 hours")
    return seconds


def _whole(text: str, what: str, *, low: int, high: int) -> int:
    if not text.isascii() or not text.isdigit():
        raise KitError(f"{what} must be a whole number")
    value = int(text)
    if not low <= value <= high:
        raise KitError(f"{what} must be from {low} to {high}")
    return value


class _World:
    """The names a row may use, taken from products.json and the camera settings."""

    def __init__(self, products: dict[str, UUID], config: CameraConfig) -> None:
        self.products = products
        self.config = config
        self.trolleys = {t.trolley_no for t in config.trolleys}
        self.lines = {ln.kind for ln in config.lines}

    def sku(self, name: str) -> UUID:
        return find_product(self.products, name)[1]

    def lane(self, text: str) -> UUID:
        """The rack that holds a product: 'Surf', or 'Surf#2' when two racks hold Surf."""
        name, _, which = text.partition("#")
        sku = self.sku(name)
        lanes = [z for z in self.config.lanes if z.sku_id == sku]
        if not lanes:
            raise KitError(f'no rack in the camera settings holds "{name.strip()}"')
        if which:
            n = _whole(which.strip(), "the number after # ", low=1, high=len(lanes))
            return lanes[n - 1].lane_id
        if len(lanes) > 1:
            raise KitError(
                f'{len(lanes)} racks hold "{name.strip()}": write {name.strip()}#1 to '
                f"{name.strip()}#{len(lanes)}"
            )
        return lanes[0].lane_id


def _payload(world: _World, kind: str, cell: dict[str, str]) -> dict:
    if kind in ("cart_add", "cart_remove"):
        trolley = _whole(cell["trolley"], "trolley", low=1, high=9999)
        if trolley not in world.trolleys:
            raise KitError(f"trolley {trolley} is not in the camera settings")
        return {
            "type": kind,
            "trolley_no": trolley,
            "sku_id": str(world.sku(cell["product"])),
            "quantity": 1,
        }
    if kind == "put_back":
        return {"type": kind, "lane_id": str(world.lane(cell["rack"])), "quantity": 1}
    if kind == "shelf_sighting":
        return {
            "type": kind,
            "found_lane_id": str(world.lane(cell["rack"])),
            "sku_id": str(world.sku(cell["product"])),
            "quantity": 1,
        }
    if kind == "shelf_gone":
        return {
            "type": kind,
            "found_lane_id": str(world.lane(cell["rack"])),
            "sku_id": str(world.sku(cell["product"])),
        }
    if kind == "shelf_count":
        before = _whole(cell["before"], "before", low=0, high=MAX_COUNT)
        after = _whole(cell["after"], "after", low=0, high=MAX_COUNT)
        if before == after:
            raise KitError("before and after are the same: nothing changed")
        return {
            "type": kind,
            "lane_id": str(world.lane(cell["rack"])),
            "count_before": before,
            "count_after": after,
        }
    line, direction = cell["line"].lower(), cell["direction"].lower()
    if line not in ("billing", "exit"):
        raise KitError('line must be "billing" or "exit"')
    if line not in world.lines:
        raise KitError(f"the camera settings have no {line} line")
    if direction not in ("inbound", "outbound"):
        raise KitError('direction must be "inbound" or "outbound"')
    return {"type": kind, "line": line, "direction": direction}


def _delimiter(sample: str) -> str:
    counts = {d: sample.count(d) for d in (",", ";", "\t")}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] else ","


def build_truth(
    text: str,
    products: dict[str, UUID],
    config: CameraConfig,
    *,
    video_seconds: float | None = None,
) -> list[dict]:
    """The rows of a truth spreadsheet as {"t": seconds, "payload": {...}}, in time order.
    With `video_seconds`, a time after the end of the video is refused: that is what Excel's
    habit of turning "1:23" into a time of day looks like."""
    text = text.removeprefix("﻿")  # Excel puts an invisible mark at the start of a .csv
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        raise KitError("The truth file is too large.")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        raise KitError("The truth file has no header row.")
    reader = csv.reader(io.StringIO("\n".join(lines)), delimiter=_delimiter(lines[0]))
    header = [h.strip().lower() for h in next(reader)]
    unknown = [h for h in header if h not in COLUMNS and h not in OPTIONAL_COLUMNS]
    missing = [c for c in COLUMNS if c not in header]
    if missing or unknown or len(set(header)) != len(header):
        raise KitError(
            "The first row must name the columns: "
            + ", ".join(COLUMNS)
            + (f" (missing: {', '.join(missing)})" if missing else "")
            + (f" (not understood: {', '.join(unknown)})" if unknown else "")
        )
    world = _World(products, config)
    out: list[dict] = []
    problems: list[str] = []
    for number, row in enumerate(reader, start=2):
        if len(out) + len(problems) >= MAX_ROWS:
            raise KitError(f"At most {MAX_ROWS} rows.")
        if not any(c.strip() for c in row):
            continue
        cell = {h: (row[i].strip() if i < len(row) else "") for i, h in enumerate(header)}
        kind = cell["event"].lower().replace("-", "_").replace(" ", "_")
        try:
            if kind not in NEEDS:
                raise KitError(f'event "{cell["event"]}" is not one of: {", ".join(NEEDS)}')
            for column in COLUMNS[2:]:
                filled = bool(cell[column])
                if column in NEEDS[kind] and not filled:
                    raise KitError(f"{kind} needs {column}")
                if column not in NEEDS[kind] and filled:
                    raise KitError(f"{kind} does not use {column}: is the row shifted?")
            t = parse_time(cell["time"])
            if video_seconds and t > video_seconds + 1.0:
                raise KitError(
                    f"the time {cell['time']} is after the end of the video "
                    f"({video_seconds:.0f} seconds). Type times as seconds, e.g. 83"
                )
            out.append({"t": t, "payload": _payload(world, kind, cell)})
        except KitError as err:
            problems.append(f"row {number}: {err}")
    if problems:
        shown = problems[:MAX_PROBLEMS]
        more = (
            f"\n...and {len(problems) - MAX_PROBLEMS} more" if len(problems) > MAX_PROBLEMS else ""
        )
        raise KitError("The truth file has problems:\n- " + "\n- ".join(shown) + more)
    if not out:
        raise KitError("The truth file has no events. (An empty truth file would score nothing.)")
    out.sort(key=lambda r: r["t"])
    return out


def write_truth(rows: list[dict], path: str | Path) -> None:
    """Write the file, then read it back with the same reader eval-events uses."""
    p = Path(path)
    lines = [
        json.dumps({"t": round(r["t"], 3), "payload": r["payload"]}, sort_keys=True) for r in rows
    ]
    write_text_atomic(p, "\n".join(lines) + "\n")
    try:
        facts_from_jsonl(p)
    except EvalDataError as err:  # cannot happen unless build and reader drift apart
        p.unlink(missing_ok=True)
        raise KitError(f"The truth file written was not readable by eval-events: {err}") from None


def summarize(path: str | Path) -> dict[str, int]:
    """How many of each kind of event a truth (or predicted) file holds."""
    try:
        facts = facts_from_jsonl(Path(path))
    except OSError:
        raise KitError(f"{Path(path).name} cannot be read.") from None
    except EvalDataError as err:
        raise KitError(str(err)) from None
    counts = {t: 0 for t in EVENT_TYPES}
    for fact in facts:
        counts[fact.type] += 1
    return {k: v for k, v in counts.items() if v}


def template_csv(products: dict[str, UUID], config: CameraConfig) -> str:
    """A spreadsheet to fill in. The example rows start with # (ignored): remove the # from a
    row to use it, and change it to what happened in your video."""
    out = io.StringIO()
    out.write("# One row per thing that really happened. Rows starting with # are ignored.\n")
    out.write("# time: seconds (83.5) or minutes:seconds (1:23). Names come from products.json.\n")
    for kind in NEEDS:
        out.write(f"# {kind}: {MEANING[kind]}\n")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([*COLUMNS, "note"])
    names = list(products)
    held = [name for name, sku in products.items() if any(z.sku_id == sku for z in config.lanes)]
    kinds = [ln.kind for ln in config.lines]
    # only examples that fit THIS camera: each one is valid as soon as the # is removed
    examples: list[tuple[str, ...]] = []
    if names and config.trolleys:
        trolley = str(config.trolleys[0].trolley_no)
        examples += [
            (
                "0:12",
                "cart_add",
                names[0],
                "",
                trolley,
                "",
                "",
                "",
                "",
                "took it, put it in the trolley",
            ),
            ("0:30", "cart_remove", names[0], "", trolley, "", "", "", "", "took it out again"),
        ]
    if held:
        rack = held[0]
        examples += [
            ("0:41", "put_back", "", rack, "", "", "", "", "", "put it back on its rack"),
            ("0:50", "shelf_sighting", rack, rack, "", "", "", "", "", "left it on this rack"),
            ("1:05", "shelf_gone", rack, rack, "", "", "", "", "", "it is not on the rack now"),
            ("1:10", "shelf_count", "", rack, "", "", "", "4", "3", "one fewer on the rack"),
        ]
    if kinds:
        examples.append(("1:20", "line_crossing", "", "", "", kinds[0], "outbound", "", "", "left"))
    for row in examples:
        writer.writerow(["#" + row[0], *row[1:]])
    return out.getvalue()
