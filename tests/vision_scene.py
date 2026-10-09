"""A tiny stage for the vision pipeline: people and items as boxes, no pictures.

Each frame lists who is where. Items carry a "hint" saying which product the (scripted)
recognizer should see, and how sure it is. Frames run at 10 per second by default.
"""

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

from shelfledger.vision.calibrate import Calibrator
from shelfledger.vision.config import CameraConfig
from shelfledger.vision.pipeline import Pipeline
from shelfledger.vision.types import Box, Detection

T0 = datetime(2026, 10, 9, 12, 0, 0, tzinfo=UTC)
FPS = 10

SKU_A = uuid.UUID("aaaaaaaa-0000-4000-8000-000000000001")  # belongs on lane 1
SKU_B = uuid.UUID("bbbbbbbb-0000-4000-8000-000000000002")  # belongs on lane 2
SKU_C = uuid.UUID("cccccccc-0000-4000-8000-000000000003")  # not on any lane here
LANE_1 = uuid.UUID("11111111-0000-4000-8000-000000000001")
LANE_2 = uuid.UUID("22222222-0000-4000-8000-000000000002")
DEVICE = uuid.UUID("dddddddd-0000-4000-8000-000000000001")


def config(**tuning) -> CameraConfig:
    return CameraConfig.model_validate(
        {
            "version": 1,
            "device_id": str(DEVICE),
            "lanes": [
                {
                    "lane_id": str(LANE_1),
                    "sku_id": str(SKU_A),
                    "polygon": [[0.05, 0.5], [0.30, 0.5], [0.30, 0.9], [0.05, 0.9]],
                },
                {
                    "lane_id": str(LANE_2),
                    "sku_id": str(SKU_B),
                    "polygon": [[0.35, 0.5], [0.60, 0.5], [0.60, 0.9], [0.35, 0.9]],
                },
            ],
            "trolleys": [
                {
                    "trolley_no": 7,
                    "polygon": [[0.65, 0.55], [0.95, 0.55], [0.95, 0.95], [0.65, 0.95]],
                    "handle_polygon": [[0.65, 0.30], [0.95, 0.30], [0.95, 0.50], [0.65, 0.50]],
                }
            ],
            "lines": [
                {"kind": "exit", "p": [0.0, 0.15], "q": [1.0, 0.15], "inbound_side": "right"}
            ],
            "tuning": tuning,
        },
        strict=False,
    )


class FakeIds:
    """Hands out random track ids, like the server does, and can be told to fail."""

    def __init__(self) -> None:
        self.issued: list[uuid.UUID] = []
        self.fail = False

    def open_track(self):
        if self.fail:
            return None
        new = uuid.uuid4()
        self.issued.append(new)
        return new


def ranked(sku, sim=0.95, other=SKU_C, other_sim=0.40):
    return ((sku, sim), (other, other_sim))


def scripted_recognize(dets, image):
    out = []
    for d in dets:
        out.append(d.hint if isinstance(d.hint, tuple) else ())
    return out


IDENTITY = Calibrator([0.0, 1.0], [0.0, 0.99])


def person(x, y=0.35, w=0.12, h=0.40, score=0.9, look=None):
    return Detection(Box(x, y, x + w, y + h), "person", score, hint=look)


def item(cx, cy, sku=None, sim=0.95, w=0.05, h=0.08, score=0.9, other=SKU_C):
    box = Box(cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
    hint = ranked(sku, sim, other) if sku is not None else ()
    return Detection(box, "item", score, hint=hint)


@dataclass
class Stage:
    cfg: CameraConfig = field(default_factory=config)
    calibrator: Calibrator | None = IDENTITY
    ids: FakeIds = field(default_factory=FakeIds)
    frame: int = 0
    events: list = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pipeline = Pipeline(
            self.cfg, ids=self.ids, recognize=scripted_recognize, calibrator=self.calibrator
        )

    @property
    def now(self) -> datetime:
        return T0 + timedelta(seconds=self.frame / FPS)

    def step(self, *detections):
        got = self.pipeline.process(self.now, [d for d in detections if d is not None])
        self.events.extend(got)
        self.frame += 1
        return got

    def run(self, seconds, make):
        """Run `seconds` of video. make(t) gives the detections for time t (seconds from now)."""
        start = self.frame
        n = int(round(seconds * FPS))
        for i in range(n):
            self.step(*make(i / FPS))
        assert self.frame == start + n

    def of(self, type_):
        return [e.payload for e in self.events if e.type == type_]


def lerp(a, b, f):
    return a + (b - a) * max(0.0, min(1.0, f))


def holder_box(cx, cy, **kw):
    """A person whose hand is at (cx, cy): the item sits inside the lower middle of the box."""
    return person(cx - 0.06, cy - 0.30, **kw)


def walk(t, start, end, t0, t1):
    """Position at time t on a straight walk from `start` to `end` between t0 and t1."""
    f = (t - t0) / (t1 - t0) if t1 > t0 else 1.0
    return lerp(start[0], end[0], f), lerp(start[1], end[1], f)


SLOTS_1 = [(0.10, 0.7), (0.17, 0.7), (0.24, 0.7)]  # where packets of lane 1 sit
SLOTS_2 = [(0.43, 0.7), (0.50, 0.7), (0.57, 0.7)]
TROLLEY = (0.80, 0.78)  # inside the basket
OPEN_AIR = (0.47, 0.30)  # nowhere in particular


def stock(slots, sku, n, **kw):
    """n resting packets of one product on the first n slots."""
    return [item(x, y, sku, **kw) for x, y in slots[:n]]


def route(*legs):
    """A path made of legs (t_start, t_end, (x0, y0), (x1, y1)); stands still between legs."""

    def at(t):
        pos = legs[0][2]
        for t0, t1, a, b in legs:
            if t >= t1:
                pos = b
            elif t >= t0:
                return walk(t, a, b, t0, t1)
            else:
                return pos
        return pos

    return at


def with_carrier(t, pos, carried_from, carried_until, sku, **kw):
    """The moving item plus the person whose hand holds it while carried."""
    x, y = pos
    out = [item(x, y, sku, **kw)]
    if carried_from <= t < carried_until:
        out.append(holder_box(x, y))
    return out
