"""The camera side talking to the real server: pictures (scripted) in, ledger and bills out.

Everything between the scene and the database is the real code: the pipeline, the signing, the
queue, the HTTP API, the ledger and the cart service. Only the camera's pictures are scripted.
"""

import json
from datetime import timedelta
from types import SimpleNamespace

import psycopg
import pytest

from shelfledger.vision.config import parse_config
from shelfledger.vision.pipeline import Pipeline
from shelfledger.vision.sender import (
    DeviceClient,
    EventSender,
    Response,
    TrackIdSource,
    TransportError,
)
from tests.vision_scene import (
    FPS,
    IDENTITY,
    OPEN_AIR,
    SLOTS_1,
    SLOTS_2,
    TROLLEY,
    config,
    item,
    person,
    route,
    scripted_recognize,
    stock,
    with_carrier,
)

WRONG_SPOT = (0.40, 0.82)  # a free spot on lane 2's rack


class Wire:
    """The camera's network: straight into the app, and it can be unplugged."""

    def __init__(self, client):
        self.client, self.down, self.sent, self.failed = client, False, [], []

    def post(self, url, headers, body, timeout):
        if self.down:
            self.failed.append(json.loads(body)["type"])
            raise TransportError
        reply = self.client.post("/v1/device/events", content=body, headers=headers)
        try:
            data = reply.json()
        except ValueError:
            data = None
        wait = reply.headers.get("Retry-After")
        self.sent.append((reply.status_code, json.loads(body)["type"]))
        return Response(reply.status_code, data if isinstance(data, dict) else None,
                        float(wait) if wait else None)  # fmt: skip


class Rig:
    """A camera: scripted detections -> pipeline -> signed queue -> the server, on the app clock."""

    def __init__(self, client, clock, camera, cfg, *, key=None, outage=None):
        self.clock, self.start, self.frame, self.outage = clock, clock.now, 0, outage
        self.unplugged_at = None
        self.wire = Wire(client)
        dc = DeviceClient(
            "https://shop.test", camera.device_id, key or camera.private_key,
            transport=self.wire, clock=clock,
        )  # fmt: skip
        self.ids = TrackIdSource(dc, pause_s=0.0, monotonic=self.mono)
        self.sender = EventSender(dc, clock=clock, monotonic=self.mono, sleep_jitter=lambda: 0.0)
        self.pipeline = Pipeline(
            cfg, ids=self.ids, recognize=scripted_recognize, calibrator=IDENTITY
        )

    def mono(self):
        return self.frame / FPS

    def run(self, seconds, make):
        for i in range(round(seconds * FPS)):
            self.clock.now = self.start + timedelta(seconds=self.frame / FPS)
            if self.outage:  # (delay, length): unplugged this long, soon after the first ID
                opened = [k for _, k in self.wire.sent].count("track_open") > 0
                if opened and self.unplugged_at is None:
                    self.unplugged_at = self.frame / FPS + self.outage[0]
                if self.unplugged_at is not None:
                    now = self.frame / FPS
                    self.wire.down = self.unplugged_at <= now < self.unplugged_at + self.outage[1]
            for e in self.pipeline.process(self.clock.now, make(i / FPS)):
                self.sender.submit(e)
            self.sender.pump()
            self.frame += 1

    def flush(self, picture, seconds=30):
        """Keep watching an unchanged picture, so the queue gets time to empty."""
        self.run(seconds, lambda t: picture)


@pytest.fixture
def world(client, clock, make_device, make_sku, make_lane, sign_in, store):
    lays, choc = make_sku("Lays Masala 30g", 30), make_sku("Dairy Milk", 120)
    lane1, lane2 = make_lane(lays, opening=10), make_lane(choc, opening=5)
    camera = make_device()
    data = config().model_dump(mode="json")
    data["device_id"] = str(camera.device_id)
    data["lanes"][0].update(lane_id=str(lane1), sku_id=str(lays.sku_id))
    data["lanes"][1].update(lane_id=str(lane2), sku_id=str(choc.sku_id))
    cfg = parse_config(json.dumps(data))
    cashier = sign_in("cashier")
    cart = client.post("/v1/carts", headers=cashier, json={"trolley_no": 7}).json()["cart_id"]
    return SimpleNamespace(
        lays=lays.sku_id, choc=choc.sku_id, lane1=lane1, lane2=lane2, camera=camera, cfg=cfg,
        cashier=cashier, cart=cart, client=client, clock=clock, sign_in=sign_in,
    )  # fmt: skip


@pytest.fixture
def rig(world, client, clock):
    return Rig(client, clock, world.camera, world.cfg)


def shelves(w, n1=3, n2=3):
    return stock(SLOTS_1, w.lays, n1) + stock(SLOTS_2, w.choc, n2)


def settle(rig, w, seconds=3.0):
    rig.run(seconds, lambda t: shelves(w))


def entries(owner_url, lane):
    with psycopg.connect(owner_url) as conn:
        rows = conn.execute(
            "SELECT e.state FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
            "WHERE s.lane_id = %s ORDER BY e.unit_no",
            (lane,),
        ).fetchall()
    return [r[0] for r in rows]


def cart_of(w):
    return w.client.get(f"/v1/carts/{w.cart}", headers=w.cashier).json()


def take_to_trolley(rig, w):
    rig.run(3.0, lambda t: shelves(w, 2) + [item(*SLOTS_1[2], w.lays)])
    leg = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    rig.run(
        5.0, lambda t: with_carrier(t, leg(t), 1.0, 3.4, w.lays) + stock(SLOTS_1, w.lays, 2)
        + stock(SLOTS_2, w.choc, 3)
    )  # fmt: skip


def walk_out(rig, w, n_left=2):
    """The person stands at the rack for a while, one packet less, then walks out the exit."""
    path = route((2.0, 5.0, (0, 0.9), (0, 0.02)))
    rig.run(
        7.0,
        lambda t: [person(0.12, path(t)[1] - 0.40)] + shelves(w, 3 if t < 1.5 else n_left),
    )


# ===================================================================== the journeys


def test_a_packet_taken_to_the_trolley_ends_up_on_the_bill_and_in_the_ledger(rig, world, owner_url):
    settle(rig, world)
    take_to_trolley(rig, world)
    rig.flush(shelves(world, 2) + [item(*TROLLEY, world.lays)])
    cart = cart_of(world)
    [line] = cart["lines"]
    assert line["sku_id"] == str(world.lays) and line["quantity"] == 1
    assert line["source"] == "camera" and line["line_class"] == "High" and line["counted"] is True
    assert cart["units"] == 1
    assert entries(owner_url, world.lane1) == ["Pending"]  # one unit left the rack, not yet billed
    assert len(rig.sender) == 0 and rig.sender.stats["refused_data"] == 0
    assert rig.sender.stats["refused_auth"] == 0
    assert [t for _, t in rig.wire.sent][:2] == ["track_open", "shelf_count"]


def test_taking_one_and_hiding_it_then_walking_out_opens_a_review_not_an_accusation(
    rig, world, owner_url
):
    settle(rig, world)
    walk_out(rig, world)
    rig.flush(shelves(world, 2))
    assert entries(owner_url, world.lane1) == ["OpenCase"]
    reviewer = world.sign_in("reviewer")
    cases = world.client.get("/v1/cases", headers=reviewer).json()
    assert len(cases) == 1
    detail = world.client.get(f"/v1/cases/{cases[0]['case_id']}", headers=reviewer)
    assert detail.status_code == 200 and "review needed" in detail.json()["reason"]
    assert not any(w in detail.text.lower() for w in ("thief", "stole", "theft by"))
    assert [t for _, t in rig.wire.sent] == ["track_open", "shelf_count", "line_crossing"]


def test_the_same_walk_with_a_put_back_opens_nothing(rig, world, owner_url):
    settle(rig, world)
    out = route((1.0, 2.0, SLOTS_1[2], OPEN_AIR), (3.0, 4.0, OPEN_AIR, SLOTS_1[2]))
    rig.run(
        8.0,
        lambda t: (
            with_carrier(t, out(t), 1.0, 4.6, world.lays)
            + stock(SLOTS_1, world.lays, 2)
            + stock(SLOTS_2, world.choc, 3)
        ),
    )
    rig.flush(shelves(world))
    assert entries(owner_url, world.lane1) == ["Returned"]
    assert world.client.get("/v1/cases", headers=world.sign_in("reviewer")).json() == []


def test_a_packet_left_on_the_wrong_rack_raises_an_alert_that_clears_when_it_is_moved(rig, world):
    staff = world.sign_in("floor_staff")
    settle(rig, world)
    rig.run(3.0, lambda t: shelves(world, 2) + [item(*SLOTS_1[2], world.lays)])  # seen at home
    leg = route((1.0, 2.0, SLOTS_1[2], WRONG_SPOT))
    rig.run(
        7.0,
        lambda t: (
            with_carrier(t, leg(t), 1.0, 2.4, world.lays)
            + stock(SLOTS_1, world.lays, 2)
            + stock(SLOTS_2, world.choc, 3)
        ),
    )
    rig.flush(shelves(world, 2) + [item(*WRONG_SPOT, world.lays)], 8)
    [alert] = world.client.get("/v1/alerts", headers=staff).json()
    assert str(world.lays) in json.dumps(alert) or "Lays" in json.dumps(alert)
    back = route((1.0, 2.0, WRONG_SPOT, SLOTS_1[2]))
    rig.run(
        6.0,
        lambda t: (
            with_carrier(t, back(t), 1.0, 2.4, world.lays)
            + stock(SLOTS_1, world.lays, 2)
            + stock(SLOTS_2, world.choc, 3)
        ),
    )
    rig.flush(shelves(world), 8)
    assert world.client.get("/v1/alerts", headers=staff).json() == []


# ===================================================================== when things go wrong


def test_a_network_outage_in_the_middle_of_a_walk_loses_nothing(client, clock, world, owner_url):
    rig = Rig(client, clock, world.camera, world.cfg, outage=(0.2, 6.0))
    settle(rig, world)
    walk_out(rig, world)
    rig.flush(shelves(world, 2))
    assert rig.unplugged_at is not None and rig.sender.stats["network_errors"] >= 1
    assert "line_crossing" in rig.wire.failed  # it really was tried while unplugged
    assert len(rig.sender) == 0
    assert entries(owner_url, world.lane1) == ["OpenCase"]
    assert [t for _, t in rig.wire.sent] == ["track_open", "shelf_count", "line_crossing"]


def test_a_camera_signing_with_the_wrong_key_changes_nothing_and_keeps_running(
    client, clock, world, owner_url
):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    rig = Rig(client, clock, world.camera, world.cfg, key=Ed25519PrivateKey.generate())
    settle(rig, world)
    walk_out(rig, world)
    rig.flush(shelves(world, 2))
    assert entries(owner_url, world.lane1) == []
    assert rig.ids.failures >= 1 and rig.sender.stats["refused_auth"] >= 1
    assert rig.pipeline.stats["frames"] > 100  # it never stopped watching
    assert world.client.get("/v1/cases", headers=world.sign_in("reviewer")).json() == []


def test_a_blind_camera_does_not_empty_the_ledger(rig, world, owner_url):
    settle(rig, world)
    rig.flush([], 20)  # the detector sees nothing at all for twenty seconds
    rig.flush(shelves(world), 5)
    assert entries(owner_url, world.lane1) == [] and entries(owner_url, world.lane2) == []
    assert rig.wire.sent == []


def test_a_camera_set_up_for_another_stores_lane_cannot_write_to_it(
    client, clock, world, make_sku, make_lane, owner_url
):
    stranger = make_lane(make_sku("Other"), opening=3, store_id="some-other-store")
    data = json.loads(world.cfg.model_dump_json())
    data["lanes"][0]["lane_id"] = str(stranger)
    rig = Rig(client, clock, world.camera, parse_config(json.dumps(data)))
    settle(rig, world)
    rig.run(5.0, lambda t: shelves(world, 2))
    rig.flush(shelves(world, 2))
    assert entries(owner_url, stranger) == []
    assert rig.sender.stats["refused_data"] >= 1 and len(rig.sender) == 0
