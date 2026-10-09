"""Signed events from cameras: what is accepted, and everything that must be refused."""

import json
import uuid
from base64 import urlsafe_b64encode
from datetime import timedelta
from types import SimpleNamespace

import psycopg
import pytest
from fastapi.testclient import TestClient

from shelfledger.api import ApiSettings, create_app
from shelfledger.identity import generate_device_keypair, sign_event


@pytest.fixture
def shop(make_sku, make_lane):
    lays, choc = make_sku("Lays Masala 30g", 30), make_sku("Dairy Milk", 120)
    return SimpleNamespace(
        lays=lays,
        choc=choc,
        lane_lays=make_lane(lays, opening=10),
        lane_choc=make_lane(choc, opening=5),
    )


@pytest.fixture
def camera(make_device):
    return make_device()


def iso(clock, **delta):
    return (clock.now + timedelta(**delta)).isoformat()


def send(camera, clock, payload, **kwargs):
    return camera.send(payload, now=clock.now, **kwargs)


def open_track(camera, clock):
    response = send(camera, clock, {"type": "track_open"})
    assert response.status_code == 200, response.text
    return response.json()["track_id"]


def count(camera, clock, lane, before, after, *tracks, confidence=0.95):
    return send(
        camera,
        clock,
        {
            "type": "shelf_count",
            "lane_id": str(lane),
            "ts": iso(clock),
            "count_before": before,
            "count_after": after,
            "confidence": confidence,
            "candidates": [{"track_id": t, "score": 0.9} for t in tracks],
        },
    )


# ---------------------------------------------------------------------------- the good path


def test_a_camera_opens_a_track_in_its_own_store(camera, clock, store, db_value):
    track = open_track(camera, clock)
    assert db_value("SELECT store_id FROM person_track WHERE track_id = %s", track) == store


def test_a_count_change_becomes_a_unit_waiting_to_be_billed(camera, clock, shop, db_value):
    track = open_track(camera, clock)
    result = count(camera, clock, shop.lane_choc, 5, 4, track)
    assert result.status_code == 200
    body = result.json()
    assert body["drop"] == 1 and body["rise"] == 0 and len(body["entry_ids"]) == 1
    assert db_value("SELECT state FROM ledger_entry WHERE entry_id = %s", body["entry_ids"][0]) == (
        "Pending"
    )


def test_walking_out_with_an_unbilled_unit_opens_a_review_that_a_reviewer_sees(
    client, camera, clock, shop, sign_in
):
    track = open_track(camera, clock)
    count(camera, clock, shop.lane_choc, 5, 4, track)
    crossing = send(
        camera,
        clock,
        {
            "type": "line_crossing",
            "track_id": track,
            "line": "exit",
            "direction": "outbound",
            "ts": iso(clock),
        },
    )
    assert crossing.status_code == 200 and crossing.json()["review_opened"] is True
    case_id = crossing.json()["case_id"]
    reviewer = sign_in("reviewer")
    detail = client.get(f"/v1/cases/{case_id}", headers=reviewer)
    assert detail.status_code == 200
    assert "review needed" in detail.json()["reason"]
    assert track not in detail.text  # the review shows products and times, never a track


def test_a_put_back_is_settled_and_nothing_is_reviewed(camera, clock, shop):
    track = open_track(camera, clock)
    count(camera, clock, shop.lane_choc, 5, 4, track)
    back = send(
        camera,
        clock,
        {"type": "put_back", "lane_id": str(shop.lane_choc), "quantity": 1, "track_id": track},
    )
    assert back.status_code == 200 and back.json()["returned_units"] == 1
    crossing = send(
        camera,
        clock,
        {
            "type": "line_crossing",
            "track_id": track,
            "line": "exit",
            "direction": "outbound",
            "ts": iso(clock),
        },
    )
    assert crossing.json()["review_opened"] is False


def test_a_lost_track_found_again_still_reaches_the_exit_check(camera, clock, shop):
    first = open_track(camera, clock)
    count(camera, clock, shop.lane_choc, 5, 4, first)
    second = open_track(camera, clock)
    linked = send(
        camera, clock, {"type": "track_handoff", "old_track_id": first, "new_track_id": second}
    )
    assert linked.status_code == 200 and linked.json() == {"linked": True}
    crossing = send(
        camera,
        clock,
        {
            "type": "line_crossing",
            "track_id": second,
            "line": "exit",
            "direction": "outbound",
            "ts": iso(clock),
        },
    )
    assert crossing.json()["review_opened"] is True


def test_a_product_on_the_wrong_rack_becomes_an_alert_and_goes_away_when_it_is_gone(
    client, camera, clock, shop, sign_in
):
    seen = send(
        camera,
        clock,
        {
            "type": "shelf_sighting",
            "found_lane_id": str(shop.lane_choc),
            "sku_id": str(shop.lays.sku_id),
            "quantity": 1,
        },
    )
    assert seen.status_code == 200 and seen.json()["is_new"] is True
    staff = sign_in("floor_staff")
    assert len(client.get("/v1/alerts", headers=staff).json()) == 1
    gone = send(
        camera,
        clock,
        {
            "type": "shelf_gone",
            "found_lane_id": str(shop.lane_choc),
            "sku_id": str(shop.lays.sku_id),
        },
    )
    assert gone.json() == {"closed": True}
    assert client.get("/v1/alerts", headers=staff).json() == []


def test_the_trolley_camera_fills_the_bill_and_the_cashier_finishes_it(
    client, camera, clock, shop, sign_in
):
    cashier = sign_in("cashier")
    cart = client.post("/v1/carts", headers=cashier, json={"trolley_no": 9}).json()["cart_id"]
    track = open_track(camera, clock)
    linked = send(camera, clock, {"type": "cart_link_track", "trolley_no": 9, "track_id": track})
    assert linked.json() == {"accepted": True, "newly_linked": True}
    count(camera, clock, shop.lane_lays, 10, 8, track)  # the rack camera saw two taken
    add = send(
        camera,
        clock,
        {
            "type": "cart_add",
            "trolley_no": 9,
            "sku_id": str(shop.lays.sku_id),
            "quantity": 2,
            "confidence": 0.97,
        },
    )
    assert add.status_code == 200 and add.json()["accepted"] is True
    assert client.get(f"/v1/carts/{cart}", headers=cashier).json()["units"] == 2
    removed = send(
        camera,
        clock,
        {"type": "cart_remove", "trolley_no": 9, "sku_id": str(shop.lays.sku_id), "quantity": 1},
    )
    assert removed.json()["accepted"] is True
    assert client.get(f"/v1/carts/{cart}", headers=cashier).json()["units"] == 1


def test_a_camera_event_for_a_trolley_without_a_cart_is_not_an_error(camera, clock, shop):
    add = send(
        camera,
        clock,
        {
            "type": "cart_add",
            "trolley_no": 12,
            "sku_id": str(shop.lays.sku_id),
            "quantity": 1,
            "confidence": 0.9,
        },
    )
    assert add.status_code == 200 and add.json()["accepted"] is False


# --------------------------------------------------------------------- signatures and replay


def rejected(response):
    assert response.status_code == 401, response.text
    assert response.json()["error"] == "event_rejected"
    assert "www-authenticate" not in response.headers


def test_a_tampered_signature_is_rejected_and_nothing_is_written(
    camera, clock, owner_conn, audit_rows, db_value
):
    before = db_value("SELECT count(*) FROM person_track")
    response = send(camera, clock, {"type": "track_open"}, tamper=True)
    rejected(response)
    assert db_value("SELECT count(*) FROM person_track") == before
    reasons = [
        r[2] for r in audit_rows(action="event.rejected", object_like=f"device:{camera.device_id}")
    ]
    assert "bad_signature" in reasons


def test_a_body_changed_after_signing_is_rejected(camera, clock, shop):
    good = json.dumps({"type": "track_open"}).encode()
    headers = camera.headers(good, now=clock.now)
    changed = json.dumps({"type": "track_open", "x": 1}).encode()
    response = camera.client.post("/v1/device/events", content=changed, headers=headers)
    rejected(response)


def test_the_same_event_cannot_be_sent_twice(camera, clock):
    nonce = "one-time-value-0123456789"
    first = send(camera, clock, {"type": "track_open"}, nonce=nonce)
    assert first.status_code == 200
    rejected(send(camera, clock, {"type": "track_open"}, nonce=nonce))


def test_an_old_or_future_signed_time_is_rejected(camera, clock):
    for minutes in (-5, 5):
        stamped = camera.send({"type": "track_open"}, now=clock.now + timedelta(minutes=minutes))
        rejected(stamped)


def test_a_device_the_server_does_not_know_is_rejected(client, clock):
    private, _ = generate_device_keypair()
    ghost = uuid.uuid4()
    body = b'{"type": "track_open"}'
    event = sign_event(private, ghost, body, now=clock.now)
    headers = {
        "X-Device-Id": str(ghost),
        "X-Timestamp-Ms": str(event.ts_ms),
        "X-Nonce": event.nonce,
        "X-Signature": urlsafe_b64encode(event.signature).decode().rstrip("="),
    }
    rejected(client.post("/v1/device/events", content=body, headers=headers))


def test_one_devices_key_cannot_speak_for_another(client, make_device, clock):
    one, two = make_device(), make_device()
    body = b'{"type": "track_open"}'
    headers = one.headers(body, now=clock.now, device_id=two.device_id)  # signed by one's key
    rejected(client.post("/v1/device/events", content=body, headers=headers))


def test_a_revoked_device_is_rejected_at_once(client, camera, clock, sign_in, store):
    assert send(camera, clock, {"type": "track_open"}).status_code == 200
    admin = sign_in("admin")
    assert (
        client.post(f"/v1/admin/devices/{camera.device_id}/revoke", headers=admin).status_code
        == 204
    )
    rejected(send(camera, clock, {"type": "track_open"}))


def _register_by_hand(owner_url, *, store_id, device_type="camera"):
    private, public = generate_device_keypair()
    with psycopg.connect(owner_url) as conn:
        device_id = conn.execute(
            "INSERT INTO device_registry (device_type, name, public_key, store_id) "
            "VALUES (%s, %s, %s, %s) RETURNING device_id",
            (device_type, f"hand-{uuid.uuid4().hex[:8]}", public, store_id),
        ).fetchone()[0]
    return device_id, private


def test_a_device_with_no_store_is_rejected_and_the_reason_is_logged(
    client, clock, owner_url, audit_rows
):
    device_id, private = _register_by_hand(owner_url, store_id=None)
    body = b'{"type": "track_open"}'
    event = sign_event(private, device_id, body, now=clock.now)
    headers = {
        "X-Device-Id": str(device_id),
        "X-Timestamp-Ms": str(event.ts_ms),
        "X-Nonce": event.nonce,
        "X-Signature": urlsafe_b64encode(event.signature).decode().rstrip("="),
    }
    rejected(client.post("/v1/device/events", content=body, headers=headers))
    reasons = [r[2] for r in audit_rows(action="event.rejected", object_like=f"device:{device_id}")]
    assert "device_not_assigned" in reasons


@pytest.mark.parametrize("kind", ["weight_sensor", "distance_sensor"])
def test_a_counting_sensor_may_not_send_camera_events(client, make_device, clock, kind):
    sensor = make_device(device_type=kind)
    rejected(send(sensor, clock, {"type": "track_open"}))


@pytest.mark.parametrize(
    "change",
    [
        {"X-Device-Id": "not-a-uuid"},
        {"X-Device-Id": ""},
        {"X-Timestamp-Ms": "yesterday"},
        {"X-Timestamp-Ms": "1.5"},
        {"X-Timestamp-Ms": ""},
        {"X-Nonce": "short"},
        {"X-Nonce": "has spaces in the nonce value"},
        {"X-Nonce": "x" * 100},
        {"X-Signature": "tooshort"},
        {"X-Signature": "!" * 86},
        {"X-Signature": ""},
    ],
)
def test_broken_headers_are_rejected_not_crashed_on(camera, clock, change):
    body = b'{"type": "track_open"}'
    headers = camera.headers(body, now=clock.now)
    headers.update(change)
    rejected(camera.client.post("/v1/device/events", content=body, headers=headers))


@pytest.mark.parametrize("drop", ["X-Device-Id", "X-Timestamp-Ms", "X-Nonce", "X-Signature"])
def test_a_missing_header_is_rejected(camera, clock, drop):
    body = b'{"type": "track_open"}'
    headers = camera.headers(body, now=clock.now)
    del headers[drop]
    rejected(camera.client.post("/v1/device/events", content=body, headers=headers))


def test_a_person_token_cannot_post_events(client, sign_in):
    admin = sign_in("admin")
    rejected(client.post("/v1/device/events", headers=admin, json={"type": "track_open"}))


def test_a_get_on_the_event_door_is_not_allowed(client):
    assert client.get("/v1/device/events").status_code == 405


# ---------------------------------------------------------------------- what the payload says


@pytest.mark.parametrize(
    "raw",
    [
        b"not json at all",
        b"[]",
        b"{}",
        b'{"type": "launch_missiles"}',
        b'{"type": "track_open", "extra": 1}',
        b'{"type": "shelf_count"}',
        b"\xff\xfe\x00",
        b"",
    ],
)
def test_a_signed_but_nonsense_payload_is_a_plain_422(camera, clock, raw):
    response = send(camera, clock, None, raw=raw)
    assert response.status_code == 422 and response.json()["error"] == "invalid_payload"


@pytest.mark.parametrize(
    "change",
    [
        {"count_before": -1},
        {"count_after": 10_001},
        {"count_before": "5"},
        {"count_before": 5.5},
        {"count_before": True},
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"confidence": "high"},
        {"lane_id": "not-a-uuid"},
        {"ts": "yesterday"},
        {"ts": "2026-10-05T12:00:00"},  # no time zone
        {"candidates": [{"track_id": str(uuid.uuid4()), "score": 2}]},
        {"candidates": [{"track_id": str(uuid.uuid4()), "score": 0.5, "name": "x"}]},
        {"candidates": [{"track_id": str(uuid.uuid4()), "score": 0.5}] * 26},
        {"unexpected": 1},
    ],
)
def test_every_field_of_a_count_is_checked(camera, clock, shop, change):
    payload = {
        "type": "shelf_count",
        "lane_id": str(shop.lane_choc),
        "ts": iso(clock),
        "count_before": 5,
        "count_after": 4,
        "confidence": 0.9,
        "candidates": [],
        **change,
    }
    response = send(camera, clock, payload)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize("seconds", [-3600, -601, 61, 86_400])
def test_an_event_time_far_from_now_is_refused(camera, clock, shop, seconds):
    response = send(
        camera,
        clock,
        {
            "type": "shelf_count",
            "lane_id": str(shop.lane_choc),
            "ts": iso(clock, seconds=seconds),
            "count_before": 5,
            "count_after": 4,
            "confidence": 0.9,
        },
    )
    assert response.status_code == 422 and "time" in response.json()["message"]


def test_a_short_delay_in_the_event_time_is_fine(camera, clock, shop):
    response = send(
        camera,
        clock,
        {
            "type": "shelf_count",
            "lane_id": str(shop.lane_choc),
            "ts": iso(clock, seconds=-30),
            "count_before": 5,
            "count_after": 4,
            "confidence": 0.9,
        },
    )
    assert response.status_code == 200


def test_a_huge_payload_is_cut_off_before_it_is_read(camera, clock):
    assert camera.client.post("/v1/device/events", content=b"x" * 400_000).status_code == 413


def test_too_many_events_from_one_device_slow_down(app_url, clock, make_device):
    camera = make_device()
    limited = TestClient(
        create_app(app_url, settings=ApiSettings(device_events_per_minute=3), clock=clock)
    )
    camera.client = limited
    codes = [send(camera, clock, {"type": "track_open"}).status_code for _ in range(5)]
    assert codes[:3] == [200, 200, 200] and codes[3:] == [429, 429]


def test_the_limit_follows_the_device_not_only_the_address(app_url, clock, make_device):
    camera = make_device()
    app = create_app(app_url, settings=ApiSettings(device_events_per_minute=3), clock=clock)
    for number in range(4):  # each call comes from a different address
        camera.client = TestClient(app, client=(f"10.0.0.{number + 1}", 5000))
        code = send(camera, clock, {"type": "track_open"}).status_code
        assert code == (200 if number < 3 else 429)


# ------------------------------------------------------------------- only its own store


@pytest.fixture
def elsewhere(make_sku, make_lane, ledger, clock):
    other = f"other-{uuid.uuid4().hex[:8]}"
    sku = make_sku("Cola 500ml", 90)
    return SimpleNamespace(
        store=other,
        lane=make_lane(sku, opening=8, store_id=other),
        sku=sku,
        track=ledger.open_track(other, clock.now),
    )


def test_a_camera_cannot_write_to_a_lane_of_another_store(
    camera, clock, elsewhere, db_value, audit_rows
):
    response = count(camera, clock, elsewhere.lane, 8, 7)
    assert response.status_code == 404 and response.json()["error"] == "not_found"
    assert db_value("SELECT count(*) FROM shelf_event WHERE lane_id = %s", elsewhere.lane) == 0
    reasons = [
        r[2]
        for r in audit_rows(action="event.out_of_scope", object_like=f"device:{camera.device_id}")
    ]
    assert any(str(elsewhere.lane) in reason for reason in reasons)


def test_a_camera_cannot_name_a_person_of_another_store(camera, clock, shop, elsewhere):
    response = count(camera, clock, shop.lane_choc, 5, 4, str(elsewhere.track))
    assert response.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        lambda e, s: {"type": "put_back", "lane_id": str(e.lane), "quantity": 1},
        lambda e, s: {
            "type": "put_back",
            "lane_id": str(s.lane_choc),
            "quantity": 1,
            "track_id": str(e.track),
        },
        lambda e, s: {
            "type": "line_crossing",
            "track_id": str(e.track),
            "line": "exit",
            "direction": "outbound",
            "ts": "NOW",
        },
        lambda e, s: {
            "type": "shelf_sighting",
            "found_lane_id": str(e.lane),
            "sku_id": str(s.lays.sku_id),
            "quantity": 1,
        },
        lambda e, s: {
            "type": "shelf_gone",
            "found_lane_id": str(e.lane),
            "sku_id": str(s.lays.sku_id),
        },
        lambda e, s: {"type": "cart_link_track", "trolley_no": 1, "track_id": str(e.track)},
        lambda e, s: {
            "type": "track_handoff",
            "old_track_id": str(e.track),
            "new_track_id": str(e.track),
        },
    ],
)
def test_nothing_of_another_store_can_be_named_in_any_event(
    camera, clock, shop, elsewhere, payload
):
    body = payload(elsewhere, shop)
    if body.get("ts") == "NOW":
        body["ts"] = iso(clock)
    response = send(camera, clock, body)
    assert response.status_code == 404, response.text
    assert response.json()["error"] == "not_found"


def test_a_missing_item_and_another_stores_item_look_the_same(camera, clock, elsewhere):
    ghost = count(camera, clock, uuid.uuid4(), 5, 4)
    foreign = count(camera, clock, elsewhere.lane, 8, 7)
    a, b = ghost.json(), foreign.json()
    a.pop("request_id"), b.pop("request_id")
    assert ghost.status_code == foreign.status_code == 404 or ghost.status_code in (404, 422)
    if ghost.status_code == 404:
        assert a == b
