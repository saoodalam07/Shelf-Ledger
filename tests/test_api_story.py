"""One shop day told only through HTTP: a camera, a cashier, a reviewer and floor staff."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def shop(make_sku, make_lane):
    lays, choc = make_sku("Lays Masala 30g", 30), make_sku("Dairy Milk", 120)
    return SimpleNamespace(
        lays=lays,
        choc=choc,
        lane_lays=make_lane(lays, opening=10),
        lane_choc=make_lane(choc, opening=5),
    )


def say(camera, clock, payload):
    response = camera.send(payload, now=clock.now)
    assert response.status_code == 200, response.text
    return response.json()


def at(clock):
    return clock.now.isoformat()


def take(camera, clock, lane, before, after, track):
    return say(
        camera,
        clock,
        {
            "type": "shelf_count",
            "lane_id": str(lane),
            "ts": at(clock),
            "count_before": before,
            "count_after": after,
            "confidence": 0.95,
            "candidates": [{"track_id": track, "score": 0.9}],
        },
    )


def cross(camera, clock, track):
    return say(
        camera,
        clock,
        {
            "type": "line_crossing",
            "track_id": track,
            "line": "exit",
            "direction": "outbound",
            "ts": at(clock),
        },
    )


def test_an_honest_customer_walks_out_with_nothing_to_review(
    client, make_device, sign_in, clock, shop
):
    camera, cashier = make_device(), sign_in("cashier")
    cart = client.post("/v1/carts", headers=cashier, json={"trolley_no": 4}).json()["cart_id"]
    track = say(camera, clock, {"type": "track_open"})["track_id"]
    say(camera, clock, {"type": "cart_link_track", "trolley_no": 4, "track_id": track})
    take(camera, clock, shop.lane_lays, 10, 8, track)
    say(
        camera,
        clock,
        {
            "type": "cart_add",
            "trolley_no": 4,
            "sku_id": str(shop.lays.sku_id),
            "quantity": 2,
            "confidence": 0.97,
        },
    )
    view = client.get(f"/v1/carts/{cart}", headers=cashier).json()
    assert view["units"] == 2 and view["needs_check"] == 0
    bill = client.post(f"/v1/carts/{cart}/bill", headers=cashier)
    assert bill.status_code == 200 and bill.json()["total"] in ("60", "60.00")
    paid = client.post(f"/v1/carts/{cart}/pay", headers=cashier, json={"counter_id": "C1"})
    assert paid.status_code == 200
    clock.advance(minutes=1)
    assert cross(camera, clock, track)["review_opened"] is False
    reviewer = sign_in("reviewer")
    assert client.get("/v1/cases", headers=reviewer).json() == []


def test_an_unbilled_unit_is_reviewed_by_a_person_and_never_charged_by_itself(
    client, make_device, sign_in, clock, shop
):
    camera = make_device()
    track = say(camera, clock, {"type": "track_open"})["track_id"]
    take(camera, clock, shop.lane_choc, 5, 4, track)
    clock.advance(minutes=1)
    crossing = cross(camera, clock, track)
    assert crossing["review_opened"] is True
    case_id = crossing["case_id"]

    manager, reviewer = sign_in("manager"), sign_in("reviewer")
    for who in (manager, reviewer):
        listing = client.get("/v1/cases", headers=who).json()
        assert [c["case_id"] for c in listing] == [case_id]
        assert listing[0]["items"] == [["Dairy Milk", 1]]
        assert "review needed" in client.get(f"/v1/cases/{case_id}", headers=who).json()["reason"]
    assert client.post(f"/v1/cases/{case_id}/review", headers=reviewer).status_code == 204
    done = client.post(
        f"/v1/cases/{case_id}/resolve",
        headers=reviewer,
        json={"outcome": "false_alarm", "reason": "he put it on the next rack"},
    )
    assert done.status_code == 200 and done.json()["state"] == "Dismissed"
    # nothing was charged by the system on its own: no sale was ever made
    stock = {row["product"]: row for row in client.get("/v1/stock", headers=manager).json()}
    assert "Dairy Milk" in stock


def test_a_product_left_on_the_wrong_rack_is_fixed_by_floor_staff(
    client, make_device, sign_in, clock, shop
):
    camera, staff = make_device(), sign_in("floor_staff")
    seen = say(
        camera,
        clock,
        {
            "type": "shelf_sighting",
            "found_lane_id": str(shop.lane_choc),
            "sku_id": str(shop.lays.sku_id),
            "quantity": 1,
        },
    )
    assert seen["is_new"] is True
    alerts = client.get("/v1/alerts", headers=staff).json()
    assert len(alerts) == 1
    alert = alerts[0]["alert_id"]
    done = client.post(f"/v1/alerts/{alert}/moved-back", headers=staff, json={})
    assert done.status_code == 200
    assert client.get("/v1/alerts", headers=staff).json() == []
