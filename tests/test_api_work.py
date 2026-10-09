"""The working routes: carts, review cases, shelf alerts, stock and administration."""

import uuid
from types import SimpleNamespace

import pytest

from shelfledger.ledger import Candidate

ACCUSING = ("thief", "stole", "steal", "theft", "criminal", "guilty", "shoplift")


def no_accusation(response):
    text = response.text.lower()
    assert not [word for word in ACCUSING if word in text], response.text


@pytest.fixture
def shop(make_sku, make_lane, make_track):
    lays, choc = make_sku("Lays Masala 30g", 30), make_sku("Dairy Milk", 120)
    return SimpleNamespace(
        lays=lays,
        choc=choc,
        lane_lays=make_lane(lays, opening=10),
        lane_choc=make_lane(choc, opening=5),
        track=make_track(),
    )


def take_one(ledger, clock, shop, *, lane=None, before=5, after=4):
    clock.advance(seconds=5)
    return ledger.ingest_shelf_event(
        lane or shop.lane_choc,
        ts=clock.now,
        count_before=before,
        count_after=after,
        confidence=0.95,
        source="simulator",
        candidates=[Candidate(shop.track, 0.9)],
    )


# --------------------------------------------------------------------------------- carts


def test_a_cashier_runs_a_whole_bill_by_scanning(client, sign_in, shop):
    cashier = sign_in("cashier")
    opened = client.post("/v1/carts", headers=cashier, json={"trolley_no": 7})
    assert opened.status_code == 201
    cart = opened.json()["cart_id"]
    assert [c["trolley_no"] for c in client.get("/v1/carts", headers=cashier).json()] == [7]
    scanned = client.post(
        f"/v1/carts/{cart}/scan",
        headers=cashier,
        json={"barcode": shop.lays.barcode, "quantity": 2},
    )
    assert scanned.status_code == 201 and "line_id" in scanned.json()
    view = client.get(f"/v1/carts/{cart}", headers=cashier).json()
    assert view["state"] == "Open" and view["units"] == 2
    assert view["total"] == "60.00" or view["total"] == "60"  # money travels as text
    bill = client.post(f"/v1/carts/{cart}/bill", headers=cashier)
    assert bill.status_code == 200 and bill.json()["total"] in ("60", "60.00")
    paid = client.post(f"/v1/carts/{cart}/pay", headers=cashier, json={"counter_id": "C1"})
    assert paid.status_code == 200 and paid.json()["total"] in ("60", "60.00")
    assert client.post(f"/v1/carts/{cart}/close", headers=cashier, json={}).status_code == 204
    assert client.get("/v1/carts", headers=cashier).json() == []


def test_a_trolley_number_can_only_have_one_open_cart(client, sign_in):
    cashier = sign_in("cashier")
    assert client.post("/v1/carts", headers=cashier, json={"trolley_no": 3}).status_code == 201
    again = client.post("/v1/carts", headers=cashier, json={"trolley_no": 3})
    assert again.status_code == 409 and again.json()["error"] == "conflict"


@pytest.mark.parametrize("number", [0, -1, 10_000, "3", 3.5, True, None])
def test_a_trolley_number_must_be_a_whole_number_in_range(client, sign_in, number):
    cashier = sign_in("cashier")
    response = client.post("/v1/carts", headers=cashier, json={"trolley_no": number})
    assert response.status_code == 422


def test_scanning_an_unknown_product_is_not_found(client, sign_in):
    cashier = sign_in("cashier")
    cart = client.post("/v1/carts", headers=cashier, json={"trolley_no": 1}).json()["cart_id"]
    response = client.post(f"/v1/carts/{cart}/scan", headers=cashier, json={"barcode": "000"})
    assert response.status_code == 404 and response.json()["error"] == "not_found"


@pytest.mark.parametrize("quantity", [0, -2, 1001, "2", 1.5, False])
def test_a_scan_quantity_must_be_a_sensible_whole_number(client, sign_in, shop, quantity):
    cashier = sign_in("cashier")
    cart = client.post("/v1/carts", headers=cashier, json={"trolley_no": 1}).json()["cart_id"]
    response = client.post(
        f"/v1/carts/{cart}/scan",
        headers=cashier,
        json={"barcode": shop.lays.barcode, "quantity": quantity},
    )
    assert response.status_code == 422


def test_closing_an_unpaid_cart_needs_a_reason(client, sign_in):
    cashier = sign_in("cashier")
    cart = client.post("/v1/carts", headers=cashier, json={"trolley_no": 2}).json()["cart_id"]
    assert client.post(f"/v1/carts/{cart}/close", headers=cashier, json={}).status_code == 422
    done = client.post(
        f"/v1/carts/{cart}/close", headers=cashier, json={"reason": "customer left the trolley"}
    )
    assert done.status_code == 204


def test_a_bill_cannot_be_made_for_an_empty_cart(client, sign_in):
    cashier = sign_in("cashier")
    cart = client.post("/v1/carts", headers=cashier, json={"trolley_no": 5}).json()["cart_id"]
    response = client.post(f"/v1/carts/{cart}/bill", headers=cashier)
    assert response.status_code == 409 and response.json()["error"] == "empty_cart"


def test_another_stores_cashier_cannot_touch_my_cart(client, sign_in):
    mine = sign_in("cashier")
    cart = client.post("/v1/carts", headers=mine, json={"trolley_no": 4}).json()["cart_id"]
    theirs = sign_in("cashier", store_id=f"other-{uuid.uuid4().hex[:8]}")
    for method, path, body in (
        ("GET", f"/v1/carts/{cart}", None),
        ("POST", f"/v1/carts/{cart}/scan", {"barcode": "123"}),
        ("POST", f"/v1/carts/{cart}/pay", {"counter_id": "C1"}),
    ):
        response = client.request(method, path, headers=theirs, json=body)
        assert response.status_code == 403, path
    assert client.get("/v1/carts", headers=theirs).json() == []


def test_a_cart_that_does_not_exist_is_not_found(client, sign_in):
    cashier = sign_in("cashier")
    response = client.get(f"/v1/carts/{uuid.uuid4()}", headers=cashier)
    assert response.status_code == 404


def test_a_bad_id_in_the_address_is_refused(client, sign_in):
    cashier = sign_in("cashier")
    assert client.get("/v1/carts/not-a-uuid", headers=cashier).status_code == 422
    assert client.get("/v1/carts/" + "1" * 500, headers=cashier).status_code == 422


def test_unknown_fields_are_refused_not_ignored(client, sign_in):
    cashier = sign_in("cashier")
    response = client.post("/v1/carts", headers=cashier, json={"trolley_no": 1, "store_id": "x"})
    assert response.status_code == 422


# --------------------------------------------------------------------------------- cases


@pytest.fixture
def open_case(ledger, clock, shop):
    take_one(ledger, clock, shop)
    review = ledger.record_line_crossing(shop.track, "exit", "outbound", clock.now).escalation
    assert review is not None
    return review.case_id


def test_a_reviewer_works_a_case_from_start_to_finish(client, sign_in, open_case):
    reviewer = sign_in("reviewer")
    cases = client.get("/v1/cases", headers=reviewer)
    assert cases.status_code == 200
    assert [c["case_id"] for c in cases.json()] == [str(open_case)]
    assert cases.json()[0]["items"] == [["Dairy Milk", 1]]
    detail = client.get(f"/v1/cases/{open_case}", headers=reviewer)
    assert detail.status_code == 200 and "review needed" in detail.json()["reason"]
    assert client.post(f"/v1/cases/{open_case}/review", headers=reviewer).status_code == 204
    done = client.post(
        f"/v1/cases/{open_case}/resolve",
        headers=reviewer,
        json={"outcome": "false_alarm", "reason": "the chocolate was on the next rack"},
    )
    assert done.status_code == 200
    assert done.json()["state"] == "Dismissed" and done.json()["units_returned"] == 1
    assert client.get("/v1/cases", headers=reviewer, params={"state": "Open"}).json() == []


def test_no_answer_about_a_case_accuses_anyone(client, sign_in, open_case):
    reviewer = sign_in("reviewer")
    no_accusation(client.get("/v1/cases", headers=reviewer))
    no_accusation(client.get(f"/v1/cases/{open_case}", headers=reviewer))
    client.post(f"/v1/cases/{open_case}/review", headers=reviewer)
    no_accusation(
        client.post(
            f"/v1/cases/{open_case}/resolve",
            headers=reviewer,
            json={"outcome": "loss_confirmed", "reason": "not found after a check"},
        )
    )


def test_a_case_cannot_be_decided_before_someone_looks_at_it(client, sign_in, open_case):
    reviewer = sign_in("reviewer")
    response = client.post(
        f"/v1/cases/{open_case}/resolve",
        headers=reviewer,
        json={"outcome": "false_alarm", "reason": "never looked"},
    )
    assert response.status_code == 409 and response.json()["error"] == "conflict"


def test_paying_after_a_check_needs_the_bill(client, sign_in, open_case):
    reviewer = sign_in("reviewer")
    client.post(f"/v1/cases/{open_case}/review", headers=reviewer)
    response = client.post(
        f"/v1/cases/{open_case}/resolve",
        headers=reviewer,
        json={"outcome": "paid_after_check", "reason": "paid at the desk"},
    )
    assert response.status_code in (409, 422)
    assert response.json()["error"] in ("conflict", "invalid_input", "bill_does_not_cover")


@pytest.mark.parametrize(
    "body",
    [
        {"outcome": "stolen", "reason": "x"},
        {"outcome": "false_alarm"},
        {"outcome": "false_alarm", "reason": ""},
        {"outcome": "false_alarm", "reason": "x" * 501},
        {"outcome": "false_alarm", "reason": "ok", "bill_id": "nope"},
        {"outcome": "false_alarm", "reason": "ok", "reviewer": "me"},
        {"outcome": 1, "reason": "ok"},
    ],
)
def test_a_decision_is_checked_before_anything_happens(client, sign_in, open_case, body):
    reviewer = sign_in("reviewer")
    client.post(f"/v1/cases/{open_case}/review", headers=reviewer)
    assert (
        client.post(f"/v1/cases/{open_case}/resolve", headers=reviewer, json=body).status_code
        == 422
    )
    assert (
        client.get(f"/v1/cases/{open_case}", headers=reviewer).json()["summary"]["state"]
        == "InReview"
    )


def test_a_case_filter_must_name_real_states(client, sign_in):
    reviewer = sign_in("reviewer")
    assert client.get("/v1/cases", headers=reviewer, params={"state": "Stolen"}).status_code == 422
    assert (
        client.get(
            "/v1/cases", headers=reviewer, params=[("state", "Open"), ("state", "InReview")]
        ).status_code
        == 200
    )


def test_a_reviewer_of_another_store_cannot_open_the_case(client, sign_in, open_case):
    other = sign_in("reviewer", store_id=f"other-{uuid.uuid4().hex[:8]}")
    assert client.get(f"/v1/cases/{open_case}", headers=other).status_code == 403
    assert client.post(f"/v1/cases/{open_case}/review", headers=other).status_code == 403


# --------------------------------------------------------------------------------- alerts


@pytest.fixture
def wrong_rack(api, shop):
    """One Lays found on the chocolate rack."""
    result = api.state.services.alerts.report_sighting(shop.lane_choc, shop.lays.sku_id, 1)
    return result.alert_id


def test_staff_move_a_product_back_and_the_alert_is_done(client, sign_in, wrong_rack):
    staff = sign_in("floor_staff")
    listed = client.get("/v1/alerts", headers=staff).json()
    assert [a["alert_id"] for a in listed] == [str(wrong_rack)]
    assert listed[0]["product"] == "Lays Masala 30g"
    done = client.post(f"/v1/alerts/{wrong_rack}/moved-back", headers=staff, json={})
    assert done.status_code == 200 and done.json()["state"] == "Fixed"
    assert client.get("/v1/alerts", headers=staff).json() == []
    finished = client.get("/v1/alerts", headers=staff, params={"state": "Fixed"}).json()
    assert [a["alert_id"] for a in finished] == [str(wrong_rack)]


def test_an_alert_tells_staff_what_to_move_and_where(client, sign_in, wrong_rack):
    staff = sign_in("floor_staff")
    alert = client.get(f"/v1/alerts/{wrong_rack}", headers=staff).json()
    assert alert["quantity"] == 1 and alert["state"] == "Open"
    assert alert["found_rack"] and alert["home_racks"]
    no_accusation(client.get("/v1/alerts", headers=staff))


def test_staff_who_cannot_find_it_hand_it_to_the_manager(client, sign_in, wrong_rack):
    staff, manager = sign_in("floor_staff"), sign_in("manager")
    gone = client.post(
        f"/v1/alerts/{wrong_rack}/cannot-find", headers=staff, json={"note": "looked on both racks"}
    )
    assert gone.status_code == 200 and gone.json()["state"] == "Escalated"
    again = client.post(
        f"/v1/alerts/{wrong_rack}/cannot-find", headers=staff, json={"note": "still not here"}
    )
    assert again.status_code == 409
    closed = client.post(
        f"/v1/alerts/{wrong_rack}/close", headers=manager, json={"reason": "checked the video"}
    )
    assert closed.status_code == 200 and closed.json()["state"] == "Closed"
    assert closed.json()["note"] == "checked the video"


def test_a_finished_alert_cannot_be_finished_again(client, sign_in, wrong_rack):
    staff = sign_in("floor_staff")
    client.post(f"/v1/alerts/{wrong_rack}/moved-back", headers=staff, json={})
    again = client.post(f"/v1/alerts/{wrong_rack}/moved-back", headers=staff, json={})
    assert again.status_code == 409 and again.json()["error"] == "conflict"


@pytest.mark.parametrize("quantity", [0, -1, "1", 1.5, 1001, True])
def test_the_number_moved_must_be_a_sensible_whole_number(client, sign_in, wrong_rack, quantity):
    staff = sign_in("floor_staff")
    response = client.post(
        f"/v1/alerts/{wrong_rack}/moved-back", headers=staff, json={"quantity": quantity}
    )
    assert response.status_code == 422


def test_moving_more_than_was_found_is_refused(client, sign_in, wrong_rack):
    staff = sign_in("floor_staff")
    response = client.post(
        f"/v1/alerts/{wrong_rack}/moved-back", headers=staff, json={"quantity": 50}
    )
    assert response.status_code in (409, 422)
    assert client.get(f"/v1/alerts/{wrong_rack}", headers=staff).json()["state"] == "Open"


@pytest.mark.parametrize("note", ["", " ", "x" * 501, None, 5])
def test_a_note_is_required_and_bounded(client, sign_in, wrong_rack, note):
    staff = sign_in("floor_staff")
    response = client.post(
        f"/v1/alerts/{wrong_rack}/cannot-find", headers=staff, json={"note": note}
    )
    assert response.status_code in (422, 409) and response.status_code != 200
    assert client.get(f"/v1/alerts/{wrong_rack}", headers=staff).json()["state"] == "Open"


def test_staff_of_another_store_cannot_see_or_move_it(client, sign_in, wrong_rack):
    other = sign_in("floor_staff", store_id=f"other-{uuid.uuid4().hex[:8]}")
    assert client.get("/v1/alerts", headers=other).json() == []
    assert client.get(f"/v1/alerts/{wrong_rack}", headers=other).status_code == 403
    assert (
        client.post(f"/v1/alerts/{wrong_rack}/moved-back", headers=other, json={}).status_code
        == 403
    )


# ---------------------------------------------------------------------------------- stock


def test_stock_moves_from_supplier_to_godown_to_rack(client, sign_in, shop):
    manager, staff = sign_in("manager"), sign_in("floor_staff")
    received = client.post(
        "/v1/stock/receive",
        headers=manager,
        json={"sku_id": str(shop.lays.sku_id), "quantity": 20, "note": "delivery 41"},
    )
    assert received.status_code == 201 and "movement_id" in received.json()
    moved = client.post(f"/v1/lanes/{shop.lane_lays}/restock", headers=staff, json={"quantity": 8})
    assert moved.status_code == 201
    rows = {r["product"]: r["levels"] for r in client.get("/v1/stock", headers=manager).json()}
    assert rows["Lays Masala 30g"]["godown"] == 12
    assert rows["Lays Masala 30g"]["shelf_expected"] == 18  # 10 opening + 8 restocked
    back = client.post(f"/v1/lanes/{shop.lane_lays}/pull-back", headers=staff, json={"quantity": 3})
    assert back.status_code == 201
    rows = {r["product"]: r["levels"] for r in client.get("/v1/stock", headers=manager).json()}
    assert rows["Lays Masala 30g"]["godown"] == 15


def test_a_manager_writes_off_damaged_units_with_a_reason(client, sign_in, shop):
    manager = sign_in("manager")
    client.post(
        "/v1/stock/receive", headers=manager, json={"sku_id": str(shop.choc.sku_id), "quantity": 6}
    )
    off = client.post(
        "/v1/stock/write-off",
        headers=manager,
        json={"sku_id": str(shop.choc.sku_id), "quantity": 2, "note": "melted in the godown"},
    )
    assert off.status_code == 201
    rows = {r["product"]: r["levels"] for r in client.get("/v1/stock", headers=manager).json()}
    assert rows["Dairy Milk"]["godown"] == 4
    no_reason = client.post(
        "/v1/stock/write-off",
        headers=manager,
        json={"sku_id": str(shop.choc.sku_id), "quantity": 1, "note": ""},
    )
    assert no_reason.status_code == 422


def test_more_cannot_leave_the_godown_than_is_in_it(client, sign_in, shop):
    staff = sign_in("floor_staff")
    response = client.post(
        f"/v1/lanes/{shop.lane_lays}/restock", headers=staff, json={"quantity": 500}
    )
    assert response.status_code == 409 and response.json()["error"] == "insufficient_stock"


@pytest.mark.parametrize("quantity", [0, -5, "5", 5.5, 100_001, None, True])
def test_a_stock_quantity_is_a_sensible_whole_number(client, sign_in, shop, quantity):
    manager = sign_in("manager")
    response = client.post(
        "/v1/stock/receive",
        headers=manager,
        json={"sku_id": str(shop.lays.sku_id), "quantity": quantity},
    )
    assert response.status_code == 422


def test_restocking_a_lane_that_does_not_exist_is_not_found(client, sign_in):
    staff = sign_in("floor_staff")
    response = client.post(f"/v1/lanes/{uuid.uuid4()}/restock", headers=staff, json={"quantity": 1})
    assert response.status_code == 404


def test_the_lane_list_names_each_rack_and_product(client, sign_in, shop):
    staff = sign_in("floor_staff")
    lanes = client.get("/v1/lanes", headers=staff).json()
    assert {lane["product"] for lane in lanes} == {"Lays Masala 30g", "Dairy Milk"}
    assert all({"lane_id", "rack_id", "sku_id", "barcode"} <= set(lane) for lane in lanes)


def test_another_stores_staff_see_none_of_my_lanes_or_stock(client, sign_in, shop):
    other = sign_in("floor_staff", store_id=f"other-{uuid.uuid4().hex[:8]}")
    assert client.get("/v1/lanes", headers=other).json() == []
    response = client.post(
        f"/v1/lanes/{shop.lane_lays}/restock", headers=other, json={"quantity": 1}
    )
    assert response.status_code == 403


# ------------------------------------------------------------------------------ administration


def test_an_admin_adds_a_user_who_can_then_sign_in(client, sign_in):
    admin = sign_in("admin")
    name = f"newcashier-{uuid.uuid4().hex[:8]}"
    created = client.post(
        "/v1/admin/users",
        headers=admin,
        json={"username": name, "password": "a long passphrase 77", "role": "cashier"},
    )
    assert created.status_code == 201
    signed = client.post(
        "/v1/auth/login", json={"username": name, "password": "a long passphrase 77"}
    )
    assert signed.status_code == 200
    assert signed.json()["user"]["store_id"] == admin.user.store  # always the admin's own store
    # the admin typed that password, so the new person must choose their own first
    assert signed.json()["user"]["pending"] == ["password_change"]


def test_a_new_user_cannot_be_placed_in_another_store_by_asking(client, sign_in):
    admin = sign_in("admin")
    response = client.post(
        "/v1/admin/users",
        headers=admin,
        json={
            "username": "sneaky",
            "password": "a long passphrase 77",
            "role": "cashier",
            "store_id": "somewhere-else",
        },
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "extra",
    [
        {"role": "superuser"},
        {"role": "Admin "},
        {"password": "short"},
        {"username": ""},
        {"username": "has space"},
    ],
)
def test_bad_user_details_are_refused(client, sign_in, extra):
    admin = sign_in("admin")
    body = {
        "username": "fresh.user",
        "password": "a long passphrase 77",
        "role": "cashier",
        **extra,
    }
    assert client.post("/v1/admin/users", headers=admin, json=body).status_code in (422, 409)
    assert client.post(
        "/v1/auth/login", json={"username": body["username"], "password": body["password"]}
    ).status_code in (401, 422)


def test_the_same_username_cannot_be_used_twice(client, sign_in):
    admin = sign_in("admin")
    body = {"username": "twin.user", "password": "a long passphrase 77", "role": "cashier"}
    assert client.post("/v1/admin/users", headers=admin, json=body).status_code == 201
    assert client.post("/v1/admin/users", headers=admin, json=body).status_code == 409


def test_deactivating_a_user_ends_their_session_at_once(client, sign_in, make_user):
    admin, cashier = sign_in("admin"), sign_in("cashier")
    assert client.get("/v1/me", headers=cashier).status_code == 200
    done = client.post(f"/v1/admin/users/{cashier.user.user_id}/deactivate", headers=admin)
    assert done.status_code == 204
    assert client.get("/v1/me", headers=cashier).status_code == 401


def test_a_role_change_takes_effect_on_the_next_call(client, sign_in):
    admin, cashier = sign_in("admin"), sign_in("cashier")
    assert client.get("/v1/carts", headers=cashier).status_code == 200
    changed = client.post(
        f"/v1/admin/users/{cashier.user.user_id}/role", headers=admin, json={"role": "reviewer"}
    )
    assert changed.status_code == 204
    assert client.get("/v1/carts", headers=cashier).status_code == 403
    assert client.get("/v1/cases", headers=cashier).status_code == 200


def test_an_admin_cannot_remove_the_last_admin_or_themselves(client, sign_in):
    admin = sign_in("admin")
    response = client.post(f"/v1/admin/users/{admin.user.user_id}/deactivate", headers=admin)
    assert response.status_code == 409
    assert client.get("/v1/me", headers=admin).status_code == 200


def test_an_admin_cannot_manage_a_user_of_another_store(client, sign_in):
    admin = sign_in("admin")
    outsider = sign_in("cashier", store_id=f"other-{uuid.uuid4().hex[:8]}")
    response = client.post(f"/v1/admin/users/{outsider.user.user_id}/deactivate", headers=admin)
    assert response.status_code in (403, 404)
    assert client.get("/v1/me", headers=outsider).status_code == 200


# ------------------------------------------------------------------ admin lists (for the screens)


def test_the_admin_sees_the_people_of_their_own_store_without_any_secret(
    client, sign_in, make_user
):
    admin = sign_in("admin")
    other = make_user("cashier", store_id=f"other-{uuid.uuid4().hex[:8]}")
    mine = make_user("cashier")
    people = client.get("/v1/admin/users", headers=admin)
    assert people.status_code == 200
    names = {p["username"] for p in people.json()}
    assert mine.username in names and admin.user.username in names
    assert other.username not in names
    for person in people.json():
        assert set(person) == {
            "user_id",
            "username",
            "role",
            "active",
            "created_at",
            "mfa_enabled",
        }
    assert "argon2" not in people.text and "password" not in people.text


def test_a_stopped_person_shows_as_not_active(client, sign_in, make_user):
    admin = sign_in("admin")
    person = make_user("cashier")
    row = next(
        p
        for p in client.get("/v1/admin/users", headers=admin).json()
        if p["username"] == person.username
    )
    assert row["active"] is True
    assert (
        client.post(f"/v1/admin/users/{row['user_id']}/deactivate", headers=admin).status_code
        == 204
    )
    row = next(
        p
        for p in client.get("/v1/admin/users", headers=admin).json()
        if p["username"] == person.username
    )
    assert row["active"] is False


def test_the_admin_sees_the_devices_of_their_own_store_without_the_key(
    client, sign_in, make_device, store
):
    admin = sign_in("admin")
    camera = make_device(admin=admin, name=f"lane-cam-{uuid.uuid4().hex[:6]}")
    elsewhere = sign_in("admin", store_id=f"other-{uuid.uuid4().hex[:8]}")
    foreign = make_device(admin=elsewhere, name=f"far-cam-{uuid.uuid4().hex[:6]}")
    devices = client.get("/v1/admin/devices", headers=admin)
    assert devices.status_code == 200
    ids = {d["device_id"] for d in devices.json()}
    assert str(camera.device_id) in ids and str(foreign.device_id) not in ids
    for device in devices.json():
        assert set(device) == {
            "device_id",
            "name",
            "device_type",
            "status",
            "certificate_expiry",
            "created_at",
        }
    assert "public_key" not in devices.text
    client.post(f"/v1/admin/devices/{camera.device_id}/revoke", headers=admin)
    again = client.get("/v1/admin/devices", headers=admin).json()
    assert next(d for d in again if d["device_id"] == str(camera.device_id))["status"] == "revoked"


def test_the_admin_lists_are_refused_to_everyone_else_and_audited(client, sign_in, audit_rows):
    cashier = sign_in("cashier")
    for path in ("/v1/admin/users", "/v1/admin/devices"):
        assert client.get(path, headers=cashier).status_code == 403
    assert audit_rows(user_id=cashier.user.user_id, action="permission.denied")
