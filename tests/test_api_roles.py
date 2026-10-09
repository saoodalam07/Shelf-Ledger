"""Who may call what. Every route is tried by every role: the matrix below is written by hand,
not read from the role table, so a change to the table shows up here."""

import uuid

import pytest

ROLES = ["cashier", "floor_staff", "manager", "reviewer", "admin", "ml_engineer"]
ANY = str(uuid.uuid4())
CART_PEOPLE = {"cashier", "manager"}  # may look at carts
CASHIER = {"cashier"}
CASE_PEOPLE = {"manager", "reviewer"}
ALERT_PEOPLE = {"floor_staff", "manager"}
STOCK_MOVERS = {"floor_staff", "manager"}
MANAGER = {"manager"}
LEDGER_VIEWERS = {"manager", "reviewer"}
ADMIN = {"admin"}

KEY = "A" * 43

# (method, path, body, roles that may call it)
ROUTES = [
    ("GET", "/v1/carts", None, CART_PEOPLE),
    ("POST", "/v1/carts", {"trolley_no": 1}, CASHIER),
    ("GET", f"/v1/carts/{ANY}", None, CART_PEOPLE),
    ("POST", f"/v1/carts/{ANY}/close", {}, CASHIER),
    ("POST", f"/v1/carts/{ANY}/scan", {"barcode": "123"}, CASHIER),
    ("POST", f"/v1/carts/{ANY}/manual", {"reason": "camera dark"}, CASHIER),
    ("POST", f"/v1/carts/{ANY}/bill", None, CASHIER),
    ("POST", f"/v1/carts/{ANY}/reopen", {"reason": "added a pack"}, CASHIER),
    ("POST", f"/v1/carts/{ANY}/pay", {"counter_id": "C1"}, CASHIER),
    ("POST", f"/v1/carts/lines/{ANY}/confirm", None, CASHIER),
    ("POST", f"/v1/carts/lines/{ANY}/fix", {"barcode": "123"}, CASHIER),
    ("POST", f"/v1/carts/lines/{ANY}/quantity", {"quantity": 2}, CASHIER),
    ("POST", f"/v1/carts/lines/{ANY}/remove", {"reason": "customer put it back"}, CASHIER),
    ("GET", "/v1/cases", None, CASE_PEOPLE),
    ("GET", f"/v1/cases/{ANY}", None, CASE_PEOPLE),
    ("POST", f"/v1/cases/{ANY}/review", None, CASE_PEOPLE),
    (
        "POST",
        f"/v1/cases/{ANY}/resolve",
        {"outcome": "false_alarm", "reason": "it was on the rack"},
        CASE_PEOPLE,
    ),
    ("GET", "/v1/alerts", None, ALERT_PEOPLE),
    ("GET", f"/v1/alerts/{ANY}", None, ALERT_PEOPLE),
    ("POST", f"/v1/alerts/{ANY}/moved-back", {}, {"floor_staff"}),
    ("POST", f"/v1/alerts/{ANY}/cannot-find", {"note": "looked twice"}, {"floor_staff"}),
    ("POST", f"/v1/alerts/{ANY}/close", {"reason": "checked by hand"}, MANAGER),
    ("GET", "/v1/lanes", None, STOCK_MOVERS | {"reviewer"}),
    ("GET", "/v1/stock", None, LEDGER_VIEWERS),
    ("POST", "/v1/stock/receive", {"sku_id": ANY, "quantity": 5}, MANAGER),
    ("POST", "/v1/stock/write-off", {"sku_id": ANY, "quantity": 1, "note": "damaged"}, MANAGER),
    ("POST", f"/v1/lanes/{ANY}/restock", {"quantity": 5}, STOCK_MOVERS),
    ("POST", f"/v1/lanes/{ANY}/pull-back", {"quantity": 5}, STOCK_MOVERS),
    (
        "POST",
        "/v1/admin/users",
        {"username": "someone-new", "password": "a long passphrase 77", "role": "cashier"},
        ADMIN,
    ),
    ("GET", "/v1/admin/users", None, ADMIN),
    ("GET", "/v1/admin/devices", None, ADMIN),
    ("POST", f"/v1/admin/users/{ANY}/deactivate", None, ADMIN),
    ("POST", f"/v1/admin/users/{ANY}/role", {"role": "cashier"}, ADMIN),
    ("POST", f"/v1/admin/users/{ANY}/reset-password", None, ADMIN),
    ("POST", f"/v1/admin/users/{ANY}/reset-mfa", None, ADMIN),
    (
        "POST",
        "/v1/admin/devices",
        {"name": "cam-matrix", "device_type": "camera", "public_key": KEY},
        ADMIN,
    ),
    ("POST", f"/v1/admin/devices/{ANY}/revoke", None, ADMIN),
]


def _id(route):
    method, path, _, _ = route
    return f"{method} {path.replace(ANY, '{id}')}"


@pytest.fixture
def people(sign_in):
    return {role: sign_in(role) for role in ROLES}


@pytest.mark.parametrize("route", ROUTES, ids=_id)
def test_only_the_right_roles_get_through(client, people, route):
    method, path, body, allowed = route
    for role in ROLES:
        response = client.request(method, path, headers=people[role], json=body)
        if role in allowed:
            assert response.status_code != 403, (role, response.text)
        else:
            assert response.status_code == 403, (role, response.status_code, response.text)
            assert response.json()["error"] == "forbidden"


@pytest.mark.parametrize("route", ROUTES, ids=_id)
def test_nobody_gets_in_without_signing_in(client, route):
    method, path, body, _ = route
    response = client.request(method, path, json=body)
    assert response.status_code == 401


def test_a_refusal_is_written_to_the_audit_log(client, people, audit_rows):
    client.get("/v1/cases", headers=people["cashier"])
    rows = audit_rows(user_id=people["cashier"].user.user_id, action="permission.denied")
    assert rows and "case.view" in rows[-1][2]


def test_the_denied_answer_is_the_same_for_every_role(client, people):
    seen = set()
    for role in ("cashier", "floor_staff", "admin", "ml_engineer"):
        response = client.get("/v1/cases", headers=people[role])
        body = response.json()
        body.pop("request_id")
        seen.add(str(body))
    assert len(seen) == 1


def test_a_user_of_another_store_sees_nothing_of_this_one(client, sign_in, make_user, store):
    mine = sign_in("manager")
    theirs = sign_in("manager", store_id=f"other-{uuid.uuid4().hex[:8]}")
    # nothing leaks through lists, which are always the caller's own store
    assert client.get("/v1/cases", headers=mine).json() == []
    assert client.get("/v1/cases", headers=theirs).json() == []
