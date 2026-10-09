"""Two-step sign-in and temporary passwords over HTTP (managers and admins required to use it)."""

import base64

import pytest

from shelfledger.identity import IdentitySettings, Role, mfa

KEY = bytes(range(32, 64))
NEW_PASSWORD = "a brand new long passphrase 31"


@pytest.fixture
def api(migrated, app_url, identity_url, clock, api_settings):
    """The app with two-step sign-in switched on, required for managers and admins."""
    from shelfledger.api import create_app

    return create_app(
        app_url,
        identity_database_url=identity_url,
        mfa_key=KEY,
        identity_settings=IdentitySettings(
            mfa_required_roles=frozenset({Role.MANAGER, Role.ADMIN})
        ),
        settings=api_settings,
        clock=clock,
    )


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def code_now(secret, clock, offset=0):
    return mfa.code_for_step(secret, mfa.step_at(clock.now.timestamp()) + offset)


def secret_of(text):
    text = text.replace(" ", "")
    return base64.b32decode(text + "=" * (-len(text) % 8))


@pytest.fixture
def enrol(client, clock):
    """Set up two-step sign-in for a user over HTTP. Returns (secret, recovery codes) and leaves
    the clock a step later, so the next sign-in needs a fresh code."""

    def _enrol(user):
        login = client.post(
            "/v1/auth/login", json={"username": user.username, "password": user.password}
        )
        assert login.status_code == 200, login.text
        head = bearer(login.json()["token"])
        setup = client.post("/v1/me/mfa/setup", headers=head, json={"password": user.password})
        assert setup.status_code == 200, setup.text
        secret = secret_of(setup.json()["secret"])
        done = client.post(
            "/v1/me/mfa/confirm", headers=head, json={"code": code_now(secret, clock)}
        )
        assert done.status_code == 200, done.text
        clock.advance(seconds=30)
        return secret, done.json()["recovery_codes"]

    return _enrol


@pytest.fixture
def full_sign_in(client, make_user, enrol, clock):
    """Make a user, set up two-step sign-in if their role needs it, sign in fully."""

    def _sign(role="admin", *, store_id=None):
        user = make_user(role, store_id=store_id)
        body = {"username": user.username, "password": user.password}
        if role in ("admin", "manager"):
            secret, _ = enrol(user)
            body["code"] = code_now(secret, clock)
        response = client.post("/v1/auth/login", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["user"]["pending"] == []
        head = bearer(response.json()["token"])
        head_user = type("H", (dict,), {})(head)
        head_user.user = user
        return head_user

    return _sign


# ------------------------------------------------------------------------- the flow


def test_a_manager_without_it_can_only_finish_setting_it_up(client, make_user, clock):
    user = make_user("manager")
    login = client.post(
        "/v1/auth/login", json={"username": user.username, "password": user.password}
    )
    assert login.status_code == 200 and login.json()["user"]["pending"] == ["mfa_setup"]
    head = bearer(login.json()["token"])
    assert client.get("/v1/me", headers=head).json()["pending"] == ["mfa_setup"]
    for path in ["/v1/cases", "/v1/stock", "/v1/alerts", "/v1/carts", "/v1/lanes"]:
        response = client.get(path, headers=head)
        assert response.status_code == 403, path
        assert response.json()["error"] == "setup_required"
        assert "set" in response.json()["message"].lower()
    status = client.get("/v1/me/mfa", headers=head)
    assert status.status_code == 200
    assert status.json() == {"enabled": False, "required": True, "recovery_codes_left": 0}


def test_setting_it_up_over_http_then_signing_in_with_a_code(client, make_user, clock):
    user = make_user("manager")
    first = client.post(
        "/v1/auth/login", json={"username": user.username, "password": user.password}
    )
    head = bearer(first.json()["token"])
    setup = client.post("/v1/me/mfa/setup", headers=head, json={"password": user.password})
    assert setup.status_code == 200
    assert setup.headers["cache-control"] == "no-store"
    assert setup.json()["uri"].startswith("otpauth://totp/ShelfLedger")
    secret = secret_of(setup.json()["secret"])
    confirmed = client.post(
        "/v1/me/mfa/confirm", headers=head, json={"code": code_now(secret, clock)}
    )
    assert confirmed.status_code == 200 and len(confirmed.json()["recovery_codes"]) == 8
    # the same session can work now
    assert client.get("/v1/cases", headers=head).status_code == 200
    assert client.get("/v1/me", headers=head).json()["pending"] == []
    clock.advance(seconds=30)
    # a new sign-in: password first, then the code
    need = client.post(
        "/v1/auth/login", json={"username": user.username, "password": user.password}
    )
    assert need.status_code == 401 and need.json()["error"] == "mfa_required"
    wrong = client.post(
        "/v1/auth/login",
        json={"username": user.username, "password": user.password, "code": "000000"},
    )
    assert wrong.status_code == 401 and wrong.json()["error"] == "invalid_credentials"
    ok = client.post(
        "/v1/auth/login",
        json={
            "username": user.username,
            "password": user.password,
            "code": code_now(secret, clock),
        },
    )
    assert ok.status_code == 200 and ok.json()["user"]["pending"] == []


def test_a_wrong_password_never_says_mfa_is_on(client, make_user, enrol):
    user = make_user("cashier")
    enrol(user)
    wrong = client.post(
        "/v1/auth/login", json={"username": user.username, "password": "not the password at all"}
    )
    assert wrong.status_code == 401 and wrong.json()["error"] == "invalid_credentials"


def test_the_code_is_checked_for_shape_and_size(client, make_user):
    user = make_user("cashier")
    base = {"username": user.username, "password": user.password}
    assert client.post("/v1/auth/login", json={**base, "code": "x" * 33}).status_code == 422
    assert client.post("/v1/auth/login", json={**base, "code": ""}).status_code == 422
    assert client.post("/v1/auth/login", json={**base, "code": 123456}).status_code == 422
    assert client.post("/v1/auth/login", json={**base, "extra": 1}).status_code == 422


def test_recovery_codes_sign_in_once_and_can_be_renewed(client, make_user, enrol, clock):
    user = make_user("cashier")
    secret, codes = enrol(user)
    body = {"username": user.username, "password": user.password}
    ok = client.post("/v1/auth/login", json={**body, "code": codes[0]})
    assert ok.status_code == 200
    again = client.post("/v1/auth/login", json={**body, "code": codes[0]})
    assert again.status_code == 401
    head = bearer(ok.json()["token"])
    status = client.get("/v1/me/mfa", headers=head).json()
    assert status == {"enabled": True, "required": False, "recovery_codes_left": 7}
    fresh = client.post(
        "/v1/me/mfa/recovery-codes",
        headers=head,
        json={"password": user.password, "code": code_now(secret, clock)},
    )
    assert fresh.status_code == 200 and len(fresh.json()["recovery_codes"]) == 8
    assert client.post("/v1/auth/login", json={**body, "code": codes[1]}).status_code == 401


def test_turning_it_off_over_http(client, make_user, enrol, clock):
    user = make_user("cashier")
    secret, _ = enrol(user)
    login = client.post(
        "/v1/auth/login",
        json={
            "username": user.username,
            "password": user.password,
            "code": code_now(secret, clock),
        },
    )
    head = bearer(login.json()["token"])
    clock.advance(seconds=30)
    refused = client.post(
        "/v1/me/mfa/disable", headers=head, json={"password": user.password, "code": "000000"}
    )
    assert refused.status_code == 401
    done = client.post(
        "/v1/me/mfa/disable",
        headers=head,
        json={"password": user.password, "code": code_now(secret, clock)},
    )
    assert done.status_code == 204
    assert client.get("/v1/me/mfa", headers=head).json()["enabled"] is False


def test_a_required_role_cannot_turn_it_off(client, full_sign_in, enrol, make_user, clock):
    user = make_user("manager")
    secret, _ = enrol(user)
    login = client.post(
        "/v1/auth/login",
        json={
            "username": user.username,
            "password": user.password,
            "code": code_now(secret, clock),
        },
    )
    clock.advance(seconds=30)
    response = client.post(
        "/v1/me/mfa/disable",
        headers=bearer(login.json()["token"]),
        json={"password": user.password, "code": code_now(secret, clock)},
    )
    assert response.status_code == 409 and response.json()["error"] == "conflict"


@pytest.mark.parametrize(
    ("path", "body"),
    [
        ("/v1/me/mfa/setup", {"password": "x", "extra": 1}),
        ("/v1/me/mfa/setup", {}),
        ("/v1/me/mfa/confirm", {"code": ""}),
        ("/v1/me/mfa/confirm", {"code": 123456}),
        ("/v1/me/mfa/disable", {"password": "x"}),
        ("/v1/me/mfa/recovery-codes", {"code": "123456"}),
    ],
)
def test_the_setup_calls_check_their_input(client, make_user, path, body):
    user = make_user("cashier")
    login = client.post(
        "/v1/auth/login", json={"username": user.username, "password": user.password}
    )
    assert client.post(path, headers=bearer(login.json()["token"]), json=body).status_code == 422


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/v1/me/mfa", None),
        ("POST", "/v1/me/mfa/setup", {"password": "x"}),
        ("POST", "/v1/me/mfa/confirm", {"code": "123456"}),
        ("POST", "/v1/me/mfa/disable", {"password": "x", "code": "123456"}),
        ("POST", "/v1/me/mfa/recovery-codes", {"password": "x", "code": "123456"}),
    ],
)
def test_the_setup_calls_need_a_session(client, method, path, body):
    assert client.request(method, path, json=body).status_code == 401


# ------------------------------------------------------------------- admin: reset


def test_an_admin_resets_a_password_and_the_person_chooses_their_own(
    client, full_sign_in, make_user
):
    admin = full_sign_in("admin")
    user = make_user("cashier")
    response = client.post(f"/v1/admin/users/{user.user_id}/reset-password", headers=admin)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    temp = response.json()["temporary_password"]
    assert response.json()["expires_at"]
    assert len(temp) == 19
    # signing in works, but only the password change does
    login = client.post("/v1/auth/login", json={"username": user.username, "password": temp})
    assert login.status_code == 200 and login.json()["user"]["pending"] == ["password_change"]
    head = bearer(login.json()["token"])
    blocked = client.get("/v1/carts", headers=head)
    assert blocked.status_code == 403 and blocked.json()["error"] == "setup_required"
    changed = client.post(
        "/v1/me/password", headers=head, json={"old_password": temp, "new_password": NEW_PASSWORD}
    )
    assert changed.status_code == 204
    final = client.post(
        "/v1/auth/login", json={"username": user.username, "password": NEW_PASSWORD}
    )
    assert final.status_code == 200 and final.json()["user"]["pending"] == []
    assert client.get("/v1/carts", headers=bearer(final.json()["token"])).status_code == 200


def test_the_temporary_password_is_not_in_any_later_answer(client, full_sign_in, make_user):
    admin = full_sign_in("admin")
    user = make_user("cashier")
    temp = client.post(f"/v1/admin/users/{user.user_id}/reset-password", headers=admin).json()[
        "temporary_password"
    ]
    for path in ["/v1/admin/users", "/v1/admin/devices", "/v1/me"]:
        assert temp not in client.get(path, headers=admin).text


def test_new_users_added_by_an_admin_start_with_a_temporary_password(client, full_sign_in):
    admin = full_sign_in("admin")
    made = client.post(
        "/v1/admin/users",
        headers=admin,
        json={"username": "temp.hire.one", "password": "typed by the admin 55", "role": "cashier"},
    )
    assert made.status_code == 201
    login = client.post(
        "/v1/auth/login", json={"username": "temp.hire.one", "password": "typed by the admin 55"}
    )
    assert login.json()["user"]["pending"] == ["password_change"]
    quiet = client.post(
        "/v1/admin/users",
        headers=admin,
        json={
            "username": "plain.hire.two",
            "password": "typed by the admin 55",
            "role": "cashier",
            "temporary_password": False,
        },
    )
    assert quiet.status_code == 201
    login = client.post(
        "/v1/auth/login", json={"username": "plain.hire.two", "password": "typed by the admin 55"}
    )
    assert login.json()["user"]["pending"] == []


def test_an_admin_resets_two_step_sign_in_and_the_list_shows_it(
    client, full_sign_in, make_user, enrol
):
    admin = full_sign_in("admin")
    user = make_user("cashier")
    enrol(user)
    listed = {u["username"]: u for u in client.get("/v1/admin/users", headers=admin).json()}
    assert listed[user.username]["mfa_enabled"] is True
    assert (
        client.post(f"/v1/admin/users/{user.user_id}/reset-mfa", headers=admin).status_code == 204
    )
    listed = {u["username"]: u for u in client.get("/v1/admin/users", headers=admin).json()}
    assert listed[user.username]["mfa_enabled"] is False
    login = client.post(
        "/v1/auth/login", json={"username": user.username, "password": user.password}
    )
    assert login.status_code == 200


def test_admin_resets_refuse_yourself_and_strangers(client, full_sign_in, make_user):
    admin = full_sign_in("admin")
    stranger = make_user("cashier", store_id="a-different-store-q9")
    me = admin.user.user_id
    for action in ["reset-password", "reset-mfa"]:
        assert client.post(f"/v1/admin/users/{me}/{action}", headers=admin).status_code == 409
        refused = client.post(f"/v1/admin/users/{stranger.user_id}/{action}", headers=admin)
        assert refused.status_code == 403


def test_an_admin_who_has_not_set_up_two_step_cannot_manage_anyone(client, make_user):
    admin = make_user("admin")
    victim = make_user("cashier")
    login = client.post(
        "/v1/auth/login", json={"username": admin.username, "password": admin.password}
    )
    head = bearer(login.json()["token"])
    for method, path in [
        ("GET", "/v1/admin/users"),
        ("POST", f"/v1/admin/users/{victim.user_id}/reset-password"),
        ("POST", f"/v1/admin/users/{victim.user_id}/reset-mfa"),
        ("POST", f"/v1/admin/users/{victim.user_id}/deactivate"),
    ]:
        response = client.request(method, path, headers=head)
        assert response.status_code == 403 and response.json()["error"] == "setup_required"
    client.post("/v1/auth/login", json={"username": victim.username, "password": victim.password})
    assert (
        client.post(  # and the victim's password still works
            "/v1/auth/login", json={"username": victim.username, "password": victim.password}
        ).status_code
        == 200
    )


def test_the_error_for_a_missing_key_is_plain(
    client, make_user, migrated, app_url, identity_url, api_settings
):
    from fastapi.testclient import TestClient

    from shelfledger.api import create_app

    bare = TestClient(
        create_app(app_url, identity_database_url=identity_url, settings=api_settings)
    )
    user = make_user("cashier")
    login = bare.post("/v1/auth/login", json={"username": user.username, "password": user.password})
    response = bare.post(
        "/v1/me/mfa/setup",
        headers=bearer(login.json()["token"]),
        json={"password": user.password},
    )
    assert response.status_code == 422 and response.json()["error"] == "invalid_input"
