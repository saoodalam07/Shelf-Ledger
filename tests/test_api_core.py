"""The HTTP layer itself: safe headers, size limits, errors, sign-in and sessions."""

import pytest
from fastapi.testclient import TestClient

from shelfledger.api import ApiSettings, create_app

SECURITY = {
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
}


# ------------------------------------------------------------------------ health and shape


def test_the_service_says_it_is_alive_and_ready(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ok"}


def test_readiness_fails_without_leaking_why(api, client):
    def broken():
        raise RuntimeError("password=hunter2 host=db.internal")

    api.state.services.connect = broken
    response = client.get("/readyz")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


def test_an_unknown_route_and_a_wrong_method_answer_in_json(client):
    missing = client.get("/v1/nothing-here")
    assert missing.status_code == 404 and missing.json()["error"] == "not_found"
    wrong = client.delete("/v1/auth/login")
    assert wrong.status_code == 405 and wrong.json()["error"] == "method_not_allowed"


@pytest.mark.parametrize("path", ["/healthz", "/v1/nothing-here", "/v1/me"])
def test_every_answer_carries_the_safe_headers(client, path):
    response = client.get(path)
    for name, value in SECURITY.items():
        assert response.headers[name] == value
    assert "default-src 'none'" in response.headers["content-security-policy"]
    assert len(response.headers["x-request-id"]) >= 8


def test_a_good_request_id_is_echoed_and_a_bad_one_replaced(client):
    assert (
        client.get("/healthz", headers={"X-Request-Id": "abc-12345"}).headers["x-request-id"]
        == "abc-12345"
    )
    for bad in ("short", "has space in it 123", "x" * 200, "<script>alert(1)</script>"):
        replaced = client.get("/healthz", headers={"X-Request-Id": bad}).headers["x-request-id"]
        assert replaced != bad and replaced.isalnum()


def test_error_bodies_name_the_request_for_support(client):
    body = client.get("/v1/me").json()
    assert body["request_id"] and set(body) == {"error", "message", "request_id"}


def test_the_interactive_docs_are_off_unless_switched_on(client, app_url, clock):
    assert client.get("/docs").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    open_app = create_app(app_url, settings=ApiSettings(docs_enabled=True), clock=clock)
    assert TestClient(open_app).get("/openapi.json").status_code == 200


def test_an_unplanned_error_shows_nothing_but_a_request_id(api, app_url):
    def explode(*args, **kwargs):
        raise RuntimeError("secret table name: user_account password_hash")

    api.state.services.identity.authenticate_session = explode
    quiet = TestClient(api, raise_server_exceptions=False)
    response = quiet.get("/v1/me", headers={"Authorization": "Bearer abcdef"})
    assert response.status_code == 500
    assert response.json()["error"] == "internal"
    assert "secret" not in response.text and "password" not in response.text


def test_bad_input_names_the_field_but_never_echoes_the_value(client):
    response = client.post(
        "/v1/auth/login", json={"username": "x" * 300, "password": "SuperSecret-Value-1"}
    )
    assert response.status_code == 422
    assert response.json()["error"] == "invalid_request"
    assert "SuperSecret-Value-1" not in response.text
    assert response.json()["fields"][0]["field"] == "username"


# ---------------------------------------------------------------------------- size limits


def test_a_big_declared_body_is_refused_before_it_is_read(client):
    response = client.post("/v1/auth/login", content=b"x" * 70_000)
    assert response.status_code == 413 and response.json()["error"] == "payload_too_large"


def test_a_big_body_without_a_declared_length_is_cut_off(client):
    def chunks():
        for _ in range(80):
            yield b"x" * 1024

    response = client.post("/v1/auth/login", content=chunks())
    assert response.status_code == 413


def test_the_device_door_takes_more_than_the_normal_limit(client):
    big = b"x" * 100_000
    assert client.post("/v1/auth/login", content=big).status_code == 413
    assert client.post("/v1/device/events", content=big).status_code != 413


def test_a_garbage_length_header_is_refused(client):
    response = client.post("/v1/auth/login", content=b"{}", headers={"Content-Length": "abc"})
    assert response.status_code in (400, 422)


# --------------------------------------------------------------------------------- CORS


def test_no_other_website_may_call_the_api_by_default(client):
    response = client.get("/healthz", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in response.headers


def test_only_named_origins_get_cors_headers(app_url, clock):
    app = create_app(
        app_url, settings=ApiSettings(cors_origins=("https://shop.example",)), clock=clock
    )
    web = TestClient(app)
    ok = web.get("/healthz", headers={"Origin": "https://shop.example"})
    assert ok.headers["access-control-allow-origin"] == "https://shop.example"
    assert "access-control-allow-credentials" not in ok.headers
    other = web.get("/healthz", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in other.headers


def test_a_wildcard_origin_is_refused_when_configuring():
    with pytest.raises(ValueError):
        ApiSettings(cors_origins=("*",))


@pytest.mark.parametrize(
    "knob",
    ["max_body_bytes", "max_device_body_bytes", "login_per_minute", "device_events_per_minute"],
)
def test_settings_must_be_positive(knob):
    with pytest.raises(ValueError):
        ApiSettings(**{knob: 0})


# -------------------------------------------------------------------------------- sign in


def test_signing_in_gives_a_token_that_works(client, make_user):
    user = make_user("cashier")
    response = client.post(
        "/v1/auth/login", json={"username": user.username, "password": user.password}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["user"] == {
        "username": user.username,
        "role": "cashier",
        "store_id": user.store,
        "pending": [],
    }
    me = client.get("/v1/me", headers={"Authorization": f"Bearer {body['token']}"})
    assert me.status_code == 200 and me.json() == body["user"]


def test_a_wrong_password_and_an_unknown_user_look_the_same(client, make_user):
    user = make_user("cashier")
    wrong = client.post("/v1/auth/login", json={"username": user.username, "password": "nope-nope"})
    ghost = client.post(
        "/v1/auth/login", json={"username": "no-such-user", "password": "nope-nope"}
    )
    assert wrong.status_code == ghost.status_code == 401
    a, b = wrong.json(), ghost.json()
    a.pop("request_id"), b.pop("request_id")
    assert a == b and a["error"] == "invalid_credentials"
    assert wrong.headers["www-authenticate"] == "Bearer"


def test_the_password_is_never_sent_back(client, make_user):
    user = make_user("cashier")
    secret = "Tr0ub4dor&3-this-is-wrong"
    response = client.post("/v1/auth/login", json={"username": user.username, "password": secret})
    assert secret not in response.text and secret not in str(response.headers)


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"username": "a"},
        {"password": "a"},
        {"username": "a", "password": "b", "role": "admin"},
        {"username": 5, "password": "b"},
        {"username": "a", "password": ["b"]},
        {"username": "", "password": "b"},
        {"username": "a", "password": ""},
        {"username": None, "password": "b"},
    ],
)
def test_sign_in_input_is_checked_strictly(client, body):
    assert client.post("/v1/auth/login", json=body).status_code == 422


def test_sign_in_needs_json(client):
    assert client.post("/v1/auth/login", content=b"not json").status_code == 422
    assert client.post("/v1/auth/login").status_code == 422


def test_an_account_locks_after_repeated_wrong_passwords(client, make_user):
    user = make_user("cashier")
    for _ in range(5):
        client.post("/v1/auth/login", json={"username": user.username, "password": "wrong-pass"})
    right = client.post(
        "/v1/auth/login", json={"username": user.username, "password": user.password}
    )
    assert right.status_code == 401  # locked: even the right password is refused for a while


def test_too_many_sign_in_attempts_from_one_address_slow_down(app_url, clock, make_user):
    app = create_app(app_url, settings=ApiSettings(login_per_minute=3), clock=clock)
    web = TestClient(app)
    codes = [
        web.post(
            "/v1/auth/login", json={"username": f"ghost{i}", "password": "wrong-pass"}
        ).status_code
        for i in range(5)
    ]
    assert codes == [401, 401, 401, 429, 429]
    limited = web.post("/v1/auth/login", json={"username": "ghost9", "password": "wrong-pass"})
    assert limited.json()["error"] == "rate_limited" and limited.headers["retry-after"] == "60"


# ---------------------------------------------------------------------- sessions and tokens


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "Bearer",
        "Bearer ",
        "Basic abc",
        "Token abc",
        "Bearer not-a-real-token",
        "bearer x" * 5,
    ],
)
def test_calls_without_a_valid_token_are_refused(client, header):
    headers = {} if header is None else {"Authorization": header}
    response = client.get("/v1/me", headers=headers)
    assert response.status_code == 401
    assert response.json()["error"] == "session_invalid"
    assert response.headers["www-authenticate"] == "Bearer"


def test_a_very_long_token_is_refused_cheaply(client):
    assert (
        client.get("/v1/me", headers={"Authorization": "Bearer " + "a" * 5000}).status_code == 401
    )


def test_logging_out_ends_the_session_and_can_be_repeated(client, sign_in):
    headers = sign_in("cashier")
    assert client.get("/v1/me", headers=headers).status_code == 200
    assert client.post("/v1/auth/logout", headers=headers).status_code == 204
    assert client.get("/v1/me", headers=headers).status_code == 401
    assert client.post("/v1/auth/logout", headers=headers).status_code == 204
    assert client.post("/v1/auth/logout").status_code == 204


def test_an_idle_session_ends(client, sign_in, clock):
    headers = sign_in("cashier")
    clock.advance(minutes=31)
    assert client.get("/v1/me", headers=headers).status_code == 401


def test_changing_your_password_ends_every_session(client, sign_in):
    headers = sign_in("cashier")
    user = headers.user
    new_password = "a brand new long passphrase 42"
    done = client.post(
        "/v1/me/password",
        headers=headers,
        json={"old_password": user.password, "new_password": new_password},
    )
    assert done.status_code == 204
    assert client.get("/v1/me", headers=headers).status_code == 401
    again = client.post(
        "/v1/auth/login", json={"username": user.username, "password": new_password}
    )
    assert again.status_code == 200


def test_a_weak_new_password_is_refused_with_the_rule(client, sign_in):
    headers = sign_in("cashier")
    response = client.post(
        "/v1/me/password",
        headers=headers,
        json={"old_password": headers.user.password, "new_password": "short"},
    )
    assert response.status_code == 422 and response.json()["error"] == "password_policy"
    assert client.get("/v1/me", headers=headers).status_code == 200


def test_a_wrong_old_password_changes_nothing(client, sign_in):
    headers = sign_in("cashier")
    response = client.post(
        "/v1/me/password",
        headers=headers,
        json={"old_password": "not the old one", "new_password": "a brand new long passphrase 42"},
    )
    assert response.status_code == 401
