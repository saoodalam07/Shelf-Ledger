"""The demo store, told through the real HTTP API on a real local port."""

import http.server
import json
import threading
import urllib.error
import urllib.request

import psycopg
import pytest

from shelfledger.api import create_app
from shelfledger.identity import IdentitySettings, Role
from shelfledger.ops import demo
from shelfledger.vision.sender import Response, TransportError, UrllibTransport
from tests.ops_server import running


@pytest.fixture
def server(migrated, app_url, identity_url):
    app = create_app(
        app_url,
        identity_database_url=identity_url,
        identity_settings=IdentitySettings(mfa_required_roles=frozenset()),
    )
    with running(app) as url:
        yield url


@pytest.fixture
def demo_env(monkeypatch, app_url, identity_url):
    monkeypatch.setenv("SHELFLEDGER_DEMO", "1")
    monkeypatch.setenv("APP_DATABASE_URL", app_url)
    monkeypatch.setenv("IDENTITY_DATABASE_URL", identity_url)


class Answer:
    def __init__(self, status, body):
        self.status, self.body = status, body


def call(method, url, token=None, payload=None):
    """Plain HTTP with the standard library (the demo's own transport only reads objects)."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=5) as reply:
            return Answer(reply.status, json.loads(reply.read() or b"null"))
    except urllib.error.HTTPError as error:
        return Answer(error.code, json.loads(error.read() or b"null"))


def sign_in(server, result, role):
    name, password = result.users[role]
    answer = call(
        "POST", server + "/v1/auth/login", payload={"username": name, "password": password}
    )
    assert answer.status == 200, answer.body
    return answer.body["token"]


def count_admins(owner_url):
    with psycopg.connect(owner_url) as conn:
        return conn.execute(
            "SELECT count(*) FROM user_account WHERE username LIKE 'admin-%'"
        ).fetchone()[0]


# ------------------------------------------------------------------ the story


def test_the_story_runs_and_each_person_sees_their_part(server, app_url, identity_url):
    result = demo.run_demo(app_url, identity_url, server, out=lambda *_: None)
    assert result.store_id.startswith("demo-")
    assert result.case_opened and result.alert_opened
    assert (result.cart_units, result.cart_needs_check) == (2, 1)
    assert set(result.users) == {"admin", "cashier", "floor_staff", "manager", "reviewer"}

    cashier = sign_in(server, result, "cashier")
    carts = call("GET", server + "/v1/carts", cashier).body
    assert len(carts) == 1 and carts[0]["trolley_no"] == 1

    staff = sign_in(server, result, "floor_staff")
    alerts = call("GET", server + "/v1/alerts", staff).body
    assert len(alerts) == 1

    for role in ("reviewer", "manager"):
        token = sign_in(server, result, role)
        cases = call("GET", server + "/v1/cases", token).body
        assert len(cases) == 1 and cases[0]["items"] == [["Biscuit Pack", 1]]
        assert (
            "review needed"
            in call("GET", server + f"/v1/cases/{cases[0]['case_id']}", token).body["reason"]
        )

    admin = sign_in(server, result, "admin")
    devices = call("GET", server + "/v1/admin/devices", admin).body
    assert len(devices) == 1 and devices[0]["device_type"] == "camera"


def test_nobody_is_charged_or_accused_by_the_demo(server, app_url, identity_url, owner_url):
    result = demo.run_demo(app_url, identity_url, server, out=lambda *_: None)
    with psycopg.connect(owner_url) as conn:
        bills = conn.execute(
            "SELECT count(*) FROM pos_bill WHERE store_id = %s", (result.store_id,)
        ).fetchone()[0]
        states = conn.execute(
            "SELECT DISTINCT c.state FROM case_record c JOIN ledger_entry l USING (entry_id) "
            "JOIN shelf_event s USING (event_id) JOIN lane ln ON ln.lane_id = s.lane_id "
            "WHERE ln.store_id = %s",
            (result.store_id,),
        ).fetchall()
    assert bills == 0
    assert states == [("Open",)]  # waiting for a person; no verdict was given


def test_two_runs_make_two_separate_stores(server, app_url, identity_url):
    first = demo.run_demo(app_url, identity_url, server, out=lambda *_: None)
    second = demo.run_demo(app_url, identity_url, server, out=lambda *_: None)
    assert first.store_id != second.store_id
    assert first.users["admin"][0] != second.users["admin"][0]
    reviewer = sign_in(server, second, "reviewer")
    assert len(call("GET", server + "/v1/cases", reviewer).body) == 1  # only its own store
    # the first store's reviewer still sees exactly one, too
    assert len(call("GET", server + "/v1/cases", sign_in(server, first, "reviewer")).body) == 1


def test_passwords_are_random_and_all_different(server, app_url, identity_url):
    result = demo.run_demo(app_url, identity_url, server, out=lambda *_: None)
    passwords = [p for _, p in result.users.values()]
    assert len(set(passwords)) == 5 and all(len(p) >= 19 for p in passwords)


def test_summary_shows_each_password_once_and_the_address(server, app_url, identity_url):
    lines: list[str] = []
    result = demo.run_demo(app_url, identity_url, server, out=lines.append)
    text = "\n".join(lines)
    assert server in text and result.store_id in text
    for _, password in result.users.values():
        assert text.count(password) == 1


def test_passwords_are_not_stored_in_clear(server, app_url, identity_url, owner_url):
    result = demo.run_demo(app_url, identity_url, server, out=lambda *_: None)
    with psycopg.connect(owner_url) as conn:
        for _, password in result.users.values():
            hit = conn.execute(
                "SELECT (SELECT count(*) FROM user_account WHERE password_hash LIKE %s) + "
                "(SELECT count(*) FROM audit_log WHERE reason LIKE %s OR object LIKE %s)",
                (f"%{password}%",) * 3,
            ).fetchone()[0]
            assert hit == 0


# ------------------------------------------------------------------ refusals


def test_it_does_not_run_without_the_demo_flag(monkeypatch, capsys, owner_url):
    monkeypatch.delenv("SHELFLEDGER_DEMO", raising=False)
    before = count_admins(owner_url)
    assert demo.main(["--url", "http://127.0.0.1:1"]) == 2
    assert "SHELFLEDGER_DEMO=1" in capsys.readouterr().err
    assert count_admins(owner_url) == before


@pytest.mark.parametrize("value", ["0", "", "true", "yes", "2"])
def test_only_exactly_one_switches_it_on(monkeypatch, value, capsys):
    monkeypatch.setenv("SHELFLEDGER_DEMO", value)
    assert demo.main([]) == 2


def test_it_refuses_a_plain_http_address_that_is_not_this_machine(demo_env, capsys, owner_url):
    before = count_admins(owner_url)
    assert demo.main(["--url", "http://shop.example.com"]) == 2
    assert "http" in capsys.readouterr().err
    assert count_admins(owner_url) == before


def test_it_needs_both_database_urls(monkeypatch, capsys):
    monkeypatch.setenv("SHELFLEDGER_DEMO", "1")
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    assert demo.main([]) == 2
    assert "must both be set" in capsys.readouterr().err


def test_a_server_that_is_not_running_is_found_before_anything_is_created(
    demo_env, capsys, owner_url
):
    before = count_admins(owner_url)
    assert demo.main(["--url", "http://127.0.0.1:1"]) == 1
    assert "Cannot reach the server" in capsys.readouterr().err
    assert count_admins(owner_url) == before  # no half-made demo left behind


def test_two_step_sign_in_on_the_server_gives_a_plain_instruction(
    migrated, app_url, identity_url, capsys, demo_env
):
    strict = create_app(
        app_url,
        identity_database_url=identity_url,
        mfa_key=b"k" * 32,
        identity_settings=IdentitySettings(mfa_required_roles=frozenset({Role.ADMIN})),
    )
    with running(strict) as url:
        assert demo.main(["--url", url]) == 1
    err = capsys.readouterr().err
    assert "two-step" in err.lower() and "Traceback" not in err


class Flaky(UrllibTransport):
    """The real transport, except one path fails."""

    def __init__(self, fail_path, status=500):
        super().__init__()
        self.fail_path, self.status = fail_path, status

    def request(self, method, url, headers, body, timeout):
        if url.endswith(self.fail_path):
            if self.status == 0:
                raise TransportError
            return Response(self.status, {"code": "boom"})
        return super().request(method, url, headers, body, timeout)


class Lying(UrllibTransport):
    """The real transport, except one kind of camera answer is changed."""

    def __init__(self, marker, change):
        super().__init__()
        self.marker, self.change = marker, change

    def request(self, method, url, headers, body, timeout):
        answer = super().request(method, url, headers, body, timeout)
        if body and self.marker in body and answer.body is not None:
            return Response(answer.status, {**answer.body, **self.change})
        return answer


@pytest.mark.parametrize(
    "marker, change",
    [
        (b'"line_crossing"', {"review_opened": False}),
        (b'"shelf_sighting"', {"is_new": False}),
        (b'"cart_link_track"', {"accepted": False}),
    ],
)
def test_a_story_that_does_not_end_as_it_should_is_reported(
    server, app_url, identity_url, marker, change
):
    with pytest.raises(demo.DemoError, match="Something is wrong|did not end"):
        demo.run_demo(
            app_url, identity_url, server, transport=Lying(marker, change), out=lambda *_: None
        )


@pytest.mark.parametrize(
    "path, words",
    [
        ("/v1/admin/devices", "Registering the camera failed (HTTP 500 boom)"),
        ("/v1/carts", "Opening trolley 1 failed"),
        ("/v1/device/events", "Camera:"),
    ],
)
def test_a_failing_step_names_itself(server, app_url, identity_url, path, words):
    with pytest.raises(demo.DemoError) as caught:
        demo.run_demo(app_url, identity_url, server, transport=Flaky(path), out=lambda *_: None)
    assert words in str(caught.value)


def test_losing_the_server_midway_is_a_plain_error(server, app_url, identity_url):
    with pytest.raises(demo.DemoError, match="Cannot reach the server"):
        demo.run_demo(
            app_url, identity_url, server, transport=Flaky("/v1/carts", 0), out=lambda *_: None
        )


def test_main_prints_a_step_failure_without_a_traceback(server, demo_env, capsys, monkeypatch):
    flaky = Flaky("/v1/admin/devices")
    assert demo.main(["--url", server], transport=flaky) == 1
    err = capsys.readouterr().err
    assert err.startswith("Error: Registering the camera failed") and "Traceback" not in err


def test_main_success_exit_code_and_output(server, demo_env, capsys):
    assert demo.main(["--url", server]) == 0
    out = capsys.readouterr().out
    assert "Demo store: demo-" in out and "review needed" in out


# ------------------------------------------------------------------ the GET path of the transport


def test_get_works_and_redirects_are_not_followed():
    hits = []

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            if self.path == "/go":
                self.send_response(302)
                self.send_header("Location", "/stolen")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            raw = b'{"status":"ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    httpd = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_port}"
        t = UrllibTransport()
        ok = t.request("GET", base + "/readyz", {}, None, 5)
        assert (ok.status, ok.body) == (200, {"status": "ok"})
        moved = t.request("GET", base + "/go", {}, None, 5)
        assert moved.status == 302 and "/stolen" not in hits
    finally:
        httpd.shutdown()
