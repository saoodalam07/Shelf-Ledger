"""Sending events: signing, the safe network rules, and the queue."""

import base64
import json
import os
import stat
import threading
import uuid
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.asymmetric.rsa import generate_private_key

from shelfledger.identity.events import generate_device_keypair, signing_input
from shelfledger.vision import events as ev
from shelfledger.vision.sender import (
    DeviceClient,
    EventSender,
    Response,
    SenderError,
    TrackIdSource,
    TransportError,
    UrllibTransport,
    check_base_url,
    load_private_key,
    write_private_key,
)

NOW = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
DEVICE = uuid.UUID("11111111-1111-4111-8111-111111111111")


class Wire:
    """A transport that records what was sent and answers from a script."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.sent = []

    def post(self, url, headers, body, timeout):
        self.sent.append((url, headers, body, timeout))
        a = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(a, Exception):
            raise a
        return a


def ok(**body):
    return Response(200, body or {"ok": True})


class Clock:
    def __init__(self):
        self.t = 0.0
        self.now = NOW

    def mono(self):
        return self.t

    def wall(self):
        return self.now

    def advance(self, s):
        self.t += s
        self.now += timedelta(seconds=s)


def client(wire, key=None, clock=None, url="https://shop.example"):
    key = key or Ed25519PrivateKey.generate()
    clock = clock or Clock()
    return DeviceClient(url, DEVICE, key, transport=wire, clock=clock.wall), key


def sender(wire, clock=None, **kw):
    clock = clock or Clock()
    c, _ = client(wire, clock=clock)
    s = EventSender(c, clock=clock.wall, monotonic=clock.mono, sleep_jitter=lambda: 0.5, **kw)
    return s, clock


def event(clock, n=0):
    return ev.put_back(uuid.uuid4(), 1 + n % 5, None, clock.now)


# ===================================================================== signing


def test_the_signature_matches_what_the_server_checks():
    wire = Wire(ok())
    c, key = client(wire)
    c.post({"type": "track_open"})
    [(url, h, body, _)] = wire.sent
    assert url == "https://shop.example/v1/device/events"
    assert body == b'{"type":"track_open"}'
    sig = base64.urlsafe_b64decode(h["X-Signature"] + "==")
    assert len(h["X-Signature"]) == 86 and len(sig) == 64
    key.public_key().verify(
        sig, signing_input(DEVICE, int(h["X-Timestamp-Ms"]), h["X-Nonce"], body)
    )
    assert h["X-Device-Id"] == str(DEVICE)


def test_a_slow_server_cannot_hold_the_camera_forever():
    wire = Wire(ok())
    c, _ = client(wire)
    c.post({})
    assert wire.sent[0][3] == 3.0
    c2 = DeviceClient("https://shop.example", DEVICE, Ed25519PrivateKey.generate(),
                      transport=wire, timeout=1.5)  # fmt: skip
    c2.post({})
    assert wire.sent[1][3] == 1.5


def test_a_changed_body_or_other_device_breaks_the_signature():
    from cryptography.exceptions import InvalidSignature

    wire = Wire(ok())
    c, key = client(wire)
    c.post({"type": "track_open"})
    [(_, h, body, _)] = wire.sent
    sig = base64.urlsafe_b64decode(h["X-Signature"] + "==")
    ts = int(h["X-Timestamp-Ms"])
    with pytest.raises(InvalidSignature):
        key.public_key().verify(sig, signing_input(DEVICE, ts, h["X-Nonce"], body + b" "))
    with pytest.raises(InvalidSignature):
        key.public_key().verify(sig, signing_input(uuid.uuid4(), ts, h["X-Nonce"], body))


def test_every_request_gets_a_new_nonce_and_the_body_is_stable():
    wire = Wire(ok())
    c, _ = client(wire)
    c.post({"b": 1, "a": 2})
    c.post({"a": 2, "b": 1})
    assert wire.sent[0][2] == wire.sent[1][2] == b'{"a":2,"b":1}'
    assert wire.sent[0][1]["X-Nonce"] != wire.sent[1][1]["X-Nonce"]


def test_the_timestamp_comes_from_the_clock():
    wire = Wire(ok())
    c, _ = client(wire)
    c.post({})
    assert wire.sent[0][1]["X-Timestamp-Ms"] == str(int(NOW.timestamp() * 1000))


# ===================================================================== addresses


@pytest.mark.parametrize(
    "url",
    [
        "http://shop.example",
        "ftp://shop.example",
        "https://user:pw@shop.example",
        "https://shop.example?x=1",
        "https://shop.example#frag",
        "https://",
        "shop.example",
        "http://127.0.0.1.evil.example",
        "http://localhost.evil.example",
    ],
)
def test_unsafe_addresses_are_refused(url):
    with pytest.raises(SenderError):
        check_base_url(url)


@pytest.mark.parametrize(
    "url",
    [
        "https://shop.example",
        "https://shop.example/",
        "http://localhost:8000",
        "http://127.0.0.1:1",
        "http://[::1]:8000",
    ],
)
def test_safe_addresses_are_accepted(url):
    assert check_base_url(url) == url.rstrip("/")


def test_a_refused_address_does_not_build_a_client():
    with pytest.raises(SenderError):
        client(Wire(ok()), url="http://shop.example")


# ===================================================================== the key file


def test_a_key_is_written_private_and_loads_back(tmp_path):
    key = Ed25519PrivateKey.generate()
    p = tmp_path / "k.pem"
    write_private_key(p, key)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert load_private_key(p).private_bytes_raw() == key.private_bytes_raw()


def test_a_key_is_never_overwritten(tmp_path):
    p = tmp_path / "k.pem"
    write_private_key(p, Ed25519PrivateKey.generate())
    before = p.read_bytes()
    with pytest.raises(FileExistsError):
        write_private_key(p, Ed25519PrivateKey.generate())
    assert p.read_bytes() == before


@pytest.mark.skipif(os.name != "posix", reason="file modes")
@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o660, 0o666])
def test_a_key_others_can_read_is_refused(tmp_path, mode):
    p = tmp_path / "k.pem"
    write_private_key(p, Ed25519PrivateKey.generate())
    os.chmod(p, mode)
    with pytest.raises(SenderError, match="owner only"):
        load_private_key(p)


def test_a_missing_or_junk_key_is_refused_without_leaking_contents(tmp_path):
    with pytest.raises(SenderError):
        load_private_key(tmp_path / "nope.pem")
    p = tmp_path / "junk.pem"
    p.write_text("hunter2-secret")
    os.chmod(p, 0o600)
    with pytest.raises(SenderError) as err:
        load_private_key(p)
    assert "hunter2" not in str(err.value)


def test_only_ed25519_keys_are_accepted(tmp_path):
    from cryptography.hazmat.primitives import serialization

    rsa = generate_private_key(65537, 2048)
    p = tmp_path / "rsa.pem"
    p.write_bytes(
        rsa.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    os.chmod(p, 0o600)
    with pytest.raises(SenderError, match="Ed25519"):
        load_private_key(p)


def test_the_keypair_helper_and_key_file_agree(tmp_path):
    private, public = generate_device_keypair()
    p = tmp_path / "k.pem"
    write_private_key(p, private)
    from cryptography.hazmat.primitives import serialization

    raw = (
        load_private_key(p)
        .public_key()
        .public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    )
    assert raw == public


# ===================================================================== a real local server


class _Server:
    def __init__(self, behave):
        outer = self
        self.hits = []

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                outer.hits.append((self.path, self.rfile.read(n)))
                behave(self)

            def do_GET(self):
                outer.hits.append(("GET " + self.path, b""))
                behave(self)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def server():
    made = []

    def make(behave):
        s = _Server(behave)
        made.append(s)
        return s

    yield make
    for s in made:
        s.close()


def reply_json(h, status, body, extra=()):
    raw = json.dumps(body).encode()
    h.send_response(status)
    h.send_header("Content-Type", "application/json")
    h.send_header("Content-Length", str(len(raw)))
    for k, v in extra:
        h.send_header(k, v)
    h.end_headers()
    h.wfile.write(raw)


def real_client(url):
    return DeviceClient(url, DEVICE, Ed25519PrivateKey.generate(), transport=UrllibTransport())


def test_a_real_request_round_trips(server):
    s = server(lambda h: reply_json(h, 200, {"track_id": "abc"}))
    r = real_client(s.url).post({"type": "track_open"})
    assert (r.status, r.body) == (200, {"track_id": "abc"})
    assert s.hits == [("/v1/device/events", b'{"type":"track_open"}')]


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_a_redirect_is_not_followed(server, code):
    target = server(lambda h: reply_json(h, 200, {"ok": 1}))

    def go(h):
        h.send_response(code)
        h.send_header("Location", target.url + "/steal")
        h.send_header("Content-Length", "0")
        h.end_headers()

    first = server(go)
    r = real_client(first.url).post({"type": "track_open"})
    assert r.status == code
    assert target.hits == []  # the signed headers never went anywhere else


def test_a_huge_reply_is_cut_off_not_swallowed(server):
    big = b'{"x":"' + b"a" * 5_000_000 + b'"}'

    def go(h):
        h.send_response(200)
        h.send_header("Content-Length", str(len(big)))
        h.end_headers()
        try:
            h.wfile.write(big)
        except OSError:
            pass

    s = server(go)
    r = real_client(s.url).post({"type": "track_open"})
    assert r.status == 200 and r.body is None  # cut at the limit, so not valid JSON


def test_a_non_json_error_reply_still_gives_a_status(server):
    def go(h):
        h.send_response(502)
        h.send_header("Content-Length", "4")
        h.end_headers()
        h.wfile.write(b"oops")

    s = server(go)
    r = real_client(s.url).post({})
    assert (r.status, r.body) == (502, None)


def test_retry_after_is_read_and_junk_is_ignored(server):
    s = server(lambda h: reply_json(h, 429, {"error": "slow"}, [("Retry-After", "7")]))
    assert real_client(s.url).post({}).retry_after == 7.0
    s2 = server(lambda h: reply_json(h, 429, {"error": "slow"}, [("Retry-After", "tomorrow")]))
    assert real_client(s2.url).post({}).retry_after is None


def test_a_dead_server_is_a_transport_error():
    with pytest.raises(TransportError):
        real_client("http://127.0.0.1:1").post({})


# ===================================================================== track ids


def test_a_track_id_is_returned():
    tid = uuid.uuid4()
    c, _ = client(Wire(ok(track_id=str(tid))))
    assert TrackIdSource(c).open_track() == tid


@pytest.mark.parametrize(
    "answer",
    [
        Response(500, None),
        Response(401, {"error": "event_rejected"}),
        Response(200, {"nope": 1}),
        Response(200, {"track_id": "not-a-uuid"}),
        Response(200, None),
        TransportError(),
    ],
)
def test_a_failed_request_gives_no_id_and_a_pause(answer):
    clock = Clock()
    wire = Wire(answer)
    c, _ = client(wire, clock=clock)
    src = TrackIdSource(c, pause_s=5.0, monotonic=clock.mono)
    assert src.open_track() is None and src.failures == 1
    assert src.open_track() is None and len(wire.sent) == 1  # paused: no new request
    clock.advance(5.1)
    assert src.open_track() is None and len(wire.sent) == 2


def test_after_the_pause_it_recovers():
    clock = Clock()
    tid = uuid.uuid4()
    wire = Wire(Response(500, None), ok(track_id=str(tid)))
    c, _ = client(wire, clock=clock)
    src = TrackIdSource(c, pause_s=5.0, monotonic=clock.mono)
    assert src.open_track() is None
    clock.advance(6)
    assert src.open_track() == tid


# ===================================================================== the queue


def test_events_go_out_in_order():
    s, clock = sender(Wire(ok()))
    events = [event(clock, i) for i in range(4)]
    for e in events:
        s.submit(e)
    assert s.pump() == 4 and len(s) == 0
    sent = [json.loads(b)["quantity"] for _, _, b, _ in s._client._transport.sent]
    assert sent == [e.payload["quantity"] for e in events]


def test_pump_respects_its_limit():
    s, clock = sender(Wire(ok()))
    for i in range(5):
        s.submit(event(clock, i))
    assert s.pump(limit=2) == 2 and len(s) == 3


def test_a_network_failure_keeps_the_event_and_waits_longer_each_time():
    wire = Wire(TransportError())
    s, clock = sender(wire)
    e = event(clock)
    s.submit(e)
    assert s.pump() == 0 and len(s) == 1
    first = s._retry_at - clock.t
    assert s.pump() == 0 and len(wire.sent) == 1  # still waiting: nothing re-sent
    clock.advance(first + 0.01)
    assert s.pump() == 0 and len(wire.sent) == 2
    second = s._retry_at - clock.t
    assert second > first
    assert s.stats["network_errors"] == 2


def test_the_wait_is_capped():
    wire = Wire(TransportError())
    s, clock = sender(wire)
    s.submit(event(clock))
    for _ in range(12):
        s.pump()
        clock.advance(61)
        clock.now = NOW  # keep the event fresh: we test the pause, not the age
    assert s._backoff <= 30.0


def test_it_recovers_and_sends_the_backlog_in_order():
    wire = Wire(TransportError(), ok())
    s, clock = sender(wire)
    es = [event(clock, i) for i in range(3)]
    for e in es:
        s.submit(e)
    s.pump()
    clock.advance(5)
    assert s.pump() == 3 and len(s) == 0
    assert [json.loads(b)["quantity"] for _, _, b, _ in wire.sent[1:]] == [
        e.payload["quantity"] for e in es
    ]
    assert s._backoff == 1.0  # a success resets the pause


def test_an_event_too_old_for_the_server_is_dropped_not_sent():
    wire = Wire(ok())
    s, clock = sender(wire, max_age_s=60)
    s.submit(event(clock))
    clock.advance(61)
    s.submit(event(clock, 1))
    assert s.pump() == 1
    assert s.stats["dropped_stale"] == 1 and len(wire.sent) == 1


def test_the_queue_is_bounded_and_the_oldest_goes_first():
    wire = Wire(ok())
    s, clock = sender(wire, max_queue=3)
    es = [event(clock, i) for i in range(5)]
    for e in es:
        s.submit(e)
    assert len(s) == 3 and s.stats["dropped_overflow"] == 2
    s.pump()
    assert [json.loads(b)["quantity"] for _, _, b, _ in wire.sent] == [
        e.payload["quantity"] for e in es[2:]
    ]


def test_an_event_the_server_refuses_for_good_does_not_block_the_next():
    wire = Wire(Response(422, {"error": "bad"}), ok())
    s, clock = sender(wire)
    s.submit(event(clock, 0))
    s.submit(event(clock, 1))
    assert s.pump() == 1 and len(s) == 0
    assert s.stats["refused_data"] == 1 and s.stats["status_422"] == 1


def test_a_rejected_signature_is_counted_and_dropped():
    wire = Wire(Response(401, {"error": "event_rejected"}))
    s, clock = sender(wire)
    s.submit(event(clock))
    s.submit(event(clock, 1))
    s.pump()
    assert s.auth_failures_in_a_row == 2 and len(s) == 0
    assert s.stats["refused_auth"] == 2


def test_one_success_clears_the_auth_failure_count():
    wire = Wire(Response(401, {}), ok())
    s, clock = sender(wire)
    s.submit(event(clock))
    s.submit(event(clock, 1))
    s.pump()
    assert s.auth_failures_in_a_row == 0


def test_a_busy_server_uses_retry_after_and_keeps_the_event():
    wire = Wire(Response(429, {"error": "rate"}, 12.0), ok())
    s, clock = sender(wire)
    s.submit(event(clock))
    assert s.pump() == 0 and len(s) == 1
    assert s._retry_at - clock.t == pytest.approx(12.0)
    clock.advance(11)
    assert s.pump() == 0 and len(wire.sent) == 1
    clock.advance(1.1)
    assert s.pump() == 1


def test_a_server_error_is_retried_not_dropped():
    wire = Wire(Response(503, None), ok())
    s, clock = sender(wire)
    s.submit(event(clock))
    assert s.pump() == 0 and len(s) == 1 and s.stats["server_busy"] == 1
    clock.advance(5)
    assert s.pump() == 1


def test_a_huge_retry_after_is_capped():
    wire = Wire(Response(429, {}, 1e9), ok())
    s, clock = sender(wire)
    s.submit(event(clock))
    s.pump()
    assert s._retry_at - clock.t <= 60.0


@pytest.mark.parametrize("kw", [{"max_queue": 0}, {"max_age_s": 0}, {"max_age_s": 541}])
def test_unusable_queue_settings_are_refused(kw):
    c, _ = client(Wire(ok()))
    with pytest.raises(SenderError):
        EventSender(c, **kw)


def test_submitting_from_two_threads_loses_nothing():
    s, clock = sender(Wire(ok()))
    es = [event(clock, i) for i in range(200)]

    def push(chunk):
        for e in chunk:
            s.submit(e)

    ts = [threading.Thread(target=push, args=(es[i::2],)) for i in range(2)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(s) == 200
