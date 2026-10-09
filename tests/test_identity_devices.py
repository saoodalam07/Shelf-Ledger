"""Device registration and signed events: genuine, fresh and single-use."""

import uuid
from dataclasses import replace
from datetime import timedelta

import psycopg
import pytest

from shelfledger.identity import (
    Conflict,
    EventRejected,
    InvalidInput,
    NotFound,
    PermissionDenied,
    generate_device_keypair,
    sign_event,
)

PAYLOAD = b'{"lane":"R4","count_before":10,"count_after":9}'


@pytest.fixture
def admin(make_user, login):
    return login(make_user("admin")).actor


@pytest.fixture
def camera(service, admin):
    """A registered camera: (device_id, private key)."""
    private, public = generate_device_keypair()
    device_id = service.register_device(
        admin, name=f"cam-{uuid.uuid4().hex[:8]}", device_type="camera", public_key=public
    )
    return device_id, private


def _reason(audit_rows, device_id):
    return [r[2] for r in audit_rows(action="event.rejected", object_like=f"device:{device_id}")]


# ------------------------------------------------------------- registration


def test_admin_registers_a_device_and_it_is_audited(service, admin, audit_rows):
    _, public = generate_device_keypair()
    device_id = service.register_device(
        admin, name=f"cam-{uuid.uuid4().hex[:8]}", device_type="camera", public_key=public
    )
    rows = audit_rows(user_id=admin.user_id, action="device.register")
    assert rows[0][1] == f"device:{device_id}"


@pytest.mark.parametrize("role", ["cashier", "floor_staff", "manager", "reviewer", "ml_engineer"])
def test_only_admin_registers_or_revokes_devices(service, make_user, login, camera, role):
    actor = login(make_user(role)).actor
    _, public = generate_device_keypair()
    with pytest.raises(PermissionDenied):
        service.register_device(actor, name="sneaky", device_type="camera", public_key=public)
    with pytest.raises(PermissionDenied):
        service.revoke_device(actor, camera[0])


def test_registration_rejects_bad_input(service, admin):
    _, public = generate_device_keypair()
    ok = {"name": f"cam-{uuid.uuid4().hex[:8]}", "device_type": "camera", "public_key": public}
    with pytest.raises(InvalidInput):
        service.register_device(admin, **{**ok, "public_key": b"too short"})
    with pytest.raises(InvalidInput):
        service.register_device(admin, **{**ok, "public_key": "a" * 32})
    with pytest.raises(InvalidInput):
        service.register_device(admin, **{**ok, "device_type": "toaster"})
    with pytest.raises(InvalidInput):
        service.register_device(admin, **{**ok, "name": ""})


def test_duplicate_device_name_is_a_conflict(service, admin):
    _, public = generate_device_keypair()
    name = f"cam-{uuid.uuid4().hex[:8]}"
    service.register_device(admin, name=name, device_type="camera", public_key=public)
    with pytest.raises(Conflict):
        service.register_device(admin, name=name, device_type="camera", public_key=public)


def test_revoking_an_unknown_device_is_not_found(service, admin):
    with pytest.raises(NotFound):
        service.revoke_device(admin, uuid.uuid4())


# ----------------------------------------------------------- genuine events


def test_genuine_event_is_accepted(service, camera, clock):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now)
    verified = service.verify_event(event)
    assert verified.payload == PAYLOAD
    assert verified.device_id == device_id
    assert abs((verified.ts - clock.now).total_seconds()) < 0.01


def test_altered_payload_is_rejected(service, camera, clock, audit_rows):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(replace(event, payload=PAYLOAD.replace(b"9", b"10")))
    assert caught.value.reason == "bad_signature"
    assert _reason(audit_rows, device_id) == ["bad_signature"]


def test_altered_time_is_rejected(service, camera, clock):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(replace(event, ts_ms=event.ts_ms + 1))
    assert caught.value.reason == "bad_signature"


def test_altered_nonce_is_rejected(service, camera, clock):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(replace(event, nonce="another-valid-nonce-0001"))
    assert caught.value.reason == "bad_signature"


def test_event_signed_with_someone_elses_key_is_rejected(service, camera, clock):
    device_id, _ = camera
    stranger_key, _ = generate_device_keypair()
    with pytest.raises(EventRejected) as caught:
        service.verify_event(sign_event(stranger_key, device_id, PAYLOAD, now=clock.now))
    assert caught.value.reason == "bad_signature"


def test_event_cannot_be_moved_to_another_device(service, admin, camera, clock):
    device_a, key_a = camera
    _, public_b = generate_device_keypair()
    device_b = service.register_device(
        admin, name=f"cam-{uuid.uuid4().hex[:8]}", device_type="camera", public_key=public_b
    )
    event = sign_event(key_a, device_a, PAYLOAD, now=clock.now)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(replace(event, device_id=device_b))
    assert caught.value.reason == "bad_signature"


def test_unknown_device_is_rejected(service, clock, audit_rows):
    key, _ = generate_device_keypair()
    ghost = uuid.uuid4()
    with pytest.raises(EventRejected) as caught:
        service.verify_event(sign_event(key, ghost, PAYLOAD, now=clock.now))
    assert caught.value.reason == "unknown_device"
    assert _reason(audit_rows, ghost) == ["unknown_device"]


def test_device_without_a_key_cannot_send_events(service, owner_url, clock):
    with psycopg.connect(owner_url) as conn:
        device_id = conn.execute(
            "INSERT INTO device_registry (device_type, name) VALUES ('camera', %s) "
            "RETURNING device_id",
            (f"nokey-{uuid.uuid4().hex[:8]}",),
        ).fetchone()[0]
    key, _ = generate_device_keypair()
    with pytest.raises(EventRejected) as caught:
        service.verify_event(sign_event(key, device_id, PAYLOAD, now=clock.now))
    assert caught.value.reason == "unknown_device"


def test_revoked_device_is_rejected(service, admin, camera, clock, audit_rows):
    device_id, key = camera
    service.verify_event(sign_event(key, device_id, PAYLOAD, now=clock.now))
    service.revoke_device(admin, device_id)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(sign_event(key, device_id, PAYLOAD, now=clock.now))
    assert caught.value.reason == "device_revoked"
    assert len(audit_rows(user_id=admin.user_id, action="device.revoke")) == 1


def test_degraded_device_is_still_accepted(service, camera, clock, owner_url):
    device_id, key = camera
    with psycopg.connect(owner_url) as conn:
        conn.execute(
            "UPDATE device_registry SET status = 'degraded' WHERE device_id = %s", (device_id,)
        )
    service.verify_event(sign_event(key, device_id, PAYLOAD, now=clock.now))


def test_expired_certificate_is_rejected(service, admin, clock):
    private, public = generate_device_keypair()
    device_id = service.register_device(
        admin,
        name=f"cam-{uuid.uuid4().hex[:8]}",
        device_type="camera",
        public_key=public,
        certificate_expiry=clock.now + timedelta(days=1),
    )
    service.verify_event(sign_event(private, device_id, PAYLOAD, now=clock.now))
    clock.advance(days=1, seconds=1)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(sign_event(private, device_id, PAYLOAD, now=clock.now))
    assert caught.value.reason == "certificate_expired"


# -------------------------------------------------------------- freshness


@pytest.mark.parametrize("offset", [-60, 60, 0])
def test_clock_difference_up_to_sixty_seconds_is_accepted(service, camera, clock, offset):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now + timedelta(seconds=offset))
    service.verify_event(event)


@pytest.mark.parametrize("offset", [-61, 61, -3600, 3600])
def test_clock_difference_over_sixty_seconds_is_rejected(service, camera, clock, offset):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now + timedelta(seconds=offset))
    with pytest.raises(EventRejected) as caught:
        service.verify_event(event)
    assert caught.value.reason == "stale_timestamp"


def test_replayed_event_is_rejected(service, camera, clock, audit_rows):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now)
    service.verify_event(event)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(event)
    assert caught.value.reason == "replay"
    assert _reason(audit_rows, device_id) == ["replay"]


def test_replay_is_still_caught_a_little_later(service, camera, clock):
    device_id, key = camera
    event = sign_event(key, device_id, PAYLOAD, now=clock.now)
    service.verify_event(event)
    clock.advance(seconds=30)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(event)
    assert caught.value.reason == "replay"


def test_two_devices_may_use_the_same_nonce(service, admin, camera, clock):
    device_a, key_a = camera
    key_b, public_b = generate_device_keypair()
    device_b = service.register_device(
        admin, name=f"cam-{uuid.uuid4().hex[:8]}", device_type="camera", public_key=public_b
    )
    nonce = "shared-nonce-0000000001"
    service.verify_event(sign_event(key_a, device_a, PAYLOAD, now=clock.now, nonce=nonce))
    service.verify_event(sign_event(key_b, device_b, PAYLOAD, now=clock.now, nonce=nonce))


def test_a_rejected_event_does_not_use_up_its_nonce(service, camera, clock, db_value):
    device_id, key = camera
    good = sign_event(key, device_id, PAYLOAD, now=clock.now, nonce="reusable-nonce-000001")
    with pytest.raises(EventRejected):
        service.verify_event(replace(good, payload=b"tampered"))
    assert db_value("SELECT count(*) FROM event_nonce WHERE device_id = %s", device_id) == 0
    service.verify_event(good)


@pytest.mark.parametrize(
    "change",
    [
        {"nonce": "short"},
        {"nonce": "has spaces and !! symbols"},
        {"nonce": "n" * 65},
        {"payload": b"x" * (256 * 1024 + 1)},
        {"payload": "not bytes"},
        {"signature": "not bytes"},
        {"ts_ms": -1},
        {"ts_ms": 2**62},
        {"ts_ms": 1.5},
    ],
)
def test_malformed_events_are_rejected_before_any_lookup(service, camera, clock, change):
    device_id, key = camera
    event = replace(sign_event(key, device_id, PAYLOAD, now=clock.now), **change)
    with pytest.raises(EventRejected) as caught:
        service.verify_event(event)
    assert caught.value.reason == "bad_format"


# ------------------------------------------------------------- housekeeping


def test_purge_removes_old_nonces_and_keeps_recent_ones(service, camera, clock, db_value):
    device_id, key = camera
    service.verify_event(sign_event(key, device_id, PAYLOAD, now=clock.now))
    clock.advance(seconds=170)
    service.verify_event(sign_event(key, device_id, PAYLOAD, now=clock.now))
    clock.advance(seconds=20)  # first nonce is now 190 s old (> 180), second only 20 s
    nonces, _ = service.purge_expired()
    assert nonces >= 1
    assert db_value("SELECT count(*) FROM event_nonce WHERE device_id = %s", device_id) == 1


def test_purge_removes_sessions_a_week_after_they_ended(service, make_user, login, clock, db_value):
    user = make_user()
    result = login(user)
    service.logout(result.token)
    clock.advance(days=6)
    service.purge_expired()
    assert db_value("SELECT count(*) FROM user_session WHERE user_id = %s", user.user_id) == 1
    clock.advance(days=2)
    service.purge_expired()
    assert db_value("SELECT count(*) FROM user_session WHERE user_id = %s", user.user_id) == 0


def test_purge_keeps_live_sessions(service, make_user, login, clock, db_value):
    user = make_user()
    login(user)
    clock.advance(hours=7)
    service.purge_expired()
    assert db_value("SELECT count(*) FROM user_session WHERE user_id = %s", user.user_id) == 1


# ------------------------------------------------------------------- a device has a store


def test_a_device_registered_with_a_store_reports_it(service, admin, clock):
    private, public = generate_device_keypair()
    device_id = service.register_device(
        admin,
        name=f"cam-{uuid.uuid4().hex[:8]}",
        device_type="camera",
        public_key=public,
        store_id=admin.store_id,
    )
    verified = service.verify_event(sign_event(private, device_id, PAYLOAD, now=clock.now))
    assert verified.store_id == admin.store_id and verified.device_type == "camera"


def test_a_device_without_a_store_reports_none(service, camera, clock):
    device_id, key = camera
    verified = service.verify_event(sign_event(key, device_id, PAYLOAD, now=clock.now))
    assert verified.store_id is None


def test_an_admin_cannot_register_a_device_for_another_store(service, admin, audit_rows):
    _, public = generate_device_keypair()
    with pytest.raises(PermissionDenied):
        service.register_device(
            admin, name="elsewhere", device_type="camera", public_key=public, store_id="other-shop"
        )


@pytest.mark.parametrize("bad", ["", "a b", "x" * 40, "a;b"])
def test_a_badly_formed_store_is_invalid_input(service, admin, bad):
    _, public = generate_device_keypair()
    with pytest.raises((InvalidInput, PermissionDenied)):
        service.register_device(
            admin, name="odd", device_type="camera", public_key=public, store_id=bad
        )


def test_an_admin_cannot_revoke_a_device_of_another_store(service, admin, make_user, login, clock):
    other = login(make_user("admin", store_id=f"other-{uuid.uuid4().hex[:8]}")).actor
    _, public = generate_device_keypair()
    device_id = service.register_device(
        other,
        name=f"cam-{uuid.uuid4().hex[:8]}",
        device_type="camera",
        public_key=public,
        store_id=other.store_id,
    )
    with pytest.raises(PermissionDenied):
        service.revoke_device(admin, device_id)
    service.revoke_device(other, device_id)


def test_admin_lists_devices_of_their_own_store_without_keys(service, admin, make_user, login):
    other = login(make_user("admin", store_id=f"other-{uuid.uuid4().hex[:8]}")).actor
    _, public = generate_device_keypair()
    mine = service.register_device(
        admin,
        name=f"cam-{uuid.uuid4().hex[:8]}",
        device_type="camera",
        public_key=public,
        store_id=admin.store_id,
    )
    theirs = service.register_device(
        other,
        name=f"cam-{uuid.uuid4().hex[:8]}",
        device_type="camera",
        public_key=public,
        store_id=other.store_id,
    )
    ids = {d.device_id for d in service.list_devices(admin)}
    assert mine in ids and theirs not in ids
    assert all(not hasattr(d, "public_key") for d in service.list_devices(admin))


@pytest.mark.parametrize("role", ["cashier", "floor_staff", "manager", "reviewer", "ml_engineer"])
def test_only_admin_lists_devices(service, make_user, login, role):
    actor = login(make_user(role)).actor
    with pytest.raises(PermissionDenied):
        service.list_devices(actor)
