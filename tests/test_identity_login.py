"""Login, lockout and the audit trail of every login outcome."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
from conftest import GOOD_PASSWORD

from shelfledger.identity import AuthenticationFailed, Role
from shelfledger.identity import service as service_module


def test_successful_login_returns_actor_and_token(service, make_user, store):
    user = make_user("manager")
    result = service.login(user.username, user.password, ip="203.0.113.7")
    assert result.actor.user_id == user.user_id
    assert result.actor.role is Role.MANAGER
    assert result.actor.store_id == store
    assert len(result.token) >= 40


def test_username_is_case_and_space_insensitive(service, make_user):
    user = make_user()
    assert service.login(f"  {user.username.upper()} ", user.password).actor.user_id == user.user_id


def test_only_the_hash_of_the_token_is_stored(service, make_user, db_value):
    user = make_user()
    result = service.login(user.username, user.password)
    stored = db_value("SELECT token_hash FROM user_session WHERE user_id = %s", user.user_id)
    assert bytes(stored) == hashlib.sha256(result.token.encode()).digest()
    assert bytes(stored) != result.token.encode()


def test_session_expiry_follows_settings(service, make_user, clock):
    user = make_user()
    result = service.login(user.username, user.password)
    assert result.expires_at == clock.now + timedelta(hours=8)


def test_login_success_is_audited_with_ip(service, make_user, audit_rows, db_value):
    user = make_user()
    service.login(user.username, user.password, ip="203.0.113.7")
    rows = audit_rows(user_id=user.user_id, action="login.success")
    assert len(rows) == 1
    ip = db_value(
        "SELECT host(ip) FROM audit_log WHERE user_id = %s AND action = 'login.success'",
        user.user_id,
    )
    assert ip == "203.0.113.7"


def test_invalid_ip_text_does_not_break_login(service, make_user):
    user = make_user()
    service.login(user.username, user.password, ip="not-an-ip")


def test_wrong_password_unknown_user_and_inactive_look_identical(service, make_user):
    user = make_user()
    inactive = make_user(active=False)
    errors = []
    for name, password in [
        (user.username, "wrong password here"),
        ("nobody-by-this-name", "whatever password"),
        (inactive.username, inactive.password),
    ]:
        with pytest.raises(AuthenticationFailed) as caught:
            service.login(name, password)
        errors.append(str(caught.value))
    assert len(set(errors)) == 1


def test_failures_are_audited_with_the_real_reason(service, make_user, audit_rows):
    user = make_user()
    inactive = make_user(active=False)
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, "wrong password here")
    with pytest.raises(AuthenticationFailed):
        service.login(inactive.username, inactive.password)
    assert audit_rows(user_id=user.user_id, action="login.failed")[0][2] == "bad_password"
    assert audit_rows(user_id=inactive.user_id, action="login.failed")[0][2] == "inactive"


def test_unknown_user_is_audited_without_the_typed_name(service, audit_rows):
    typed = "hunter2-typed-into-the-username-box"
    before = len(audit_rows(action="login.failed", object_like="login"))
    with pytest.raises(AuthenticationFailed):
        service.login(typed, "whatever password")
    rows = audit_rows(action="login.failed", object_like="login")
    assert len(rows) == before + 1
    assert rows[-1][2] == "unknown_user" and rows[-1][3] is None
    everything = " ".join(" ".join(str(c) for c in row) for row in audit_rows())
    assert typed not in everything


@pytest.mark.parametrize("case", ["unknown", "locked", "inactive"])
def test_every_failure_path_still_does_the_password_work(
    service, make_user, clock, monkeypatch, case
):
    calls = []
    monkeypatch.setattr(service_module, "burn_time", lambda password: calls.append(password))
    user = make_user(active=case != "inactive")
    if case == "locked":
        for _ in range(5):
            with pytest.raises(AuthenticationFailed):
                service.login(user.username, "wrong password here")
        calls.clear()
    name = "ghost-user-name" if case == "unknown" else user.username
    with pytest.raises(AuthenticationFailed):
        service.login(name, GOOD_PASSWORD)
    assert calls == [GOOD_PASSWORD]


# ------------------------------------------------------------------- lockout


def _fail(service, user, times):
    for _ in range(times):
        with pytest.raises(AuthenticationFailed):
            service.login(user.username, "wrong password here")


def test_four_failures_do_not_lock_and_success_resets_the_counter(service, make_user, db_value):
    user = make_user()
    _fail(service, user, 4)
    assert (
        db_value("SELECT failed_attempts FROM user_account WHERE user_id = %s", user.user_id) == 4
    )
    service.login(user.username, user.password)
    assert (
        db_value("SELECT failed_attempts FROM user_account WHERE user_id = %s", user.user_id) == 0
    )
    _fail(service, user, 4)  # counting started again from zero, so still not locked
    service.login(user.username, user.password)


def test_fifth_failure_locks_even_for_the_right_password(service, make_user, audit_rows):
    user = make_user()
    _fail(service, user, 5)
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, user.password)
    assert len(audit_rows(user_id=user.user_id, action="account.locked")) == 1
    blocked = audit_rows(user_id=user.user_id, action="login.blocked")
    assert [r[2] for r in blocked] == ["account_locked"]


def test_lock_lasts_fifteen_minutes(service, make_user, clock):
    user = make_user()
    _fail(service, user, 5)
    clock.advance(minutes=14, seconds=59)
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, user.password)
    clock.advance(seconds=2)
    service.login(user.username, user.password)


def test_after_a_lock_ends_one_mistake_does_not_lock_again(service, make_user, clock):
    user = make_user()
    _fail(service, user, 5)
    clock.advance(minutes=16)
    _fail(service, user, 1)
    service.login(user.username, user.password)


def test_parallel_guessing_cannot_beat_the_lockout(service, make_user, db_value, audit_rows):
    user = make_user()

    def attempt(_):
        try:
            service.login(user.username, "wrong password here")
        except AuthenticationFailed:
            return "failed"
        return "logged in"

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(attempt, range(8)))
    assert outcomes == ["failed"] * 8
    assert (
        db_value("SELECT failed_attempts FROM user_account WHERE user_id = %s", user.user_id) == 5
    )
    assert len(audit_rows(user_id=user.user_id, action="login.failed")) == 5
    assert len(audit_rows(user_id=user.user_id, action="login.blocked")) == 3
