"""Sessions: validity, idle and absolute limits, logout, and immediate effect of changes."""

import pytest

from shelfledger.identity import Role, SessionInvalid


def test_valid_token_gives_the_actor(service, make_user, login):
    user = make_user("floor_staff")
    result = login(user)
    actor = service.authenticate_session(result.token)
    assert actor == result.actor
    assert actor.role is Role.FLOOR_STAFF


@pytest.mark.parametrize("bad", ["", "nonsense", "a" * 500, None, 12345])
def test_garbage_tokens_are_rejected(service, bad):
    with pytest.raises(SessionInvalid):
        service.authenticate_session(bad)


def test_unknown_tokens_do_not_flood_the_audit_log(service, audit_rows):
    before = len(audit_rows(action="session.rejected"))
    for i in range(5):
        with pytest.raises(SessionInvalid):
            service.authenticate_session(f"random-token-{i}")
    assert len(audit_rows(action="session.rejected")) == before


def test_idle_session_times_out_after_thirty_minutes(service, make_user, login, clock, audit_rows):
    user = make_user()
    token = login(user).token
    clock.advance(minutes=29, seconds=59)
    service.authenticate_session(token)
    clock.advance(minutes=30)
    with pytest.raises(SessionInvalid):
        service.authenticate_session(token)
    assert audit_rows(user_id=user.user_id, action="session.rejected")[0][2] == "idle_timeout"


def test_activity_keeps_a_session_alive_but_not_past_eight_hours(
    service, make_user, login, clock, audit_rows
):
    user = make_user()
    token = login(user).token
    for _ in range(16):  # 16 x 29 minutes = 7h44m, always active
        clock.advance(minutes=29)
        service.authenticate_session(token)
    clock.advance(minutes=29)  # now past 8 hours in total
    with pytest.raises(SessionInvalid):
        service.authenticate_session(token)
    assert audit_rows(user_id=user.user_id, action="session.rejected")[0][2] == "expired"


def test_logout_ends_the_session_and_is_audited(service, make_user, login, audit_rows):
    user = make_user()
    token = login(user).token
    service.logout(token)
    with pytest.raises(SessionInvalid):
        service.authenticate_session(token)
    assert len(audit_rows(user_id=user.user_id, action="logout")) == 1
    assert audit_rows(user_id=user.user_id, action="session.rejected")[0][2] == "revoked"


def test_logout_twice_or_with_junk_is_harmless(service, make_user, login, audit_rows):
    user = make_user()
    token = login(user).token
    service.logout(token)
    service.logout(token)
    service.logout("junk")
    service.logout("")
    assert len(audit_rows(user_id=user.user_id, action="logout")) == 1


def test_each_login_is_its_own_session(service, make_user, login):
    user = make_user()
    first, second = login(user).token, login(user).token
    assert first != second
    service.logout(first)
    service.authenticate_session(second)


def test_deactivated_user_loses_access_on_the_next_request(
    service, make_user, login, owner_url, audit_rows
):
    import psycopg

    user = make_user()
    token = login(user).token
    with psycopg.connect(owner_url) as conn:
        conn.execute("UPDATE user_account SET active = false WHERE user_id = %s", (user.user_id,))
    with pytest.raises(SessionInvalid):
        service.authenticate_session(token)
    assert audit_rows(user_id=user.user_id, action="session.rejected")[0][2] == "user_inactive"


def test_role_change_applies_on_the_next_request(service, make_user, login, owner_url):
    import psycopg

    user = make_user("manager")
    token = login(user).token
    assert service.authenticate_session(token).role is Role.MANAGER
    with psycopg.connect(owner_url) as conn:
        conn.execute("UPDATE user_account SET role = 'cashier' WHERE user_id = %s", (user.user_id,))
    assert service.authenticate_session(token).role is Role.CASHIER
