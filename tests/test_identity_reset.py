"""An admin issues a temporary password; the person must choose their own before anything else."""

from datetime import timedelta

import pytest

from shelfledger.identity import (
    AuthenticationFailed,
    Conflict,
    NotFound,
    PasswordPolicyError,
    Permission,
    PermissionDenied,
    SessionInvalid,
    SetupRequired,
)
from shelfledger.identity.passwords import generate_temporary_password, validate_password

NEW_PASSWORD = "my very own long passphrase 58"


@pytest.fixture
def admin(make_user, login):
    return login(make_user("admin")).actor


# ----------------------------------------------------------------------- the generator


def test_temporary_passwords_are_random_readable_and_acceptable_to_the_policy():
    seen = {generate_temporary_password("someone") for _ in range(200)}
    assert len(seen) == 200
    for text in seen:
        assert len(text) == 19 and text.count("-") == 3
        assert not set(text) & set("01lioOIL")
        validate_password(text, "someone")


def test_a_temporary_password_never_contains_the_username():
    for _ in range(300):
        assert "abc" not in generate_temporary_password("abc")


# ------------------------------------------------------------------------------ reset


def test_reset_gives_a_working_one_time_password_once(
    service, admin, make_user, login, audit_rows, db_value
):
    user = make_user("cashier")
    temp = service.reset_password(admin, user.user_id)
    assert temp.expires_at == service._clock() + timedelta(hours=24)
    stored = db_value("SELECT password_hash FROM user_account WHERE user_id = %s", user.user_id)
    assert stored.startswith("$argon2id$") and temp.password not in stored
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, user.password)  # the old password is gone
    result = service.login(user.username, temp.password)
    assert result.actor.pending == ("password_change",)
    row = audit_rows(user_id=admin.user_id, action="password.reset")[-1]
    assert row[1] == f"user_account:{user.user_id}" and temp.password not in row[2]


def test_until_they_choose_their_own_nothing_else_works(service, admin, make_user):
    user = make_user("manager")
    temp = service.reset_password(admin, user.user_id)
    actor = service.login(user.username, temp.password).actor
    assert service.authenticate_session(service.login(user.username, temp.password).token).pending
    for permission in Permission:
        with pytest.raises(SetupRequired):
            service.authorize(actor, permission, object="x")


def test_choosing_their_own_password_ends_the_restriction(service, admin, make_user, login):
    user = make_user("cashier")
    temp = service.reset_password(admin, user.user_id)
    session = service.login(user.username, temp.password)
    service.change_password(session.actor, temp.password, NEW_PASSWORD)
    with pytest.raises(SessionInvalid):
        service.authenticate_session(session.token)  # signing in again is required
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, temp.password)
    fresh = service.login(user.username, NEW_PASSWORD)
    assert fresh.actor.pending == ()
    service.authorize(fresh.actor, Permission.CART_VIEW, object="carts")


def test_the_temporary_password_cannot_be_kept(service, admin, make_user):
    user = make_user("cashier")
    temp = service.reset_password(admin, user.user_id)
    actor = service.login(user.username, temp.password).actor
    with pytest.raises(PasswordPolicyError):
        service.change_password(actor, temp.password, temp.password)


def test_nobody_may_reuse_their_current_password_as_the_new_one(service, make_user, login):
    user = make_user()
    actor = login(user).actor
    with pytest.raises(PasswordPolicyError):
        service.change_password(actor, user.password, user.password)


def test_an_unused_temporary_password_expires(service, admin, make_user, clock, audit_rows):
    user = make_user("cashier")
    temp = service.reset_password(admin, user.user_id)
    clock.advance(hours=23, minutes=59)
    service.login(user.username, temp.password)
    clock.advance(minutes=2)
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, temp.password)
    reasons = [r[2] for r in audit_rows(user_id=user.user_id, action="login.failed")]
    assert "temporary_password_expired" in reasons
    service.reset_password(admin, user.user_id)  # the admin can simply issue another


def test_reset_ends_sessions_and_lifts_a_lockout(service, admin, make_user, login, clock):
    user = make_user("cashier")
    token = login(user).token
    for _ in range(5):
        with pytest.raises(AuthenticationFailed):
            service.login(user.username, "not the password at all")
    temp = service.reset_password(admin, user.user_id)
    with pytest.raises(SessionInvalid):
        service.authenticate_session(token)
    assert service.login(user.username, temp.password).actor.user_id == user.user_id


def test_reset_is_refused_for_yourself_strangers_stopped_and_unknown_accounts(
    service, admin, make_user
):
    with pytest.raises(Conflict):
        service.reset_password(admin, admin.user_id)
    stranger = make_user("cashier", store_id="another-store-r1")
    with pytest.raises(PermissionDenied):
        service.reset_password(admin, stranger.user_id)
    stopped = make_user("cashier", active=False)
    with pytest.raises(Conflict):
        service.reset_password(admin, stopped.user_id)
    import uuid

    with pytest.raises(NotFound):
        service.reset_password(admin, uuid.uuid4())


@pytest.mark.parametrize("role", ["cashier", "floor_staff", "manager", "reviewer", "ml_engineer"])
def test_only_an_admin_can_reset_a_password(service, make_user, login, role):
    victim = make_user("cashier")
    actor = login(make_user(role)).actor
    with pytest.raises(PermissionDenied):
        service.reset_password(actor, victim.user_id)
    with pytest.raises(AuthenticationFailed):  # and the victim's password is untouched
        service.login(victim.username, "not the password at all")
    service.login(victim.username, victim.password)


# ------------------------------------------------------------------ new users (temporary)


def test_a_user_created_with_a_temporary_password_must_choose_their_own(service, admin, store):
    password = "typed in by the admin 4321"
    service.create_user(
        admin,
        username="fresh.hire",
        password=password,
        role="cashier",
        store_id=store,
        temporary=True,
    )
    result = service.login("fresh.hire", password)
    assert result.actor.pending == ("password_change",)
    service.change_password(result.actor, password, NEW_PASSWORD)
    assert service.login("fresh.hire", NEW_PASSWORD).actor.pending == ()


def test_a_normal_created_user_is_not_restricted(service, admin, store):
    service.create_user(
        admin, username="regular.hire", password=NEW_PASSWORD, role="cashier", store_id=store
    )
    assert service.login("regular.hire", NEW_PASSWORD).actor.pending == ()


def test_a_new_temporary_user_expires_too(service, admin, store, clock):
    service.create_user(
        admin,
        username="late.hire",
        password=NEW_PASSWORD,
        role="cashier",
        store_id=store,
        temporary=True,
    )
    clock.advance(hours=25)
    with pytest.raises(AuthenticationFailed):
        service.login("late.hire", NEW_PASSWORD)
