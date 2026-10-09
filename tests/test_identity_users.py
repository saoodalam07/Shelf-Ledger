"""User management by an admin, and changing your own password."""

import uuid

import pytest

from shelfledger.identity import (
    AuthenticationFailed,
    Conflict,
    InvalidInput,
    NotFound,
    PasswordPolicyError,
    PermissionDenied,
    Role,
    SessionInvalid,
)

NEW_PASSWORD = "an entirely different phrase 42"


@pytest.fixture
def admin(make_user, login):
    return login(make_user("admin")).actor


# --------------------------------------------------------------- create_user


def test_admin_creates_a_user_who_can_log_in(service, admin, store, audit_rows, db_value):
    user_id = service.create_user(
        admin, username="New.Cashier", password=NEW_PASSWORD, role="cashier", store_id=store
    )
    result = service.login("new.cashier", NEW_PASSWORD)
    assert result.actor.user_id == user_id and result.actor.role is Role.CASHIER
    stored = db_value("SELECT password_hash FROM user_account WHERE user_id = %s", user_id)
    assert stored.startswith("$argon2id$") and NEW_PASSWORD not in stored
    rows = audit_rows(user_id=admin.user_id, action="user.create")
    assert rows[0][1] == f"user_account:{user_id}" and "role=cashier" in rows[0][2]


@pytest.mark.parametrize("role", ["cashier", "floor_staff", "manager", "reviewer", "ml_engineer"])
def test_non_admin_cannot_create_users(
    service, make_user, login, store, role, db_value, audit_rows
):
    actor = login(make_user(role)).actor
    name = f"x{uuid.uuid4().hex[:8]}"
    with pytest.raises(PermissionDenied):
        service.create_user(
            actor, username=name, password=NEW_PASSWORD, role="admin", store_id=store
        )
    assert db_value("SELECT count(*) FROM user_account WHERE username = %s", name) == 0
    assert len(audit_rows(user_id=actor.user_id, action="permission.denied")) == 1


def test_admin_cannot_create_users_in_another_store(service, admin, db_value):
    name = f"x{uuid.uuid4().hex[:8]}"
    with pytest.raises(PermissionDenied):
        service.create_user(
            admin, username=name, password=NEW_PASSWORD, role="cashier", store_id="other-store"
        )
    assert db_value("SELECT count(*) FROM user_account WHERE username = %s", name) == 0


def test_create_user_rejects_bad_input(service, admin, store):
    def make(**overrides):
        args = {
            "username": f"u{uuid.uuid4().hex[:8]}",
            "password": NEW_PASSWORD,
            "role": "cashier",
            "store_id": store,
        }
        args.update(overrides)
        return service.create_user(admin, **args)

    with pytest.raises(PasswordPolicyError):
        make(password="short")
    with pytest.raises(InvalidInput):
        make(username="Bad Name!")
    with pytest.raises(InvalidInput):
        make(username="ab")
    with pytest.raises(InvalidInput):
        make(role="owner")
    with pytest.raises(PasswordPolicyError, match="username"):
        make(username="meera.khan", password="meera.khan is my name")


def test_duplicate_username_is_a_conflict(service, admin, store):
    name = f"d{uuid.uuid4().hex[:8]}"
    service.create_user(admin, username=name, password=NEW_PASSWORD, role="cashier", store_id=store)
    with pytest.raises(Conflict):
        service.create_user(
            admin, username=name.upper(), password=NEW_PASSWORD, role="manager", store_id=store
        )


# ---------------------------------------------------------------- deactivate


def test_deactivate_user_ends_sessions_and_blocks_login(
    service, admin, make_user, login, audit_rows, db_value
):
    target = make_user("cashier")
    token = login(target).token
    service.deactivate_user(admin, target.user_id, ip="198.51.100.4")
    assert db_value("SELECT active FROM user_account WHERE user_id = %s", target.user_id) is False
    with pytest.raises(SessionInvalid):
        service.authenticate_session(token)
    with pytest.raises(AuthenticationFailed):
        service.login(target.username, target.password)
    assert len(audit_rows(user_id=admin.user_id, action="user.deactivate")) == 1


def test_deactivate_twice_is_harmless(service, admin, make_user, audit_rows):
    target = make_user()
    service.deactivate_user(admin, target.user_id)
    service.deactivate_user(admin, target.user_id)
    assert len(audit_rows(user_id=admin.user_id, action="user.deactivate")) == 1


def test_cannot_deactivate_yourself(service, admin):
    with pytest.raises(Conflict):
        service.deactivate_user(admin, admin.user_id)


def test_non_admin_gets_denied_not_not_found(service, make_user, login):
    cashier = login(make_user("cashier")).actor
    with pytest.raises(PermissionDenied):
        service.deactivate_user(cashier, uuid.uuid4())


def test_unknown_user_is_not_found_for_an_admin(service, admin):
    with pytest.raises(NotFound):
        service.deactivate_user(admin, uuid.uuid4())


def test_admin_cannot_touch_users_of_another_store(service, admin, make_user, db_value):
    foreign = make_user("cashier", store_id="other-store")
    with pytest.raises(PermissionDenied):
        service.deactivate_user(admin, foreign.user_id)
    with pytest.raises(PermissionDenied):
        service.change_role(admin, foreign.user_id, "manager")
    assert db_value("SELECT active FROM user_account WHERE user_id = %s", foreign.user_id) is True
    assert (
        db_value("SELECT role FROM user_account WHERE user_id = %s", foreign.user_id) == "cashier"
    )


def test_a_store_keeps_at_least_one_active_admin(service, make_user, login):
    first, second = make_user("admin"), make_user("admin")
    actor_first, actor_second = login(first).actor, login(second).actor
    service.deactivate_user(actor_first, second.user_id)
    # actor_second logged in earlier, so it is still a valid object, but it is now the last
    # admin standing and must not be able to remove the first one's only colleague.
    with pytest.raises(Conflict):
        service.deactivate_user(actor_second, first.user_id)
    with pytest.raises(Conflict):
        service.change_role(actor_second, first.user_id, "cashier")


# --------------------------------------------------------------- change_role


def test_change_role_is_applied_and_audited(service, admin, make_user, audit_rows, db_value):
    target = make_user("cashier")
    service.change_role(admin, target.user_id, Role.REVIEWER)
    assert (
        db_value("SELECT role FROM user_account WHERE user_id = %s", target.user_id) == "reviewer"
    )
    rows = audit_rows(user_id=admin.user_id, action="user.role_change")
    assert rows[0][2] == "cashier->reviewer"


def test_change_to_same_role_does_nothing(service, admin, make_user, audit_rows):
    target = make_user("cashier")
    service.change_role(admin, target.user_id, "cashier")
    assert audit_rows(user_id=admin.user_id, action="user.role_change") == []


def test_cannot_change_own_role_or_to_an_unknown_role(service, admin, make_user):
    with pytest.raises(Conflict):
        service.change_role(admin, admin.user_id, "cashier")
    with pytest.raises(InvalidInput):
        service.change_role(admin, make_user().user_id, "owner")


def test_non_admin_cannot_change_roles(service, make_user, login):
    manager = login(make_user("manager")).actor
    target = make_user("cashier")
    with pytest.raises(PermissionDenied):
        service.change_role(manager, target.user_id, "manager")


# ----------------------------------------------------------- change_password


def test_change_password_works_and_ends_all_sessions(service, make_user, login, audit_rows):
    user = make_user()
    first, second = login(user), login(user)
    service.change_password(first.actor, user.password, NEW_PASSWORD)
    for token in (first.token, second.token):
        with pytest.raises(SessionInvalid):
            service.authenticate_session(token)
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, user.password)
    service.login(user.username, NEW_PASSWORD)
    assert len(audit_rows(user_id=user.user_id, action="password.change")) == 1


def test_change_password_needs_the_old_password(service, make_user, login, audit_rows):
    user = make_user()
    actor = login(user).actor
    with pytest.raises(AuthenticationFailed):
        service.change_password(actor, "not the old password", NEW_PASSWORD)
    service.login(user.username, user.password)  # unchanged
    assert audit_rows(user_id=user.user_id, action="password.change_failed")[0][2] == (
        "bad_old_password"
    )


def test_guessing_the_old_password_locks_the_account(service, make_user, login, audit_rows):
    user = make_user()
    actor = login(user).actor
    for _ in range(5):
        with pytest.raises(AuthenticationFailed):
            service.change_password(actor, "not the old password", NEW_PASSWORD)
    with pytest.raises(AuthenticationFailed):
        service.change_password(actor, user.password, NEW_PASSWORD)  # even the right one
    with pytest.raises(AuthenticationFailed):
        service.login(user.username, user.password)
    assert len(audit_rows(user_id=user.user_id, action="account.locked")) == 1
    assert len(audit_rows(user_id=user.user_id, action="password.change_blocked")) == 1


def test_new_password_must_meet_the_policy(service, make_user, login):
    user = make_user()
    actor = login(user).actor
    with pytest.raises(PasswordPolicyError):
        service.change_password(actor, user.password, "short")
    with pytest.raises(PasswordPolicyError, match="username"):
        service.change_password(actor, user.password, f"my name is {user.username}!!")
    service.login(user.username, user.password)  # unchanged


# ------------------------------------------------------------------------------- lists


def test_admin_lists_only_users_of_their_own_store(service, admin, make_user):
    mine = make_user("cashier")
    theirs = make_user("cashier", store_id=f"other-{uuid.uuid4().hex[:8]}")
    names = {u.username for u in service.list_users(admin)}
    assert mine.username in names and theirs.username not in names


def test_the_user_list_holds_no_password_data(service, admin):
    rows = service.list_users(admin)
    assert rows and all(not hasattr(u, "password_hash") for u in rows)
    assert set(rows[0].__dataclass_fields__) == {
        "user_id",
        "username",
        "role",
        "active",
        "created_at",
        "mfa_enabled",
    }


@pytest.mark.parametrize("role", ["cashier", "floor_staff", "manager", "reviewer", "ml_engineer"])
def test_only_admin_lists_users(service, make_user, login, role):
    actor = login(make_user(role)).actor
    with pytest.raises(PermissionDenied):
        service.list_users(actor)
