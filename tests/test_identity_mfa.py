"""Two-step sign-in: setting it up, signing in with it, replay and lockout, recovery codes,
admin reset, and the rule that a role which needs it can do nothing until it is on."""

import base64

import pytest

from shelfledger.identity import (
    AuthenticationFailed,
    Conflict,
    IdentityService,
    IdentitySettings,
    InvalidInput,
    MfaRequired,
    Permission,
    PermissionDenied,
    Role,
    SessionInvalid,
    SetupRequired,
    connect_with,
    mfa,
)

KEY = bytes(range(32))
REQUIRED = frozenset({Role.MANAGER, Role.ADMIN})


@pytest.fixture
def svc(migrated, identity_url, clock) -> IdentityService:
    """The identity service with two-step sign-in available and required for managers/admins."""
    return IdentityService(
        connect_with(identity_url),
        clock=clock,
        mfa_key=KEY,
        settings=IdentitySettings(mfa_required_roles=REQUIRED),
    )


def secret_of(setup) -> bytes:
    text = setup.secret.replace(" ", "")
    return base64.b32decode(text + "=" * (-len(text) % 8))


def code_now(secret: bytes, clock, offset=0) -> str:
    return mfa.code_for_step(secret, mfa.step_at(clock.now.timestamp()) + offset)


@pytest.fixture
def enrolled(svc, make_user, clock):
    """A cashier with two-step sign-in on: (user, secret, recovery codes)."""

    def _make(role="cashier"):
        user = make_user(role)
        actor = svc.login(user.username, user.password).actor
        setup = svc.mfa_begin(actor, user.password)
        secret = secret_of(setup)
        codes = svc.mfa_confirm(actor, code_now(secret, clock))
        clock.advance(seconds=30)  # the enrolment code is used up; the next login needs a new one
        return user, secret, codes

    return _make


# ----------------------------------------------------------------------------- setting up


def test_setup_gives_a_secret_and_a_link_and_changes_nothing_yet(svc, make_user, db_value):
    user = make_user()
    actor = svc.login(user.username, user.password).actor
    setup = svc.mfa_begin(actor, user.password)
    assert len(secret_of(setup)) == 20
    assert (
        setup.uri.startswith("otpauth://totp/") and mfa.secret_text(secret_of(setup)) in setup.uri
    )
    assert (
        db_value("SELECT mfa_enabled FROM user_account WHERE user_id = %s", user.user_id) is False
    )
    assert (
        svc.login(user.username, user.password).actor.user_id == user.user_id
    )  # still just a password
    assert svc.mfa_status(actor).enabled is False


def test_the_secret_is_stored_sealed_and_bound_to_its_owner(svc, make_user, db_value, owner_url):
    import psycopg

    user = make_user()
    actor = svc.login(user.username, user.password).actor
    secret = secret_of(svc.mfa_begin(actor, user.password))
    sealed = bytes(db_value("SELECT secret_sealed FROM user_mfa WHERE user_id = %s", user.user_id))
    assert secret not in sealed and mfa.secret_text(secret).encode() not in sealed
    assert mfa.unseal(KEY, sealed, user.user_id.bytes) == secret
    other = make_user()
    with psycopg.connect(owner_url) as conn:  # the same bytes copied onto another person's row
        conn.execute(
            "INSERT INTO user_mfa (user_id, secret_sealed, confirmed_at) VALUES (%s, %s, now())",
            (other.user_id, sealed),
        )
        conn.execute(
            "UPDATE user_account SET mfa_enabled = true WHERE user_id = %s", (other.user_id,)
        )
    with pytest.raises(AuthenticationFailed):
        svc.login(
            other.username,
            other.password,
            code=mfa.code_for_step(secret, mfa.step_at(svc._clock().timestamp())),
        )


def test_setup_needs_the_password_and_wrong_ones_count_toward_the_lockout(
    svc, make_user, audit_rows
):
    user = make_user()
    actor = svc.login(user.username, user.password).actor
    for _ in range(5):
        with pytest.raises(AuthenticationFailed):
            svc.mfa_begin(actor, "not the password at all")
    with pytest.raises(AuthenticationFailed):  # locked now, even with the right password
        svc.mfa_begin(actor, user.password)
    assert len(audit_rows(user_id=user.user_id, action="mfa.setup_failed")) == 5
    assert audit_rows(user_id=user.user_id, action="account.locked")
    assert audit_rows(user_id=user.user_id, action="mfa.setup_blocked")


def test_setup_is_refused_when_the_system_has_no_key(make_user, identity_url, clock):
    plain = IdentityService(connect_with(identity_url), clock=clock)
    user = make_user()
    actor = plain.login(user.username, user.password).actor
    with pytest.raises(InvalidInput):
        plain.mfa_begin(actor, user.password)
    with pytest.raises(InvalidInput):
        plain.mfa_confirm(actor, "123456")


def test_a_key_of_the_wrong_size_is_refused(identity_url):
    with pytest.raises(ValueError):
        IdentityService(connect_with(identity_url), mfa_key=b"short")


def test_confirming_turns_it_on_and_gives_eight_recovery_codes(
    svc, make_user, clock, db_value, audit_rows
):
    user = make_user()
    actor = svc.login(user.username, user.password).actor
    secret = secret_of(svc.mfa_begin(actor, user.password))
    codes = svc.mfa_confirm(actor, code_now(secret, clock))
    assert len(codes) == 8 and len(set(codes)) == 8
    assert db_value("SELECT mfa_enabled FROM user_account WHERE user_id = %s", user.user_id) is True
    stored = db_value("SELECT count(*) FROM mfa_recovery_code WHERE user_id = %s", user.user_id)
    assert stored == 8
    status = svc.mfa_status(actor)
    assert status.enabled and status.recovery_codes_left == 8 and status.required is False
    assert audit_rows(user_id=user.user_id, action="mfa.enabled")
    with pytest.raises(Conflict):  # starting again while it is on
        svc.mfa_begin(actor, user.password)


def test_recovery_codes_are_stored_only_as_hashes(svc, enrolled, owner_url):
    import psycopg

    user, _, codes = enrolled()
    with psycopg.connect(owner_url) as conn:
        rows = conn.execute(
            "SELECT code_hash FROM mfa_recovery_code WHERE user_id = %s", (user.user_id,)
        ).fetchall()
    stored = {bytes(r[0]) for r in rows}
    assert stored == {mfa.recovery_digest(c) for c in codes}
    for code in codes:
        assert code.encode() not in b"".join(stored)


def test_confirm_needs_a_started_setup_and_the_right_code(svc, make_user, clock):
    user = make_user()
    actor = svc.login(user.username, user.password).actor
    with pytest.raises(Conflict):
        svc.mfa_confirm(actor, "123456")  # nothing started
    secret = secret_of(svc.mfa_begin(actor, user.password))
    good = code_now(secret, clock)
    wrong = "000000" if good != "000000" else "000001"
    with pytest.raises(AuthenticationFailed):
        svc.mfa_confirm(actor, wrong)
    assert svc.mfa_status(actor).enabled is False
    svc.mfa_confirm(actor, good)


def test_guessing_the_confirm_code_hits_the_lockout(svc, make_user, clock):
    user = make_user()
    actor = svc.login(user.username, user.password).actor
    secret = secret_of(svc.mfa_begin(actor, user.password))
    good = code_now(secret, clock)
    wrong = "000000" if good != "000000" else "000001"
    for _ in range(5):
        with pytest.raises(AuthenticationFailed):
            svc.mfa_confirm(actor, wrong)
    with pytest.raises(AuthenticationFailed):  # even the right code, while locked
        svc.mfa_confirm(actor, good)


def test_starting_again_replaces_an_unconfirmed_secret(svc, make_user, clock):
    user = make_user()
    actor = svc.login(user.username, user.password).actor
    first = secret_of(svc.mfa_begin(actor, user.password))
    second = secret_of(svc.mfa_begin(actor, user.password))
    assert first != second
    wrong = "000000" if code_now(first, clock) != "000000" else "000001"
    with pytest.raises(AuthenticationFailed):
        svc.mfa_confirm(
            actor,
            code_now(first, clock) if code_now(first, clock) != code_now(second, clock) else wrong,
        )
    svc.mfa_confirm(actor, code_now(second, clock))


# ---------------------------------------------------------------------------- signing in


def test_a_password_alone_is_not_enough_once_it_is_on(svc, enrolled, audit_rows):
    user, _, _ = enrolled()
    with pytest.raises(MfaRequired):
        svc.login(user.username, user.password)
    with pytest.raises(MfaRequired):
        svc.login(user.username, user.password, code="  ")
    assert audit_rows(user_id=user.user_id, action="login.mfa_required")


def test_a_wrong_password_never_reveals_that_it_is_on(svc, enrolled):
    user, _, _ = enrolled()
    with pytest.raises(AuthenticationFailed) as caught:
        svc.login(user.username, "not the password at all")
    assert not isinstance(caught.value, MfaRequired)


def test_the_right_code_signs_in(svc, enrolled, clock):
    user, secret, _ = enrolled()
    result = svc.login(user.username, user.password, code=code_now(secret, clock))
    assert result.actor.user_id == user.user_id
    assert svc.authenticate_session(result.token).user_id == user.user_id


def test_a_code_works_once_only(svc, enrolled, clock, audit_rows):
    user, secret, _ = enrolled()
    code = code_now(secret, clock)
    svc.login(user.username, user.password, code=code)
    with pytest.raises(AuthenticationFailed):  # the same code again, same 30 seconds
        svc.login(user.username, user.password, code=code)
    assert audit_rows(user_id=user.user_id, action="login.failed")[-1][2] == "bad_mfa_code"
    clock.advance(seconds=30)
    svc.login(user.username, user.password, code=code_now(secret, clock))


def test_an_older_code_cannot_be_used_after_a_newer_one(svc, enrolled, clock):
    user, secret, _ = enrolled()
    old = code_now(secret, clock, offset=-1)
    svc.login(user.username, user.password, code=code_now(secret, clock))
    with pytest.raises(AuthenticationFailed):
        svc.login(user.username, user.password, code=old)


def test_a_phone_a_little_fast_or_slow_still_works(svc, enrolled, clock):
    user, secret, _ = enrolled()
    svc.login(user.username, user.password, code=code_now(secret, clock, offset=1))
    clock.advance(seconds=90)
    svc.login(user.username, user.password, code=code_now(secret, clock, offset=-1))
    clock.advance(seconds=300)
    with pytest.raises(AuthenticationFailed):  # five minutes off is too far
        svc.login(user.username, user.password, code=code_now(secret, clock, offset=-10))


def test_wrong_codes_lock_the_account_like_wrong_passwords(svc, enrolled, clock, audit_rows):
    user, secret, _ = enrolled()
    good = code_now(secret, clock)
    wrong = "000000" if good != "000000" else "000001"
    for _ in range(5):
        with pytest.raises(AuthenticationFailed):
            svc.login(user.username, user.password, code=wrong)
    with pytest.raises(AuthenticationFailed):  # now even the right code is refused
        svc.login(user.username, user.password, code=good)
    assert audit_rows(user_id=user.user_id, action="account.locked")
    clock.advance(minutes=16)
    svc.login(user.username, user.password, code=code_now(secret, clock))


def test_codes_and_secrets_never_reach_the_audit_log(svc, enrolled, clock, owner_url):
    import psycopg

    user, secret, codes = enrolled()
    code = code_now(secret, clock)
    svc.login(user.username, user.password, code=code)
    svc.login(user.username, user.password, code=codes[0])
    with psycopg.connect(owner_url) as conn:
        rows = conn.execute(
            "SELECT action, object, coalesce(reason, '') FROM audit_log WHERE user_id = %s",
            (user.user_id,),
        ).fetchall()
    text = " ".join(" ".join(r) for r in rows)
    for secret_bit in [code, codes[0], mfa.secret_text(secret), user.password]:
        assert secret_bit not in text


def test_a_recovery_code_signs_in_once(svc, enrolled, clock, audit_rows):
    user, _, codes = enrolled()
    svc.login(user.username, user.password, code=codes[0].upper())  # forgiving of case
    with pytest.raises(AuthenticationFailed):
        svc.login(user.username, user.password, code=codes[0])
    svc.login(user.username, user.password, code=f" {codes[1]} ")
    used = audit_rows(user_id=user.user_id, action="mfa.recovery_used")
    assert len(used) == 2 and "7 recovery codes left" in used[0][2]
    actor = svc.login(user.username, user.password, code=codes[2]).actor
    assert svc.mfa_status(actor).recovery_codes_left == 5


def test_a_made_up_recovery_code_is_refused(svc, enrolled):
    user, _, _ = enrolled()
    with pytest.raises(AuthenticationFailed):
        svc.login(user.username, user.password, code="abcde-fghjk")
    with pytest.raises(AuthenticationFailed):
        svc.login(user.username, user.password, code="not a code")


def test_it_fails_closed_when_the_secret_cannot_be_opened(
    svc, enrolled, clock, identity_url, audit_rows
):
    user, secret, _ = enrolled()
    no_key = IdentityService(connect_with(identity_url), clock=clock)  # forgot the key setting
    with pytest.raises(AuthenticationFailed):
        no_key.login(user.username, user.password, code=code_now(secret, clock))
    other_key = IdentityService(connect_with(identity_url), clock=clock, mfa_key=b"z" * 32)
    with pytest.raises(AuthenticationFailed):
        other_key.login(user.username, user.password, code=code_now(secret, clock))
    assert audit_rows(user_id=user.user_id, action="mfa.secret_unreadable")


def test_a_recovery_code_still_works_if_the_key_is_lost(svc, enrolled, clock, identity_url):
    user, _, codes = enrolled()
    no_key = IdentityService(connect_with(identity_url), clock=clock)
    assert no_key.login(user.username, user.password, code=codes[0]).actor.user_id == user.user_id


# -------------------------------------------------------------------- turning it off again


def test_turning_it_off_needs_password_and_a_current_code(svc, enrolled, clock, audit_rows):
    user, secret, _ = enrolled()
    actor = svc.login(user.username, user.password, code=code_now(secret, clock)).actor
    clock.advance(seconds=30)
    with pytest.raises(AuthenticationFailed):
        svc.mfa_disable(actor, "not the password at all", code_now(secret, clock))
    wrong = "000000" if code_now(secret, clock) != "000000" else "000001"
    with pytest.raises(AuthenticationFailed):
        svc.mfa_disable(actor, user.password, wrong)
    svc.mfa_disable(actor, user.password, code_now(secret, clock))
    assert svc.mfa_status(actor).enabled is False
    assert svc.login(user.username, user.password).actor.user_id == user.user_id
    assert audit_rows(user_id=user.user_id, action="mfa.disabled")
    with pytest.raises(Conflict):
        svc.mfa_disable(actor, user.password, "123456")


def test_a_role_that_must_have_it_cannot_turn_it_off(svc, enrolled, clock):
    user, secret, _ = enrolled("manager")
    actor = svc.login(user.username, user.password, code=code_now(secret, clock)).actor
    clock.advance(seconds=30)
    with pytest.raises(Conflict):
        svc.mfa_disable(actor, user.password, code_now(secret, clock))
    assert svc.mfa_status(actor).required is True


def test_new_recovery_codes_replace_the_old_ones(svc, enrolled, clock):
    user, secret, old = enrolled()
    actor = svc.login(user.username, user.password, code=code_now(secret, clock)).actor
    clock.advance(seconds=30)
    new = svc.mfa_new_recovery_codes(actor, user.password, code_now(secret, clock))
    assert len(new) == 8 and not set(new) & set(old)
    with pytest.raises(AuthenticationFailed):
        svc.login(user.username, user.password, code=old[0])
    clock.advance(seconds=30)
    svc.login(user.username, user.password, code=new[0])


# ------------------------------------------------------------ a role that must have it


def test_a_manager_without_it_gets_a_session_that_can_only_finish_setup(
    svc, make_user, store, audit_rows
):
    user = make_user("manager")
    result = svc.login(user.username, user.password)
    assert result.actor.pending == ("mfa_setup",)
    assert svc.authenticate_session(result.token).pending == ("mfa_setup",)
    with pytest.raises(SetupRequired) as caught:
        svc.authorize(result.actor, Permission.CASE_VIEW, object="cases")
    assert isinstance(caught.value, PermissionDenied)
    denied = audit_rows(user_id=user.user_id, action="permission.denied")
    assert "setup pending (mfa_setup)" in denied[-1][2]
    assert svc.mfa_status(result.actor).required is True  # the setup calls themselves work


def test_setting_it_up_lifts_the_restriction_on_the_next_request(svc, make_user, clock):
    user = make_user("manager")
    first = svc.login(user.username, user.password)
    secret = secret_of(svc.mfa_begin(first.actor, user.password))
    svc.mfa_confirm(first.actor, code_now(secret, clock))
    assert svc.authenticate_session(first.token).pending == ()
    svc.authorize(svc.authenticate_session(first.token), Permission.CASE_VIEW, object="cases")


def test_admins_are_held_to_it_too_and_other_roles_are_not(svc, make_user):
    assert svc.login(*(lambda u: (u.username, u.password))(make_user("admin"))).actor.pending
    for role in ["cashier", "floor_staff", "reviewer", "ml_engineer"]:
        user = make_user(role)
        assert svc.login(user.username, user.password).actor.pending == ()


def test_every_permission_is_refused_while_setup_is_pending(svc, make_user):
    actor = svc.login(*(lambda u: (u.username, u.password))(make_user("manager"))).actor
    for permission in Permission:
        with pytest.raises(SetupRequired):
            svc.authorize(actor, permission, object="x")


# ------------------------------------------------------------------------- admin reset


@pytest.fixture
def boss(svc, make_user, clock):
    """An admin who has set up two-step sign-in and is fully signed in."""
    user = make_user("admin")
    actor = svc.login(user.username, user.password).actor
    secret = secret_of(svc.mfa_begin(actor, user.password))
    svc.mfa_confirm(actor, code_now(secret, clock))
    clock.advance(seconds=30)
    return svc.login(user.username, user.password, code=code_now(secret, clock)).actor


def test_an_admin_resets_someones_two_step_sign_in(svc, boss, enrolled, audit_rows, clock):
    user, secret, _ = enrolled()
    token = svc.login(user.username, user.password, code=code_now(secret, clock)).token
    svc.reset_mfa(boss, user.user_id)
    assert (
        svc.login(user.username, user.password).actor.user_id == user.user_id
    )  # password only again
    with pytest.raises(SessionInvalid):
        svc.authenticate_session(token)  # the old session ended
    row = audit_rows(user_id=boss.user_id, action="mfa.reset")[-1]
    assert row[1] == f"user_account:{user.user_id}"


def test_a_reset_manager_must_set_it_up_again(svc, boss, enrolled):
    user, _, _ = enrolled("manager")
    svc.reset_mfa(boss, user.user_id)
    assert svc.login(user.username, user.password).actor.pending == ("mfa_setup",)


def test_reset_is_for_admins_of_the_same_store_and_never_yourself(svc, boss, make_user, enrolled):
    stranger = make_user("cashier", store_id="another-store-x1")
    with pytest.raises(PermissionDenied):
        svc.reset_mfa(boss, stranger.user_id)
    with pytest.raises(Conflict):
        svc.reset_mfa(boss, boss.user_id)


@pytest.mark.parametrize("role", ["cashier", "floor_staff", "manager", "reviewer", "ml_engineer"])
def test_only_an_admin_can_reset(svc, make_user, enrolled, role):
    victim, _, _ = enrolled()
    user = make_user(role)
    actor = svc.login(user.username, user.password).actor
    with pytest.raises(PermissionDenied):
        svc.reset_mfa(actor, victim.user_id)


def test_the_user_list_shows_who_has_it_on(svc, boss, enrolled, make_user):
    on, _, _ = enrolled()
    off = make_user("cashier")
    by_name = {u.username: u.mfa_enabled for u in svc.list_users(boss)}
    assert by_name[on.username] is True and by_name[off.username] is False


def test_changing_the_password_keeps_two_step_on(svc, enrolled, clock):
    user, secret, _ = enrolled()
    actor = svc.login(user.username, user.password, code=code_now(secret, clock)).actor
    svc.change_password(actor, user.password, "a brand new long passphrase 77")
    clock.advance(seconds=30)
    with pytest.raises(MfaRequired):
        svc.login(user.username, "a brand new long passphrase 77")
    svc.login(user.username, "a brand new long passphrase 77", code=code_now(secret, clock))


def test_two_people_never_share_a_replay_window(svc, enrolled, clock):
    a, secret_a, _ = enrolled()
    b, secret_b, _ = enrolled()
    svc.login(a.username, a.password, code=code_now(secret_a, clock))
    svc.login(b.username, b.password, code=code_now(secret_b, clock))  # b is unaffected by a
