"""The two-step and temporary-password screens in a real browser (skipped without Playwright)."""

import base64
import re

import pytest
from test_ui_browser import (  # noqa: F401
    _open,
    chromium,
    dialog,
    expect,
    no_raw_keys,
    page,
    see,
    server,
    sign_in,
)

from shelfledger.identity import IdentitySettings, Role, mfa

KEY = bytes(range(64, 96))
NEW_PASSWORD = "my brand new long passphrase 64"


@pytest.fixture
def api(migrated, app_url, identity_url, clock, api_settings):
    """The app with two-step sign-in available, required for managers and admins."""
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


def secret_of(text):
    text = text.replace(" ", "").strip()
    return base64.b32decode(text + "=" * (-len(text) % 8))


def code_now(secret, clock, offset=0):
    return mfa.code_for_step(secret, mfa.step_at(clock.now.timestamp()) + offset)


@pytest.fixture
def enrolled(client, clock):
    """Set up two-step sign-in for a user over the API: returns (secret, recovery codes)."""

    def _enrol(user):
        login = client.post(
            "/v1/auth/login", json={"username": user.username, "password": user.password}
        )
        head = {"Authorization": f"Bearer {login.json()['token']}"}
        setup = client.post("/v1/me/mfa/setup", headers=head, json={"password": user.password})
        secret = secret_of(setup.json()["secret"])
        done = client.post(
            "/v1/me/mfa/confirm", headers=head, json={"code": code_now(secret, clock)}
        )
        clock.advance(seconds=30)
        return secret, done.json()["recovery_codes"]

    return _enrol


def sign_in_with_code(page, user, secret, clock, password=None):
    page.fill("#username", user.username)
    page.fill("#password", password or user.password)
    page.get_by_role("button", name="Sign in").click()
    page.locator("#code").wait_for()
    page.fill("#code", code_now(secret, clock))
    page.get_by_role("button", name="Sign in").click()
    page.wait_for_selector("header.top")


# ------------------------------------------------------------------- the forced setup


def test_a_manager_must_set_up_two_step_before_seeing_any_screen(page, make_user, clock):
    user = make_user("manager")
    page.fill("#username", user.username)
    page.fill("#password", user.password)
    page.get_by_role("button", name="Sign in").click()
    see(page, "Your role needs two-step sign-in")
    assert page.locator("nav.nav").count() == 0  # no menu until it is on
    page.evaluate("location.hash = '#/cases'")
    see(page, "Step 1: confirm your password")  # still the setup, the hash changes nothing
    # a wrong password is refused, nothing starts
    page.fill("#sec-pw", "not the password at all")
    page.get_by_role("button", name="Start setup").click()
    see(page, "That password is not right.")
    page.fill("#sec-pw", user.password)
    page.get_by_role("button", name="Start setup").click()
    see(page, "Step 2: add it to your app")
    key = page.locator("pre.secret").inner_text()
    secret = secret_of(key)
    assert (
        page.get_by_role("link", name="Open in my authenticator app")
        .get_attribute("href")
        .startswith("otpauth://totp/ShelfLedger")
    )
    # a wrong code does not turn it on
    page.fill("#sec-code", "000000" if code_now(secret, clock) != "000000" else "000001")
    page.get_by_role("button", name="Turn on").click()
    see(page, "That code did not work.")
    page.fill("#sec-code", code_now(secret, clock))
    page.get_by_role("button", name="Turn on").click()
    see(page, "Your recovery codes")
    codes = page.locator("ul.codes li").all_inner_texts()
    assert len(codes) == 8 and all(re.fullmatch(r"[a-z2-9]{5}-[a-z2-9]{5}", c) for c in codes)
    done = page.get_by_role("button", name="Continue")
    assert done.is_disabled()  # not until they say the codes are saved
    page.get_by_label("I have saved these codes").check()
    done.click()
    page.locator("nav.nav a").first.wait_for()
    assert page.locator("nav.nav a").all_inner_texts()[:2] == ["Review cases", "Rack alerts"]
    # the key and the codes are not left in browser storage
    stored = page.evaluate("JSON.stringify([sessionStorage, localStorage])")
    for secret_bit in [key.replace(" ", ""), codes[0], user.password]:
        assert secret_bit not in stored


def test_signing_in_afterwards_asks_for_the_code(page, make_user, enrolled, clock):
    user = make_user("manager")
    secret, _ = enrolled(user)
    page.fill("#username", user.username)
    page.fill("#password", user.password)
    page.get_by_role("button", name="Sign in").click()
    see(page, "Your password is right. Now type the code")
    assert page.locator("#password").input_value() == user.password  # kept for the next try
    page.fill("#code", "000000" if code_now(secret, clock) != "000000" else "000001")
    page.get_by_role("button", name="Sign in").click()
    see(page, "That code did not work.")
    assert page.locator("#code").input_value() == ""
    page.fill("#code", code_now(secret, clock))
    page.get_by_role("button", name="Sign in").click()
    page.wait_for_selector("header.top")
    see(page, "Review cases")
    assert page.evaluate("sessionStorage.getItem('sl-token')")


def test_a_wrong_password_does_not_show_the_code_box(page, make_user, enrolled):
    user = make_user("manager")
    enrolled(user)
    page.fill("#username", user.username)
    page.fill("#password", "not the password at all")
    page.get_by_role("button", name="Sign in").click()
    see(page, "Wrong username or password.")
    assert page.locator("#code").is_hidden()


def test_a_recovery_code_signs_in_from_the_screen(page, make_user, enrolled):
    user = make_user("manager")
    _, codes = enrolled(user)
    page.fill("#username", user.username)
    page.fill("#password", user.password)
    page.get_by_role("button", name="Sign in").click()
    page.locator("#code").wait_for()
    page.fill("#code", codes[0])
    page.get_by_role("button", name="Sign in").click()
    page.wait_for_selector("header.top")
    page.get_by_role("link", name="Two-step").click()
    see(page, "7 recovery codes left")


# ----------------------------------------------------------------- your own settings


def test_a_cashier_turns_two_step_on_and_off_from_the_screen(page, make_user, clock):
    user = make_user("cashier")
    sign_in(page, user)
    page.get_by_role("link", name="Two-step").click()
    see(page, "Step 1: confirm your password")
    assert page.get_by_text("must keep two-step sign-in on").count() == 0  # optional for cashiers
    page.fill("#sec-pw", user.password)
    page.get_by_role("button", name="Start setup").click()
    secret = secret_of(page.locator("pre.secret").inner_text())
    page.fill("#sec-code", code_now(secret, clock))
    page.get_by_role("button", name="Turn on").click()
    page.get_by_label("I have saved these codes").check()
    page.get_by_role("button", name="Continue").click()
    see(page, "Two-step sign-in is on")
    see(page, "8 recovery codes left")
    clock.advance(seconds=30)
    page.get_by_role("button", name="Turn off").click()
    box = dialog(page)
    box.locator("#f-password").fill(user.password)
    box.locator("#f-code").fill(code_now(secret, clock))
    box.get_by_role("button", name="Turn off").click()
    see(page, "Two-step sign-in is off.")
    see(page, "Step 1: confirm your password")


def test_a_manager_cannot_turn_it_off_from_the_screen(page, make_user, enrolled, clock):
    user = make_user("manager")
    secret, _ = enrolled(user)
    sign_in_with_code(page, user, secret, clock)
    page.get_by_role("link", name="Two-step").click()
    see(page, "Two-step sign-in is on")
    see(page, "Your role must keep two-step sign-in on.")
    assert page.get_by_role("button", name="Turn off").count() == 0
    assert page.get_by_role("button", name="Get new recovery codes").count() == 1


def test_new_recovery_codes_replace_the_old_ones_on_screen(page, make_user, enrolled, clock):
    user = make_user("manager")
    secret, old = enrolled(user)
    sign_in_with_code(page, user, secret, clock)
    page.get_by_role("link", name="Two-step").click()
    clock.advance(seconds=30)
    page.get_by_role("button", name="Get new recovery codes").click()
    box = dialog(page)
    box.locator("#f-password").fill(user.password)
    box.locator("#f-code").fill(code_now(secret, clock))
    box.get_by_role("button", name="Get new recovery codes").click()
    see(page, "Your recovery codes")
    fresh = page.locator("ul.codes li").all_inner_texts()
    assert len(fresh) == 8 and not set(fresh) & set(old)


# --------------------------------------------------------------- admin: reset and temporary


@pytest.fixture
def boss(make_user, enrolled):
    user = make_user("admin")
    secret, _ = enrolled(user)
    return user, secret


def test_an_admin_resets_a_password_and_the_person_chooses_their_own(
    page, chromium, server, boss, make_user, clock
):
    admin, secret = boss
    cashier = make_user("cashier")
    sign_in_with_code(page, admin, secret, clock)
    see(page, cashier.username)
    row = page.get_by_role("row").filter(has_text=cashier.username)
    row.get_by_role("button", name="Reset password").click()
    box = dialog(page)
    see(page, "They get a temporary password")
    box.get_by_role("button", name="Reset password").click()
    see(page, f"Temporary password for {cashier.username}")
    temp = page.locator("pre.secret").inner_text().strip()
    assert re.fullmatch(r"[a-z2-9]{4}(-[a-z2-9]{4}){3}", temp)
    page.get_by_role("button", name="Close").click()
    assert temp not in page.locator("main").inner_text()  # gone once closed
    # the person signs in with it and is held at the password step
    other = _open(chromium, server)
    try:
        sign_in(other, cashier, temp)
        see(other, "Choose your own password")
        assert other.locator("nav.nav").count() == 0
        other.fill("#gate-old", temp)
        other.fill("#gate-new", NEW_PASSWORD)
        other.fill("#gate-again", NEW_PASSWORD + "x")
        other.get_by_role("button", name="Change password").click()
        see(other, "The two new passwords are not the same.")
        other.fill("#gate-again", NEW_PASSWORD)
        other.get_by_role("button", name="Change password").click()
        see(other, "Password changed. Please sign in again.")
        sign_in(other, cashier, NEW_PASSWORD)
        see(other, "Trolleys")
        assert not other.problems, other.problems
    finally:
        other.context.close()


def test_a_wrong_temporary_password_is_explained(page, chromium, server, boss, make_user, clock):
    admin, secret = boss
    cashier = make_user("cashier")
    sign_in_with_code(page, admin, secret, clock)
    page.get_by_role("row").filter(has_text=cashier.username).get_by_role(
        "button", name="Reset password"
    ).click()
    dialog(page).get_by_role("button", name="Reset password").click()
    temp = page.locator("pre.secret").inner_text().strip()
    page.get_by_role("button", name="Close").click()
    other = _open(chromium, server)
    try:
        sign_in(other, cashier, temp)
        see(other, "Choose your own password")
        other.fill("#gate-old", "not the temporary one")
        other.fill("#gate-new", NEW_PASSWORD)
        other.fill("#gate-again", NEW_PASSWORD)
        other.get_by_role("button", name="Change password").click()
        see(other, "The temporary password is not right")
    finally:
        other.context.close()


def test_a_person_added_by_an_admin_must_choose_their_own_password(
    page, chromium, server, boss, clock
):
    admin, secret = boss
    sign_in_with_code(page, admin, secret, clock)
    page.get_by_role("button", name="Add person").click()
    box = dialog(page)
    box.locator("#f-username").fill("fresh.cashier.ui")
    box.locator("#f-password").fill("typed by the admin 4242")
    box.get_by_role("button", name="Add person").click()
    see(page, "Person added.")
    other = _open(chromium, server)
    try:
        other.fill("#username", "fresh.cashier.ui")
        other.fill("#password", "typed by the admin 4242")
        other.get_by_role("button", name="Sign in").click()
        see(other, "Choose your own password")
    finally:
        other.context.close()


def test_the_reset_two_step_button_is_only_for_people_who_have_it_on(
    page, boss, make_user, enrolled, clock
):
    admin, secret = boss
    on, off = make_user("cashier"), make_user("cashier")
    enrolled(on)
    sign_in_with_code(page, admin, secret, clock)
    see(page, on.username)
    assert (
        page.get_by_role("row")
        .filter(has_text=on.username)
        .get_by_role("button", name="Reset two-step")
        .count()
        == 1
    )
    assert (
        page.get_by_role("row")
        .filter(has_text=off.username)
        .get_by_role("button", name="Reset two-step")
        .count()
        == 0
    )
    page.get_by_role("row").filter(has_text=on.username).get_by_role(
        "button", name="Reset two-step"
    ).click()
    dialog(page).get_by_role("button", name="Reset two-step").click()
    see(page, "Two-step sign-in reset.")
    gone = (
        page.get_by_role("row")
        .filter(has_text=on.username)
        .get_by_role("button", name="Reset two-step")
    )
    expect(gone).to_have_count(0)


def test_an_admin_who_has_not_set_up_two_step_sees_only_the_setup(page, make_user):
    admin = make_user("admin")
    sign_in(page, admin)
    see(page, "Your role needs two-step sign-in")
    assert page.get_by_text("Add person").count() == 0  # the People screen is not reachable


def test_the_new_screens_speak_roman_urdu_with_no_raw_keys(page, make_user, boss, clock):
    manager = make_user("manager")
    page.get_by_role("button", name="Roman Urdu").click()
    page.fill("#username", manager.username)
    page.fill("#password", manager.password)
    page.get_by_role("button", name="Login").click()
    see(page, "Aap ke role ke liye 2-step login zaroori hai")
    no_raw_keys(page)
    page.fill("#sec-pw", manager.password)
    page.get_by_role("button", name="Setup shuru karein").click()
    see(page, "Qadam 2: apni app mein jorein")
    no_raw_keys(page)
