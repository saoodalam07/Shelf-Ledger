"""The screens in a real browser, against a real server and database.

These tests need Playwright and a Chromium. They are skipped when either is missing:
    pip install playwright && playwright install chromium
Set CHROMIUM_PATH to use a Chromium that is already installed. They fail on any script error or
content-security-policy violation the browser reports, so a blocked script cannot hide.
"""

import os
import re
import socket
import threading
import time
import uuid
from base64 import urlsafe_b64encode
from types import SimpleNamespace

import pytest

from shelfledger.identity import generate_device_keypair
from shelfledger.ledger import Candidate

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect

RAW_KEY = re.compile(
    r"\b(?:nav|cart|carts|cases|cstate|astate|alerts|racks|stock|users|devices|dtype|dstate|"
    r"line|err|login|pw|role|state|outcome|res|src|sec|gate)\.[A-Za-z_.]+\b"
)


# ---------------------------------------------------------------------------- fixtures


@pytest.fixture
def server(api):
    import uvicorn

    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    srv = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    assert srv.started, "the test server did not start"
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    thread.join(10)


@pytest.fixture
def chromium():
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(executable_path=os.environ.get("CHROMIUM_PATH") or None)
        except Exception as error:  # no browser installed here
            pytest.skip(f"no Chromium available: {str(error)[:80]}")
        yield browser
        browser.close()


def _open(chromium, server, width=1200, height=900):
    context = chromium.new_context(viewport={"width": width, "height": height}, locale="en-GB")
    page = context.new_page()
    page.problems = []

    def on_console(message):
        text = message.text
        # a refused API call (401, 409...) is logged by the browser too; it is not a script fault
        if message.type == "error" and not text.startswith("Failed to load resource"):
            page.problems.append(text)

    page.on("console", on_console)
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    page.goto(server + "/app/")
    page.set_default_timeout(8000)
    return page


@pytest.fixture
def page(chromium, server):
    page = _open(chromium, server)
    yield page
    problems = page.problems
    page.context.close()
    assert not problems, problems


@pytest.fixture
def shop(make_sku, make_lane, make_track):
    lays, choc = make_sku("Lays Masala 30g", 30), make_sku("Dairy Milk", 120)
    return SimpleNamespace(
        lays=lays,
        choc=choc,
        lane_lays=make_lane(lays, opening=10),
        lane_choc=make_lane(choc, opening=5),
        track=make_track(),
    )


@pytest.fixture
def open_case(ledger, clock, shop):
    clock.advance(seconds=5)
    ledger.ingest_shelf_event(
        shop.lane_choc,
        ts=clock.now,
        count_before=5,
        count_after=4,
        confidence=0.95,
        source="simulator",
        candidates=[Candidate(shop.track, 0.9)],
    )
    review = ledger.record_line_crossing(shop.track, "exit", "outbound", clock.now).escalation
    assert review is not None
    return review.case_id


def sign_in(page, user, password=None):
    page.fill("#username", user.username)
    page.fill("#password", password or user.password)
    page.get_by_role("button", name=re.compile("^(Sign in|Login)$")).click()
    page.wait_for_selector("header.top")


def dialog(page):
    box = page.locator("dialog[open]")
    box.wait_for()
    return box


def see(page, text, **kw):
    page.get_by_text(text, **kw).first.wait_for()


def no_raw_keys(page):
    shown = page.locator("body").inner_text()
    assert not RAW_KEY.findall(shown), RAW_KEY.findall(shown)


# ---------------------------------------------------------------------------- sign in


def test_a_wrong_password_is_refused_and_the_menu_fits_the_role(page, make_user):
    cashier = make_user("cashier")
    page.fill("#username", cashier.username)
    page.fill("#password", "not-the-password")
    page.get_by_role("button", name="Sign in").click()
    see(page, "Wrong username or password.")
    assert page.input_value("#password") == ""  # the typed password is not kept
    sign_in(page, cashier)
    tabs = page.locator("nav.nav a").all_inner_texts()
    assert tabs == ["Trolleys"]
    assert cashier.username in page.locator(".chip.strong").inner_text()
    assert page.evaluate("location.hash") == "#/carts"


def test_every_role_gets_only_its_own_screens(page, make_user):
    expected = {
        "cashier": ["Trolleys"],
        "floor_staff": ["Rack alerts", "Racks"],
        "manager": ["Review cases", "Rack alerts", "Stock", "Racks", "Trolleys"],
        "reviewer": ["Review cases", "Stock", "Racks"],
        "admin": ["People", "Cameras"],
    }
    for role, tabs in expected.items():
        page.goto(page.url.split("#")[0])
        page.evaluate("sessionStorage.clear()")
        page.reload()
        sign_in(page, make_user(role))
        assert page.locator("nav.nav a").all_inner_texts() == tabs, role
        # asking for a screen the role does not have lands on its first screen
        page.evaluate(
            "location.hash = '#/users'" if role != "admin" else "location.hash = '#/carts'"
        )
        expect(page.locator("nav.nav a").first).to_have_attribute("aria-current", "page")
        assert page.locator("nav.nav a").first.get_attribute("aria-current") == "page"


def test_a_role_without_screens_is_told_so(page, make_user):
    sign_in(page, make_user("ml_engineer"))
    see(page, "No screen for your role yet")
    assert page.locator("nav.nav a").count() == 0


def test_signing_out_clears_the_session(page, make_user):
    sign_in(page, make_user("cashier"))
    assert page.evaluate("sessionStorage.getItem('sl-token')")
    page.get_by_role("button", name="Sign out").click()
    page.wait_for_selector("#username")
    assert page.evaluate("sessionStorage.getItem('sl-token')") is None
    assert page.evaluate("localStorage.length") == 0 or "token" not in page.evaluate(
        "JSON.stringify(localStorage)"
    )


def test_a_session_that_ends_sends_the_person_back_with_a_message(page, make_user, clock):
    sign_in(page, make_user("cashier"))
    clock.advance(minutes=31)  # the server's idle limit
    see(page, "Your session ended. Please sign in again.")
    page.wait_for_selector("#username")
    assert page.evaluate("sessionStorage.getItem('sl-token')") is None


def test_changing_the_password_from_the_screen(page, make_user, client):
    user = make_user("cashier")
    sign_in(page, user)
    page.get_by_role("button", name="Password", exact=True).click()
    box = dialog(page)
    box.locator("#f-old").fill(user.password)
    box.locator("#f-next").fill("another long passphrase 91")
    box.locator("#f-again").fill("something else entirely 12")
    box.get_by_role("button", name="Change password").click()
    see(page, "The two new passwords are not the same.")
    box = dialog(page)  # still open, nothing typed is lost
    assert box.locator("#f-old").input_value() == user.password
    page.locator("dialog[open] #f-again").fill("another long passphrase 91")
    page.locator("dialog[open]").get_by_role("button", name="Change password").click()
    see(page, "Password changed. Please sign in again.")
    sign_in(page, user, "another long passphrase 91")
    assert (
        client.post(
            "/v1/auth/login", json={"username": user.username, "password": user.password}
        ).status_code
        == 401
    )


# ---------------------------------------------------------------------------- the cashier


def test_a_cashier_bills_and_closes_a_trolley_by_scanning(page, make_user, shop):
    sign_in(page, make_user("cashier"))
    see(page, "No trolley is open right now.")
    page.fill("#trolley-no", "7")
    page.get_by_role("button", name="Open trolley").click()
    see(page, "Trolley 7")
    page.fill("#scan-code", shop.lays.barcode)
    page.fill("#scan-qty", "2")
    page.keyboard.press("Enter")
    see(page, "Lays Masala 30g")
    assert page.locator("#scan-code").input_value() == ""  # ready for the next item
    see(page, "2 items counted")
    page.get_by_role("button", name="Make bill").click()
    see(page, "Total Rs 60.00")
    page.get_by_role("button", name="Record payment").click()
    box = dialog(page)
    assert box.get_by_label("Counter").input_value() == "C1"
    box.get_by_role("button", name="Record as paid").click()
    see(page, "Payment recorded.")
    page.get_by_role("button", name="Close trolley").click()
    see(page, "No trolley is open right now.")


def test_an_unknown_barcode_gives_a_clear_message_and_keeps_the_trolley(page, make_user, shop):
    sign_in(page, make_user("cashier"))
    page.fill("#trolley-no", "8")
    page.get_by_role("button", name="Open trolley").click()
    see(page, "Trolley 8")
    page.fill("#scan-code", "0000000000000")
    page.keyboard.press("Enter")
    page.locator(".toast.bad").wait_for()
    assert page.locator("#scan-code").input_value() == "0000000000000"


def test_a_line_the_camera_is_unsure_about_must_be_checked_before_the_bill(
    page, make_user, shop, api, store
):
    sign_in(page, make_user("cashier"))
    page.fill("#trolley-no", "9")
    page.get_by_role("button", name="Open trolley").click()
    see(page, "Trolley 9")
    carts = api.state.services.carts
    cart = carts.live_cart(store, 9)
    carts.camera_add(cart, shop.lays.sku_id, 1, 0.5)
    page.get_by_role("button", name="Confirm").first.wait_for(timeout=9000)
    assert page.get_by_role("button", name="Make bill").is_disabled()
    see(page, "need your check")
    page.get_by_role("button", name="Confirm").first.click()
    expect(page.get_by_role("button", name="Make bill")).to_be_enabled()
    page.get_by_role("button", name="Make bill").click()
    see(page, "Billed")


def test_a_reason_is_required_to_remove_a_line(page, make_user, shop):
    sign_in(page, make_user("cashier"))
    page.fill("#trolley-no", "10")
    page.get_by_role("button", name="Open trolley").click()
    see(page, "Trolley 10")
    page.fill("#scan-code", shop.choc.barcode)
    page.keyboard.press("Enter")
    see(page, "Dairy Milk")
    page.get_by_role("button", name="Remove").first.click()
    box = dialog(page)
    box.get_by_role("button", name="Remove").click()  # no reason typed
    assert page.locator("dialog[open]").count() == 1  # the form did not accept an empty reason
    box.get_by_label("Reason").fill("customer put it back")
    box.get_by_role("button", name="Remove").click()
    see(page, "Line removed.")
    see(page, "Nothing in this trolley yet.")


# ---------------------------------------------------------------------------- review cases


def test_a_reviewer_looks_decides_and_the_case_moves_to_finished(page, make_user, open_case):
    sign_in(page, make_user("reviewer"))
    page.get_by_role("button", name=re.compile("Dairy Milk")).first.click()
    see(page, "review needed")
    assert page.get_by_role("button", name="Close the case").count() == 0  # not yet being checked
    page.get_by_role("button", name="Start checking").click()
    see(page, "Your decision")
    page.get_by_label("False alarm").check()
    page.get_by_label("Reason", exact=True).fill("the chocolate was on the next rack")
    page.get_by_role("button", name="Close the case").click()
    see(page, "Case closed.")
    page.get_by_role("button", name="Finished").click()
    page.locator(".case-item").first.click()
    see(page, "the chocolate was on the next rack")
    page.get_by_role("button", name="To do").click()
    see(page, "No cases here.")


def test_the_bill_box_shows_only_when_a_case_was_paid_after_the_check(page, make_user, open_case):
    sign_in(page, make_user("reviewer"))
    page.get_by_role("button", name=re.compile("Dairy Milk")).first.click()
    page.get_by_role("button", name="Start checking").click()
    see(page, "Your decision")
    assert page.locator("#decision-bill").is_hidden()  # a hidden box must really be hidden
    page.get_by_label("False alarm").check()
    assert page.locator("#decision-bill").is_hidden()
    page.get_by_label("Paid after check").check()
    expect(page.locator("#decision-bill")).to_be_visible()


def test_a_reviewer_cannot_write_off_stock_but_a_manager_can(
    page, make_user, open_case, db_value, store, chromium, server, client, shop
):
    boss = make_user("manager")
    token = client.post(
        "/v1/auth/login", json={"username": boss.username, "password": boss.password}
    ).json()["token"]
    got = client.post(
        "/v1/stock/receive",
        headers={"Authorization": f"Bearer {token}"},
        json={"sku_id": str(shop.choc.sku_id), "quantity": 5},
    )
    assert got.status_code == 201  # a write-off needs units in the godown to take off
    sign_in(page, make_user("reviewer"))
    page.get_by_role("button", name=re.compile("Dairy Milk")).first.click()
    page.get_by_role("button", name="Start checking").click()
    page.get_by_label("Loss confirmed").check()
    page.get_by_label("Reason", exact=True).fill("not on any rack after a full check")
    page.get_by_role("button", name="Close the case").click()
    see(page, "Case closed.")
    page.get_by_role("button", name="Loss confirmed").first.click()
    page.locator(".case-item").first.click()
    see(page, "not on any rack after a full check")
    assert page.get_by_role("button", name="Write off stock").count() == 0

    before = db_value("SELECT count(*) FROM stock_movement WHERE store_id = %s", store)
    manager_page = _open(chromium, server)
    try:
        sign_in(manager_page, boss)
        manager_page.get_by_role("button", name="Loss confirmed").first.click()
        manager_page.locator(".case-item").first.click()
        manager_page.get_by_role("button", name="Write off stock").click()
        box = dialog(manager_page)
        assert box.get_by_label("Reason").input_value() == "not on any rack after a full check"
        box.get_by_role("button", name="Write off", exact=True).click()
        see(manager_page, "Written off.")
        assert not manager_page.problems, manager_page.problems
    finally:
        manager_page.context.close()
    assert db_value("SELECT count(*) FROM stock_movement WHERE store_id = %s", store) == before + 1


def test_the_case_screen_never_shows_a_person_or_an_accusation(page, make_user, open_case):
    sign_in(page, make_user("manager"))
    page.get_by_role("button", name=re.compile("Dairy Milk")).first.click()
    see(page, "review needed")
    shown = page.locator("main").inner_text().lower()
    for word in ("thief", "stole", "theft", "criminal", "guilty", "shoplift", "caught"):
        assert word not in shown


# ---------------------------------------------------------------------------- floor staff


def test_floor_staff_put_a_product_back_and_the_alert_goes(page, make_user, shop, api):
    api.state.services.alerts.report_sighting(shop.lane_choc, shop.lays.sku_id, 1)
    sign_in(page, make_user("floor_staff"))
    see(page, "Please put it back on")
    see(page, "1 × Lays Masala 30g found on rack")
    page.get_by_role("button", name="I put it back").click()
    box = dialog(page)
    box.get_by_role("button", name="I put it back").click()
    see(page, "Thank you. Marked as moved back.")
    see(page, "Everything is on its own rack.")
    page.get_by_role("button", name="Show finished too").click()
    see(page, "Put back on its rack")


def test_floor_staff_who_cannot_find_it_must_say_what_they_checked(page, make_user, shop, api):
    api.state.services.alerts.report_sighting(shop.lane_choc, shop.lays.sku_id, 1)
    sign_in(page, make_user("floor_staff"))
    page.get_by_role("button", name="I cannot find it").click()
    box = dialog(page)
    box.get_by_role("button", name="I cannot find it").click()  # no note
    assert page.locator("dialog[open]").count() == 1
    box.get_by_label("What did you check?").fill("both racks and the godown door")
    box.get_by_role("button", name="I cannot find it").click()
    see(page, "Sent to a manager.")
    see(page, "Needs a manager")


def test_a_manager_closes_an_alert_with_a_reason(page, make_user, shop, api):
    api.state.services.alerts.report_sighting(shop.lane_choc, shop.lays.sku_id, 1)
    sign_in(page, make_user("manager"))
    page.get_by_role("link", name="Rack alerts").click()
    page.get_by_role("button", name="Close with reason").click()
    box = dialog(page)
    box.get_by_label("Reason").fill("counted by hand, stock is right")
    box.get_by_role("button", name="Close with reason").click()
    see(page, "Alert closed.")


# ---------------------------------------------------------------------------- stock and racks


def test_a_manager_receives_stock_and_the_gap_is_worded_as_a_check(
    page, make_user, shop, db_value, store
):
    sign_in(page, make_user("manager"))
    page.get_by_role("link", name="Stock").click()
    see(page, "Dairy Milk")
    before = db_value("SELECT count(*) FROM stock_movement WHERE store_id = %s", store)
    page.get_by_role("button", name="Receive stock").click()
    box = dialog(page)
    box.get_by_label("Product").select_option(label="Dairy Milk")
    box.get_by_label("Quantity").fill("40")
    box.get_by_role("button", name="Receive stock").click()
    see(page, "Stock received.")
    assert db_value("SELECT count(*) FROM stock_movement WHERE store_id = %s", store) == before + 1
    expect(page.locator("main table")).to_contain_text("40")  # the table reloads after the toast
    assert "gap" not in page.locator("main table").inner_text().lower()


def test_a_manager_moves_units_from_the_godown_onto_a_rack(page, make_user, shop, db_value, store):
    sign_in(page, make_user("manager"))
    page.get_by_role("link", name="Stock").click()
    see(page, "Lays Masala 30g")
    page.get_by_role("button", name="Receive stock").click()
    box = dialog(page)
    box.get_by_label("Product").select_option(label="Lays Masala 30g")
    box.get_by_label("Quantity").fill("50")
    box.get_by_role("button", name="Receive stock").click()
    see(page, "Stock received.")
    page.get_by_role("link", name="Racks").click()
    # the lane order is not fixed, and only Lays has units in the godown
    page.get_by_role("row", name=re.compile("Lays")).get_by_role(
        "button", name="Add to rack"
    ).click()
    box = dialog(page)
    box.get_by_label("Quantity").fill("5")
    before = db_value("SELECT count(*) FROM stock_movement WHERE store_id = %s", store)
    box.get_by_role("button", name="Add to rack").click()
    see(page, "Moved onto the rack.")
    assert db_value("SELECT count(*) FROM stock_movement WHERE store_id = %s", store) == before + 1


def test_a_reviewer_can_look_at_racks_but_not_move_stock(page, make_user, shop):
    sign_in(page, make_user("reviewer"))
    page.get_by_role("link", name="Racks").click()
    see(page, "Lays Masala 30g")
    assert page.get_by_role("button", name="Add to rack").count() == 0


# ---------------------------------------------------------------------------- admin


def test_an_admin_adds_and_stops_a_person_and_registers_and_revokes_a_camera(
    page, make_user, client
):
    sign_in(page, make_user("admin"))
    name = f"newhand-{uuid.uuid4().hex[:6]}"
    page.get_by_role("button", name="Add person").click()
    box = dialog(page)
    box.get_by_label("Username").fill(name)
    box.get_by_label("First password").fill("a long first passphrase 55")
    box.get_by_label("Role").select_option(label="Floor staff")
    box.get_by_role("button", name="Add person").click()
    see(page, "Person added.")
    row = page.locator("tr", has_text=name)
    row.wait_for()
    assert "Floor staff" in row.inner_text() and "Active" in row.inner_text()
    assert (
        client.post(
            "/v1/auth/login", json={"username": name, "password": "a long first passphrase 55"}
        ).status_code
        == 200
    )
    row.get_by_role("button", name="Stop access").click()
    dialog(page).get_by_role("button", name="Stop access").click()
    see(page, "Access stopped.")
    page.locator("tr", has_text=name).get_by_text("Stopped").wait_for()
    assert (
        client.post(
            "/v1/auth/login", json={"username": name, "password": "a long first passphrase 55"}
        ).status_code
        == 401
    )

    page.get_by_role("link", name="Cameras").click()
    _, public = generate_device_keypair()
    key = urlsafe_b64encode(public).decode().rstrip("=")
    camera = f"door-cam-{uuid.uuid4().hex[:6]}"
    page.get_by_role("button", name="Add device").click()
    box = dialog(page)
    box.get_by_label("Name").fill(camera)
    box.get_by_label("Public key").fill("too-short")
    box.get_by_role("button", name="Add device").click()
    see(page, "The public key must be 43 characters")
    box = dialog(page) if page.locator("dialog[open]").count() else None
    assert box is None  # the dialog closed on submit; try again with a good key
    page.get_by_role("button", name="Add device").click()
    box = dialog(page)
    box.get_by_label("Name").fill(camera)
    box.get_by_label("Public key").fill(key)
    box.get_by_role("button", name="Add device").click()
    see(page, "Device added.")
    row = page.locator("tr", has_text=camera)
    row.wait_for()
    assert "Active" in row.inner_text()
    row.get_by_role("button", name="Revoke").click()
    dialog(page).get_by_role("button", name="Revoke").click()
    see(page, "Device revoked.")
    page.locator("tr", has_text=camera).get_by_text("Revoked").wait_for()
    assert key not in page.locator("main").inner_text()  # a key is never shown back


# ---------------------------------------------------------------------------- words and safety


def test_the_screens_speak_roman_urdu_and_never_show_a_raw_word_key(page, make_user, shop, api):
    api.state.services.alerts.report_sighting(shop.lane_choc, shop.lays.sku_id, 1)
    page.get_by_role("button", name="Roman Urdu").click()
    see(page, "Apni screens dekhne ke liye login karein.")
    staff = make_user("floor_staff")
    sign_in(page, staff)
    see(page, "Meharbani karke")
    see(page, "Review needed")
    no_raw_keys(page)
    page.get_by_role("link", name="Racks").click()
    see(page, "Godown aur rack lane")
    no_raw_keys(page)
    page.get_by_role("button", name="English").click()
    see(page, "Move units between the godown and a rack lane.")
    no_raw_keys(page)
    page.reload()  # the chosen language is remembered
    page.wait_for_selector("header.top")
    assert "English" not in page.locator("header.top").inner_text()
    assert page.evaluate("document.documentElement.lang") in ("ur-Latn", "en")


@pytest.mark.parametrize("language", ["English", "Roman Urdu"])
def test_no_screen_of_any_role_shows_a_raw_word_key(
    chromium, server, make_user, shop, open_case, language
):
    for role in ("cashier", "floor_staff", "manager", "reviewer", "admin"):
        page = _open(chromium, server)
        try:
            if language == "Roman Urdu":
                page.get_by_role("button", name="Roman Urdu").click()
            sign_in(page, make_user(role))
            for index in range(page.locator("nav.nav a").count()):
                page.locator("nav.nav a").nth(index).click()
                page.wait_for_timeout(500)
                no_raw_keys(page)
            assert not page.problems, (role, page.problems)
        finally:
            page.context.close()


def test_text_that_looks_like_code_is_shown_as_text_and_never_run(
    page, make_user, make_sku, make_lane
):
    evil = '<img src=x onerror="window.__xss=1"><script>window.__xss=2</script>'
    sku = make_sku(evil, 10)
    make_lane(sku, opening=3)
    sign_in(page, make_user("manager"))
    page.get_by_role("link", name="Stock").click()
    see(page, "<img src=x onerror", exact=False)
    assert page.evaluate("window.__xss") is None
    assert page.locator("main img").count() == 0
    assert page.locator("main script").count() == 0


@pytest.mark.parametrize("role", ["cashier", "manager", "admin"])
def test_the_screens_fit_a_phone(chromium, server, make_user, shop, role):
    page = _open(chromium, server, width=390, height=800)
    try:
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        sign_in(page, make_user(role))
        for index in range(page.locator("nav.nav a").count()):
            page.locator("nav.nav a").nth(index).click()
            page.wait_for_timeout(400)
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth + 1"), (
                role,
                page.url,
            )
        assert not page.problems, page.problems
    finally:
        page.context.close()
