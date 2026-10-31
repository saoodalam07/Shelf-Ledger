"""The live window: the cart on screen follows the events, and the picture can be drawn."""

import json
from datetime import UTC, datetime

import numpy as np
import pytest

from shelfledger.vision import events as ev
from shelfledger.vision.liveview import LiveView, PriceError, load_prices

NOW = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
NIMCO = "2156454c-e74a-4262-b3b2-d215ac1143df"
CHOC = "04fc2f0d-910a-44cb-9c1c-5753d412dc60"
NAMES = {NIMCO: "Nimcos Salty Sticks", CHOC: "Chocolatto"}


def view(prices=None):
    return LiveView(NAMES, prices if prices is not None else {NIMCO: 120.0, CHOC: 50.5})


def add(v, sku, guess=None):
    from uuid import UUID

    v.on_event(
        ev.cart_add(1, UUID(sku) if sku else None, 1, 0.9, UUID(guess) if guess else None, NOW)
    )


def test_an_add_shows_in_the_cart_with_its_price():
    v = view()
    add(v, NIMCO)
    add(v, NIMCO)
    add(v, CHOC)
    assert v.cart == {NIMCO: 2, CHOC: 1}
    assert v.total() == (290.5, 0)


def test_a_remove_takes_it_out_again():
    from uuid import UUID

    v = view()
    add(v, NIMCO)
    v.on_event(ev.cart_remove(1, UUID(NIMCO), 1, NOW))
    assert v.cart == {}
    assert v.total() == (0.0, 0)


def test_a_packet_that_was_not_named_is_review_only_and_costs_nothing():
    v = view()
    add(v, None, guess=CHOC)
    add(v, None)
    assert v.cart == {} and v.reviews == [CHOC, None]
    assert v.total() == (0.0, 0)


def test_a_product_without_a_price_is_counted_not_priced():
    v = view({NIMCO: 120.0})
    add(v, NIMCO)
    add(v, CHOC)
    assert v.total() == (120.0, 1)


def test_the_picture_is_drawn_with_names_and_the_cart():
    v = view()
    v.begin(np.full((720, 1280, 3), 90, np.uint8))
    v.on_trace("basket", {"poly": [[0.05, 0.1], [0.4, 0.1], [0.4, 0.9], [0.05, 0.9]]})
    v.on_trace("track", {"box": [0.5, 0.5, 0.6, 0.9], "zone": ["lane", 0], "guess": NIMCO})
    v.on_trace("track", {"box": [0.1, 0.3, 0.3, 0.7], "zone": ["trolley", 0], "guess": CHOC})
    v.on_trace("track", {"box": [0.7, 0.5, 0.8, 0.9], "zone": None, "guess": None})
    v.on_trace("vote", {"t": 0})  # other records are ignored
    add(v, NIMCO)
    img = v.render_image()
    assert img.shape == (540, 960 + 440, 3) and img.dtype == np.uint8
    assert img.std() > 20


def test_drawing_before_any_picture_is_harmless():
    img = view().render_image()
    assert img.shape[0] == 540
    assert view().show() is True


def test_prices_are_read_by_name(tmp_path):
    p = tmp_path / "prices.json"
    p.write_text(json.dumps({"Nimcos Salty Sticks": 120, "chocolatto": 50.5}))
    assert load_prices(p) == {"nimcos salty sticks": 120.0, "chocolatto": 50.5}


@pytest.mark.parametrize(
    "body",
    ["[]", '{"a": "12"}', '{"a": true}', '{"a": -1}', '{"a": 1e12}', "not json"],
)
def test_bad_price_files_are_refused(tmp_path, body):
    p = tmp_path / "prices.json"
    p.write_text(body)
    with pytest.raises(PriceError):
        load_prices(p)


def test_a_missing_price_file_is_refused_politely(tmp_path):
    with pytest.raises(PriceError, match="not found"):
        load_prices(tmp_path / "nope.json")


# ----------------------------------------------------------------- the line of a packet


def track(v, tid, x, y, zone=None, guess=None):
    v.on_trace(
        "track",
        {
            "track": tid,
            "box": [x - 0.03, y - 0.04, x + 0.03, y + 0.04],
            "zone": zone,
            "guess": guess,
        },
    )


def test_a_packet_leaves_a_line_from_where_it_was_first_seen():
    v = view()
    for i in range(10):
        v.begin(np.zeros((90, 160, 3), np.uint8))
        track(v, 5, 0.1 + 0.07 * i, 0.5, zone=["lane", 1] if i < 2 else None, guess=NIMCO)
    trail = v._trails[5]
    assert trail["origin"] == "rack 2" and trail["start"] == pytest.approx((0.1, 0.5))
    assert len(trail["points"]) == 10 and trail["numbers"] == {NIMCO: 1}


def test_a_packet_that_is_still_does_not_grow_its_line():
    v = view()
    for _ in range(30):
        v.begin(np.zeros((90, 160, 3), np.uint8))
        track(v, 1, 0.5, 0.5)
    assert len(v._trails[1]["points"]) == 1


def test_each_packet_of_one_product_gets_the_next_number():
    v = view()
    v.begin(np.zeros((90, 160, 3), np.uint8))
    track(v, 1, 0.2, 0.5, guess=NIMCO)
    track(v, 2, 0.4, 0.5, guess=NIMCO)
    track(v, 3, 0.6, 0.5, guess=CHOC)
    assert [v._trails[i]["numbers"] for i in (1, 2, 3)] == [{NIMCO: 1}, {NIMCO: 2}, {CHOC: 1}]
    assert v._label(NIMCO, v._trails[2]) == "Nimcos Salty Sticks 2"


def test_a_product_keeps_the_same_colour_all_the_way():
    v = view()
    assert v._colour(NIMCO) == v._colour(NIMCO) != v._colour(CHOC)
    assert v._colour(None) == v._colour(None)
    sooper = LiveView({"x": "Sooper"})
    assert sooper._colour("x") == (50, 50, 235)  # Sooper is red


def _into_the_basket(v, sku=NIMCO, tid=1):
    for i in range(5):
        v.begin(np.zeros((90, 160, 3), np.uint8))
        track(v, tid, 0.5 + 0.05 * i, 0.6, zone=["trolley", 0] if i > 2 else None, guess=sku)
    add(v, sku)


def test_a_billed_packet_that_is_covered_still_shows_as_in_the_basket():
    v = view()
    _into_the_basket(v)
    for _ in range(60):  # something covers it: its track is gone for a long time
        v.begin(np.zeros((90, 160, 3), np.uint8))
    assert v._ghosts() == {1} and 1 in v._trails
    image = v.render_image()
    assert image.shape[0] == 540 and image.any()


def test_a_packet_that_never_reached_the_bill_is_forgotten_when_it_vanishes():
    v = view()
    for i in range(5):
        v.begin(np.zeros((90, 160, 3), np.uint8))
        track(v, 2, 0.3 + 0.05 * i, 0.5, guess=NIMCO)  # taken, but never added to the cart
    for _ in range(60):
        v.begin(np.zeros((90, 160, 3), np.uint8))
    assert v._ghosts() == set() and 2 not in v._trails


def test_when_it_is_removed_from_the_cart_the_marker_goes_too():
    from uuid import UUID

    v = view()
    _into_the_basket(v)
    for _ in range(5):
        v.begin(np.zeros((90, 160, 3), np.uint8))
    assert v._ghosts() == {1}
    v.on_event(ev.cart_remove(1, UUID(NIMCO), 1, NOW))
    assert v._ghosts() == set()


def test_never_more_markers_than_the_cart_holds():
    v = view()
    _into_the_basket(v, tid=1)
    _into_the_basket(v, tid=2)  # a second track of the same product (the tracker lost it once)
    for _ in range(5):
        v.begin(np.zeros((90, 160, 3), np.uint8))
    # one add per _into_the_basket call: two in the cart, two markers
    assert v.cart == {NIMCO: 2} and v._ghosts() == {1, 2}
    v.on_event(ev.cart_remove(1, __import__("uuid").UUID(NIMCO), 1, NOW))
    assert len(v._ghosts()) == 1


def test_the_window_can_be_held_open_for_a_moment_after_the_video(monkeypatch):
    import time as _time

    from shelfledger.vision.liveview import LiveView

    view = LiveView({}, {})
    shown = []
    monkeypatch.setattr(view, "show", lambda: shown.append(1) or True)
    began = _time.monotonic()
    view.hold(0.05)
    assert shown and _time.monotonic() - began >= 0.05
