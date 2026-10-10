"""The zone tool, in a real browser, and the page builder.

The browser tests need Playwright and a Chromium and are skipped without them
(CHROMIUM_PATH points at one that is already installed). They fail on any script error or
content-security-policy violation the browser reports.
"""

import json
import os
import random
from pathlib import Path
from uuid import UUID, uuid4

import cv2
import numpy as np
import pytest

from shelfledger.testkit import products as pr
from shelfledger.testkit import zonetool
from shelfledger.testkit.common import KitError
from shelfledger.vision.config import ConfigError, parse_config
from shelfledger.vision.geometry import Line

sync_api = pytest.importorskip("playwright.sync_api")


def frame_file(path: Path, size=(960, 540)) -> Path:
    img = np.full((size[1], size[0], 3), 190, np.uint8)
    cv2.rectangle(img, (60, 60), (300, 200), (40, 100, 200), -1)
    cv2.imwrite(str(path), img)
    return path


@pytest.fixture
def prods():
    p = {}
    pr.add_products(p, ["Dairy Milk", "Surf", "Lays"])
    return p


@pytest.fixture
def chromium():
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch(
                executable_path=os.environ.get("CHROMIUM_PATH") or None, args=["--no-sandbox"]
            )
        except Exception as error:  # no browser installed here
            pytest.skip(f"no Chromium available: {str(error)[:80]}")
        yield browser
        browser.close()


class Tool:
    """The page, with helpers that click where a person would click (0..1 across the picture)."""

    def __init__(self, chromium, html: Path, width=1300, height=900):
        self.context = chromium.new_context(viewport={"width": width, "height": height})
        self.page = self.context.new_page()
        self.problems: list[str] = []
        self.requests: list[str] = []
        self.page.on("console", lambda m: m.type == "error" and self.problems.append(m.text))
        self.page.on("pageerror", lambda e: self.problems.append(str(e)))
        self.page.on("request", lambda r: self.requests.append(r.url))
        self.page.goto(html.resolve().as_uri())
        self.page.wait_for_function("window.zoneTool && document.getElementById('c').width > 0")

    def click(self, nx, ny):
        box = self.page.locator("#c").bounding_box()
        self.page.mouse.click(box["x"] + nx * box["width"], box["y"] + ny * box["height"])

    def shape(self, points, finish="Enter"):
        for p in points:
            self.click(*p)
        if finish == "Enter":
            self.page.keyboard.press("Enter")
        elif finish == "first":
            self.click(*points[0])

    def tool(self, value):
        self.page.locator(f"input[name=tool][value={value}]").check()

    def choose(self, name):
        self.page.locator("#product").select_option(label=name)

    @property
    def config(self):
        text = self.page.locator("#json").input_value()
        return json.loads(text) if text.strip() else None

    @property
    def notice(self):
        return self.page.locator("#notice").inner_text()

    @property
    def problems_list(self):
        return self.page.locator("#problems li").all_inner_texts()

    def shapes(self):
        return self.page.locator("#shapes li span").all_inner_texts()

    def close(self):
        assert self.problems == [], self.problems
        self.context.close()


@pytest.fixture
def tool(chromium, tmp_path, prods):
    html = zonetool.build_zone_tool(frame_file(tmp_path / "f.jpg"), tmp_path / "t.html", prods)
    t = Tool(chromium, html)
    yield t
    t.close()


RECT = [(0.10, 0.50), (0.30, 0.50), (0.30, 0.90), (0.10, 0.90)]


def near(a, b, tol=0.004):
    return all(
        abs(x - y) <= tol for p, q in zip(a, b, strict=True) for x, y in zip(p, q, strict=True)
    )


# ------------------------------------------------------------------------------- the page


def test_the_page_loads_cleanly_offline_and_lists_the_products(tool, prods):
    assert tool.page.title() == "Camera Zones"
    assert tool.page.locator("#product option").all_inner_texts() == list(prods)
    assert all(u.startswith(("file:", "data:")) for u in tool.requests), tool.requests
    assert tool.page.locator("#download").is_disabled()
    assert tool.config is None
    assert "Draw at least one" in tool.problems_list[0]


def test_it_fits_a_phone_sized_screen(chromium, tmp_path, prods):
    html = zonetool.build_zone_tool(frame_file(tmp_path / "f.jpg"), tmp_path / "t.html", prods)
    t = Tool(chromium, html, width=390, height=800)
    try:
        assert t.page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
        assert t.page.locator("#c").bounding_box()["width"] <= 390
    finally:
        t.close()


def test_a_wide_picture_keeps_its_shape(chromium, tmp_path, prods):
    html = zonetool.build_zone_tool(
        frame_file(tmp_path / "big.jpg", size=(3200, 1800)), tmp_path / "t.html", prods
    )
    t = Tool(chromium, html)
    try:
        w, h = t.page.evaluate(
            "[document.getElementById('c').width, document.getElementById('c').height]"
        )
        assert (w, h) == (1600, 900)  # smaller copy, same shape: zones are fractions
    finally:
        t.close()


# --------------------------------------------------------------------------------- racks


def test_a_rack_becomes_a_lane_with_the_right_product_and_corners(tool, prods):
    tool.choose("Surf")
    tool.shape(RECT)
    cfg = tool.config
    assert tool.shapes() == ["Rack: Surf"]
    (lane,) = cfg["lanes"]
    assert lane["sku_id"] == str(prods["Surf"]) and UUID(lane["lane_id"]).version == 4
    assert near(lane["polygon"], RECT)
    parsed = parse_config(json.dumps(cfg))  # the camera's own checker accepts it
    assert parsed.lanes[0].sku_id == prods["Surf"]
    assert str(parsed.device_id) == cfg["device_id"]


def test_the_first_corner_can_be_clicked_to_finish(tool):
    tool.shape(RECT, finish="first")
    assert len(tool.config["lanes"]) == 1 and len(tool.config["lanes"][0]["polygon"]) == 4


def test_each_rack_gets_its_own_lane_id_and_two_racks_can_share_a_product(tool, prods):
    tool.choose("Surf")
    tool.shape(RECT)
    tool.shape([(0.4, 0.5), (0.6, 0.5), (0.6, 0.9), (0.4, 0.9)])
    lanes = tool.config["lanes"]
    assert len(lanes) == 2 and lanes[0]["lane_id"] != lanes[1]["lane_id"]
    assert {ln["sku_id"] for ln in lanes} == {str(prods["Surf"])}
    parse_config(json.dumps(tool.config))


def test_enter_needs_three_corners_and_a_bowtie_is_refused_with_a_reason(tool):
    tool.click(0.1, 0.5)
    tool.click(0.3, 0.5)
    tool.page.keyboard.press("Enter")
    assert tool.config is None and tool.shapes() == []
    # 0.1,.5 -> 0.3,.5 -> 0.1,.9 -> 0.4,.9 : a bow-tie (not symmetric, so its area is not zero)
    tool.click(0.1, 0.9)
    tool.click(0.4, 0.9)
    tool.page.keyboard.press("Enter")
    assert "edges that cross" in tool.notice
    assert tool.shapes() == []  # nothing was added
    # undo the last two corners, then finish a proper rectangle
    tool.page.keyboard.press("Backspace")
    tool.page.keyboard.press("Backspace")
    tool.click(0.3, 0.9)
    tool.click(0.1, 0.9)
    tool.page.keyboard.press("Enter")
    assert tool.notice == "" and len(tool.config["lanes"]) == 1


def test_a_flat_shape_is_refused(tool):
    tool.shape([(0.1, 0.5), (0.2, 0.5), (0.3, 0.5)])
    assert "too small or its corners are in a line" in tool.notice and tool.shapes() == []


def test_the_thirty_third_corner_is_refused(tool):
    import math

    pts = [
        (0.5 + 0.3 * math.cos(i / 32 * 2 * math.pi), 0.5 + 0.4 * math.sin(i / 32 * 2 * math.pi))
        for i in range(32)
    ]
    for p in pts:
        tool.click(*p)
    tool.click(0.5, 0.5)
    assert "At most 32 corners" in tool.notice
    tool.page.keyboard.press("Enter")
    assert len(tool.config["lanes"][0]["polygon"]) == 32
    parse_config(json.dumps(tool.config))


def test_there_is_no_rack_without_a_product_and_the_page_says_how_to_fix_it(chromium, tmp_path):
    html = zonetool.build_zone_tool(frame_file(tmp_path / "f.jpg"), tmp_path / "t.html")
    t = Tool(chromium, html)
    try:
        assert "products add" in t.page.locator("#hint").inner_text()
        t.click(0.2, 0.5)
        assert "Choose a product" in t.notice and t.shapes() == []
    finally:
        t.close()


# -------------------------------------------------------------------------------- trolley


def test_a_trolley_has_an_opening_and_an_optional_handle(tool):
    tool.tool("opening")
    tool.page.locator("#trolleyNo").fill("7")
    tool.shape([(0.65, 0.55), (0.95, 0.55), (0.95, 0.95), (0.65, 0.95)])
    tool.tool("handle")
    tool.page.locator("#trolleyNo").fill("7")
    tool.shape([(0.65, 0.30), (0.95, 0.30), (0.95, 0.50), (0.65, 0.50)])
    cfg = tool.config
    parsed = parse_config(json.dumps(cfg))
    assert [t.trolley_no for t in parsed.trolleys] == [7]
    assert parsed.trolleys[0].handle_polygon is not None
    assert tool.shapes() == ["Trolley 7 opening", "Trolley 7 handle"]


def test_a_handle_without_an_opening_is_a_problem_and_blocks_the_download(tool):
    tool.tool("handle")
    tool.shape([(0.65, 0.30), (0.95, 0.30), (0.95, 0.50), (0.65, 0.50)])
    assert any("no opening" in p for p in tool.problems_list)
    assert tool.config is None and tool.page.locator("#download").is_disabled()
    tool.tool("opening")
    tool.shape([(0.65, 0.55), (0.95, 0.55), (0.95, 0.95), (0.65, 0.95)])
    assert tool.problems_list == [] and tool.config["trolleys"][0]["trolley_no"] == 1


def test_drawing_a_trolley_opening_again_replaces_it(tool):
    tool.tool("opening")
    tool.shape([(0.6, 0.5), (0.9, 0.5), (0.9, 0.9), (0.6, 0.9)])
    tool.shape([(0.5, 0.4), (0.8, 0.4), (0.8, 0.8), (0.5, 0.8)])
    cfg = tool.config
    assert len(cfg["trolleys"]) == 1
    assert near(cfg["trolleys"][0]["polygon"], [(0.5, 0.4), (0.8, 0.4), (0.8, 0.8), (0.5, 0.8)])


def test_a_bad_trolley_number_is_refused(tool):
    tool.tool("opening")
    tool.page.locator("#trolleyNo").fill("0")
    tool.click(0.5, 0.5)
    assert "whole number from 1 to 9999" in tool.notice and tool.shapes() == []
    tool.page.locator("#trolleyNo").fill("2.5")
    tool.click(0.5, 0.5)
    assert "whole number" in tool.notice


# ---------------------------------------------------------------------------------- lines


LINES = [
    ((0.02, 0.15), (0.98, 0.15)),  # left to right
    ((0.98, 0.15), (0.02, 0.15)),  # right to left
    ((0.5, 0.05), (0.5, 0.95)),  # downward
    ((0.5, 0.95), (0.5, 0.05)),  # upward
    ((0.1, 0.1), (0.9, 0.8)),  # slanted
    ((0.9, 0.2), (0.2, 0.9)),
]


@pytest.mark.parametrize("p, q", LINES)
def test_the_floor_side_you_click_is_the_inbound_side_the_camera_uses(tool, p, q):
    """Click the shop floor on each side of the line: the camera must call that side inbound."""
    mid = ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2)
    dx, dy = q[0] - p[0], q[1] - p[1]
    norm = (dx * dx + dy * dy) ** 0.5
    for sign in (1, -1):
        tool.page.keyboard.press("Escape")
        tool.page.evaluate("zoneTool.state.shapes.length = 0")
        tool.tool("billing")
        floor = (mid[0] + sign * -dy / norm * 0.12, mid[1] + sign * dx / norm * 0.12)
        for pt in (p, q, floor):
            tool.click(*pt)
        (line,) = tool.config["lines"]
        parsed = parse_config(json.dumps(tool.config)).lines[0]
        camera = Line(tuple(parsed.p), tuple(parsed.q), parsed.inbound_side, parsed.margin)
        assert camera.side(floor) == 1, (p, q, sign, line["inbound_side"])
        far_side = (mid[0] - sign * -dy / norm * 0.12, mid[1] - sign * dx / norm * 0.12)
        assert camera.side(far_side) == -1


def test_exit_and_billing_lines_and_the_margin(tool):
    tool.tool("exit")
    tool.page.locator("#margin").fill("0.03")
    for pt in ((0.02, 0.2), (0.98, 0.2), (0.5, 0.6)):
        tool.click(*pt)
    tool.tool("billing")
    tool.page.locator("#margin").fill("0.01")
    for pt in ((0.02, 0.8), (0.98, 0.8), (0.5, 0.95)):
        tool.click(*pt)
    lines = parse_config(json.dumps(tool.config)).lines
    assert [(ln.kind, ln.margin) for ln in lines] == [("exit", 0.03), ("billing", 0.01)]


def test_a_line_whose_end_is_too_close_is_refused_and_a_third_line_of_a_kind_too(tool):
    tool.tool("billing")
    tool.click(0.5, 0.5)
    tool.click(0.51, 0.5)
    assert "too close" in tool.notice
    tool.click(0.5, 0.54)  # 0.04 is still too short; 0.06 is long enough
    assert "too close" in tool.notice
    tool.click(0.56, 0.5)
    tool.click(0.7, 0.8)
    for y in (0.2, 0.3):
        for pt in ((0.02, y), (0.98, y), (0.5, y + 0.05)):
            tool.click(*pt)
    assert len([s for s in tool.shapes() if s.startswith("billing")]) == 2
    tool.click(0.02, 0.9)
    assert "At most two billing lines" in tool.notice


# ------------------------------------------------------------------------- editing shapes


def test_undo_escape_and_delete(tool):
    tool.shape(RECT)
    tool.tool("billing")
    for pt in ((0.02, 0.15), (0.98, 0.15), (0.5, 0.4)):
        tool.click(*pt)
    assert len(tool.shapes()) == 2
    tool.page.keyboard.press("Backspace")  # nothing in progress: takes back the last shape
    assert tool.shapes() == ["Rack: Dairy Milk"]
    tool.tool("rack")
    tool.click(0.5, 0.5)
    tool.click(0.6, 0.5)
    tool.page.keyboard.press("Backspace")
    tool.page.keyboard.press("Backspace")
    assert tool.shapes() == ["Rack: Dairy Milk"]  # the half-drawn one is gone, the rack stays
    tool.click(0.5, 0.5)
    tool.page.keyboard.press("Escape")
    tool.click(0.5, 0.5)
    tool.click(0.6, 0.5)
    tool.click(0.6, 0.6)
    tool.page.keyboard.press("Enter")
    assert len(tool.shapes()) == 2
    tool.page.locator("#shapes li button").first.click()
    assert tool.shapes() == ["Rack: Dairy Milk"]
    assert len(tool.config["lanes"]) == 1
    tool.page.locator("#shapes li button").first.click()
    assert tool.config is None and tool.page.locator("#empty").is_visible()


def test_the_buttons_do_what_the_keys_do(tool):
    for pt in RECT[:3]:
        tool.click(*pt)
    assert tool.page.locator("#finish").is_enabled()
    tool.page.locator("#finish").click()
    assert len(tool.config["lanes"]) == 1
    tool.click(0.5, 0.5)
    tool.page.locator("#cancel").click()
    tool.click(0.4, 0.4)
    tool.click(0.5, 0.4)
    tool.page.locator("#undo").click()
    tool.page.locator("#undo").click()
    assert len(tool.shapes()) == 1


def test_changing_the_tool_drops_a_half_drawn_shape(tool):
    tool.click(0.1, 0.5)
    tool.click(0.3, 0.5)
    tool.tool("opening")
    assert tool.shapes() == []
    tool.tool("rack")
    tool.shape(RECT)
    assert len(tool.config["lanes"]) == 1


# ------------------------------------------------------------------------------ saving


def test_the_downloaded_file_is_the_one_shown_and_the_camera_accepts_it(tool, tmp_path):
    tool.shape(RECT)
    tool.tool("exit")
    for pt in ((0.02, 0.15), (0.98, 0.15), (0.5, 0.4)):
        tool.click(*pt)
    shown = tool.page.locator("#json").input_value()
    with tool.page.expect_download() as info:
        tool.page.locator("#download").click()
    download = info.value
    assert download.suggested_filename == "camera-config.json"
    target = tmp_path / "camera-config.json"
    download.save_as(target)
    assert target.read_text() == shown
    from shelfledger.vision import cli as vcli

    assert vcli.main(["check-config", "--config", str(target)]) == 0


def test_the_copy_button_copies_or_says_how(tool):
    tool.shape(RECT)
    tool.page.locator("#copy").click()
    assert tool.page.locator("#state").inner_text() in (
        "Copied.",
        "Select the text above and copy it yourself.",
    )


def test_the_page_uses_no_inline_event_handlers_or_remote_scripts(tmp_path, prods):
    html = zonetool.build_zone_tool(frame_file(tmp_path / "f.jpg"), tmp_path / "t.html", prods)
    text = html.read_text()
    assert "Content-Security-Policy" in text and "default-src 'none'" in text
    assert "http://" not in text and "https://" not in text
    assert " onclick=" not in text and "<script src" not in text


# ----------------------------------------------------- the browser agrees with the camera


def python_verdict(points) -> bool:
    body = {
        "version": 1,
        "device_id": str(uuid4()),
        "lanes": [{"lane_id": str(uuid4()), "sku_id": str(uuid4()), "polygon": points}],
    }
    try:
        parse_config(json.dumps(body))
    except ConfigError:
        return False
    return True


def test_the_pages_shape_rules_match_the_cameras_on_many_shapes(tool):
    rng = random.Random(7)
    shapes = [
        [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]],
        [[0.1, 0.1], [0.5, 0.5], [0.1, 0.5], [0.5, 0.1]],  # bow-tie
        [[0.1, 0.1], [0.2, 0.1], [0.3, 0.1]],  # a line
        [[0.1, 0.1], [0.1005, 0.1], [0.1, 0.1005]],  # tiny
        [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.3, 0.2], [0.1, 0.5]],  # concave
        [[0.1, 0.1], [0.5, 0.1]],  # two corners
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],  # the whole picture
        [[0.5, 0.5]] * 3,  # one point three times
        [[0.1, 0.1], [0.109, 0.1], [0.109, 0.111], [0.1, 0.111]],  # area just under the minimum
        [[0.1, 0.1], [0.11, 0.1], [0.11, 0.111], [0.1, 0.111]],  # area just over it
        [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.3, 0.1]],  # a corner touching another edge
    ]
    for _ in range(300):
        k = rng.randint(3, 8)
        shapes.append([[round(rng.random(), 3), round(rng.random(), 3)] for _ in range(k)])
    shapes.append(
        [[round(0.5 + 0.4 * (i % 2), 3), round(i / 40, 3)] for i in range(40)]
    )  # 40 corners
    verdicts = tool.page.evaluate(
        "(shapes) => shapes.map(s => zoneTool.validatePolygon(s) === '')", shapes
    )
    disagree = [(s, v) for s, v in zip(shapes, verdicts, strict=True) if v != python_verdict(s)]
    assert disagree == []
    assert verdicts.count(True) > 20 and verdicts.count(False) > 20  # both kinds were exercised


def test_the_pages_inbound_side_matches_the_cameras_for_many_lines(tool):
    rng = random.Random(11)
    cases = []
    for _ in range(200):
        p = [rng.random(), rng.random()]
        q = [rng.random(), rng.random()]
        s = [rng.random(), rng.random()]
        cases.append((p, q, s))
    sides = tool.page.evaluate("(cs) => cs.map(c => zoneTool.sideOf(c[0], c[1], c[2]))", cases)
    checked = 0
    for (p, q, s), side in zip(cases, sides, strict=True):
        if (q[0] - p[0]) ** 2 + (q[1] - p[1]) ** 2 < 1e-3:
            continue
        camera = Line(tuple(p), tuple(q), side, 0.0)
        if abs(camera.signed_distance(tuple(s))) < 1e-6:
            continue
        assert camera.side(tuple(s)) == 1
        checked += 1
    assert checked > 150


# ------------------------------------------------------------------------- the builder


def test_the_page_holds_the_picture_the_products_and_a_fresh_device_id(tmp_path, prods):
    a = zonetool.build_zone_tool(frame_file(tmp_path / "f.jpg"), tmp_path / "a.html", prods)
    b = zonetool.build_zone_tool(frame_file(tmp_path / "f.jpg"), tmp_path / "b.html", prods)
    pinned = uuid4()
    c = zonetool.build_zone_tool(
        frame_file(tmp_path / "f.jpg"), tmp_path / "c.html", prods, device_id=pinned
    )
    text = a.read_text()
    assert "data:image/jpeg;base64," in text and text.count(zonetool.MARKER) == 0
    for name, sku in prods.items():
        assert name in text and str(sku) in text
    assert str(pinned) in c.read_text()
    assert a.read_text() != b.read_text()  # a different device id each time


def test_nothing_in_the_data_can_close_the_script_tag():
    out = zonetool._safe_json({"x": "</script><!-- &   "})  # noqa: SLF001
    assert "<" not in out and ">" not in out and "&" not in out
    assert json.loads(out)["x"] == "</script><!-- &   "


def test_a_bad_picture_is_refused_with_a_reason(tmp_path):
    with pytest.raises(KitError, match="not found"):
        zonetool.build_zone_tool(tmp_path / "none.jpg", tmp_path / "t.html")
    junk = tmp_path / "junk.jpg"
    junk.write_bytes(b"not a picture")
    with pytest.raises(KitError, match="not a usable picture"):
        zonetool.build_zone_tool(junk, tmp_path / "t.html")
    tiny = tmp_path / "tiny.png"
    cv2.imwrite(str(tiny), np.zeros((20, 20, 3), np.uint8))
    with pytest.raises(KitError, match="not a usable picture"):
        zonetool.build_zone_tool(tiny, tmp_path / "t.html")
    huge = tmp_path / "huge.jpg"
    huge.write_bytes(b"\0" * (zonetool.MAX_FRAME_BYTES + 1))
    with pytest.raises(KitError, match="too large"):
        zonetool.build_zone_tool(huge, tmp_path / "t.html")
    assert not (tmp_path / "t.html").exists()


def test_a_png_frame_works_too(tmp_path, prods):
    png = tmp_path / "f.png"
    cv2.imwrite(str(png), np.full((300, 400, 3), 128, np.uint8))
    assert zonetool.build_zone_tool(png, tmp_path / "t.html", prods).exists()


def test_the_page_template_is_shipped_with_the_package():
    from importlib import resources

    page = resources.files("shelfledger.testkit") / "static" / "zone_tool.html"
    assert page.read_text(encoding="utf-8").count(zonetool.MARKER) == 1
    root = Path(__file__).resolve().parents[1]
    assert "testkit/static/*" in (root / "pyproject.toml").read_text()
