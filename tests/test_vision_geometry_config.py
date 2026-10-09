"""Geometry, boxes and the camera settings file."""

import json
import uuid

import pytest

from shelfledger.vision.config import MAX_CONFIG_BYTES, ConfigError, load_config, parse_config
from shelfledger.vision.geometry import (
    Line,
    point_in_polygon,
    polygon_area,
    polygon_box,
    polygon_box_overlap,
    polygon_is_simple,
)
from shelfledger.vision.types import Box

SQUARE = [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)]
L_SHAPE = [(0.0, 0.0), (0.6, 0.0), (0.6, 0.2), (0.2, 0.2), (0.2, 0.6), (0.0, 0.6)]


# ------------------------------------------------------------------------------------- boxes


def test_box_basics():
    b = Box(0.1, 0.2, 0.5, 0.6)
    assert b.w == pytest.approx(0.4) and b.h == pytest.approx(0.4)
    assert b.area == pytest.approx(0.16) and b.center == pytest.approx((0.3, 0.4))
    assert b.diagonal == pytest.approx(0.4 * 2**0.5)


@pytest.mark.parametrize(
    "args",
    [(0.5, 0.1, 0.1, 0.5), (0.1, 0.5, 0.5, 0.1), (float("nan"), 0, 1, 1), (0, 0, float("inf"), 1)],
)
def test_box_refuses_nonsense(args):
    with pytest.raises(ValueError):
        Box(*args)


def test_iou_and_fraction():
    a, b = Box(0, 0, 0.4, 0.4), Box(0.2, 0, 0.6, 0.4)
    assert a.iou(b) == pytest.approx(1 / 3)
    assert a.fraction_inside(b) == pytest.approx(0.5)
    assert a.iou(Box(0.5, 0.5, 0.9, 0.9)) == 0.0
    assert Box(0.1, 0.1, 0.1, 0.5).iou(Box(0.1, 0.1, 0.1, 0.5)) == 0.0  # no area: no overlap
    assert Box(0, 0, 0, 0).fraction_inside(a) == 0.0


def test_grown_and_clipped():
    g = Box(0.4, 0.4, 0.6, 0.6).grown(0.5)
    assert (g.x1, g.x2) == pytest.approx((0.3, 0.7))
    c = Box(-0.2, -0.1, 1.3, 1.1).clipped()
    assert (c.x1, c.y1, c.x2, c.y2) == (0.0, 0.0, 1.0, 1.0)


# ---------------------------------------------------------------------------------- polygons


def test_area_is_positive_whatever_the_direction():
    assert polygon_area(SQUARE) == pytest.approx(0.16)
    assert polygon_area(SQUARE[::-1]) == pytest.approx(0.16)
    assert polygon_area(L_SHAPE) == pytest.approx(0.6 * 0.2 + 0.2 * 0.4)


def test_simple_polygons():
    assert polygon_is_simple(SQUARE) and polygon_is_simple(L_SHAPE)
    bow_tie = [(0.1, 0.1), (0.5, 0.5), (0.5, 0.1), (0.1, 0.5)]
    assert not polygon_is_simple(bow_tie)


@pytest.mark.parametrize(
    "point,inside",
    [((0.3, 0.3), True), ((0.05, 0.3), False), ((0.6, 0.3), False), ((0.3, 0.7), False)],
)
def test_point_in_square(point, inside):
    assert point_in_polygon(point, SQUARE) is inside


def test_point_in_concave_polygon():
    assert point_in_polygon((0.1, 0.4), L_SHAPE)  # the tall arm
    assert point_in_polygon((0.5, 0.1), L_SHAPE)  # the long arm
    assert not point_in_polygon((0.4, 0.4), L_SHAPE)  # the notch


def test_polygon_box_overlap():
    assert polygon_box_overlap(SQUARE, Box(0, 0, 1, 1)) == pytest.approx(0.16)
    assert polygon_box_overlap(SQUARE, Box(0.3, 0.3, 0.7, 0.7)) == pytest.approx(0.04)
    assert polygon_box_overlap(SQUARE, Box(0.6, 0.6, 0.9, 0.9)) == 0.0
    assert polygon_box_overlap(L_SHAPE, Box(0.3, 0.3, 0.5, 0.5)) == 0.0  # only the notch
    assert polygon_box(SQUARE) == Box(0.1, 0.1, 0.5, 0.5)


# ------------------------------------------------------------------------------------ lines


def test_line_sides_follow_the_declared_inbound_side():
    # a horizontal line pointing right; "right" of that direction is DOWN the picture
    down = Line((0.0, 0.5), (1.0, 0.5), "right", 0.02)
    assert down.side((0.5, 0.8)) == 1 and down.side((0.5, 0.2)) == -1
    up = Line((0.0, 0.5), (1.0, 0.5), "left", 0.02)
    assert up.side((0.5, 0.8)) == -1 and up.side((0.5, 0.2)) == 1


def test_line_dead_band_stops_flicker():
    line = Line((0.0, 0.5), (1.0, 0.5), "right", 0.03)
    assert line.side((0.5, 0.51)) == 0 and line.side((0.5, 0.49)) == 0
    assert line.side((0.5, 0.54)) == 1 and line.side((0.5, 0.46)) == -1


def test_line_along_and_validation():
    line = Line((0.2, 0.5), (0.8, 0.5), "left", 0.0)
    assert line.along((0.2, 0.9)) == pytest.approx(0.0)
    assert line.along((0.5, 0.1)) == pytest.approx(0.5)
    assert line.along((0.9, 0.5)) > 1.0
    with pytest.raises(ValueError):
        Line((0.1, 0.1), (0.1, 0.1), "left", 0.0)
    with pytest.raises(ValueError):
        Line((0.0, 0.0), (1.0, 0.0), "up", 0.0)


def test_sloped_line_distance():
    line = Line((0.0, 0.0), (1.0, 1.0), "right", 0.0)  # points down-right; its right is below-left
    assert line.signed_distance((0.0, 1.0)) == pytest.approx(2**-0.5)
    assert line.side((1.0, 0.0)) == -1


# --------------------------------------------------------------------------------- settings


def good() -> dict:
    return {
        "version": 1,
        "device_id": str(uuid.uuid4()),
        "lanes": [
            {
                "lane_id": str(uuid.uuid4()),
                "sku_id": str(uuid.uuid4()),
                "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]],
            }
        ],
        "trolleys": [
            {"trolley_no": 3, "polygon": [[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]]}
        ],
        "lines": [{"kind": "exit", "p": [0, 0.1], "q": [1, 0.1], "inbound_side": "right"}],
    }


def parse(data: dict):
    return parse_config(json.dumps(data))


def test_a_good_file_loads_with_defaults():
    cfg = parse(good())
    assert len(cfg.lanes) == 1 and cfg.tuning.zone_dwell_s == 0.4
    assert cfg.tuning.uncalibrated_cap < 0.85  # an uncalibrated camera can never bill by itself


def test_load_from_disk(tmp_path):
    path = tmp_path / "cam.json"
    path.write_text(json.dumps(good()))
    assert load_config(path).trolleys[0].trolley_no == 3


def test_unreadable_or_huge_or_binary_files(tmp_path):
    with pytest.raises(ConfigError, match="cannot be read"):
        load_config(tmp_path / "missing.json")
    big = tmp_path / "big.json"
    big.write_bytes(b" " * (MAX_CONFIG_BYTES + 1))
    with pytest.raises(ConfigError, match="too large"):
        load_config(big)
    binary = tmp_path / "bin.json"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(ConfigError, match="UTF-8"):
        load_config(binary)


@pytest.mark.parametrize("text", ["", "{", "[]", "null", '{"version": 1', "\x00"])
def test_not_json_or_not_an_object(text):
    with pytest.raises(ConfigError):
        parse_config(text)


def mutate(fn):
    data = good()
    fn(data)
    return data


BAD = {
    "unknown top-level key": lambda d: d.update(colour="red"),
    "wrong version": lambda d: d.update(version=2),
    "device id not a uuid": lambda d: d.update(device_id="nope"),
    "coordinate above 1": lambda d: d["lanes"][0]["polygon"].__setitem__(0, [1.5, 0.1]),
    "coordinate below 0": lambda d: d["lanes"][0]["polygon"].__setitem__(0, [-0.1, 0.1]),
    "polygon of two points": lambda d: d["lanes"][0].update(polygon=[[0.1, 0.1], [0.4, 0.4]]),
    "polygon in a line": lambda d: d["lanes"][0].update(
        polygon=[[0.1, 0.1], [0.2, 0.2], [0.3, 0.3]]
    ),
    "bow-tie polygon": lambda d: d["lanes"][0].update(
        polygon=[[0.1, 0.1], [0.5, 0.5], [0.5, 0.1], [0.1, 0.5]]
    ),
    "tiny polygon": lambda d: d["lanes"][0].update(
        polygon=[[0.1, 0.1], [0.105, 0.1], [0.105, 0.105], [0.1, 0.105]]
    ),
    "same lane twice": lambda d: d["lanes"].append(dict(d["lanes"][0])),
    "same trolley twice": lambda d: d["trolleys"].append(dict(d["trolleys"][0])),
    "trolley number zero": lambda d: d["trolleys"][0].update(trolley_no=0),
    "trolley number huge": lambda d: d["trolleys"][0].update(trolley_no=10000),
    "line too short": lambda d: d["lines"][0].update(p=[0.5, 0.5], q=[0.51, 0.5]),
    "line kind unknown": lambda d: d["lines"][0].update(kind="side-door"),
    "inbound side unknown": lambda d: d["lines"][0].update(inbound_side="up"),
    "nothing to watch": lambda d: d.update(lanes=[], trolleys=[], lines=[]),
    "three exit lines": lambda d: d["lines"].extend(dict(d["lines"][0]) for _ in range(2)),
    "tuning out of range": lambda d: d.update(tuning={"zone_dwell_s": 99}),
    "tuning unknown key": lambda d: d.update(tuning={"hocus": 1}),
    "cap above the auto-bill level": lambda d: d.update(tuning={"uncalibrated_cap": 0.9}),
    "age shorter than dwell": lambda d: d.update(
        tuning={"item_max_age_s": 0.2, "zone_dwell_s": 0.5}
    ),
    "string for a number": lambda d: d.update(tuning={"min_hits": "3"}),
    "bool for a number": lambda d: d.update(tuning={"min_hits": True}),
}


@pytest.mark.parametrize("name", list(BAD))
def test_bad_files_are_refused(name):
    with pytest.raises(ConfigError):
        parse(mutate(BAD[name]))


def test_nan_and_infinity_are_refused():
    text = json.dumps(good())[:-1] + ', "tuning": {"zone_dwell_s": NaN}}'
    with pytest.raises(ConfigError):
        parse_config(text)
    text = json.dumps(good())[:-1] + ', "tuning": {"zone_dwell_s": Infinity}}'
    with pytest.raises(ConfigError):
        parse_config(text)


def test_error_text_never_echoes_values():
    data = good()
    data["device_id"] = "SECRET-TOKEN-1234"
    with pytest.raises(ConfigError) as err:
        parse(data)
    assert "SECRET-TOKEN-1234" not in str(err.value)
    assert "device_id" in str(err.value)


def test_tuning_is_frozen():
    cfg = parse(good())
    with pytest.raises(ValueError):
        cfg.tuning.min_hits = 99


def test_the_example_settings_file_in_the_docs_is_valid():
    from pathlib import Path

    from shelfledger.vision.config import load_config

    cfg = load_config(Path(__file__).parent.parent / "docs" / "camera-config.example.json")
    assert len(cfg.lanes) == 2 and len(cfg.trolleys) == 1 and cfg.lines[0].kind == "exit"
