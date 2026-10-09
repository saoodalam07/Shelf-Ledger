"""Zones and lines on the picture, in normalised coordinates.

A zone is a polygon (a rack lane, the opening of a trolley). A line is a segment with a
declared "inbound" side. Everything here is plain geometry with no knowledge of shops.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from shelfledger.vision.types import Box

Point = tuple[float, float]


def polygon_area(points: Sequence[Point]) -> float:
    """Shoelace area, always positive."""
    total = 0.0
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def _segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool:
    """True when segment ab properly crosses segment cd (touching at an end does not count)."""

    def turn(p: Point, q: Point, r: Point) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1, d2 = turn(c, d, a), turn(c, d, b)
    d3, d4 = turn(a, b, c), turn(a, b, d)
    return d1 * d2 < 0 and d3 * d4 < 0


def polygon_is_simple(points: Sequence[Point]) -> bool:
    """No two edges cross each other (a bow-tie is refused: its area would be meaningless)."""
    n = len(points)
    for i in range(n):
        a, b = points[i], points[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i or (j + 1) % n == i or (i + 1) % n == j:
                continue
            c, d = points[j], points[(j + 1) % n]
            if _segments_cross(a, b, c, d):
                return False
    return True


def point_in_polygon(point: Point, points: Sequence[Point]) -> bool:
    x, y = point
    inside = False
    n = len(points)
    for i in range(n):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            cross_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < cross_x:
                inside = not inside
    return inside


def _clip(subject: list[Point], inside, intersect) -> list[Point]:
    output: list[Point] = []
    if not subject:
        return output
    previous = subject[-1]
    for current in subject:
        if inside(current):
            if not inside(previous):
                output.append(intersect(previous, current))
            output.append(current)
        elif inside(previous):
            output.append(intersect(previous, current))
        previous = current
    return output


def polygon_box_overlap(points: Sequence[Point], box: Box) -> float:
    """Area of the polygon that lies inside the box (Sutherland-Hodgman against the box)."""
    poly = list(points)

    def x_cut(x: float):
        return lambda p, q: (x, p[1] + (x - p[0]) * (q[1] - p[1]) / (q[0] - p[0]))

    def y_cut(y: float):
        return lambda p, q: (p[0] + (y - p[1]) * (q[0] - p[0]) / (q[1] - p[1]), y)

    poly = _clip(poly, lambda p: p[0] >= box.x1, x_cut(box.x1))
    poly = _clip(poly, lambda p: p[0] <= box.x2, x_cut(box.x2))
    poly = _clip(poly, lambda p: p[1] >= box.y1, y_cut(box.y1))
    poly = _clip(poly, lambda p: p[1] <= box.y2, y_cut(box.y2))
    return polygon_area(poly) if len(poly) >= 3 else 0.0


def polygon_box(points: Sequence[Point]) -> Box:
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    return Box(min(xs), min(ys), max(xs), max(ys))


class Line:
    """A directed segment p -> q. `inbound_side` is the side the shop floor is on, 'left' or
    'right' of the direction p -> q as seen in the picture (y pointing down): stepping onto it is
    "inbound", stepping off it is "outbound". Distances are in normalised units; a small dead
    band stops a person who stands on the line from crossing it back and forth."""

    def __init__(self, p: Point, q: Point, inbound_side: str, margin: float) -> None:
        if inbound_side not in ("left", "right"):
            raise ValueError("inbound_side must be 'left' or 'right'.")
        self.p, self.q = p, q
        self._length = math.hypot(q[0] - p[0], q[1] - p[1])
        if self._length <= 0:
            raise ValueError("A line needs two different points.")
        self.margin = margin
        self._sign = 1.0 if inbound_side == "left" else -1.0

    def signed_distance(self, point: Point) -> float:
        """Positive on the inbound side, negative on the outbound side."""
        cross = (self.q[0] - self.p[0]) * (point[1] - self.p[1]) - (self.q[1] - self.p[1]) * (
            point[0] - self.p[0]
        )
        # In image coordinates (y down) a positive cross product is on the RIGHT of p -> q.
        return -self._sign * cross / self._length

    def side(self, point: Point) -> int:
        """+1 inbound, -1 outbound, 0 inside the dead band."""
        d = self.signed_distance(point)
        if d > self.margin:
            return 1
        if d < -self.margin:
            return -1
        return 0

    def along(self, point: Point) -> float:
        """Where the point's shadow falls on the line: 0 at p, 1 at q (outside 0..1 = beside it)."""
        dx, dy = self.q[0] - self.p[0], self.q[1] - self.p[1]
        return ((point[0] - self.p[0]) * dx + (point[1] - self.p[1]) * dy) / (self._length**2)
