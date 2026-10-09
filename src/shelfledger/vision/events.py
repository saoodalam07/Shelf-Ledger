"""What the camera side sends: exactly the JSON the API's /v1/device/events accepts.

Nothing here carries a picture, a name or a face. People are random track IDs handed out by the
server, products are SKU IDs, places are lane IDs and trolley numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID


@dataclass(frozen=True)
class OutEvent:
    payload: dict[str, Any]
    at: datetime  # when it happened; the sender drops events that grew too old to be accepted

    @property
    def type(self) -> str:
        return str(self.payload["type"])


def _iso(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def _s(value: UUID | None) -> str | None:
    return None if value is None else str(value)


def track_open(at: datetime) -> OutEvent:
    return OutEvent({"type": "track_open"}, at)


def track_handoff(old: UUID, new: UUID, at: datetime) -> OutEvent:
    return OutEvent(
        {"type": "track_handoff", "old_track_id": str(old), "new_track_id": str(new)}, at
    )


def shelf_count(
    lane_id: UUID,
    ts: datetime,
    before: int,
    after: int,
    confidence: float,
    candidates: list[tuple[UUID, float]],
    at: datetime,
) -> OutEvent:
    return OutEvent(
        {
            "type": "shelf_count",
            "lane_id": str(lane_id),
            "ts": _iso(ts),
            "count_before": before,
            "count_after": after,
            "confidence": round(confidence, 4),
            "candidates": [{"track_id": str(t), "score": round(s, 4)} for t, s in candidates],
        },
        at,
    )


def put_back(lane_id: UUID, quantity: int, track_id: UUID | None, at: datetime) -> OutEvent:
    body: dict[str, Any] = {"type": "put_back", "lane_id": str(lane_id), "quantity": quantity}
    if track_id is not None:
        body["track_id"] = str(track_id)
    return OutEvent(body, at)


def line_crossing(
    track_id: UUID, line: str, direction: str, ts: datetime, at: datetime
) -> OutEvent:
    return OutEvent(
        {
            "type": "line_crossing",
            "track_id": str(track_id),
            "line": line,
            "direction": direction,
            "ts": _iso(ts),
        },
        at,
    )


def shelf_sighting(
    lane_id: UUID, sku_id: UUID, quantity: int, track_id: UUID | None, at: datetime
) -> OutEvent:
    body: dict[str, Any] = {
        "type": "shelf_sighting",
        "found_lane_id": str(lane_id),
        "sku_id": str(sku_id),
        "quantity": quantity,
    }
    if track_id is not None:
        body["track_id"] = str(track_id)
    return OutEvent(body, at)


def shelf_gone(lane_id: UUID, sku_id: UUID, at: datetime) -> OutEvent:
    return OutEvent(
        {"type": "shelf_gone", "found_lane_id": str(lane_id), "sku_id": str(sku_id)}, at
    )


def cart_link_track(trolley_no: int, track_id: UUID, at: datetime) -> OutEvent:
    return OutEvent(
        {"type": "cart_link_track", "trolley_no": trolley_no, "track_id": str(track_id)}, at
    )


def cart_add(
    trolley_no: int,
    sku_id: UUID | None,
    quantity: int,
    confidence: float,
    guess_sku_id: UUID | None,
    at: datetime,
) -> OutEvent:
    body: dict[str, Any] = {
        "type": "cart_add",
        "trolley_no": trolley_no,
        "quantity": quantity,
        "confidence": round(confidence, 4),
    }
    if sku_id is not None:
        body["sku_id"] = str(sku_id)
    if guess_sku_id is not None:
        body["guess_sku_id"] = str(guess_sku_id)
    return OutEvent(body, at)


def cart_remove(trolley_no: int, sku_id: UUID, quantity: int, at: datetime) -> OutEvent:
    return OutEvent(
        {
            "type": "cart_remove",
            "trolley_no": trolley_no,
            "sku_id": str(sku_id),
            "quantity": quantity,
        },
        at,
    )
