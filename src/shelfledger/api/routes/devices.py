"""Signed events from cameras and edge servers.

Every request carries four headers and a JSON body:

    X-Device-Id    the device's ID (a UUID)
    X-Timestamp-Ms milliseconds since the Unix epoch, set by the device
    X-Nonce        a one-time value (16-64 characters from A-Z a-z 0-9 _ -)
    X-Signature    Ed25519 signature, base64url without padding (86 characters)

The signature covers the device ID, the time, the nonce and the exact body bytes, so an event
cannot be changed, moved to another device or sent twice. The device must have been registered
by an admin for one store, and may only name lanes, tracks and trolleys of that store.
"""

import base64
import re
from datetime import datetime, timedelta
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter
from starlette.concurrency import run_in_threadpool

from shelfledger.api import ownership
from shelfledger.api.common import Services, ServicesDep, client_ip, reply
from shelfledger.api.errors import BadPayload, RateLimited
from shelfledger.identity import EventRejected, SignedEvent, VerifiedEvent, audit
from shelfledger.ledger import Candidate

router = APIRouter(prefix="/v1/device", tags=["devices"])

_NONCE = re.compile(r"^[A-Za-z0-9_-]{16,64}$")
_SIGNATURE = re.compile(r"^[A-Za-z0-9_-]{86}$")  # 64 bytes, base64url without padding
_DEVICE_TYPES = {"camera", "edge_server"}  # sensors that only count do not send these events
_MAX_PAST = timedelta(minutes=10)
_MAX_FUTURE = timedelta(seconds=60)


class _Ev(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Cand(_Ev):
    track_id: UUID
    score: Annotated[float, Field(ge=0.0, le=1.0)]


class TrackOpen(_Ev):
    type: Literal["track_open"]


class TrackHandoff(_Ev):
    type: Literal["track_handoff"]
    old_track_id: UUID
    new_track_id: UUID


class ShelfCount(_Ev):
    type: Literal["shelf_count"]
    lane_id: UUID
    ts: AwareDatetime
    count_before: Annotated[int, Field(ge=0, le=10_000)]
    count_after: Annotated[int, Field(ge=0, le=10_000)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    candidates: Annotated[list[Cand], Field(max_length=25)] = []


class PutBack(_Ev):
    type: Literal["put_back"]
    lane_id: UUID
    quantity: Annotated[int, Field(ge=1, le=100)]
    track_id: UUID | None = None


class LineCrossing(_Ev):
    type: Literal["line_crossing"]
    track_id: UUID
    line: Literal["billing", "exit"]
    direction: Literal["inbound", "outbound"]
    ts: AwareDatetime


class Sighting(_Ev):
    type: Literal["shelf_sighting"]
    found_lane_id: UUID
    sku_id: UUID
    quantity: Annotated[int, Field(ge=1, le=100)]
    track_id: UUID | None = None


class SightingGone(_Ev):
    type: Literal["shelf_gone"]
    found_lane_id: UUID
    sku_id: UUID


class CartLinkTrack(_Ev):
    type: Literal["cart_link_track"]
    trolley_no: Annotated[int, Field(ge=1, le=9999)]
    track_id: UUID


class CartAdd(_Ev):
    type: Literal["cart_add"]
    trolley_no: Annotated[int, Field(ge=1, le=9999)]
    sku_id: UUID | None = None
    quantity: Annotated[int, Field(ge=1, le=100)]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    guess_sku_id: UUID | None = None


class CartRemove(_Ev):
    type: Literal["cart_remove"]
    trolley_no: Annotated[int, Field(ge=1, le=9999)]
    sku_id: UUID
    quantity: Annotated[int, Field(ge=1, le=100)]


Event = Annotated[
    TrackOpen
    | TrackHandoff
    | ShelfCount
    | PutBack
    | LineCrossing
    | Sighting
    | SightingGone
    | CartLinkTrack
    | CartAdd
    | CartRemove,
    Field(discriminator="type"),
]
_EVENT = TypeAdapter(Event)


class _Refused(Exception):
    """A signed event the device was not allowed to send; answered as a rejected event."""


def _decode_signature(text: str) -> bytes:
    if not _SIGNATURE.match(text):
        raise EventRejected("bad_format")
    return base64.urlsafe_b64decode(text + "==")


def _signed_event(request: Request, body: bytes) -> SignedEvent:
    h = request.headers
    try:
        device_id = UUID(h.get("x-device-id", ""))
        ts_ms = int(h.get("x-timestamp-ms", ""))
    except ValueError:
        raise EventRejected("bad_format") from None
    nonce = h.get("x-nonce", "")
    if not _NONCE.match(nonce):
        raise EventRejected("bad_format")
    return SignedEvent(device_id, ts_ms, nonce, body, _decode_signature(h.get("x-signature", "")))


def _in_time(moment: datetime, around: datetime) -> None:
    """A camera reports what it saw a moment ago, not hours ago and not in the future."""
    if not around - _MAX_PAST <= moment <= around + _MAX_FUTURE:
        raise _Refused


def _handle(services: Services, device: VerifiedEvent, event: Event, ip: str | None):
    store = device.store_id
    assert store is not None  # checked by the caller

    def inside(kind: str, key: UUID, found: str | None) -> None:
        ownership.require_in_store(services, device.device_id, store, kind, key, found, ip)

    def lane(lane_id: UUID) -> None:
        inside("lane", lane_id, ownership.lane_store(services, lane_id))

    def track(track_id: UUID | None) -> None:
        if track_id is not None:
            inside("track", track_id, ownership.track_store(services, track_id))

    ledger = services.ledger
    match event:
        case TrackOpen():
            return {"track_id": ledger.open_track(store, device.ts)}
        case TrackHandoff():
            track(event.old_track_id)
            track(event.new_track_id)
            ledger.hand_off(event.old_track_id, event.new_track_id, device.ts)
            return {"linked": True}
        case ShelfCount():
            _in_time(event.ts, device.ts)
            lane(event.lane_id)
            for cand in event.candidates:
                track(cand.track_id)
            result = ledger.ingest_shelf_event(
                event.lane_id,
                ts=event.ts,
                count_before=event.count_before,
                count_after=event.count_after,
                confidence=event.confidence,
                source="camera",
                device_id=device.device_id,
                candidates=[Candidate(c.track_id, c.score) for c in event.candidates],
            )
            return result
        case PutBack():
            lane(event.lane_id)
            track(event.track_id)
            returned = ledger.record_return(event.lane_id, event.quantity, track_id=event.track_id)
            return {"returned_units": len(returned)}
        case LineCrossing():
            _in_time(event.ts, device.ts)
            track(event.track_id)
            crossing = ledger.record_line_crossing(
                event.track_id, event.line, event.direction, event.ts, ip=ip
            )
            review = crossing.escalation
            return {
                "crossing_id": crossing.crossing_id,
                "review_opened": review is not None,
                "case_id": review.case_id if review else None,
            }
        case Sighting():
            lane(event.found_lane_id)
            track(event.track_id)
            return services.alerts.report_sighting(
                event.found_lane_id, event.sku_id, event.quantity, track_id=event.track_id
            )
        case SightingGone():
            lane(event.found_lane_id)
            return {"closed": services.alerts.camera_saw_gone(event.found_lane_id, event.sku_id)}
        case CartLinkTrack():
            track(event.track_id)
            cart_id = services.carts.live_cart(store, event.trolley_no)
            if cart_id is None:
                return {"accepted": False, "reason": "no open cart for this trolley"}
            return {
                "accepted": True,
                "newly_linked": services.carts.link_track(cart_id, event.track_id),
            }
        case CartAdd():
            cart_id = services.carts.live_cart(store, event.trolley_no)
            if cart_id is None:
                return {"accepted": False, "reason": "no open cart for this trolley"}
            return services.carts.camera_add(
                cart_id,
                event.sku_id,
                event.quantity,
                event.confidence,
                guess_sku_id=event.guess_sku_id,
            )
        case CartRemove():
            cart_id = services.carts.live_cart(store, event.trolley_no)
            if cart_id is None:
                return {"accepted": False, "reason": "no open cart for this trolley"}
            return services.carts.camera_remove(cart_id, event.sku_id, event.quantity)
    raise AssertionError("unhandled event type")  # pragma: no cover


def _process(services: Services, signed: SignedEvent, ip: str | None):
    device = services.identity.verify_event(signed)
    if not services.device_limiter.allow(str(device.device_id)):
        raise RateLimited
    if device.store_id is None or device.device_type not in _DEVICE_TYPES:
        with services.connect() as conn:
            audit.record(
                conn,
                action="event.rejected",
                object=f"device:{device.device_id}",
                reason="device_not_assigned" if device.store_id is None else "device_type",
                ip=ip,
            )
        raise EventRejected("device_not_assigned")
    try:
        event = _EVENT.validate_json(device.payload)
    except ValueError:
        with services.connect() as conn:
            audit.record(
                conn,
                action="event.rejected",
                object=f"device:{device.device_id}",
                reason="bad_payload",
                ip=ip,
            )
        raise BadPayload from None
    try:
        return _handle(services, device, event, ip)
    except _Refused:
        with services.connect() as conn:
            audit.record(
                conn,
                action="event.rejected",
                object=f"device:{device.device_id}",
                reason="time_out_of_range",
                ip=ip,
            )
        raise BadPayload("The event time is not close to now.") from None


@router.post("/events")
async def receive_event(request: Request, services: ServicesDep):
    """One signed event. The answer says what the ledger did, and carries no personal data."""
    ip = client_ip(request)
    if not services.device_limiter.allow(f"ip:{ip}"):
        raise RateLimited
    body = await request.body()
    signed = _signed_event(request, body)
    result = await run_in_threadpool(_process, services, signed, ip)
    return reply(result)
