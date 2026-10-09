from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

from shelfledger.api.common import ActorDep, ServicesDep, Text, Uid, client_ip, reply

router = APIRouter(prefix="/v1", tags=["stock"])

Quantity = Annotated[int, Field(ge=1, le=100_000)]


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ReceiveIn(_In):
    sku_id: Uid
    quantity: Quantity
    note: Text | None = None


class MoveIn(_In):
    quantity: Quantity
    note: Text | None = None


class WriteOffIn(_In):
    sku_id: Uid
    quantity: Quantity
    note: Text
    lane_id: Uid | None = None


@router.get("/lanes")
def lanes(actor: ActorDep, request: Request, services: ServicesDep):
    """Every rack lane of your store and the product that belongs on it."""
    return reply(services.ledger.list_lanes(actor, actor.store_id, ip=client_ip(request)))


@router.get("/stock")
def stock(actor: ActorDep, request: Request, services: ServicesDep):
    """Stock of every product: godown, expected on the racks, seen on the racks, gap."""
    rows = services.ledger.stock_overview(actor, actor.store_id, ip=client_ip(request))
    return reply([{"product": name, "levels": levels} for name, levels in rows])


@router.post("/stock/receive", status_code=201)
def receive(body: ReceiveIn, actor: ActorDep, request: Request, services: ServicesDep):
    """Stock arrives from a supplier into the godown (manager)."""
    movement = services.ledger.receive_stock(
        actor,
        store_id=actor.store_id,
        sku_id=body.sku_id,
        quantity=body.quantity,
        note=body.note,
        ip=client_ip(request),
    )
    return reply({"movement_id": movement}, 201)


@router.post("/stock/write-off", status_code=201)
def write_off(body: WriteOffIn, actor: ActorDep, request: Request, services: ServicesDep):
    """A manager removes damaged or expired units from the books, with a reason."""
    movement = services.ledger.write_off(
        actor,
        store_id=actor.store_id,
        sku_id=body.sku_id,
        quantity=body.quantity,
        note=body.note,
        lane_id=body.lane_id,
        ip=client_ip(request),
    )
    return reply({"movement_id": movement}, 201)


@router.post("/lanes/{lane_id}/restock", status_code=201)
def restock(lane_id: UUID, body: MoveIn, actor: ActorDep, request: Request, services: ServicesDep):
    """Staff move units from the godown onto the rack."""
    movement = services.ledger.restock_lane(
        actor, lane_id, body.quantity, note=body.note, ip=client_ip(request)
    )
    return reply({"movement_id": movement}, 201)


@router.post("/lanes/{lane_id}/pull-back", status_code=201)
def pull_back(
    lane_id: UUID, body: MoveIn, actor: ActorDep, request: Request, services: ServicesDep
):
    """Staff move units from the rack back to the godown."""
    movement = services.ledger.pull_back(
        actor, lane_id, body.quantity, note=body.note, ip=client_ip(request)
    )
    return reply({"movement_id": movement}, 201)
