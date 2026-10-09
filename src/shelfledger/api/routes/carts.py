from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from shelfledger.api.common import ActorDep, ServicesDep, Text, client_ip, reply

router = APIRouter(prefix="/v1/carts", tags=["carts"])

Barcode = Annotated[str, Field(min_length=1, max_length=64)]
Quantity = Annotated[int, Field(ge=1, le=1000)]


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class OpenIn(_In):
    trolley_no: Annotated[int, Field(ge=1, le=9999)]


class CloseIn(_In):
    reason: Text | None = None


class ScanIn(_In):
    barcode: Barcode
    quantity: Quantity = 1


class FixIn(_In):
    barcode: Barcode
    quantity: Quantity | None = None


class QuantityIn(_In):
    quantity: Quantity
    reason: Text | None = None


class ReasonIn(_In):
    reason: Text


class PayIn(_In):
    counter_id: Annotated[str, Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")]
    external_ref: Annotated[str, Field(min_length=1, max_length=64)] | None = None


@router.get("")
def list_carts(actor: ActorDep, request: Request, services: ServicesDep):
    """Every live trolley of your store."""
    return reply(services.carts.list_carts(actor, actor.store_id, ip=client_ip(request)))


@router.post("", status_code=201)
def open_cart(body: OpenIn, actor: ActorDep, request: Request, services: ServicesDep):
    cart_id = services.carts.open_cart(
        actor, actor.store_id, body.trolley_no, ip=client_ip(request)
    )
    return reply({"cart_id": cart_id}, 201)


@router.get("/{cart_id}")
def get_cart(cart_id: UUID, actor: ActorDep, request: Request, services: ServicesDep):
    return reply(services.carts.get_cart(actor, cart_id, ip=client_ip(request)))


@router.post("/{cart_id}/close", status_code=204)
def close_cart(
    cart_id: UUID, body: CloseIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.carts.close_cart(actor, cart_id, reason=body.reason, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/{cart_id}/scan", status_code=201)
def scan(cart_id: UUID, body: ScanIn, actor: ActorDep, request: Request, services: ServicesDep):
    line_id = services.carts.scan_item(
        actor, cart_id, body.barcode, body.quantity, ip=client_ip(request)
    )
    return reply({"line_id": line_id}, 201)


@router.post("/{cart_id}/manual", status_code=204)
def manual(
    cart_id: UUID, body: ReasonIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.carts.switch_to_manual(actor, cart_id, body.reason, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/{cart_id}/bill")
def bill(cart_id: UUID, actor: ActorDep, request: Request, services: ServicesDep):
    """Freeze the bill. Refused while any line still waits for the cashier."""
    return reply(services.carts.generate_bill(actor, cart_id, ip=client_ip(request)))


@router.post("/{cart_id}/reopen", status_code=204)
def reopen(
    cart_id: UUID, body: ReasonIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.carts.reopen(actor, cart_id, body.reason, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/{cart_id}/pay")
def pay(cart_id: UUID, body: PayIn, actor: ActorDep, request: Request, services: ServicesDep):
    """The customer paid at the counter (the payment itself stays in the POS)."""
    return reply(
        services.carts.record_payment(
            actor, cart_id, body.counter_id, external_ref=body.external_ref, ip=client_ip(request)
        )
    )


@router.post("/lines/{line_id}/confirm", status_code=204)
def confirm(line_id: UUID, actor: ActorDep, request: Request, services: ServicesDep) -> Response:
    services.carts.confirm_line(actor, line_id, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/lines/{line_id}/fix", status_code=201)
def fix(line_id: UUID, body: FixIn, actor: ActorDep, request: Request, services: ServicesDep):
    new_line = services.carts.fix_line(
        actor, line_id, body.barcode, body.quantity, ip=client_ip(request)
    )
    return reply({"line_id": new_line}, 201)


@router.post("/lines/{line_id}/quantity", status_code=204)
def quantity(
    line_id: UUID, body: QuantityIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.carts.set_quantity(actor, line_id, body.quantity, body.reason, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/lines/{line_id}/remove", status_code=204)
def remove(
    line_id: UUID, body: ReasonIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.carts.remove_line(actor, line_id, body.reason, ip=client_ip(request))
    return Response(status_code=204)
