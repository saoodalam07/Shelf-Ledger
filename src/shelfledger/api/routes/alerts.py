from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field

from shelfledger.alerts import AlertState
from shelfledger.api.common import ActorDep, ServicesDep, Text, client_ip, reply

router = APIRouter(prefix="/v1/alerts", tags=["shelf alerts"])


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class MovedIn(_In):
    quantity: Annotated[int, Field(ge=1, le=1000)] | None = None


class NoteIn(_In):
    note: Text


class ReasonIn(_In):
    reason: Text


@router.get("")
def list_alerts(
    actor: ActorDep,
    request: Request,
    services: ServicesDep,
    state: Annotated[list[AlertState] | None, Query()] = None,
):
    """Products found on the wrong rack. By default only the ones still to do."""
    return reply(
        services.alerts.list_alerts(actor, actor.store_id, states=state, ip=client_ip(request))
    )


@router.get("/{alert_id}")
def get_alert(alert_id: UUID, actor: ActorDep, request: Request, services: ServicesDep):
    return reply(services.alerts.get_alert(actor, alert_id, ip=client_ip(request)))


@router.post("/{alert_id}/moved-back")
def moved_back(
    alert_id: UUID, body: MovedIn, actor: ActorDep, request: Request, services: ServicesDep
):
    """Staff put the product back on its own rack (all of it, or `quantity`)."""
    return reply(
        services.alerts.mark_moved_back(actor, alert_id, body.quantity, ip=client_ip(request))
    )


@router.post("/{alert_id}/cannot-find")
def cannot_find(
    alert_id: UUID, body: NoteIn, actor: ActorDep, request: Request, services: ServicesDep
):
    """Staff looked and it is not there: the alert goes to the manager."""
    return reply(services.alerts.cannot_find(actor, alert_id, body.note, ip=client_ip(request)))


@router.post("/{alert_id}/close")
def close(alert_id: UUID, body: ReasonIn, actor: ActorDep, request: Request, services: ServicesDep):
    """A manager closes the alert with a written reason."""
    return reply(services.alerts.close_alert(actor, alert_id, body.reason, ip=client_ip(request)))
