from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from shelfledger.api.common import ActorDep, ServicesDep, Text, Uid, client_ip, reply
from shelfledger.cases import CaseState, Outcome

router = APIRouter(prefix="/v1/cases", tags=["cases"])


class ResolveIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    outcome: Annotated[Outcome, Field(strict=False)]  # a word from the list, as text
    reason: Text
    bill_id: Uid | None = None


@router.get("")
def list_cases(
    actor: ActorDep,
    request: Request,
    services: ServicesDep,
    state: Annotated[list[CaseState] | None, Query()] = None,
):
    """The newest review cases of your store, optionally only some states."""
    return reply(
        services.cases.list_cases(actor, actor.store_id, states=state, ip=client_ip(request))
    )


@router.get("/{case_id}")
def get_case(case_id: UUID, actor: ActorDep, request: Request, services: ServicesDep):
    return reply(services.cases.get_case(actor, case_id, ip=client_ip(request)))


@router.post("/{case_id}/review", status_code=204)
def start_review(
    case_id: UUID, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.cases.start_review(actor, case_id, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/{case_id}/resolve")
def resolve(
    case_id: UUID, body: ResolveIn, actor: ActorDep, request: Request, services: ServicesDep
):
    return reply(
        services.cases.resolve(
            actor, case_id, body.outcome, body.reason, bill_id=body.bill_id, ip=client_ip(request)
        )
    )
