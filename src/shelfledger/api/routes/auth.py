from typing import Annotated

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from shelfledger.api.common import ActorDep, ServicesDep, bearer_token, client_ip, plain, reply
from shelfledger.api.errors import RateLimited

router = APIRouter(prefix="/v1", tags=["auth"])


class LoginIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    username: Annotated[str, Field(min_length=1, max_length=64)]
    password: Annotated[str, Field(min_length=1, max_length=256)]


class PasswordIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    old_password: Annotated[str, Field(min_length=1, max_length=256)]
    new_password: Annotated[str, Field(min_length=1, max_length=256)]


def _who(actor) -> dict:
    return {"username": actor.username, "role": actor.role, "store_id": actor.store_id}


@router.post("/auth/login")
def login(body: LoginIn, request: Request, services: ServicesDep):
    """Sign in. The answer for a wrong name and a wrong password is the same. The token is
    shown once; send it as `Authorization: Bearer <token>`."""
    ip = client_ip(request) or "unknown"
    if not services.login_limiter.allow(ip):
        raise RateLimited
    result = services.identity.login(body.username, body.password, ip=ip)
    return reply(
        {"token": result.token, "expires_at": result.expires_at, "user": _who(result.actor)}
    )


@router.post("/auth/logout", status_code=204)
def logout(request: Request, services: ServicesDep) -> Response:
    """End this session. Safe to repeat."""
    try:
        token = bearer_token(request)
    except Exception:
        return Response(status_code=204)
    services.identity.logout(token, ip=client_ip(request))
    return Response(status_code=204)


@router.get("/me")
def me(actor: ActorDep):
    return plain(_who(actor))


@router.post("/me/password", status_code=204)
def change_password(
    body: PasswordIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    """Change your own password. Every session of yours ends, so sign in again."""
    services.identity.change_password(
        actor, body.old_password, body.new_password, ip=client_ip(request)
    )
    return Response(status_code=204)
