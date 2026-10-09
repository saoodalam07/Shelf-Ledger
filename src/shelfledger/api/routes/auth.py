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
    # six digits from the authenticator app, or a recovery code; only for accounts that use it
    code: Annotated[str, Field(min_length=1, max_length=32)] | None = None


class PasswordIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    old_password: Annotated[str, Field(min_length=1, max_length=256)]
    new_password: Annotated[str, Field(min_length=1, max_length=256)]


class MfaPasswordIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    password: Annotated[str, Field(min_length=1, max_length=256)]


class MfaCodeIn(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    code: Annotated[str, Field(min_length=1, max_length=32)]


class MfaPasswordCodeIn(MfaPasswordIn):
    code: Annotated[str, Field(min_length=1, max_length=32)]


def _who(actor) -> dict:
    return {
        "username": actor.username,
        "role": actor.role,
        "store_id": actor.store_id,
        # what must be finished before anything else: "password_change", "mfa_setup"
        "pending": list(actor.pending),
    }


@router.post("/auth/login")
def login(body: LoginIn, request: Request, services: ServicesDep):
    """Sign in. The answer for a wrong name and a wrong password is the same. The token is
    shown once; send it as `Authorization: Bearer <token>`."""
    ip = client_ip(request) or "unknown"
    if not services.login_limiter.allow(ip):
        raise RateLimited
    result = services.identity.login(body.username, body.password, code=body.code, ip=ip)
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


# ----------------------------------------------------------------- two-step sign-in (own account)


@router.get("/me/mfa")
def mfa_status(actor: ActorDep, services: ServicesDep):
    """Is two-step sign-in on for you, must it be, and how many recovery codes are left."""
    return reply(services.identity.mfa_status(actor))


@router.post("/me/mfa/setup")
def mfa_setup(body: MfaPasswordIn, actor: ActorDep, request: Request, services: ServicesDep):
    """Step 1: with your password, get the secret to put into an authenticator app. Shown once."""
    return reply(services.identity.mfa_begin(actor, body.password, ip=client_ip(request)))


@router.post("/me/mfa/confirm")
def mfa_confirm(body: MfaCodeIn, actor: ActorDep, request: Request, services: ServicesDep):
    """Step 2: type the code the app shows. Turns it on and returns your recovery codes, shown
    once: keep them somewhere safe."""
    codes = services.identity.mfa_confirm(actor, body.code, ip=client_ip(request))
    return reply({"recovery_codes": codes})


@router.post("/me/mfa/disable", status_code=204)
def mfa_disable(
    body: MfaPasswordCodeIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    """Turn it off (password and a current code). Roles that must have it cannot."""
    services.identity.mfa_disable(actor, body.password, body.code, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/me/mfa/recovery-codes")
def mfa_recovery_codes(
    body: MfaPasswordCodeIn, actor: ActorDep, request: Request, services: ServicesDep
):
    """Get a fresh set of recovery codes (password and a current code). The old ones stop."""
    codes = services.identity.mfa_new_recovery_codes(
        actor, body.password, body.code, ip=client_ip(request)
    )
    return reply({"recovery_codes": codes})
