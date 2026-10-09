import base64
import re
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from shelfledger.api.common import ActorDep, ServicesDep, When, client_ip, reply
from shelfledger.identity import InvalidInput, Role

router = APIRouter(prefix="/v1/admin", tags=["admin"])

_KEY = re.compile(r"^[A-Za-z0-9_-]{43}$")  # 32 bytes, base64url without padding


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class UserIn(_In):
    username: Annotated[str, Field(min_length=1, max_length=64)]
    password: Annotated[str, Field(min_length=1, max_length=256)]
    role: Annotated[Role, Field(strict=False)]  # a word from the list, as text


class RoleIn(_In):
    role: Annotated[Role, Field(strict=False)]  # a word from the list, as text


class DeviceIn(_In):
    name: Annotated[str, Field(min_length=1, max_length=64)]
    device_type: Literal["camera", "edge_server", "weight_sensor", "distance_sensor"]
    public_key: str  # the device's Ed25519 public key, base64url without padding
    certificate_expiry: When | None = None

    @field_validator("public_key")
    @classmethod
    def _shape(cls, value: str) -> str:
        if not _KEY.match(value):
            raise ValueError("must be a 32-byte key in base64url without padding")
        return value


@router.get("/users")
def list_users(actor: ActorDep, request: Request, services: ServicesDep):
    """The users of your own store."""
    return reply(services.identity.list_users(actor, ip=client_ip(request)))


@router.get("/devices")
def list_devices(actor: ActorDep, request: Request, services: ServicesDep):
    """The cameras and sensors of your own store."""
    return reply(services.identity.list_devices(actor, ip=client_ip(request)))


@router.post("/users", status_code=201)
def create_user(body: UserIn, actor: ActorDep, request: Request, services: ServicesDep):
    """Add a user to your own store."""
    user_id = services.identity.create_user(
        actor,
        username=body.username,
        password=body.password,
        role=body.role,
        store_id=actor.store_id,
        ip=client_ip(request),
    )
    return reply({"user_id": user_id}, 201)


@router.post("/users/{user_id}/deactivate", status_code=204)
def deactivate(user_id: UUID, actor: ActorDep, request: Request, services: ServicesDep) -> Response:
    services.identity.deactivate_user(actor, user_id, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/users/{user_id}/role", status_code=204)
def change_role(
    user_id: UUID, body: RoleIn, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.identity.change_role(actor, user_id, body.role, ip=client_ip(request))
    return Response(status_code=204)


@router.post("/devices", status_code=201)
def register_device(body: DeviceIn, actor: ActorDep, request: Request, services: ServicesDep):
    """Register a camera or edge server of your own store by its public key."""
    try:
        key = base64.urlsafe_b64decode(body.public_key + "=")
    except ValueError:
        raise InvalidInput("Device public key is not valid base64url.") from None
    device_id = services.identity.register_device(
        actor,
        name=body.name,
        device_type=body.device_type,
        public_key=key,
        certificate_expiry=body.certificate_expiry,
        store_id=actor.store_id,
        ip=client_ip(request),
    )
    return reply({"device_id": device_id}, 201)


@router.post("/devices/{device_id}/revoke", status_code=204)
def revoke_device(
    device_id: UUID, actor: ActorDep, request: Request, services: ServicesDep
) -> Response:
    services.identity.revoke_device(actor, device_id, ip=client_ip(request))
    return Response(status_code=204)
