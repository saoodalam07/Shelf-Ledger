"""Which store a lane, track or trolley belongs to, and the audit line for a device that names
something that is not in its store."""

from uuid import UUID

from shelfledger.api.common import Services
from shelfledger.api.errors import DeviceScope
from shelfledger.identity import audit


def _store_of(services: Services, sql: str, key: UUID) -> str | None:
    with services.connect() as conn:
        row = conn.execute(sql, (key,)).fetchone()
    return None if row is None else row[0]


def lane_store(services: Services, lane_id: UUID) -> str | None:
    return _store_of(services, "SELECT store_id FROM lane WHERE lane_id = %s", lane_id)


def track_store(services: Services, track_id: UUID) -> str | None:
    return _store_of(services, "SELECT store_id FROM person_track WHERE track_id = %s", track_id)


def require_in_store(
    services: Services,
    device_id: UUID,
    device_store: str,
    kind: str,
    key: UUID,
    store_of: str | None,
    ip: str | None,
) -> None:
    """Pass when `store_of` is the device's store. Otherwise write an audit line and raise
    DeviceScope, which the API answers like an unknown item: other stores are not revealed."""
    if store_of == device_store:
        return
    with services.connect() as conn:
        audit.record(
            conn,
            action="event.out_of_scope",
            object=f"device:{device_id}",
            reason=f"{kind} {key} is not in the device's store",
            ip=ip,
        )
    raise DeviceScope
