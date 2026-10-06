"""Shelf alert service (SRS M2): a product on the wrong rack, and who moves it back.

Rules this module keeps:
- An alert is a task for floor staff ("put 1 x Dairy Milk back on rack A"), never a finding
  about a person. Nothing here stores or shows a track, a name or a clip.
- The camera side (`report_sighting`, `camera_saw_gone`, `escalate_stale`) is trusted gateway
  code with no person behind it. The staff side always needs a role and the right store.
- Seeing the same item again updates its alert instead of adding another.
- Units are returned in the ledger only by a person who moved them (`mark_moved_back`), in the
  same transaction as the alert. If the camera merely sees the item gone, the alert closes but
  the ledger is left alone: the item may have been picked up by a customer, and a unit that is
  still unaccounted for must reach the exit line or the daily sweep, not vanish.
- Staff who cannot find the item say so (`cannot_find`) and the alert goes to the manager. So
  does an alert nobody dealt with in time. Only a manager closes an alert without a move, and
  needs a written reason.
- Every change is audited.
"""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from typing import NamedTuple
from uuid import UUID

import psycopg

from shelfledger.alerts.errors import (
    InvalidAlertChange,
    InvalidInput,
    InvalidSighting,
    UnknownAlert,
)
from shelfledger.alerts.models import (
    LIVE_STATES,
    AlertSettings,
    AlertState,
    AlertView,
    MoveResult,
    Resolution,
    SightingResult,
)
from shelfledger.identity import audit
from shelfledger.identity.db import ConnectionFactory
from shelfledger.identity.models import Actor
from shelfledger.identity.roles import Permission
from shelfledger.identity.service import IdentityService
from shelfledger.ledger.service import LedgerService

_MIN_NOTE, _MAX_NOTE = 3, 200
_LIST_LIMIT = 200
_LIVE = [s.value for s in LIVE_STATES]


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _note(text: str | None) -> str:
    text = (text or "").strip()
    if not _MIN_NOTE <= len(text) <= _MAX_NOTE:
        raise InvalidInput(f"A note of {_MIN_NOTE} to {_MAX_NOTE} characters is needed.")
    return text


class _Alert(NamedTuple):
    alert_id: UUID
    store_id: str
    sku_id: UUID
    found_lane_id: UUID
    quantity: int
    state: AlertState


class ShelfAlertService:
    def __init__(
        self,
        connect: ConnectionFactory,
        identity: IdentityService,
        ledger: LedgerService,
        *,
        clock: Callable[[], datetime] = _utcnow,
        settings: AlertSettings | None = None,
    ) -> None:
        self._connect = connect
        self._identity = identity
        self._ledger = ledger
        self._clock = clock
        self._s = settings or AlertSettings()

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _load(conn: psycopg.Connection, alert_id: UUID, *, lock: bool = False) -> _Alert:
        row = conn.execute(
            "SELECT alert_id, store_id, sku_id, found_lane_id, quantity, state FROM shelf_alert "
            "WHERE alert_id = %s" + (" FOR UPDATE" if lock else ""),
            (alert_id,),
        ).fetchone()
        if row is None:
            raise UnknownAlert("Alert not found.")
        return _Alert(*row[:5], AlertState(row[5]))

    def _enter(
        self,
        conn: psycopg.Connection,
        actor: Actor,
        permission: Permission,
        alert_id: UUID,
        ip: str | None,
        *,
        lock: bool = True,
    ) -> _Alert:
        """Role check first (strangers learn nothing, not even whether an alert exists), then the
        store check. Only refusals are audited here: allowed changes write their own row."""
        obj = f"shelf_alert:{alert_id}"
        self._identity.authorize(actor, permission, object=obj, audit_allowed=False, ip=ip)
        alert = self._load(conn, alert_id, lock=lock)
        self._identity.authorize(
            actor, permission, object=obj, store_id=alert.store_id, audit_allowed=False, ip=ip
        )
        return alert

    @staticmethod
    def _audit(conn, actor: Actor | None, action: str, alert_id: UUID, detail: str, ip=None):
        audit.record(
            conn,
            action=action,
            object=f"shelf_alert:{alert_id}",
            user_id=actor.user_id if actor else None,
            reason=detail,
            ip=ip,
        )

    @staticmethod
    def _require_live(alert: _Alert) -> None:
        if alert.state not in LIVE_STATES:
            raise InvalidAlertChange(f"This alert is already {alert.state.value.lower()}.")

    @staticmethod
    def _lane(conn: psycopg.Connection, lane_id: UUID):
        row = conn.execute(
            "SELECT store_id, sku_id, rack_id FROM lane WHERE lane_id = %s", (lane_id,)
        ).fetchone()
        if row is None:
            raise InvalidSighting("That rack lane does not exist.")
        return row

    # ----------------------------------------------------------------- the camera

    def report_sighting(
        self,
        found_lane_id: UUID,
        sku_id: UUID,
        quantity: int = 1,
        *,
        track_id: UUID | None = None,
    ) -> SightingResult:
        """The camera sees `quantity` units of a product on a rack that holds something else.

        `quantity` is what is on that rack right now, so seeing the same item twice does not
        double it. The first sighting opens the alert. When the tracker also names who left the
        item (`track_id`), that person's missing units turn from "missing" into "misplaced", so
        they do not cause a review at the exit. Without a name nothing in the ledger changes: a
        wrong sighting must never be able to hide someone else's missing unit."""
        if (
            not isinstance(quantity, int)
            or isinstance(quantity, bool)
            or not 1 <= quantity <= self._s.max_quantity
        ):
            raise InvalidInput(f"Quantity must be a whole number from 1 to {self._s.max_quantity}.")
        now = self._clock()
        with self._connect() as conn:
            store_id, lane_sku, rack = self._lane(conn, found_lane_id)
            if lane_sku == sku_id:
                raise InvalidSighting("That product belongs on this rack, so it is not misplaced.")
            known = conn.execute("SELECT 1 FROM sku WHERE sku_id = %s", (sku_id,)).fetchone()
            if known is None:
                raise InvalidSighting("That product does not exist.")
            previous = 0
            alert_id = None
            for _ in range(3):  # two cameras may report at the same moment: the second one waits
                row = conn.execute(
                    "SELECT alert_id, quantity FROM shelf_alert "
                    "WHERE store_id = %s AND sku_id = %s AND found_lane_id = %s "
                    "AND state = ANY(%s) FOR UPDATE",
                    (store_id, sku_id, found_lane_id, _LIVE),
                ).fetchone()
                if row:
                    alert_id, previous = row
                    conn.execute(
                        "UPDATE shelf_alert SET quantity = %s, last_seen = GREATEST(last_seen, %s) "
                        "WHERE alert_id = %s",
                        (quantity, now, alert_id),
                    )
                    break
                try:
                    with conn.transaction():
                        alert_id = conn.execute(
                            "INSERT INTO shelf_alert (store_id, sku_id, found_lane_id, quantity, "
                            "first_seen, last_seen) VALUES (%s, %s, %s, %s, %s, %s) "
                            "RETURNING alert_id",
                            (store_id, sku_id, found_lane_id, quantity, now, now),
                        ).fetchone()[0]
                    self._audit(
                        conn,
                        None,
                        "shelf_alert.opened",
                        alert_id,
                        f"{quantity} unit(s) on rack {rack}",
                    )
                    break
                except psycopg.errors.UniqueViolation:
                    continue
            if alert_id is None:
                raise InvalidAlertChange("The alert could not be opened, try again.")
        is_new = previous == 0
        new_units = max(quantity - previous, 0)
        linked = 0
        if new_units and track_id is not None:
            linked = len(
                self._ledger.record_misplaced(
                    store_id, sku_id, found_lane_id, new_units, track_id=track_id
                )
            )
        return SightingResult(alert_id, is_new, quantity, linked)

    def camera_saw_gone(self, found_lane_id: UUID, sku_id: UUID) -> bool:
        """The camera no longer sees the product on that rack. The alert closes, so staff stop
        looking for it, but the ledger is not touched (see the module notes). Returns whether an
        alert was closed."""
        now = self._clock()
        with self._connect() as conn:
            store_id, _, _ = self._lane(conn, found_lane_id)
            row = conn.execute(
                "SELECT alert_id FROM shelf_alert WHERE store_id = %s AND sku_id = %s "
                "AND found_lane_id = %s AND state = ANY(%s) FOR UPDATE",
                (store_id, sku_id, found_lane_id, _LIVE),
            ).fetchone()
            if row is None:
                return False
            conn.execute(
                "UPDATE shelf_alert SET state = 'Fixed', resolution = 'camera_saw_it_gone', "
                "resolved_at = %s, last_seen = GREATEST(last_seen, %s) WHERE alert_id = %s",
                (now, now, row[0]),
            )
            self._audit(conn, None, "shelf_alert.camera_saw_gone", row[0], "no longer on that rack")
            return True

    def escalate_stale(self, store_id: str | None = None) -> int:
        """Open alerts nobody dealt with in time go to the manager. Run it regularly, for every
        store or for one."""
        now = self._clock()
        cutoff = now - timedelta(minutes=self._s.escalate_after_minutes)
        why = f"not dealt with within {self._s.escalate_after_minutes} minutes"
        with self._connect() as conn:
            rows = conn.execute(
                "UPDATE shelf_alert SET state = 'Escalated', escalated_at = %s, escalated_why = %s "
                "WHERE state = 'Open' AND first_seen <= %s AND (%s::text IS NULL OR store_id = %s) "
                "RETURNING alert_id",
                (now, why, cutoff, store_id, store_id),
            ).fetchall()
            for (alert_id,) in rows:
                self._audit(conn, None, "shelf_alert.escalated", alert_id, why)
            return len(rows)

    # ---------------------------------------------------------------- floor staff

    def _view(self, conn: psycopg.Connection, alert_id: UUID) -> AlertView:
        row = conn.execute(
            "SELECT a.alert_id, a.store_id, a.sku_id, s.name, a.quantity, l.rack_id, a.state, "
            "a.first_seen, a.last_seen, a.escalated_why, a.resolution, a.note "
            "FROM shelf_alert a JOIN sku s ON s.sku_id = a.sku_id "
            "JOIN lane l ON l.lane_id = a.found_lane_id WHERE a.alert_id = %s",
            (alert_id,),
        ).fetchone()
        homes = conn.execute(
            "SELECT rack_id FROM lane WHERE store_id = %s AND sku_id = %s ORDER BY rack_id",
            (row[1], row[2]),
        ).fetchall()
        return AlertView(
            alert_id=row[0],
            store_id=row[1],
            sku_id=row[2],
            product=row[3],
            quantity=row[4],
            found_rack=row[5],
            home_racks=tuple(h[0] for h in homes),
            state=AlertState(row[6]),
            first_seen=row[7],
            last_seen=row[8],
            escalated_why=row[9],
            resolution=Resolution(row[10]) if row[10] else None,
            note=row[11],
        )

    def list_alerts(
        self,
        actor: Actor,
        store_id: str,
        *,
        states: Sequence[AlertState] | None = None,
        ip: str | None = None,
    ) -> list[AlertView]:
        """The newest alerts of a store (at most 200), by default only the ones still live."""
        obj = f"store:{store_id}"
        self._identity.authorize(
            actor, Permission.SHELF_ALERT_VIEW, object=obj, audit_allowed=False, ip=ip
        )
        self._identity.authorize(
            actor,
            Permission.SHELF_ALERT_VIEW,
            object=obj,
            store_id=store_id,
            audit_allowed=False,
            ip=ip,
        )
        wanted = [s.value for s in states] if states else _LIVE
        with self._connect() as conn:
            ids = conn.execute(
                "SELECT alert_id FROM shelf_alert WHERE store_id = %s AND state = ANY(%s) "
                "ORDER BY first_seen, alert_id LIMIT %s",
                (store_id, wanted, _LIST_LIMIT),
            ).fetchall()
            return [self._view(conn, row[0]) for row in ids]

    def get_alert(self, actor: Actor, alert_id: UUID, *, ip: str | None = None) -> AlertView:
        with self._connect() as conn:
            self._enter(conn, actor, Permission.SHELF_ALERT_VIEW, alert_id, ip, lock=False)
            return self._view(conn, alert_id)

    def mark_moved_back(
        self,
        actor: Actor,
        alert_id: UUID,
        quantity: int | None = None,
        *,
        ip: str | None = None,
    ) -> MoveResult:
        """Staff moved `quantity` units (default: all of them) back to their own rack. The
        matching misplaced units go back to Returned in the ledger, in the same transaction. If
        fewer than all were moved, the alert stays open for the rest."""
        with self._connect() as conn:
            alert = self._enter(conn, actor, Permission.SHELF_ALERT_RESOLVE, alert_id, ip)
            self._require_live(alert)
            moved = alert.quantity if quantity is None else quantity
            if (
                not isinstance(moved, int)
                or isinstance(moved, bool)
                or not 1 <= moved <= alert.quantity
            ):
                raise InvalidInput(f"Quantity must be a whole number from 1 to {alert.quantity}.")
            now = self._clock()
            with conn.transaction():
                returned = self._ledger.return_misplaced_in(
                    conn,
                    alert.store_id,
                    alert.sku_id,
                    alert.found_lane_id,
                    moved,
                    ref=f"moved back by staff (alert {alert_id})",
                    user_id=actor.user_id,
                    ip=ip,
                )
                left = alert.quantity - moved
                if left:
                    conn.execute(
                        "UPDATE shelf_alert SET quantity = %s WHERE alert_id = %s", (left, alert_id)
                    )
                    state = alert.state
                else:
                    conn.execute(
                        "UPDATE shelf_alert SET state = 'Fixed', resolution = 'moved_back', "
                        "resolved_at = %s, resolved_by = %s WHERE alert_id = %s",
                        (now, actor.user_id, alert_id),
                    )
                    state = AlertState.FIXED
                self._audit(
                    conn,
                    actor,
                    "shelf_alert.moved_back",
                    alert_id,
                    f"{moved} unit(s) moved back, {len(returned)} ledger unit(s) returned",
                    ip,
                )
            return MoveResult(alert_id, state, left, len(returned))

    def cannot_find(
        self, actor: Actor, alert_id: UUID, note: str, *, ip: str | None = None
    ) -> AlertView:
        """Staff looked and the product is not there. The alert goes to the manager."""
        text = _note(note)
        with self._connect() as conn:
            alert = self._enter(conn, actor, Permission.SHELF_ALERT_RESOLVE, alert_id, ip)
            self._require_live(alert)
            if alert.state is AlertState.ESCALATED:
                raise InvalidAlertChange("This alert is already with the manager.")
            conn.execute(
                "UPDATE shelf_alert SET state = 'Escalated', escalated_at = %s, "
                "escalated_why = %s WHERE alert_id = %s",
                (self._clock(), f"staff could not find it: {text}", alert_id),
            )
            self._audit(conn, actor, "shelf_alert.escalated", alert_id, text, ip)
            return self._view(conn, alert_id)

    def close_alert(
        self, actor: Actor, alert_id: UUID, reason: str, *, ip: str | None = None
    ) -> AlertView:
        """A manager closes an alert without the product being moved, with a written reason.
        The ledger is not touched: any unit still unaccounted for stays on its way to the exit
        line or the daily sweep."""
        text = _note(reason)
        with self._connect() as conn:
            alert = self._enter(conn, actor, Permission.SHELF_ALERT_CLOSE, alert_id, ip)
            self._require_live(alert)
            resolution = (
                Resolution.NOT_FOUND
                if alert.state is AlertState.ESCALATED
                else Resolution.MANAGER_CLOSED
            )
            conn.execute(
                "UPDATE shelf_alert SET state = 'Closed', resolution = %s, resolved_at = %s, "
                "resolved_by = %s, note = %s WHERE alert_id = %s",
                (resolution.value, self._clock(), actor.user_id, text, alert_id),
            )
            self._audit(conn, actor, "shelf_alert.closed", alert_id, text, ip)
            return self._view(conn, alert_id)
