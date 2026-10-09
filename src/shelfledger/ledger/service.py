"""Ledger service: stock arithmetic and the life of every missing unit.

Rules this module keeps (SRS M3):
- Nothing is charged or flagged while a person is shopping. A unit only becomes a review case
  when its most likely taker crosses the exit line (or, as a safety net, when the daily audit
  finds it unresolved for too long).
- A case is always worded "review needed". The ledger never decides that anyone did anything.
- Stock moves only through append-only movements. Time of a movement is the server's own
  clock, never a value supplied by the caller, so history cannot be back-dated.
- Every state change of an entry, every case and every audit run is written to audit_log in
  the same transaction as the change itself.
"""

import hashlib
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import psycopg

from shelfledger.identity import audit
from shelfledger.identity.db import ConnectionFactory
from shelfledger.identity.models import Actor
from shelfledger.identity.roles import Permission, is_allowed
from shelfledger.identity.service import IdentityService
from shelfledger.ledger import calc
from shelfledger.ledger.errors import InsufficientStock, InvalidEvent, UnknownReference
from shelfledger.ledger.models import (
    AuditLine,
    AuditReport,
    BillResult,
    Candidate,
    ClearResult,
    CrossingResult,
    Escalation,
    LaneView,
    LedgerSettings,
    MovementKind,
    ShelfEventResult,
    StockLevels,
)
from shelfledger.ledger.models import EntryState as S

_MAX_QUANTITY = 1_000_000
_AUDIT_ACTION = {
    S.CLEARED: "ledger.entry.cleared",
    S.RETURNED: "ledger.entry.returned",
    S.MISPLACED: "ledger.entry.misplaced",
    S.OPEN_CASE: "ledger.entry.escalated",
}


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _lock_key(text: str) -> int:
    """A stable number for pg_advisory_xact_lock, which takes a signed 64-bit integer."""
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") >> 1


def _quantity(value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= _MAX_QUANTITY:
        raise InvalidEvent(f"Quantity must be a whole number from 1 to {_MAX_QUANTITY}.")
    return value


def _aware(moment: datetime) -> datetime:
    if not isinstance(moment, datetime) or moment.tzinfo is None:
        raise InvalidEvent("Time must include a time zone.")
    return moment


def move_entries(
    conn: psycopg.Connection,
    entry_ids: Sequence[UUID],
    to_state: S,
    *,
    from_states: Sequence[S],
    ref: str,
    now: datetime,
    misplaced_lane_id: UUID | None = None,
    case_id: UUID | None = None,
    user_id: UUID | None = None,
    ip: str | None = None,
) -> list[UUID]:
    """Change the state of entries and write one audit row per entry, atomically."""
    if not entry_ids:
        return []
    finished = now if to_state in (S.CLEARED, S.RETURNED) else None
    rows = conn.execute(
        "UPDATE ledger_entry SET state = %s, resolved_at = %s, resolution_ref = %s, "
        "misplaced_lane_id = COALESCE(%s, misplaced_lane_id), "
        "case_id = COALESCE(%s, case_id) "
        "WHERE entry_id = ANY(%s) AND state = ANY(%s) RETURNING entry_id",
        (
            to_state.value,
            finished,
            ref,
            misplaced_lane_id,
            case_id,
            list(entry_ids),
            [s.value for s in from_states],
        ),
    ).fetchall()
    moved = [row[0] for row in rows]
    for entry_id in moved:
        audit.record(
            conn,
            action=_AUDIT_ACTION[to_state],
            object=f"ledger_entry:{entry_id}",
            user_id=user_id,
            reason=ref,
            ip=ip,
        )
    return moved


_RISE_REF = "rack count rose"
_CAMERA_REF = "camera saw it put back"
_PAIRED = " (the other witness agreed)"


class LedgerService:
    def __init__(
        self,
        connect: ConnectionFactory,
        identity: IdentityService,
        *,
        settings: LedgerSettings | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._connect = connect
        self._identity = identity
        self._s = settings or LedgerSettings()
        self._clock = clock

    # ---------------------------------------------------------------- queries

    def _lane(self, conn: psycopg.Connection, lane_id: UUID, *, lock: bool = False):
        row = conn.execute(
            "SELECT store_id, sku_id, opening_stock FROM lane WHERE lane_id = %s"
            + (" FOR UPDATE" if lock else ""),
            (lane_id,),
        ).fetchone()
        if row is None:
            raise UnknownReference("Lane not found.")
        return row

    @staticmethod
    def _last_count(conn: psycopg.Connection, lane_id: UUID, as_of: datetime) -> int | None:
        row = conn.execute(
            "SELECT count_after FROM shelf_event WHERE lane_id = %s AND ts <= %s "
            "ORDER BY ts DESC, seq DESC LIMIT 1",
            (lane_id, as_of),
        ).fetchone()
        return None if row is None else row[0]

    def _levels(
        self, conn: psycopg.Connection, store_id: str, sku_id: UUID, as_of: datetime
    ) -> StockLevels:
        lanes = conn.execute(
            "SELECT lane_id, opening_stock FROM lane WHERE store_id = %s AND sku_id = %s",
            (store_id, sku_id),
        ).fetchall()
        if not lanes:
            raise UnknownReference("No lane holds this product in this store.")
        counts = [self._last_count(conn, lane_id, as_of) for lane_id, _ in lanes]
        moved = conn.execute(
            "SELECT "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'receive'), 0), "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'restock'), 0), "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'pull_back'), 0), "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'write_off_godown'), 0), "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'write_off_rack'), 0) "
            "FROM stock_movement WHERE store_id = %s AND sku_id = %s AND occurred_at <= %s",
            (store_id, sku_id, as_of),
        ).fetchone()
        received, restocked, pulled_back, off_godown, off_rack = moved
        sold = conn.execute(
            "SELECT COALESCE(SUM(pl.quantity), 0) FROM pos_line pl "
            "JOIN pos_bill pb ON pb.bill_id = pl.bill_id "
            "WHERE pb.store_id = %s AND pl.sku_id = %s AND pb.billed_at <= %s",
            (store_id, sku_id, as_of),
        ).fetchone()[0]
        expected = calc.shelf_expected(
            sum(opening for _, opening in lanes), restocked, pulled_back, off_rack, sold
        )
        complete = all(count is not None for count in counts)
        observed = sum(counts) if complete else None
        return StockLevels(
            store_id=store_id,
            sku_id=sku_id,
            godown=calc.godown_stock(received, restocked, pulled_back, off_godown),
            shelf_expected=expected,
            shelf_observed=observed,
            gap=None if observed is None else calc.gap(expected, observed),
            lanes_total=len(lanes),
            lanes_observed=sum(1 for count in counts if count is not None),
        )

    def stock_levels(
        self, store_id: str, sku_id: UUID, *, as_of: datetime | None = None
    ) -> StockLevels:
        with self._connect() as conn:
            return self._levels(conn, store_id, sku_id, as_of or self._clock())

    # ----------------------------------------------------- human stock movements

    def list_lanes(self, actor: Actor, store_id: str, *, ip: str | None = None) -> list[LaneView]:
        """Every rack lane of the store with its product, for the screens that restock and
        count. Floor staff and managers may ask."""
        permission = (
            Permission.STOCK_RESTOCK
            if is_allowed(actor.role, Permission.STOCK_RESTOCK)
            else Permission.LEDGER_VIEW
        )
        self._authorize_stock(
            actor,
            permission,
            obj=f"store:{store_id}",
            store_id=store_id,
            reason="list lanes",
            ip=ip,
        )
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT l.lane_id, l.rack_id, l.sku_id, s.name, s.barcode FROM lane l "
                "JOIN sku s ON s.sku_id = l.sku_id WHERE l.store_id = %s "
                "ORDER BY l.rack_id, s.name, l.lane_id",
                (store_id,),
            ).fetchall()
        return [LaneView(*row) for row in rows]

    def stock_overview(
        self, actor: Actor, store_id: str, *, ip: str | None = None
    ) -> list[tuple[str, StockLevels]]:
        """Stock of every product that has a lane in the store: (product, levels). Managers and
        reviewers may ask."""
        self._authorize_stock(
            actor,
            Permission.LEDGER_VIEW,
            obj=f"store:{store_id}",
            store_id=store_id,
            reason="stock overview",
            ip=ip,
        )
        now = self._clock()
        with self._connect() as conn:
            skus = conn.execute(
                "SELECT DISTINCT s.sku_id, s.name FROM lane l JOIN sku s ON s.sku_id = l.sku_id "
                "WHERE l.store_id = %s ORDER BY s.name, s.sku_id",
                (store_id,),
            ).fetchall()
            return [(name, self._levels(conn, store_id, sku_id, now)) for sku_id, name in skus]

    def _authorize_stock(
        self,
        actor: Actor,
        permission: Permission,
        *,
        obj: str,
        store_id: str | None,
        reason: str,
        ip: str | None,
    ) -> None:
        """Role check first (so strangers learn nothing), then the store check with audit."""
        self._identity.authorize(actor, permission, object=obj, audit_allowed=False, ip=ip)
        if store_id is not None:
            self._identity.authorize(
                actor, permission, object=obj, store_id=store_id, reason=reason, ip=ip
            )

    def _add_movement(
        self,
        conn: psycopg.Connection,
        actor: Actor,
        *,
        store_id: str,
        sku_id: UUID,
        lane_id: UUID | None,
        kind: MovementKind,
        quantity: int,
        note: str | None,
        now: datetime,
    ) -> UUID:
        return conn.execute(
            "INSERT INTO stock_movement (store_id, sku_id, lane_id, kind, quantity, note, "
            "created_by, occurred_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
            "RETURNING movement_id",
            (store_id, sku_id, lane_id, kind.value, quantity, note, actor.user_id, now),
        ).fetchone()[0]

    def receive_stock(
        self,
        actor: Actor,
        *,
        store_id: str,
        sku_id: UUID,
        quantity: int,
        note: str | None = None,
        ip: str | None = None,
    ) -> UUID:
        """Stock arrives from a supplier into the godown."""
        self._authorize_stock(
            actor,
            Permission.STOCK_RECEIVE,
            obj=f"sku:{sku_id}",
            store_id=store_id,
            reason=f"receive {quantity}",
            ip=ip,
        )
        qty = _quantity(quantity)
        now = self._clock()
        with self._connect() as conn:
            self._require_sku(conn, sku_id)
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_lock_key(f"{store_id}:{sku_id}"),))
            return self._add_movement(
                conn,
                actor,
                store_id=store_id,
                sku_id=sku_id,
                lane_id=None,
                kind=MovementKind.RECEIVE,
                quantity=qty,
                note=note,
                now=now,
            )

    def restock_lane(
        self,
        actor: Actor,
        lane_id: UUID,
        quantity: int,
        *,
        note: str | None = None,
        ip: str | None = None,
    ) -> UUID:
        """Staff move units from the godown onto a rack lane."""
        return self._lane_movement(
            actor, lane_id, quantity, MovementKind.RESTOCK, Permission.STOCK_RESTOCK, note, ip
        )

    def pull_back(
        self,
        actor: Actor,
        lane_id: UUID,
        quantity: int,
        *,
        note: str | None = None,
        ip: str | None = None,
    ) -> UUID:
        """Staff move units from a rack lane back to the godown."""
        return self._lane_movement(
            actor, lane_id, quantity, MovementKind.PULL_BACK, Permission.STOCK_RESTOCK, note, ip
        )

    def write_off(
        self,
        actor: Actor,
        *,
        store_id: str,
        sku_id: UUID,
        quantity: int,
        note: str,
        lane_id: UUID | None = None,
        ip: str | None = None,
    ) -> UUID:
        """A manager removes damaged or expired units from the books. A reason is required.

        With `lane_id` the units come off that rack lane, otherwise off the godown.
        """
        if lane_id is not None:
            return self._lane_movement(
                actor,
                lane_id,
                quantity,
                MovementKind.WRITE_OFF_RACK,
                Permission.STOCK_WRITE_OFF,
                note,
                ip,
            )
        self._authorize_stock(
            actor,
            Permission.STOCK_WRITE_OFF,
            obj=f"sku:{sku_id}",
            store_id=store_id,
            reason=f"write off godown {quantity}",
            ip=ip,
        )
        qty = _quantity(quantity)
        self._require_reason(note)
        now = self._clock()
        with self._connect() as conn:
            self._require_sku(conn, sku_id)
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_lock_key(f"{store_id}:{sku_id}"),))
            have = self._levels_godown(conn, store_id, sku_id, now)
            if qty > have:
                raise InsufficientStock(f"The godown holds only {have} unit(s).")
            return self._add_movement(
                conn,
                actor,
                store_id=store_id,
                sku_id=sku_id,
                lane_id=None,
                kind=MovementKind.WRITE_OFF_GODOWN,
                quantity=qty,
                note=note,
                now=now,
            )

    @staticmethod
    def _require_reason(note: str | None) -> None:
        if not isinstance(note, str) or not note.strip():
            raise InvalidEvent("A written reason is required for a write-off.")

    @staticmethod
    def _require_sku(conn: psycopg.Connection, sku_id: UUID) -> None:
        if conn.execute("SELECT 1 FROM sku WHERE sku_id = %s", (sku_id,)).fetchone() is None:
            raise UnknownReference("Product not found.")

    def _levels_godown(
        self, conn: psycopg.Connection, store_id: str, sku_id: UUID, as_of: datetime
    ) -> int:
        row = conn.execute(
            "SELECT "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'receive'), 0), "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'restock'), 0), "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'pull_back'), 0), "
            "COALESCE(SUM(quantity) FILTER (WHERE kind = 'write_off_godown'), 0) "
            "FROM stock_movement WHERE store_id = %s AND sku_id = %s AND occurred_at <= %s",
            (store_id, sku_id, as_of),
        ).fetchone()
        return calc.godown_stock(*row)

    def _lane_movement(
        self,
        actor: Actor,
        lane_id: UUID,
        quantity: int,
        kind: MovementKind,
        permission: Permission,
        note: str | None,
        ip: str | None,
    ) -> UUID:
        obj = f"lane:{lane_id}"
        self._identity.authorize(actor, permission, object=obj, audit_allowed=False, ip=ip)
        qty = _quantity(quantity)
        if kind is MovementKind.WRITE_OFF_RACK:
            self._require_reason(note)
        now = self._clock()
        with self._connect() as conn:
            store_id, sku_id, _ = self._lane(conn, lane_id)
            self._identity.authorize(
                actor,
                permission,
                object=obj,
                store_id=store_id,
                reason=f"{kind.value} {qty}",
                ip=ip,
            )
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (_lock_key(f"{store_id}:{sku_id}"),))
            if kind is MovementKind.RESTOCK:
                have = self._levels_godown(conn, store_id, sku_id, now)
                if qty > have:
                    raise InsufficientStock(f"The godown holds only {have} unit(s).")
            else:  # units leave the rack: the camera's last count must cover them
                on_lane = self._last_count(conn, lane_id, now)
                if on_lane is not None and qty > on_lane:
                    raise InsufficientStock(f"The lane holds only {on_lane} unit(s).")
            return self._add_movement(
                conn,
                actor,
                store_id=store_id,
                sku_id=sku_id,
                lane_id=lane_id,
                kind=kind,
                quantity=qty,
                note=note,
                now=now,
            )

    # ------------------------------------------------------------- transitions

    def _move(
        self,
        conn: psycopg.Connection,
        entry_ids: Sequence[UUID],
        to_state: S,
        *,
        from_states: Sequence[S],
        ref: str,
        now: datetime,
        misplaced_lane_id: UUID | None = None,
        case_id: UUID | None = None,
        ip: str | None = None,
    ) -> list[UUID]:
        return move_entries(
            conn,
            entry_ids,
            to_state,
            from_states=from_states,
            ref=ref,
            now=now,
            misplaced_lane_id=misplaced_lane_id,
            case_id=case_id,
            ip=ip,
        )

    @staticmethod
    def _pending_for(
        conn: psycopg.Connection,
        store_id: str,
        sku_id: UUID,
        quantity: int,
        track_ids: Sequence[UUID] | None,
        states: Sequence[S] = (S.PENDING,),
        *,
        rank_one_only: bool = False,
    ) -> list[UUID]:
        """Oldest matching entries first. Rows another worker holds are skipped, not waited on,
        so two bills at the same time take different units."""
        track_filter = (
            "AND EXISTS (SELECT 1 FROM entry_candidate c "
            "WHERE c.entry_id = e.entry_id AND c.track_id = ANY(%s)"
            + (" AND c.rank = 1)" if rank_one_only else ")")
            if track_ids
            else ""
        )
        # With known tracks, the unit these people were MOST likely to take (best rank) goes
        # first, so a bystander's bill cannot clear the unit that the camera tied to someone else.
        rank_order = (
            "(SELECT min(c.rank) FROM entry_candidate c "
            "WHERE c.entry_id = e.entry_id AND c.track_id = ANY(%s)), "
            if track_ids
            else ""
        )
        params: list = [[s.value for s in states], store_id, sku_id]
        if track_ids:
            params.append(list(track_ids))
            params.append(list(track_ids))
        params.append(quantity)
        rows = conn.execute(
            "SELECT e.entry_id FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id "
            "JOIN lane l ON l.lane_id = s.lane_id "
            f"WHERE e.state = ANY(%s) AND l.store_id = %s AND l.sku_id = %s {track_filter} "
            f"ORDER BY {rank_order}s.ts, s.seq, e.unit_no LIMIT %s FOR UPDATE OF e SKIP LOCKED",
            params,
        ).fetchall()
        return [row[0] for row in rows]

    # ----------------------------------------------------------- shelf events

    def open_track(self, store_id: str, ts: datetime) -> UUID:
        """Start an anonymous visit track. The ID is random and links to nothing else."""
        _aware(ts)
        return conn_value(
            self._connect,
            "INSERT INTO person_track (store_id, first_seen, last_seen) VALUES (%s, %s, %s) "
            "RETURNING track_id",
            (store_id, ts, ts),
        )

    @staticmethod
    def _with_earlier_tracks(conn: psycopg.Connection, track_ids: Sequence[UUID]) -> list[UUID]:
        """These tracks plus every earlier track of the same visit (the tracker lost the person
        and picked them up again; see `hand_off`)."""
        rows = conn.execute(
            "WITH RECURSIVE chain(track_id) AS ("
            "SELECT unnest(%s::uuid[]) "
            "UNION SELECT h.old_track_id FROM track_handoff h JOIN chain c "
            "ON h.new_track_id = c.track_id) SELECT track_id FROM chain",
            (list(track_ids),),
        ).fetchall()
        return [r[0] for r in rows]

    def hand_off(self, old_track_id: UUID, new_track_id: UUID, ts: datetime) -> None:
        """The tracker lost a person and picked them up again: `new_track_id` is the same visit
        as `old_track_id`. Units taken on the old track then count for the new one at the exit.

        Only call this when the tracker is sure. A wrong handoff can put a review on the wrong
        person, which a security reviewer then checks, so a doubtful match must be left out.
        Both tracks must be in one store, the new one must not be older, the old one must not
        have left through the exit, and a track continues at most one other."""
        _aware(ts)
        if old_track_id == new_track_id:
            raise InvalidEvent("A track cannot continue itself.")
        with self._connect() as conn:
            found = conn.execute(
                "SELECT count(*) FROM person_track WHERE track_id IN (%s, %s)",
                (old_track_id, new_track_id),
            ).fetchone()[0]
            if found != 2:
                raise UnknownReference("Track not found.")
            try:
                with conn.transaction():
                    conn.execute(
                        "INSERT INTO track_handoff (old_track_id, new_track_id, linked_at) "
                        "VALUES (%s, %s, %s)",
                        (old_track_id, new_track_id, ts),
                    )
            except (
                psycopg.errors.CheckViolation,
                psycopg.errors.UniqueViolation,
                psycopg.errors.RestrictViolation,
            ) as exc:
                raise InvalidEvent(f"Cannot link these tracks: {exc.diag.message_primary}") from exc

    def ingest_shelf_event(
        self,
        lane_id: UUID,
        *,
        ts: datetime,
        count_before: int,
        count_after: int,
        confidence: float,
        source: str,
        device_id: UUID | None = None,
        candidates: Sequence[Candidate] = (),
    ) -> ShelfEventResult:
        """Record a camera count change. Each missing unit becomes a Pending entry that lists
        who might have taken it. A rise is stored but opens nothing: restocks and returns are
        explained by their own records."""
        _aware(ts)
        for value in (count_before, count_after):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise InvalidEvent("Counts must be whole numbers, zero or more.")
        ranked = self._rank(candidates)
        with self._connect() as conn:
            store_id, _, _ = self._lane(conn, lane_id, lock=True)  # events of one lane take turns
            if ranked:
                known = conn.execute(
                    "SELECT count(*) FROM person_track WHERE track_id = ANY(%s) AND store_id = %s",
                    ([c.track_id for c, _ in ranked], store_id),
                ).fetchone()[0]
                if known != len(ranked):
                    raise InvalidEvent("A candidate track is unknown or belongs to another store.")
            previous = self._last_count(conn, lane_id, ts)
            try:
                event_id = conn.execute(
                    "INSERT INTO shelf_event (lane_id, ts, count_before, count_after, confidence, "
                    "source, device_id) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING event_id",
                    (lane_id, ts, count_before, count_after, confidence, source, device_id),
                ).fetchone()[0]
            except (psycopg.errors.CheckViolation, psycopg.errors.ForeignKeyViolation):
                raise InvalidEvent(
                    "The event was refused: check confidence, source and device."
                ) from None
            discontinuity = previous is not None and previous != count_before
            if discontinuity:
                audit.record(
                    conn,
                    action="shelf_event.discontinuity",
                    object=f"shelf_event:{event_id}",
                    reason=f"previous count {previous}, event says {count_before}",
                )
            drop = max(count_before - count_after, 0)
            entry_ids = []
            for unit in range(1, drop + 1):
                entry_id = conn.execute(
                    "INSERT INTO ledger_entry (event_id, unit_no) VALUES (%s, %s) "
                    "RETURNING entry_id",
                    (event_id, unit),
                ).fetchone()[0]
                entry_ids.append(entry_id)
                for candidate, rank in ranked:
                    conn.execute(
                        "INSERT INTO entry_candidate (entry_id, track_id, rank, score, reason) "
                        "VALUES (%s, %s, %s, %s, %s)",
                        (entry_id, candidate.track_id, rank, candidate.score, candidate.reason),
                    )
            rise = max(count_after - count_before, 0)
            returned: list[UUID] = []
            if rise and self._s.rise_confirm:
                returned = self._confirm_by_rise(conn, lane_id, event_id, rise, ranked, ts)
            return ShelfEventResult(
                event_id=event_id,
                drop=drop,
                rise=rise,
                entry_ids=tuple(entry_ids),
                discontinuity=discontinuity,
                returned_entry_ids=tuple(returned),
            )

    def _confirm_by_rise(
        self,
        conn: psycopg.Connection,
        lane_id: UUID,
        event_id: UUID,
        rise: int,
        ranked: Sequence[tuple[Candidate, int]],
        ts: datetime,
    ) -> list[UUID]:
        """A rack count that rises is a second witness for a put-back. It never decides alone.

        The units go back only when all of this holds: nobody restocked the lane just before (a
        restock explains a rise); exactly one person clearly stood at the rack (no tie, and
        everyone else far less likely); and they hold Pending units of this lane that are
        theirs alone (most likely taker, no tie). Anything else stays as it is, so a doubtful
        rise can only leave a review open, never hide a missing unit."""

        def doubt(why: str) -> list[UUID]:
            audit.record(
                conn,
                action="ledger.ambiguous",
                object=f"shelf_event:{event_id}",
                reason=f"rack count rose by {rise}: {why}",
            )
            return []

        pending = conn.execute(
            "SELECT 1 FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
            "WHERE e.state = 'Pending' AND s.lane_id = %s LIMIT 1",
            (lane_id,),
        ).fetchone()
        if not pending:
            return []  # nothing is waiting on this lane: a restock or a recount, nothing to settle
        window = timedelta(minutes=self._s.rise_restock_minutes)
        restocked = conn.execute(
            "SELECT 1 FROM stock_movement WHERE lane_id = %s AND kind = 'restock' "
            "AND occurred_at >= %s LIMIT 1",
            (lane_id, ts - window),
        ).fetchone()
        if restocked:
            return doubt("a restock explains it")
        top = [c for c, rank in ranked if rank == 1]
        if len(top) != 1:
            return doubt("nobody clearly stood at the rack" if not top else "several people tied")
        person = top[0]
        if any(c.score > person.score * self._s.rise_dominance for c, rank in ranked if rank > 1):
            return doubt("someone else stood nearly as close")
        # The camera may already have returned this very put-back: that unit is not returned twice.
        visit_tracks = self._with_earlier_tracks(conn, [person.track_id])
        agreed = self._pair_recent_returns(conn, lane_id, visit_tracks, rise, _CAMERA_REF)
        rise -= len(agreed)
        if rise <= 0:
            return []
        rows = conn.execute(
            "SELECT e.entry_id FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
            "WHERE e.state = 'Pending' AND s.lane_id = %s AND "
            "(SELECT array_agg(c.track_id) FROM entry_candidate c "
            " WHERE c.entry_id = e.entry_id AND c.rank = 1) <@ %s::uuid[] "
            "ORDER BY s.ts, s.seq, e.unit_no LIMIT %s FOR UPDATE OF e SKIP LOCKED",
            (lane_id, visit_tracks, rise),
        ).fetchall()
        return self._move(
            conn,
            [row[0] for row in rows],
            S.RETURNED,
            from_states=[S.PENDING],
            ref=f"{_RISE_REF}, one person at the rack (event {event_id})",
            now=self._clock(),
            ip=None,
        )

    @staticmethod
    def _rank(candidates: Sequence[Candidate]) -> list[tuple[Candidate, int]]:
        seen: set[UUID] = set()
        for candidate in candidates:
            if candidate.track_id in seen:
                raise InvalidEvent("A track is listed twice as a candidate.")
            if not 0 <= candidate.score <= 1:
                raise InvalidEvent("Candidate score must be between 0 and 1.")
            seen.add(candidate.track_id)
        ranks = calc.rank_candidates([c.score for c in candidates])
        return sorted(zip(candidates, ranks, strict=True), key=lambda pair: pair[1])

    # -------------------------------------------------------------- resolutions

    def _clear(
        self,
        conn: psycopg.Connection,
        store_id: str,
        sku_id: UUID,
        quantity: int,
        track_ids: Sequence[UUID],
        ref: str,
        now: datetime,
        ip: str | None,
    ) -> ClearResult:
        # A person already flagged at the exit who now pays is settling that case first.
        # Only units whose most likely taker is the payer count, so a stranger's bill cannot
        # hide a case, and the payer's own flagged units never get skipped in favour of
        # someone else's units that merely list the payer as a bystander.
        flagged = self._pending_for(
            conn,
            store_id,
            sku_id,
            quantity,
            track_ids,
            states=(S.OPEN_CASE,),
            rank_one_only=True,
        )
        settled = self._move(
            conn, flagged, S.CLEARED, from_states=[S.OPEN_CASE], ref=ref, now=now, ip=ip
        )
        self._close_paid_cases(conn, settled, ref, now, ip)
        left = quantity - len(settled)
        cleared = list(settled)
        if left:
            ids = self._pending_for(conn, store_id, sku_id, left, track_ids)
            cleared += self._move(
                conn, ids, S.CLEARED, from_states=[S.PENDING], ref=ref, now=now, ip=ip
            )
        return ClearResult(cleared=tuple(cleared), shortfall=quantity - len(cleared))

    @staticmethod
    def _close_paid_cases(
        conn: psycopg.Connection, entry_ids: Sequence[UUID], ref: str, now: datetime, ip: str | None
    ) -> None:
        """A case whose every unit has been paid for closes by itself."""
        if not entry_ids:
            return
        rows = conn.execute(
            "SELECT DISTINCT case_id FROM ledger_entry WHERE entry_id = ANY(%s) "
            "AND case_id IS NOT NULL",
            (list(entry_ids),),
        ).fetchall()
        for (case_id,) in rows:
            still_open = conn.execute(
                "SELECT count(*) FROM ledger_entry WHERE case_id = %s AND state = 'OpenCase'",
                (case_id,),
            ).fetchone()[0]
            if still_open:
                continue
            closed = conn.execute(
                "UPDATE case_record SET state = 'Closed', outcome = 'paid_after_check', "
                "decision = %s, closed_at = %s, updated_at = %s "
                "WHERE case_id = %s AND state IN ('Open', 'InReview') RETURNING case_id",
                (f"paid: {ref}", now, now, case_id),
            ).fetchone()
            if closed:
                audit.record(
                    conn,
                    action="case.closed",
                    object=f"case_record:{case_id}",
                    reason=f"paid_after_check: {ref}",
                    ip=ip,
                )

    def clear_units(
        self,
        store_id: str,
        sku_id: UUID,
        quantity: int,
        *,
        track_ids: Sequence[UUID],
        ref: str,
        ip: str | None = None,
    ) -> ClearResult:
        """Units were billed. Clears the oldest Pending units that one of these tracks might
        have taken. Needs the tracks: without them a stranger's bill could clear the wrong
        person's unit."""
        if not track_ids:
            raise InvalidEvent("At least one track is needed to clear units.")
        with self._connect() as conn:
            return self._clear(
                conn, store_id, sku_id, _quantity(quantity), track_ids, ref, self._clock(), ip
            )

    def record_pos_bill(
        self,
        *,
        store_id: str,
        counter_id: str,
        billed_at: datetime,
        lines: Sequence[tuple[UUID, int]],
        external_ref: str | None = None,
        cart_id: UUID | None = None,
        track_ids: Sequence[UUID] | None = None,
        ip: str | None = None,
    ) -> BillResult:
        """Store a finished bill (this is what stock counts as sold) and, when the tracks of the
        paying customer are known, clear the matching Pending units in the same transaction."""
        with self._connect() as conn:
            return self.record_pos_bill_in(
                conn,
                store_id=store_id,
                counter_id=counter_id,
                billed_at=billed_at,
                lines=lines,
                external_ref=external_ref,
                cart_id=cart_id,
                track_ids=track_ids,
                ip=ip,
            )

    def record_pos_bill_in(
        self,
        conn: psycopg.Connection,
        *,
        store_id: str,
        counter_id: str,
        billed_at: datetime,
        lines: Sequence[tuple[UUID, int]],
        external_ref: str | None = None,
        cart_id: UUID | None = None,
        track_ids: Sequence[UUID] | None = None,
        ip: str | None = None,
    ) -> BillResult:
        """Same as `record_pos_bill`, but inside a transaction the caller owns, so a bill and the
        change that goes with it (a cart becoming Paid) succeed or fail together."""
        _aware(billed_at)
        if not lines:
            raise InvalidEvent("A bill needs at least one line.")
        totals: dict[UUID, int] = {}
        for sku_id, qty in lines:
            totals[sku_id] = totals.get(sku_id, 0) + _quantity(qty)
        now = self._clock()
        try:
            with conn.transaction():
                bill_id = conn.execute(
                    "INSERT INTO pos_bill (external_ref, store_id, counter_id, billed_at, cart_id) "
                    "VALUES (%s, %s, %s, %s, %s) RETURNING bill_id",
                    (external_ref, store_id, counter_id, billed_at, cart_id),
                ).fetchone()[0]
                for sku_id, qty in totals.items():
                    conn.execute(
                        "INSERT INTO pos_line (bill_id, sku_id, quantity) VALUES (%s, %s, %s)",
                        (bill_id, sku_id, qty),
                    )
        except psycopg.errors.ForeignKeyViolation:
            raise UnknownReference("A product or cart on the bill does not exist.") from None
        cleared = shortfall = 0
        if track_ids:
            # the bill belongs to the whole visit, including tracks the tracker lost on the way
            track_ids = self._with_earlier_tracks(conn, track_ids)
            for sku_id, qty in totals.items():
                result = self._clear(
                    conn, store_id, sku_id, qty, track_ids, f"bill:{bill_id}", now, ip
                )
                cleared += len(result.cleared)
                shortfall += result.shortfall
        else:
            shortfall = sum(totals.values())
        return BillResult(
            bill_id=bill_id,
            cleared=cleared,
            shortfall=shortfall,
            attributed=bool(track_ids),
        )

    def _pair_recent_returns(
        self,
        conn: psycopg.Connection,
        lane_id: UUID,
        track_ids: Sequence[UUID],
        quantity: int,
        ref_prefix: str,
    ) -> list[UUID]:
        """Units the other witness returned a moment ago for this same person (all their tracks)
        and lane. They are
        marked as agreed with, so one put-back settles one unit however many reports it causes."""
        since = self._clock() - timedelta(seconds=self._s.pair_window_seconds)
        rows = conn.execute(
            "SELECT e.entry_id FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
            "WHERE e.state = 'Returned' AND s.lane_id = %s AND e.resolved_at >= %s "
            "AND e.resolution_ref LIKE %s AND e.resolution_ref NOT LIKE %s "
            "AND (SELECT array_agg(c.track_id) FROM entry_candidate c "
            "     WHERE c.entry_id = e.entry_id AND c.rank = 1) <@ %s::uuid[] "
            "ORDER BY e.resolved_at, e.entry_id LIMIT %s FOR UPDATE OF e SKIP LOCKED",
            (lane_id, since, ref_prefix + "%", "%" + _PAIRED, list(track_ids), quantity),
        ).fetchall()
        ids = [row[0] for row in rows]
        if ids:
            conn.execute(
                "UPDATE ledger_entry SET resolution_ref = resolution_ref || %s "
                "WHERE entry_id = ANY(%s)",
                (_PAIRED, ids),
            )
        return ids

    @staticmethod
    def units_held_by(
        conn: psycopg.Connection, store_id: str, track_ids: Sequence[UUID]
    ) -> dict[UUID, int]:
        """Units the rack cameras say these people most likely took and have not paid for yet
        (Pending, or flagged at the exit), per product. This is the second witness for a cart:
        the trolley camera and the rack camera should roughly agree.

        A unit the camera could not give to one person (several tied for first place) counts
        only as its share, and the total is rounded down, so a tie makes the witness more
        cautious, never more generous: two people who took one unit each and tied are each
        credited with one unit, not with two."""
        if not track_ids:
            return {}
        track_ids = LedgerService._with_earlier_tracks(conn, track_ids)
        rows = conn.execute(
            "SELECT l.sku_id, floor(sum(c.mine::numeric / c.total) + 0.000001)::int "
            "FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id JOIN lane l ON l.lane_id = s.lane_id "
            "JOIN LATERAL (SELECT count(*) FILTER (WHERE track_id = ANY(%s)) AS mine, "
            "count(*) AS total FROM entry_candidate WHERE entry_id = e.entry_id AND rank = 1) c "
            "ON c.mine > 0 "
            "WHERE e.state IN ('Pending', 'OpenCase') AND l.store_id = %s GROUP BY l.sku_id",
            (list(track_ids), store_id),
        ).fetchall()
        return {sku_id: int(n) for sku_id, n in rows if n}

    def record_return(
        self,
        lane_id: UUID,
        quantity: int = 1,
        *,
        track_id: UUID | None = None,
        ref: str = "returned to rack",
        ip: str | None = None,
    ) -> list[UUID]:
        """Units are back on their own lane. With a `track_id` (a person put it back) the
        oldest Pending or Misplaced units that person might have taken are Returned. Without
        one (staff moved a misplaced item) only Misplaced units are Returned."""
        qty = _quantity(quantity)
        now = self._clock()
        with self._connect() as conn:
            store_id, sku_id, _ = self._lane(conn, lane_id)
            states = [S.PENDING, S.MISPLACED] if track_id else [S.MISPLACED]
            agreed: list[UUID] = []
            visit_tracks = self._with_earlier_tracks(conn, [track_id]) if track_id else None
            if visit_tracks:
                if ref == "returned to rack":
                    ref = _CAMERA_REF
                # the rack count may already have settled this very put-back
                agreed = self._pair_recent_returns(conn, lane_id, visit_tracks, qty, _RISE_REF)
                qty -= len(agreed)
            ids = self._lane_entries(conn, lane_id, qty, visit_tracks, states) if qty else []
            moved = self._move(conn, ids, S.RETURNED, from_states=states, ref=ref, now=now, ip=ip)
            return agreed + moved

    @staticmethod
    def _lane_entries(
        conn: psycopg.Connection,
        lane_id: UUID,
        quantity: int,
        track_ids: Sequence[UUID] | None,
        states: Sequence[S],
    ) -> list[UUID]:
        track_filter = (
            "AND EXISTS (SELECT 1 FROM entry_candidate c "
            "WHERE c.entry_id = e.entry_id AND c.track_id = ANY(%s))"
            if track_ids
            else ""
        )
        rank_order = (
            "(SELECT min(c.rank) FROM entry_candidate c "
            "WHERE c.entry_id = e.entry_id AND c.track_id = ANY(%s)), "
            if track_ids
            else ""
        )
        params: list = [[s.value for s in states], lane_id]
        if track_ids:
            params.append(list(track_ids))
            params.append(list(track_ids))
        params.append(quantity)
        rows = conn.execute(
            "SELECT e.entry_id FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id "
            f"WHERE e.state = ANY(%s) AND s.lane_id = %s {track_filter} "
            f"ORDER BY (e.state = 'Misplaced') DESC, {rank_order}s.ts, s.seq, e.unit_no "
            "LIMIT %s FOR UPDATE OF e SKIP LOCKED",
            params,
        ).fetchall()
        return [row[0] for row in rows]

    def record_misplaced(
        self,
        store_id: str,
        sku_id: UUID,
        found_lane_id: UUID,
        quantity: int = 1,
        *,
        track_id: UUID | None = None,
        ip: str | None = None,
    ) -> list[UUID]:
        """The product was found on a lane that holds something else (SRS M2).

        The oldest matching Pending units become Misplaced, so they will not cause a review case
        at the exit line. Without a `track_id` this is only done when it is unambiguous, that
        is, when exactly this many units are Pending: otherwise a guess could hide one person's
        unit and expose another's."""
        qty = _quantity(quantity)
        now = self._clock()
        with self._connect() as conn:
            lane_store, lane_sku, _ = self._lane(conn, found_lane_id)
            if lane_store != store_id:
                raise InvalidEvent("That lane belongs to another store.")
            if lane_sku == sku_id:
                raise InvalidEvent("The product belongs on that lane, so it is not misplaced.")
            visit_tracks = self._with_earlier_tracks(conn, [track_id]) if track_id else None
            ids = self._pending_for(conn, store_id, sku_id, qty, visit_tracks)
            if not track_id:
                total_pending = conn.execute(
                    "SELECT count(*) FROM ledger_entry e "
                    "JOIN shelf_event s ON s.event_id = e.event_id "
                    "JOIN lane l ON l.lane_id = s.lane_id "
                    "WHERE e.state = 'Pending' AND l.store_id = %s AND l.sku_id = %s",
                    (store_id, sku_id),
                ).fetchone()[0]
                if total_pending != qty:
                    audit.record(
                        conn,
                        action="ledger.ambiguous",
                        object=f"lane:{found_lane_id}",
                        reason=f"{qty} misplaced unit(s), {total_pending} pending: not matched",
                        ip=ip,
                    )
                    return []
            return self._move(
                conn,
                ids,
                S.MISPLACED,
                from_states=[S.PENDING],
                ref=f"found on lane {found_lane_id}",
                now=now,
                misplaced_lane_id=found_lane_id,
                ip=ip,
            )

    def return_misplaced_in(
        self,
        conn: psycopg.Connection,
        store_id: str,
        sku_id: UUID,
        found_lane_id: UUID,
        quantity: int,
        *,
        ref: str,
        user_id: UUID | None = None,
        ip: str | None = None,
    ) -> list[UUID]:
        """Staff moved units of a product from the wrong lane back to its own. Misplaced units of
        that product that were left on that lane (oldest first) become Returned, in a transaction
        the caller owns so the alert and the ledger change together. Returns what changed; it can
        be fewer than asked when the ledger never knew about some of the units."""
        qty = _quantity(quantity)
        rows = conn.execute(
            "SELECT e.entry_id FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
            "JOIN lane l ON l.lane_id = s.lane_id "
            "WHERE e.state = 'Misplaced' AND e.misplaced_lane_id = %s AND l.sku_id = %s "
            "AND l.store_id = %s ORDER BY s.ts, s.seq, e.unit_no LIMIT %s "
            "FOR UPDATE OF e SKIP LOCKED",
            (found_lane_id, sku_id, store_id, qty),
        ).fetchall()
        return move_entries(
            conn,
            [row[0] for row in rows],
            S.RETURNED,
            from_states=[S.MISPLACED],
            ref=ref,
            now=self._clock(),
            user_id=user_id,
            ip=ip,
        )

    # -------------------------------------------------------- cases and the exit

    def _open_case(
        self,
        conn: psycopg.Connection,
        entry_ids: Sequence[UUID],
        note: str,
        now: datetime,
        ip: str | None,
        *,
        source: str,
        exit_at: datetime | None = None,
    ) -> Escalation | None:
        """Turn Pending entries into one review case. The wording is always 'review needed'.
        The case also records which camera minutes show the pick-up (and the exit line)."""
        locked = conn.execute(
            "SELECT e.entry_id, sk.name, l.store_id, l.lane_id, s.ts FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id "
            "JOIN lane l ON l.lane_id = s.lane_id JOIN sku sk ON sk.sku_id = l.sku_id "
            "WHERE e.entry_id = ANY(%s) AND e.state = 'Pending' "
            "ORDER BY s.ts, s.seq, e.unit_no FOR UPDATE OF e SKIP LOCKED",
            (list(entry_ids),),
        ).fetchall()
        if not locked:
            return None
        ids = [row[0] for row in locked]
        items: dict[str, int] = {}
        for _, name, _, _, _ in locked:
            items[name] = items.get(name, 0) + 1
        summary = ", ".join(f"{qty} x {name}" for name, qty in items.items())
        reason = f"review needed: {note} ({summary}). This is a check, not a finding."
        case_id = conn.execute(
            "INSERT INTO case_record (entry_id, reason, store_id, source, exit_at, "
            "created_at, updated_at) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING case_id",
            (ids[0], reason, locked[0][2], source, exit_at, now, now),
        ).fetchone()[0]
        self._move(
            conn,
            ids,
            S.OPEN_CASE,
            from_states=[S.PENDING],
            ref=f"case:{case_id}",
            now=now,
            case_id=case_id,
            ip=ip,
        )
        self._attach_clips(conn, case_id, {(row[3], row[4]) for row in locked}, exit_at, now)
        audit.record(
            conn, action="ledger.case.opened", object=f"case_record:{case_id}", reason=reason, ip=ip
        )
        return Escalation(case_id, tuple(ids), tuple(items.items()), reason)

    def _attach_clips(
        self,
        conn: psycopg.Connection,
        case_id: UUID,
        picks: set[tuple[UUID, datetime]],
        exit_at: datetime | None,
        now: datetime,
    ) -> None:
        """One clip reference per pick-up (the camera over that lane) and one for the exit line.
        A clip is a reference plus a time window; the video itself comes from the camera later.
        Every clip expires."""
        before = timedelta(seconds=self._s.clip_seconds_before)
        after = timedelta(seconds=self._s.clip_seconds_after)
        expiry = now + timedelta(days=self._s.evidence_days)
        for lane_id, picked_at in sorted(picks, key=lambda p: (p[1], str(p[0]))):
            conn.execute(
                "INSERT INTO evidence (case_id, kind, lane_id, clip_ref, clip_start, clip_end, "
                "retain_until, created_at) VALUES (%s, 'pickup', %s, %s, %s, %s, %s, %s)",
                (
                    case_id,
                    lane_id,
                    f"lane:{lane_id}",
                    picked_at - before,
                    picked_at + after,
                    expiry,
                    now,
                ),
            )
        if exit_at is not None:
            conn.execute(
                "INSERT INTO evidence (case_id, kind, clip_ref, clip_start, clip_end, "
                "retain_until, created_at) VALUES (%s, 'exit', 'line:exit', %s, %s, %s, %s)",
                (case_id, exit_at - before, exit_at + after, expiry, now),
            )

    def record_line_crossing(
        self,
        track_id: UUID,
        line: str,
        direction: str,
        ts: datetime,
        *,
        ip: str | None = None,
    ) -> CrossingResult:
        """A person crossed the billing or exit line. Leaving through the exit with units that
        are still Pending opens one review case, but only for units this person is the most
        likely taker of (rank 1). When several people tie for rank 1, the unit waits until all of
        them have left. Other candidates are not touched."""
        _aware(ts)
        if line not in ("billing", "exit") or direction not in ("inbound", "outbound"):
            raise InvalidEvent("Unknown line or direction.")
        now = self._clock()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT store_id FROM person_track WHERE track_id = %s FOR UPDATE", (track_id,)
            ).fetchone()
            if row is None:
                raise UnknownReference("Track not found.")
            store_id = row[0]
            crossing_id = conn.execute(
                "INSERT INTO line_crossing (track_id, line, direction, ts) "
                "VALUES (%s, %s, %s, %s) RETURNING crossing_id",
                (track_id, line, direction, ts),
            ).fetchone()[0]
            conn.execute(
                "UPDATE person_track SET last_seen = GREATEST(last_seen, %s), "
                "first_seen = LEAST(first_seen, %s) WHERE track_id = %s",
                (ts, ts, track_id),
            )
            escalation = None
            if line == "exit" and direction == "outbound":
                visit_tracks = self._with_earlier_tracks(conn, [track_id])
                ids = [
                    r[0]
                    for r in conn.execute(
                        "SELECT e.entry_id FROM ledger_entry e "
                        "JOIN shelf_event s ON s.event_id = e.event_id "
                        "JOIN lane l ON l.lane_id = s.lane_id "
                        "JOIN entry_candidate c ON c.entry_id = e.entry_id "
                        "AND c.track_id = ANY(%s) AND c.rank = 1 "
                        "WHERE e.state = 'Pending' AND l.store_id = %s "
                        # A tie means the camera cannot tell the people apart. The unit waits
                        # until every tied person has left, so nobody is flagged for a unit
                        # that a person still inside the shop may yet pay for.
                        "AND NOT EXISTS (SELECT 1 FROM entry_candidate t "
                        "WHERE t.entry_id = e.entry_id AND t.rank = 1 AND t.track_id <> ALL(%s) "
                        "AND NOT EXISTS (SELECT 1 FROM line_crossing x "
                        "WHERE x.track_id = t.track_id AND x.line = 'exit' "
                        "AND x.direction = 'outbound')) "
                        "ORDER BY s.ts, s.seq, e.unit_no",
                        (visit_tracks, store_id, visit_tracks),
                    ).fetchall()
                ]
                if ids:
                    escalation = self._open_case(
                        conn,
                        ids,
                        "units not billed before the exit line",
                        now,
                        ip,
                        source="exit",
                        exit_at=ts,
                    )
            return CrossingResult(crossing_id=crossing_id, escalation=escalation)

    def sweep_stale(self, store_id: str, *, ip: str | None = None) -> list[Escalation]:
        """Safety net: Pending units older than the shopping limit become review cases, one case
        per shelf event, even when nobody was seen at the exit."""
        now = self._clock()
        cutoff = now - timedelta(minutes=self._s.max_pending_minutes)
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT s.event_id, array_agg(e.entry_id ORDER BY e.unit_no) "
                "FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
                "JOIN lane l ON l.lane_id = s.lane_id "
                "WHERE e.state = 'Pending' AND l.store_id = %s AND s.ts <= %s "
                "GROUP BY s.event_id, s.ts ORDER BY s.ts",
                (store_id, cutoff),
            ).fetchall()
            cases = []
            for _, ids in rows:
                case = self._open_case(
                    conn,
                    ids,
                    f"units not billed and not matched to anyone within "
                    f"{self._s.max_pending_minutes} minutes",
                    now,
                    ip,
                    source="sweep",
                )
                if case is not None:
                    cases.append(case)
            return cases

    # ------------------------------------------------------------- daily audit

    def run_daily_audit(self, store_id: str, *, ip: str | None = None) -> AuditReport:
        """Compare the arithmetic with the entries for every product of a store.

        For each product: how many units should be on the racks, how many the camera counts,
        and whether open entries account for the difference. The result is saved (append-only)
        and a summary goes to the audit log."""
        escalations = self.sweep_stale(store_id, ip=ip)
        run_id = uuid4()
        now = self._clock()
        lines: list[AuditLine] = []
        with self._connect() as conn:
            skus = [
                row[0]
                for row in conn.execute(
                    "SELECT DISTINCT sku_id FROM lane WHERE store_id = %s ORDER BY sku_id",
                    (store_id,),
                ).fetchall()
            ]
            for sku_id in skus:
                levels = self._levels(conn, store_id, sku_id, now)
                unresolved = conn.execute(
                    "SELECT count(*) FROM ledger_entry e "
                    "JOIN shelf_event s ON s.event_id = e.event_id "
                    "JOIN lane l ON l.lane_id = s.lane_id "
                    "WHERE e.state IN ('Pending', 'Misplaced', 'OpenCase') "
                    "AND l.store_id = %s AND l.sku_id = %s",
                    (store_id, sku_id),
                ).fetchone()[0]
                status, unexplained = calc.audit_verdict(levels.gap, unresolved)
                conn.execute(
                    "INSERT INTO stock_audit (run_id, store_id, sku_id, ran_at, godown_stock, "
                    "shelf_expected, shelf_observed, gap, unresolved_units, unexplained, status) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                    (
                        run_id,
                        store_id,
                        sku_id,
                        now,
                        levels.godown,
                        levels.shelf_expected,
                        levels.shelf_observed,
                        levels.gap,
                        unresolved,
                        unexplained,
                        status,
                    ),
                )
                lines.append(
                    AuditLine(
                        sku_id,
                        levels.godown,
                        levels.shelf_expected,
                        levels.shelf_observed,
                        levels.gap,
                        unresolved,
                        unexplained,
                        status,
                    )
                )
            report = AuditReport(run_id, store_id, tuple(lines), tuple(escalations))
            audit.record(
                conn,
                action="ledger.audit.run",
                object=f"store:{store_id}",
                reason=(
                    f"run={run_id} products={len(lines)} findings={len(report.findings)} "
                    f"new_cases={len(escalations)}"
                ),
                ip=ip,
            )
            return report


def conn_value(connect: ConnectionFactory, sql: str, params: tuple):
    """Run one statement that returns one value, and commit."""
    with connect() as conn:
        return conn.execute(sql, params).fetchone()[0]
