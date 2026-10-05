"""Case service: a person looks at a review case and closes it.

Rules this module keeps:
- Every action is allowed only for the right role in the right store (deny by default).
- A case cannot be decided before someone has started reviewing it, and a closed case never
  changes again (the database enforces both).
- Every decision needs a written reason and is written to the audit log with the case.
- Looking at the camera evidence is itself audited.
- A confirmed loss states that units are missing. It never names or accuses a person.
- Evidence clips expire; `purge_expired_evidence` removes them.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from uuid import UUID

import psycopg

from shelfledger.cases.errors import (
    BillDoesNotCover,
    InvalidCaseChange,
    InvalidDecision,
    UnknownCase,
)
from shelfledger.cases.models import (
    CaseDetail,
    CaseState,
    CaseSummary,
    Clip,
    Outcome,
    Pickup,
    Resolution,
)
from shelfledger.identity import audit
from shelfledger.identity.db import ConnectionFactory
from shelfledger.identity.models import Actor
from shelfledger.identity.roles import Permission, is_allowed
from shelfledger.identity.service import IdentityService
from shelfledger.ledger.models import EntryState as S
from shelfledger.ledger.service import move_entries

_MIN_REASON, _MAX_REASON = 3, 500
_LIST_LIMIT = 200
_CLOSING_STATE = {
    Outcome.PAID_AFTER_CHECK: CaseState.CLOSED,
    Outcome.FALSE_ALARM: CaseState.DISMISSED,
    Outcome.LOSS_CONFIRMED: CaseState.CONFIRMED,
}


def _utcnow() -> datetime:
    return datetime.now(UTC)


class CaseService:
    def __init__(
        self,
        connect: ConnectionFactory,
        identity: IdentityService,
        *,
        clock: Callable[[], datetime] = _utcnow,
    ) -> None:
        self._connect = connect
        self._identity = identity
        self._clock = clock

    # ------------------------------------------------------------------ helpers

    def _authorize(
        self,
        actor: Actor,
        permission: Permission,
        *,
        obj: str,
        store_id: str | None,
        reason: str | None,
        ip: str | None,
        audited: bool = True,
    ) -> None:
        """Role check first (strangers learn nothing, not even whether a case exists), then the
        store check."""
        self._identity.authorize(actor, permission, object=obj, audit_allowed=False, ip=ip)
        if store_id is not None:
            self._identity.authorize(
                actor,
                permission,
                object=obj,
                store_id=store_id,
                reason=reason,
                ip=ip,
                audit_allowed=audited,
            )

    @staticmethod
    def _load(conn: psycopg.Connection, case_id: UUID, *, lock: bool = False):
        row = conn.execute(
            "SELECT store_id, state, source, created_at, exit_at, reason, reviewer_id, outcome, "
            "decision, closed_at FROM case_record WHERE case_id = %s"
            + (" FOR UPDATE" if lock else ""),
            (case_id,),
        ).fetchone()
        if row is None:
            raise UnknownCase("Case not found.")
        return row

    @staticmethod
    def _open_items(conn: psycopg.Connection, case_id: UUID) -> list[tuple[str, int]]:
        return conn.execute(
            "SELECT sk.name, count(*) FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id JOIN lane l ON l.lane_id = s.lane_id "
            "JOIN sku sk ON sk.sku_id = l.sku_id "
            "WHERE e.case_id = %s AND e.state = 'OpenCase' GROUP BY sk.name ORDER BY sk.name",
            (case_id,),
        ).fetchall()

    # -------------------------------------------------------------------- reading

    def list_cases(
        self,
        actor: Actor,
        store_id: str,
        *,
        states: Sequence[CaseState] | None = None,
        ip: str | None = None,
    ) -> list[CaseSummary]:
        """The newest cases of a store (at most 200), optionally only some states."""
        self._authorize(
            actor,
            Permission.CASE_VIEW,
            obj=f"store:{store_id}",
            store_id=store_id,
            reason="list cases",
            ip=ip,
        )
        wanted = [s.value for s in states] if states else [s.value for s in CaseState]
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT case_id FROM case_record WHERE store_id = %s AND state = ANY(%s) "
                "ORDER BY created_at DESC, case_id LIMIT %s",
                (store_id, wanted, _LIST_LIMIT),
            ).fetchall()
            return [self._summary(conn, case_id) for (case_id,) in rows]

    def _summary(self, conn: psycopg.Connection, case_id: UUID) -> CaseSummary:
        store_id, state, source, created_at, exit_at, *_ = self._load(conn, case_id)
        items = self._open_items(conn, case_id)
        return CaseSummary(
            case_id=case_id,
            store_id=store_id,
            state=CaseState(state),
            source=source,
            opened_at=created_at,
            exit_at=exit_at,
            units_open=sum(n for _, n in items),
            items=tuple((name, int(n)) for name, n in items),
        )

    def get_case(self, actor: Actor, case_id: UUID, *, ip: str | None = None) -> CaseDetail:
        """Everything a reviewer needs: what, when, where, and which camera minutes to watch.
        Clips are included only for roles that may see evidence, and that is audited."""
        obj = f"case:{case_id}"
        self._identity.authorize(
            actor, Permission.CASE_VIEW, object=obj, audit_allowed=False, ip=ip
        )
        with self._connect() as conn:
            store_id, state, *_rest = self._load(conn, case_id)
            self._authorize(
                actor,
                Permission.CASE_VIEW,
                obj=obj,
                store_id=store_id,
                reason="view case",
                ip=ip,
            )
            reason, reviewer_id, outcome, decision, closed_at = (
                _rest[3],
                _rest[4],
                _rest[5],
                _rest[6],
                _rest[7],
            )
            reviewer = None
            if reviewer_id is not None:
                row = conn.execute(
                    "SELECT username FROM user_account WHERE user_id = %s", (reviewer_id,)
                ).fetchone()
                reviewer = row[0] if row else None
            pickups = tuple(self._pickups(conn, case_id))
            clips: tuple[Clip, ...] = ()
            if is_allowed(actor.role, Permission.EVIDENCE_VIEW):
                clips = tuple(self._clips(conn, case_id))
                self._identity.authorize(
                    actor,
                    Permission.EVIDENCE_VIEW,
                    object=obj,
                    store_id=store_id,
                    reason=f"{len(clips)} clip(s)",
                    ip=ip,
                )
            tied = conn.execute(
                "SELECT COALESCE(max(n), 0) FROM (SELECT count(*) AS n FROM entry_candidate c "
                "JOIN ledger_entry e ON e.entry_id = c.entry_id "
                "WHERE e.case_id = %s AND c.rank = 1 GROUP BY c.entry_id) t",
                (case_id,),
            ).fetchone()[0]
            summary = self._summary(conn, case_id)
            notes = self._notes(conn, case_id, int(tied))
        return CaseDetail(
            summary=summary,
            reason=reason,
            reviewer=reviewer,
            outcome=Outcome(outcome) if outcome else None,
            decision=decision,
            closed_at=closed_at,
            pickups=pickups,
            clips=clips,
            tied_candidates=int(tied),
            notes=notes,
        )

    @staticmethod
    def _pickups(conn: psycopg.Connection, case_id: UUID) -> list[Pickup]:
        rows = conn.execute(
            "SELECT sk.name, l.rack_id, s.ts, e.state, count(*) FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id JOIN lane l ON l.lane_id = s.lane_id "
            "JOIN sku sk ON sk.sku_id = l.sku_id WHERE e.case_id = %s "
            "GROUP BY sk.name, l.rack_id, s.ts, e.state ORDER BY s.ts, sk.name",
            (case_id,),
        ).fetchall()
        return [Pickup(name, rack, ts, int(n), state) for name, rack, ts, state, n in rows]

    @staticmethod
    def _clips(conn: psycopg.Connection, case_id: UUID) -> list[Clip]:
        rows = conn.execute(
            "SELECT v.kind, l.rack_id, v.clip_start, v.clip_end, v.clip_ref, v.retain_until "
            "FROM evidence v LEFT JOIN lane l ON l.lane_id = v.lane_id WHERE v.case_id = %s "
            "ORDER BY v.clip_start, v.kind",
            (case_id,),
        ).fetchall()
        return [
            Clip(
                kind=kind,
                source=f"camera over rack {rack}" if rack else "exit line camera",
                rack_id=rack,
                start=start,
                end=end,
                clip_ref=ref,
                retain_until=keep,
            )
            for kind, rack, start, end, ref, keep in rows
        ]

    @staticmethod
    def _notes(conn: psycopg.Connection, case_id: UUID, tied: int) -> tuple[str, ...]:
        notes: list[str] = []
        misplaced = conn.execute(
            "SELECT count(*) FROM ledger_entry "
            "WHERE case_id = %s AND misplaced_lane_id IS NOT NULL",
            (case_id,),
        ).fetchone()[0]
        if not misplaced:
            notes.append("No put-back and no wrong-rack record exists for these units.")
        if tied > 1:
            notes.append(
                f"The camera could not tell {tied} people apart for these units. "
                "Check before assuming who took them."
            )
        return tuple(notes)

    # ------------------------------------------------------------------- deciding

    def start_review(self, actor: Actor, case_id: UUID, *, ip: str | None = None) -> None:
        """A person takes the case. Needed before it can be decided."""
        obj = f"case:{case_id}"
        self._identity.authorize(
            actor, Permission.CASE_REVIEW, object=obj, audit_allowed=False, ip=ip
        )
        now = self._clock()
        with self._connect() as conn:
            store_id, state, *_ = self._load(conn, case_id, lock=True)
            self._authorize(
                actor,
                Permission.CASE_REVIEW,
                obj=obj,
                store_id=store_id,
                reason="start review",
                ip=ip,
            )
            if state != CaseState.OPEN:
                raise InvalidCaseChange(
                    "Someone is already reviewing this case."
                    if state == CaseState.IN_REVIEW
                    else "This case is already closed."
                )
            conn.execute(
                "UPDATE case_record SET state = 'InReview', reviewer_id = %s, updated_at = %s "
                "WHERE case_id = %s",
                (actor.user_id, now, case_id),
            )
            audit.record(
                conn,
                action="case.review.started",
                object=obj,
                user_id=actor.user_id,
                reason="review started",
                ip=ip,
            )

    def resolve(
        self,
        actor: Actor,
        case_id: UUID,
        outcome: Outcome,
        reason: str,
        *,
        bill_id: UUID | None = None,
        ip: str | None = None,
    ) -> Resolution:
        """Close a case that is being reviewed.

        paid_after_check  needs the bill; every open unit must be paid for by it.
        false_alarm       the units were not missing: they count as back on the rack.
        loss_confirmed    the units are missing. They stay as explained losses until a manager
                          writes them off. Nobody is named.
        """
        obj = f"case:{case_id}"
        self._identity.authorize(
            actor, Permission.CASE_DECIDE, object=obj, audit_allowed=False, ip=ip
        )
        outcome = self._valid_outcome(outcome)
        text = self._valid_reason(reason)
        now = self._clock()
        with self._connect() as conn:
            store_id, state, *_ = self._load(conn, case_id, lock=True)
            self._authorize(
                actor,
                Permission.CASE_DECIDE,
                obj=obj,
                store_id=store_id,
                reason=f"{outcome.value}: {text}",
                ip=ip,
            )
            if state != CaseState.IN_REVIEW:
                raise InvalidCaseChange(
                    "Start the review before deciding."
                    if state == CaseState.OPEN
                    else "This case is already closed."
                )
            entry_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT entry_id FROM ledger_entry WHERE case_id = %s AND state = 'OpenCase' "
                    "ORDER BY entry_id FOR UPDATE",
                    (case_id,),
                ).fetchall()
            ]
            paid = returned = 0
            if outcome is Outcome.PAID_AFTER_CHECK:
                if bill_id is None:
                    raise InvalidDecision("Name the bill that paid for these units.")
                paid_ids = self._units_paid_by(conn, store_id, bill_id, entry_ids)
                move_entries(
                    conn,
                    paid_ids,
                    S.CLEARED,
                    from_states=[S.OPEN_CASE],
                    ref=f"bill:{bill_id}",
                    now=now,
                    case_id=case_id,
                    user_id=actor.user_id,
                    ip=ip,
                )
                paid = len(paid_ids)
            elif outcome is Outcome.FALSE_ALARM:
                returned = len(
                    move_entries(
                        conn,
                        entry_ids,
                        S.RETURNED,
                        from_states=[S.OPEN_CASE],
                        ref=f"case:{case_id}:false_alarm",
                        now=now,
                        case_id=case_id,
                        user_id=actor.user_id,
                        ip=ip,
                    )
                )
            conn.execute(
                "UPDATE case_record SET state = %s, outcome = %s, decision = %s, decided_by = %s, "
                "closed_at = %s, updated_at = %s WHERE case_id = %s",
                (
                    _CLOSING_STATE[outcome].value,
                    outcome.value,
                    text,
                    actor.user_id,
                    now,
                    now,
                    case_id,
                ),
            )
            audit.record(
                conn,
                action="case.resolved",
                object=obj,
                user_id=actor.user_id,
                reason=f"{outcome.value}: {text}",
                ip=ip,
            )
            return Resolution(
                case_id=case_id,
                state=_CLOSING_STATE[outcome],
                outcome=outcome,
                units_paid=paid,
                units_returned=returned,
                units_left_open=len(entry_ids) - paid - returned,
            )

    @staticmethod
    def _valid_outcome(outcome: Outcome | str) -> Outcome:
        try:
            return Outcome(outcome)
        except ValueError:
            raise InvalidDecision("Unknown outcome.") from None

    @staticmethod
    def _valid_reason(reason: str) -> str:
        text = reason.strip() if isinstance(reason, str) else ""
        if not _MIN_REASON <= len(text) <= _MAX_REASON:
            raise InvalidDecision(f"Write a reason of {_MIN_REASON} to {_MAX_REASON} characters.")
        return text

    @staticmethod
    def _units_paid_by(
        conn: psycopg.Connection, store_id: str, bill_id: UUID, entry_ids: list[UUID]
    ) -> list[UUID]:
        """The open units this bill pays for. Raises unless it pays for all of them."""
        bill = conn.execute(
            "SELECT 1 FROM pos_bill WHERE bill_id = %s AND store_id = %s", (bill_id, store_id)
        ).fetchone()
        if bill is None:
            raise InvalidDecision("That bill does not exist in this store.")
        billed = dict(
            conn.execute(
                "SELECT sku_id, SUM(quantity) FROM pos_line WHERE bill_id = %s GROUP BY sku_id",
                (bill_id,),
            ).fetchall()
        )
        already = dict(
            conn.execute(
                "SELECT l.sku_id, count(*) FROM ledger_entry e "
                "JOIN shelf_event s ON s.event_id = e.event_id "
                "JOIN lane l ON l.lane_id = s.lane_id "
                "WHERE e.resolution_ref = %s AND e.state = 'Cleared' GROUP BY l.sku_id",
                (f"bill:{bill_id}",),
            ).fetchall()
        )
        by_sku: dict[UUID, list[UUID]] = defaultdict(list)
        for entry_id, sku_id in conn.execute(
            "SELECT e.entry_id, l.sku_id FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id JOIN lane l ON l.lane_id = s.lane_id "
            "WHERE e.entry_id = ANY(%s) ORDER BY s.ts, s.seq, e.unit_no",
            (entry_ids,),
        ).fetchall():
            by_sku[sku_id].append(entry_id)
        chosen: list[UUID] = []
        for sku_id, ids in by_sku.items():
            room = int(billed.get(sku_id, 0)) - int(already.get(sku_id, 0))
            if room < len(ids):
                raise BillDoesNotCover(
                    "That bill does not pay for every unit of this case. "
                    "Close it as a loss, or find the right bill."
                )
            chosen.extend(ids)
        return chosen

    # ------------------------------------------------------------------ retention

    def purge_expired_evidence(self) -> int:
        """Delete clip references past their expiry. Runs as a scheduled job, not for a person."""
        now = self._clock()
        with self._connect() as conn:
            deleted = conn.execute(
                "DELETE FROM evidence WHERE retain_until <= %s RETURNING evidence_id", (now,)
            ).fetchall()
            if deleted:
                audit.record(
                    conn,
                    action="evidence.purged",
                    object="evidence",
                    reason=f"{len(deleted)} expired clip(s) removed",
                )
            return len(deleted)
