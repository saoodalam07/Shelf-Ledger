"""The referee: compares what the ledger did with what really happened.

Two kinds of checks:

* Safety invariants must hold under any noise. A failure here is a bug in the system.
* Quality scores (misses, false alarms) depend on how noisy the sensors are. They show how
  good the whole system is, and how it degrades.

Units of one product are interchangeable, so the referee judges per person (or per group that
shares a trolley) and per product, never by pairing a particular unit with a particular person.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from shelfledger.ledger import AuditReport
from shelfledger.simulator.engine import Engine

BANNED_WORDS = ("thief", "theft", "stole", "steal", "shoplift", "guilty", "accuse", "criminal")
TRACK_COLUMNS = {"track_id", "store_id", "group_id", "first_seen", "last_seen"}


@dataclass
class Scorecard:
    groups: int = 0
    unpaid_groups: int = 0  # groups that left with units they did not pay for
    flagged_correctly: int = 0  # TP: unpaid group, review raised at exit
    missed_at_exit: int = 0  # FN: unpaid group, no review at exit
    false_alarms: int = 0  # FP: nothing unpaid, review raised anyway
    quiet_honest: int = 0  # TN
    unpaid_units: int = 0
    reviewed_units: int = 0  # units in review cases raised at exit
    over_units: int = 0  # reviewed beyond what was really unpaid
    under_units: int = 0  # unpaid but not reviewed at exit
    tied_covered: int = (
        0  # unpaid group not flagged itself, but listed as a tied candidate of a case
    )
    tied_alarms: int = 0  # review at an honest exit for a unit the camera could not assign
    open_units: int = 0  # units in review cases at the end of the day (exit or sweep)
    late_units: int = 0  # reviewed by the sweep, not at the exit
    per_sku: dict[str, dict[str, int]] = field(default_factory=dict)
    states: dict[str, int] = field(default_factory=dict)
    audit_status: dict[str, int] = field(default_factory=dict)
    unexplained_units: int = 0
    invariant_failures: list[str] = field(default_factory=list)
    desk_used: bool = False
    desk_outcomes: dict[str, int] = field(default_factory=dict)  # how the desk closed cases
    desk_stuck: int = 0  # cases left with a person because the camera saw a tie
    case_states: dict[str, int] = field(default_factory=dict)
    exit_cases_untouched: int = 0  # exit cases nobody at the desk took
    sweep_units: int = 0  # units that reached review through the daily sweep
    carts_used: bool = False
    carts_paid: int = 0
    bills_exact: int = 0  # bills that matched what was really in the trolley
    overbilled_units: int = 0  # billed but not in the trolley: the customer is overcharged
    underbilled_units: int = 0  # in the trolley but not on the bill: left for the exit line
    cashier_checks: int = 0
    cashier_blind: int = 0
    carts_not_billed: int = 0
    alerts_used: bool = False
    alerts_opened: int = 0
    alerts_fixed: int = 0  # staff moved the item back
    alerts_escalated: int = 0  # went to the manager
    alerts_closed: int = 0  # the manager closed it
    phantom_alerts: int = 0  # reports of misplaced items that were never there
    handoffs: int = 0  # lost tracks tied back to the right person
    wrong_handoffs: int = 0  # lost tracks tied to the wrong person
    alert_fix_seconds: float = 0.0  # total time from first sighting to the item moved back
    alerts_left: int = 0  # still live after closing time

    @property
    def recall(self) -> float:
        hit = self.flagged_correctly + self.tied_covered
        return hit / self.unpaid_groups if self.unpaid_groups else 1.0

    @property
    def precision(self) -> float:
        raised = self.flagged_correctly + self.false_alarms
        return self.flagged_correctly / raised if raised else 1.0

    @property
    def false_alarm_rate(self) -> float:
        honest = self.false_alarms + self.quiet_honest
        return self.false_alarms / honest if honest else 0.0

    @property
    def unit_coverage(self) -> float:
        """Share of truly unpaid units that sit in a review case by the end of the day."""
        covered = sum(row["covered"] for row in self.per_sku.values())
        return covered / self.unpaid_units if self.unpaid_units else 1.0

    def deviations(self) -> list[str]:
        """What differs from a flawless run. Empty means the ledger matched the truth exactly."""
        found = list(self.invariant_failures)
        if self.missed_at_exit or self.false_alarms:
            found.append(f"missed={self.missed_at_exit} false_alarms={self.false_alarms}")
        if self.over_units or self.under_units:
            found.append(f"units over={self.over_units} under={self.under_units}")
        for sku, row in self.per_sku.items():
            if row["truth"] != row["open"]:
                found.append(f"{sku}: truth={row['truth']} in review={row['open']}")
        if self.late_units:
            found.append(f"late_units={self.late_units}")
        bad_audit = {k: v for k, v in self.audit_status.items() if k not in ("ok", "explained")}
        if bad_audit or self.unexplained_units:
            found.append(f"audit={bad_audit} unexplained={self.unexplained_units}")
        if self.desk_used:
            if self.exit_cases_untouched:
                found.append(f"{self.exit_cases_untouched} exit case(s) never reached the desk")
            if self.case_states.get("InReview", 0) != self.desk_stuck:
                found.append(f"cases in review={self.case_states.get('InReview', 0)}")
        if self.carts_used and (
            self.bills_exact != self.carts_paid or self.overbilled_units or self.underbilled_units
        ):
            found.append(
                f"bills exact={self.bills_exact}/{self.carts_paid} "
                f"over={self.overbilled_units} under={self.underbilled_units}"
            )
        if self.carts_used and self.carts_not_billed:
            found.append(f"{self.carts_not_billed} cart(s) ended with nothing to bill")
        if self.alerts_used:
            if self.alerts_left:
                found.append(f"{self.alerts_left} shelf alert(s) still live at closing")
            if self.phantom_alerts:
                found.append(f"{self.phantom_alerts} phantom alert(s)")
            if self.alerts_opened != self.alerts_fixed:
                found.append(f"alerts opened={self.alerts_opened} fixed={self.alerts_fixed}")
        for state in ("Pending", "Misplaced"):
            if self.states.get(state):
                found.append(f"{self.states[state]} unit(s) left {state}")
        return found


def _blames_another(people: set[str], me: str, info: dict) -> bool:
    """Does a tied case also list someone else who really left with unpaid units?"""
    return any(info[other][0] for other in people if other != me)


def score(engine: Engine, report: AuditReport) -> Scorecard:
    card = Scorecard()
    store = engine.store
    names = {sku_id: name for name, sku_id in store.sku_id.items()}

    # ---- what the ledger holds at the end of the day
    with store.connect() as conn:
        card.states = dict(
            conn.execute(
                "SELECT e.state, count(*) FROM ledger_entry e "
                "JOIN shelf_event s ON s.event_id = e.event_id "
                "JOIN lane l ON l.lane_id = s.lane_id WHERE l.store_id = %s GROUP BY e.state",
                (store.store_id,),
            ).fetchall()
        )
        open_by_sku = dict(
            conn.execute(
                "SELECT l.sku_id, count(*) FROM ledger_entry e "
                "JOIN shelf_event s ON s.event_id = e.event_id "
                "JOIN lane l ON l.lane_id = s.lane_id "
                "WHERE e.state = 'OpenCase' AND l.store_id = %s GROUP BY l.sku_id",
                (store.store_id,),
            ).fetchall()
        )
        first_choice: dict = defaultdict(set)
        for entry_id, track_id in conn.execute(
            "SELECT e.entry_id, c.track_id FROM ledger_entry e "
            "JOIN shelf_event s ON s.event_id = e.event_id JOIN lane l ON l.lane_id = s.lane_id "
            "JOIN entry_candidate c ON c.entry_id = e.entry_id AND c.rank = 1 "
            "WHERE e.state = 'OpenCase' AND l.store_id = %s",
            (store.store_id,),
        ).fetchall():
            first_choice[entry_id].add(track_id)
        card.case_states = dict(
            conn.execute(
                "SELECT state, count(*) FROM case_record WHERE store_id = %s GROUP BY state",
                (store.store_id,),
            ).fetchall()
        )
        card.exit_cases_untouched = conn.execute(
            "SELECT count(*) FROM case_record WHERE store_id = %s AND source = 'exit' "
            "AND state = 'Open'",
            (store.store_id,),
        ).fetchone()[0]
        card.sweep_units = conn.execute(
            "SELECT count(*) FROM ledger_entry e JOIN case_record c ON c.case_id = e.case_id "
            "WHERE c.store_id = %s AND c.source = 'sweep'",
            (store.store_id,),
        ).fetchone()[0]
        card.invariant_failures = _invariants(conn, engine, names)

    # ---- what really happened, per group (people sharing one bill count as one)
    owner = {t: out.visit.key for vid, out in engine.outcomes.items() for t in engine._tracks[vid]}
    people_of = {e: {owner[t] for t in tracks if t in owner} for e, tracks in first_choice.items()}
    truth: dict[str, int] = defaultdict(int)
    info: dict[str, tuple[int, int, tuple]] = {}
    for key, members in engine.groups.items():
        held: dict[str, int] = defaultdict(int)
        for vid in members:
            for sku, qty in engine.outcomes[vid].held_at_exit.items():
                held[sku] += qty
        unpaid = {s: held[s] - engine.paid[key][s] for s in held if held[s] > engine.paid[key][s]}
        for sku, qty in unpaid.items():
            # a person stopped at the desk who then paid is no longer a loss
            truth[sku] += qty - min(qty, engine.paid_after_stop[key][sku])
        entries = tuple(e for vid in members for e in engine.outcomes[vid].review_entry_ids)
        reviewed = sum(engine.outcomes[vid].review_units for vid in members)
        info[key] = (sum(unpaid.values()), reviewed, entries)

    for key, (unpaid_units, reviewed, entries) in info.items():
        card.groups += 1
        card.unpaid_units += unpaid_units
        card.reviewed_units += reviewed
        tied = False
        if unpaid_units:
            card.unpaid_groups += 1
            if reviewed:
                card.flagged_correctly += 1
            elif any(key in who and len(who) > 1 for who in people_of.values()):
                card.tied_covered += (
                    1  # the case lists this group as one of several equal candidates
                )
                tied = True
            else:
                card.missed_at_exit += 1
        elif reviewed:
            if entries and all(
                _blames_another(people_of.get(e, set()), key, info) for e in entries
            ):
                card.tied_alarms += 1  # the camera could not tell this person from the real taker
                tied = True
            else:
                card.false_alarms += 1
        else:
            card.quiet_honest += 1
        if not tied:
            card.over_units += max(reviewed - unpaid_units, 0)
            card.under_units += max(unpaid_units - reviewed, 0)

    for name in store.names:
        open_units = open_by_sku.get(store.sku_id[name], 0)
        wanted = truth.get(name, 0)
        card.per_sku[name] = {
            "truth": wanted,
            "open": open_units,
            "covered": min(wanted, open_units),
            "false": max(open_units - wanted, 0),
            "missed": max(wanted - open_units, 0),
        }
    card.open_units = sum(open_by_sku.values())
    card.late_units = (
        card.sweep_units if engine.desk else max(card.open_units - card.reviewed_units, 0)
    )
    card.desk_used = engine.desk
    card.carts_used = engine.use_carts
    trace = engine.trace
    card.carts_paid, card.bills_exact = trace.carts_paid, trace.bills_exact
    card.overbilled_units, card.underbilled_units = trace.cart_over, trace.cart_under
    card.cashier_checks, card.cashier_blind = trace.cashier_checks, trace.cashier_blind
    card.carts_not_billed = trace.carts_not_billed
    card.alerts_used = engine.use_alerts
    card.alerts_opened, card.alerts_fixed = trace.alerts_opened, trace.alerts_fixed
    card.alerts_escalated, card.alerts_closed = trace.alerts_escalated, trace.alerts_closed
    card.phantom_alerts, card.alerts_left = trace.phantoms, trace.alerts_left
    card.handoffs, card.wrong_handoffs = trace.handoffs, trace.wrong_handoffs
    card.alert_fix_seconds = sum(trace.fix_seconds)
    card.desk_outcomes = dict(engine.trace.desk_closed)
    card.desk_stuck = engine.trace.desk_stuck
    for line in report.lines:
        card.audit_status[line.status] = card.audit_status.get(line.status, 0) + 1
        card.unexplained_units += abs(line.unexplained or 0)
    return card


def _invariants(conn, engine: Engine, names: dict) -> list[str]:
    """Rules that must hold whatever the sensors did."""
    store = engine.store
    trace = engine.trace
    failures: list[str] = []

    total = conn.execute(
        "SELECT count(*) FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
        "JOIN lane l ON l.lane_id = s.lane_id WHERE l.store_id = %s",
        (store.store_id,),
    ).fetchone()[0]
    if total != trace.drops_seen:
        failures.append(f"entries={total} but the camera saw {trace.drops_seen} units leave")

    bills = conn.execute(
        "SELECT count(*) FROM pos_bill WHERE store_id = %s", (store.store_id,)
    ).fetchone()[0]
    if bills != trace.bills_sent:
        failures.append(f"{bills} bills exist but the simulator sent {trace.bills_sent}")

    billed = {
        names[sku_id]: int(n)
        for sku_id, n in conn.execute(
            "SELECT pl.sku_id, SUM(pl.quantity) FROM pos_line pl "
            "JOIN pos_bill pb ON pb.bill_id = pl.bill_id WHERE pb.store_id = %s "
            "GROUP BY pl.sku_id",
            (store.store_id,),
        ).fetchall()
    }
    if billed != {k: v for k, v in trace.bill_units.items() if v}:
        failures.append("billed units in the database differ from what was sent")

    for sku_id, n in conn.execute(
        "SELECT l.sku_id, count(*) FROM ledger_entry e "
        "JOIN shelf_event s ON s.event_id = e.event_id JOIN lane l ON l.lane_id = s.lane_id "
        "WHERE e.state = 'Cleared' AND l.store_id = %s GROUP BY l.sku_id",
        (store.store_id,),
    ).fetchall():
        if n > billed.get(names[sku_id], 0):
            failures.append(f"{names[sku_id]}: {n} units cleared but only billed {billed}")

    bad_dates = conn.execute(
        "SELECT count(*) FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
        "JOIN lane l ON l.lane_id = s.lane_id WHERE l.store_id = %s AND "
        "((e.state IN ('Pending', 'Misplaced', 'OpenCase')) <> (e.resolved_at IS NULL))",
        (store.store_id,),
    ).fetchone()[0]
    if bad_dates:
        failures.append(f"{bad_dates} entries have a finish time that does not match their state")

    cases = conn.execute(
        "SELECT c.case_id, c.reason FROM case_record c JOIN ledger_entry e "
        "ON e.entry_id = c.entry_id JOIN shelf_event s ON s.event_id = e.event_id "
        "JOIN lane l ON l.lane_id = s.lane_id WHERE l.store_id = %s",
        (store.store_id,),
    ).fetchall()
    for case_id, reason in cases:
        lowered = reason.lower()
        if "review needed" not in lowered:
            failures.append(f"case {case_id} is not worded as 'review needed'")
        if any(word in lowered for word in BANNED_WORDS):
            failures.append(f"case {case_id} uses accusing words")
    logged = {
        row[0]
        for row in conn.execute(
            "SELECT object FROM audit_log WHERE action = 'ledger.case.opened'"
        ).fetchall()
    }
    for case_id, _ in cases:
        if f"case_record:{case_id}" not in logged:
            failures.append(f"case {case_id} has no audit-log entry")

    if engine.use_carts:
        failures += _cart_invariants(conn, store.store_id, trace)
    if engine.use_alerts:
        failures += _alert_invariants(conn, store.store_id, trace)

    columns = {
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'person_track' AND table_schema = 'public'"
        ).fetchall()
    }
    if columns != TRACK_COLUMNS:
        failures.append(f"person_track holds more than anonymous data: {sorted(columns)}")
    return failures


def _alert_invariants(conn, store_id: str, trace) -> list[str]:
    """Rules of the shelf alerts that must hold whatever the camera and the staff did."""
    failures: list[str] = []
    rows = conn.execute(
        "SELECT state, resolution, note, escalated_why FROM shelf_alert WHERE store_id = %s",
        (store_id,),
    ).fetchall()
    live = [row for row in rows if row[0] in ("Open", "Escalated")]
    if live:
        failures.append(f"{len(live)} shelf alert(s) were left live at closing")
    for state, resolution, note, why in rows:
        text = f"{note or ''} {why or ''}".lower()
        if any(word in text for word in BANNED_WORDS):
            failures.append("a shelf alert uses accusing words")
        if state == "Fixed" and resolution != "moved_back":
            failures.append(f"a fixed alert says {resolution}")
    # a unit the ledger calls "moved back by staff" must really have been carried back
    returned = conn.execute(
        "SELECT count(*) FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
        "JOIN lane l ON l.lane_id = s.lane_id WHERE l.store_id = %s AND e.state = 'Returned' "
        "AND e.resolution_ref LIKE %s",
        (store_id, "moved back by staff%"),
    ).fetchone()[0]
    if returned > trace.units_moved:
        failures.append(f"{returned} units marked moved back but staff moved {trace.units_moved}")
    unaudited = conn.execute(
        "SELECT count(*) FROM shelf_alert a WHERE a.store_id = %s AND NOT EXISTS ("
        "SELECT 1 FROM audit_log g WHERE g.object = 'shelf_alert:' || a.alert_id::text "
        "AND g.action = 'shelf_alert.opened')",
        (store_id,),
    ).fetchone()[0]
    if unaudited:
        failures.append(f"{unaudited} shelf alert(s) have no audit-log entry")
    return failures


def _cart_invariants(conn, store_id: str, trace) -> list[str]:
    """Rules of the trolley bill that must hold whatever the camera and the cashier did."""
    failures: list[str] = []
    paid = conn.execute(
        "SELECT count(*) FROM trolley_cart WHERE store_id = %s AND bill_id IS NOT NULL",
        (store_id,),
    ).fetchone()[0]
    if paid != trace.carts_paid:
        failures.append(f"{paid} paid carts exist but the simulator paid {trace.carts_paid}")
    live = conn.execute(
        "SELECT count(*) FROM trolley_cart WHERE store_id = %s AND state <> 'Closed'",
        (store_id,),
    ).fetchone()[0]
    if live:
        failures.append(f"{live} cart(s) were left open")

    # the bill is exactly the cart: same products, same units, same total
    def units(table: str, key: str) -> str:
        return (
            "(SELECT coalesce(json_agg(json_build_array(sku_id, q) ORDER BY sku_id), '[]'::json)"
            f"::text FROM (SELECT sku_id, sum(quantity) q FROM {table} "
            f"WHERE {key} = {'c.cart_id' if key == 'cart_id' else 'c.bill_id'} "
            "AND sku_id IS NOT NULL GROUP BY sku_id) t)"
        )

    mismatched = conn.execute(
        "SELECT count(*) FROM trolley_cart c WHERE c.store_id = %s AND c.bill_id IS NOT NULL AND ("
        f"{units('cart_line', 'cart_id')} <> {units('pos_line', 'bill_id')} "
        "OR c.total <> (SELECT coalesce(sum(quantity * unit_price), 0) FROM cart_line "
        "WHERE cart_id = c.cart_id))",
        (store_id,),
    ).fetchone()[0]
    if mismatched:
        failures.append(f"{mismatched} paid cart(s) differ from their bill")
    unchecked = conn.execute(
        "SELECT count(*) FROM cart_line l JOIN trolley_cart c ON c.cart_id = l.cart_id "
        "WHERE c.store_id = %s AND c.bill_id IS NOT NULL AND l.confirmed_by IS NULL "
        "AND l.confidence_class <> 'High'",
        (store_id,),
    ).fetchone()[0]
    if unchecked:
        failures.append(f"{unchecked} billed line(s) the camera was unsure of nobody checked")
    unknown = conn.execute(
        "SELECT count(*) FROM cart_line l JOIN trolley_cart c ON c.cart_id = l.cart_id "
        "WHERE c.store_id = %s AND c.bill_id IS NOT NULL AND l.sku_id IS NULL",
        (store_id,),
    ).fetchone()[0]
    if unknown:
        failures.append(f"{unknown} billed line(s) have no product")
    unpriced = conn.execute(
        "SELECT count(*) FROM cart_line l JOIN trolley_cart c ON c.cart_id = l.cart_id "
        "WHERE c.store_id = %s AND c.bill_id IS NOT NULL AND l.unit_price IS NULL",
        (store_id,),
    ).fetchone()[0]
    if unpriced:
        failures.append(f"{unpriced} billed line(s) have no frozen price")
    return failures
