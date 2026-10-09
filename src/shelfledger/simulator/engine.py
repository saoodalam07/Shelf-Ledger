"""Plays visits in a fake store against the real ledger.

The engine knows the truth (what people really do). The ledger is only told what a camera and
a tracker would report, with the noise from `NoiseConfig`. Everything is driven by two seeded
random streams (one for the plans, one for the noise), so a run can be repeated exactly and the
same plans can be replayed under different noise.
"""

from __future__ import annotations

import heapq
import os
import random
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from uuid import UUID

from shelfledger.alerts import AlertState, ShelfAlertService
from shelfledger.carts import CartConflict, CartService, EmptyCart, NeedsCheck
from shelfledger.cases import CaseService, CaseState, Outcome
from shelfledger.identity import IdentityService, connect_with
from shelfledger.ledger import Candidate, InvalidEvent, LedgerService, LedgerSettings
from shelfledger.simulator.clock import SimClock
from shelfledger.simulator.model import (
    CATALOG,
    Browse,
    Exit,
    NoiseConfig,
    Pay,
    Pick,
    Product,
    PutBack,
    Visit,
    VisitOutcome,
)

# order of things that happen in the same second
_ARRIVE, _ACT, _OBSERVE, _FOLLOW_UP, _STAFF, _CLOSE = range(6)

NEAR_SECONDS = 3.0  # someone this close in time to a change is a candidate for it
CONFIDENCE = 0.95
STAFF_ROUND_SECONDS = 1800.0
DESK_SECONDS = 20.0  # how long after the exit the person has been stopped and checked


@dataclass
class RunTrace:
    """Counts the engine keeps so the referee can check the ledger never loses a unit."""

    drops_seen: int = 0
    camera_events: int = 0
    bills_sent: int = 0
    bill_units: dict[str, int] = field(default_factory=dict)
    skipped_picks: int = 0
    desk_stuck: int = (
        0  # cases the desk left in review because the camera could not tell people apart
    )
    desk_closed: dict[str, int] = field(default_factory=dict)  # outcome -> cases
    # trolley bills (only when the engine runs with carts)
    carts_paid: int = 0
    bills_exact: int = 0  # the bill matched what was really in the trolley
    cart_over: int = 0  # units billed that were not in the trolley
    cart_under: int = 0  # units in the trolley that the bill left out
    cashier_checks: int = 0  # flagged lines a cashier had to look at
    cashier_blind: int = 0  # flagged lines the cashier tapped without really looking
    carts_not_billed: int = 0  # carts that ended with nothing to bill
    # shelf alerts (only when the engine runs with alerts)
    alerts_opened: int = 0
    alerts_fixed: int = 0  # staff moved the item back
    alerts_escalated: int = 0  # went to the manager (not found, or not dealt with in time)
    alerts_closed: int = 0  # the manager closed it
    phantoms: int = 0  # camera reports of misplaced items that were never there
    handoffs: int = 0  # lost tracks the tracker tied back to the right person
    wrong_handoffs: int = 0  # lost tracks tied to the wrong person
    fix_seconds: list[float] = field(default_factory=list)  # first sighting to the item moved back
    alerts_left: int = 0  # still live after closing time
    units_moved: int = 0  # units staff really carried back to their own rack
    log: list[str] = field(default_factory=list)


def _identity_url() -> str:
    """The simulator signs people in through the identity role, like the real API does."""
    url = os.environ.get("IDENTITY_DATABASE_URL")
    if not url:
        raise RuntimeError(
            "IDENTITY_DATABASE_URL is not set. The identity service needs its own role."
        )
    return url


class Store:
    """A fake store with one rack lane per product, created through the app's own database role."""

    def __init__(self, app_url: str, catalog: tuple[Product, ...] = CATALOG) -> None:
        self.connect = connect_with(app_url)
        self.store_id = f"sim-{uuid.uuid4().hex[:10]}"
        self.catalog = catalog
        self.sku_id: dict[str, UUID] = {}
        self.lane_id: dict[str, UUID] = {}
        with self.connect() as conn:
            for product in catalog:
                barcode = f"89{uuid.uuid4().int % 10**11:011d}"
                sku = conn.execute(
                    "INSERT INTO sku (barcode, name, price) VALUES (%s, %s, %s) RETURNING sku_id",
                    (barcode, product.name, product.price),
                ).fetchone()[0]
                lane = conn.execute(
                    "INSERT INTO lane (store_id, rack_id, sku_id, opening_stock) "
                    "VALUES (%s, %s, %s, %s) RETURNING lane_id",
                    (self.store_id, f"R{len(self.lane_id) + 1}", sku, product.opening),
                ).fetchone()[0]
                self.sku_id[product.name] = sku
                self.lane_id[product.name] = lane

    @property
    def names(self) -> list[str]:
        return [p.name for p in self.catalog]

    @property
    def opening(self) -> dict[str, int]:
        return {p.name: p.opening for p in self.catalog}


class Engine:
    def __init__(
        self,
        store: Store,
        noise: NoiseConfig,
        seed: int,
        *,
        close_at: float,
        app_url: str,
        staff_round: float = STAFF_ROUND_SECONDS,
        desk: bool = False,
        pay_when_stopped: float = 0.7,
        carts: bool = False,
        rise_confirm: bool = True,
        alerts: bool = False,
    ) -> None:
        self.use_alerts = alerts
        self.desk = desk
        self.use_carts = carts
        self._trolley = 0
        self._admin = None
        self.pay_when_stopped = pay_when_stopped
        self.store = store
        self.noise = noise
        self.rng = random.Random(f"{seed}:noise")
        # handoffs get their own dice, so switching them on changes nothing else in the day
        self._handoff_rng = random.Random(f"{seed}:handoff")
        self.close_at = close_at
        self.staff_round = staff_round
        self.clock = SimClock()
        identity = IdentityService(connect_with(_identity_url()), clock=self.clock)
        self.ledger = LedgerService(
            connect_with(app_url),
            identity,
            clock=self.clock,
            settings=LedgerSettings(rise_confirm=rise_confirm),
        )
        self.paid_after_stop: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        if desk:
            self.cases = CaseService(connect_with(app_url), identity, clock=self.clock)
            self.reviewer = self._hire(identity, "reviewer")
        if carts:
            self.cartsvc = CartService(
                connect_with(app_url), identity, self.ledger, clock=self.clock
            )
            self.cashier = self._hire(identity, "cashier")
        if alerts:
            self.alertsvc = ShelfAlertService(
                connect_with(app_url), identity, self.ledger, clock=self.clock
            )
            self.floor = self._hire(identity, "floor_staff")
            self.boss = self._hire(identity, "manager")
            self._rack_name = {f"R{i + 1}": name for i, name in enumerate(store.names)}
            self._alert_born: dict[UUID, float] = {}
        self.trace = RunTrace()
        self.outcomes: dict[str, VisitOutcome] = {}
        self.groups: dict[str, list[str]] = defaultdict(list)
        self.paid: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self._tracks: dict[str, list[UUID]] = {}  # visit -> its tracks, oldest first
        self._present: dict[str, list[tuple[float, float, str]]] = defaultdict(list)
        self.real = dict(store.opening)  # units really on each rack
        self._cam_last = dict(store.opening)  # what the camera last reported
        self._cands: dict[str, dict[str, float]] = defaultdict(dict)  # waiting for a report
        self._shared: dict[str, float] = {}  # the score takers of one report share
        self._takers: dict[str, set[str]] = defaultdict(set)
        self._misplaced_real: dict[tuple[str, str], int] = defaultdict(int)  # (wrong lane, sku)
        self._misplaced_known: dict[tuple[str, str], int] = defaultdict(int)  # ledger knows
        self._heap: list[tuple[float, int, int, object]] = []
        self._seq = 0

    def _hire(self, identity: IdentityService, role: str):
        """A staff member for this store, created the same way an operator would."""
        sid = self.store.store_id
        password = f"sim-{uuid.uuid4().hex}"
        if self._admin is None:
            identity.bootstrap_admin(username=f"admin-{sid}", password=password, store_id=sid)
            self._admin = identity.login(f"admin-{sid}", password).actor
        identity.create_user(
            self._admin, username=f"{role}-{sid}", password=password, role=role, store_id=sid
        )
        return identity.login(f"{role}-{sid}", password).actor

    # ------------------------------------------------------------------ scheduling

    def _push(self, at: float, prio: int, action) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (at, prio, self._seq, action))

    def run(self, visits: list[Visit]) -> None:
        for name in self.store.names:  # the camera's opening count of every rack
            self._report(name, self.real[name], exact=True)
        for visit in visits:
            self.outcomes[visit.visit_id] = VisitOutcome(visit)
            self.groups[visit.key].append(visit.visit_id)
            self._push(visit.arrive, _ARRIVE, lambda v=visit: self._arrive(v))
            for step in visit.steps:
                at = visit.arrive + step.at
                self._push(at, _ACT, lambda v=visit, s=step, t=at: self._act(v, s, t))
            if self.noise.track_split and self.rng.random() < self.noise.track_split:
                span = visit.exit_at - visit.arrive
                at = visit.arrive + span * self.rng.uniform(0.2, 0.8)
                self._push(at, _ACT, lambda v=visit, t=at: self._split(v, t))
        tick = self.staff_round
        while tick < self.close_at:
            self._push(tick, _STAFF, lambda t=tick: self._staff(t))
            tick += self.staff_round
        self._push(self.close_at, _CLOSE, self._close)
        while self._heap:
            at, _, _, action = heapq.heappop(self._heap)
            self.clock.set(at)
            action()

    # --------------------------------------------------------------------- people

    def _arrive(self, visit: Visit) -> None:
        self._tracks[visit.visit_id] = [self.ledger.open_track(self.store.store_id, self.clock.now)]

    def _split(self, visit: Visit, at: float) -> None:
        """The tracker loses this person and starts a fresh anonymous track."""
        new_track = self.ledger.open_track(self.store.store_id, self.clock.now)
        old_track = self._tracks[visit.visit_id][-1]
        self._tracks[visit.visit_id].append(new_track)
        if not self.noise.handoff or self._handoff_rng.random() >= self.noise.handoff:
            return  # the tracker did not recognise the person: the old track is simply lost
        if self.noise.handoff_wrong and self._handoff_rng.random() < self.noise.handoff_wrong:
            # it recognised the wrong person: the lost track is tied to someone else's track
            others = sorted(
                vid
                for vid, tracks in self._tracks.items()
                if vid != visit.visit_id
                and self.outcomes[vid].visit.key != visit.key
                and not self.outcomes[vid].exited
            )
            if not others:
                return
            target = self._tracks[self._handoff_rng.choice(others)][-1]
            try:
                self.ledger.hand_off(old_track, target, self.clock.now)
                self.trace.wrong_handoffs += 1
            except InvalidEvent:
                pass  # the database refused the nonsense link
            return
        self.ledger.hand_off(old_track, new_track, self.clock.now)
        self.trace.handoffs += 1

    def _act(self, visit: Visit, step, at: float) -> None:
        out = self.outcomes[visit.visit_id]
        if isinstance(step, Pick):
            self._pick(visit, out, step, at)
        elif isinstance(step, PutBack):
            self._put_back(visit, out, step, at)
        elif isinstance(step, Browse):
            self._present[step.sku].append((at, at + step.duration, visit.visit_id))
        elif isinstance(step, Pay):
            self._pay(visit, out, step, at)
        elif isinstance(step, Exit):
            self._exit(visit, out, at)

    def _pick(self, visit: Visit, out: VisitOutcome, step: Pick, at: float) -> None:
        qty = min(step.qty, self.real[step.sku])
        if qty < step.qty:
            self.trace.skipped_picks += step.qty - qty  # the rack was empty: nothing to take
        if qty <= 0:
            return
        self.real[step.sku] -= qty
        out.held[step.sku] = out.held.get(step.sku, 0) + qty
        self._present[step.sku].append((at - NEAR_SECONDS, at + NEAR_SECONDS, visit.visit_id))
        self._changed(step.sku, at, takers=[visit.visit_id])
        self.trace.log.append(f"{at:8.1f} {visit.visit_id} picks {qty} x {step.sku}")

    def _put_back(self, visit: Visit, out: VisitOutcome, step: PutBack, at: float) -> None:
        qty = min(step.qty, out.held.get(step.sku, 0))
        if qty <= 0:
            return
        out.held[step.sku] -= qty
        track = self._tracks[visit.visit_id][-1]
        self._present[step.sku].append((at - NEAR_SECONDS, at + NEAR_SECONDS, visit.visit_id))
        delay = self.noise.camera_delay_s + 1.0
        if step.wrong_lane is None:
            self.real[step.sku] += qty
            self._changed(step.sku, at, takers=[])
            if self.rng.random() < self.noise.putback_detect:
                self._push(
                    at + delay,
                    _FOLLOW_UP,
                    lambda: self.ledger.record_return(
                        self.store.lane_id[step.sku], qty, track_id=track
                    ),
                )
            self.trace.log.append(f"{at:8.1f} {visit.visit_id} puts back {qty} x {step.sku}")
            if self.use_alerts and self.rng.random() < self.noise.phantom_sighting:
                self._push(at + delay, _FOLLOW_UP, lambda: self._phantom(step.sku))
        else:
            key = (step.wrong_lane, step.sku)
            self._misplaced_real[key] += qty
            seen = self.rng.random() < self.noise.misplace_detect
            if seen:
                self._push(at + delay, _FOLLOW_UP, lambda: self._flag_misplaced(key, qty, track))
            self.trace.log.append(
                f"{at:8.1f} {visit.visit_id} leaves {qty} x {step.sku} on {step.wrong_lane} rack"
            )

    def _phantom(self, sku: str) -> None:
        """The camera claims a unit of `sku` lies on another rack. Nothing is there."""
        wrong = self.rng.choice([n for n in self.store.names if n != sku])
        if self._misplaced_real[(wrong, sku)] > 0:
            return  # a real unit is there: the report would simply be true
        self.alertsvc.report_sighting(self.store.lane_id[wrong], self.store.sku_id[sku], 1)
        self.trace.phantoms += 1
        self.trace.log.append(f"{self._now():8.1f} camera wrongly sees {sku} on {wrong} rack")

    def _flag_misplaced(self, key: tuple[str, str], qty: int, track: UUID) -> None:
        wrong, sku = key
        if self.use_alerts:
            seen = self._misplaced_real[key]  # what is on that rack right now
            if seen <= 0:
                return
            result = self.alertsvc.report_sighting(
                self.store.lane_id[wrong], self.store.sku_id[sku], seen, track_id=track
            )
            if result.is_new:
                self.trace.alerts_opened += 1
                self._alert_born[result.alert_id] = self._now()
            return
        moved = self.ledger.record_misplaced(
            self.store.store_id,
            self.store.sku_id[sku],
            self.store.lane_id[wrong],
            qty,
            track_id=track,
        )
        self._misplaced_known[key] += len(moved)

    def _bill_tracks(self, visits: list[str]) -> list[UUID]:
        """The tracks the counter camera ties to this bill: each person's newest track, and with
        probability `bill_link` their older ones too."""
        tracks: list[UUID] = []
        for vid in visits:
            mine = self._tracks[vid]
            tracks.append(mine[-1])
            tracks.extend(t for t in mine[:-1] if self.rng.random() < self.noise.bill_link)
        return tracks

    def _pay(self, visit: Visit, out: VisitOutcome, step: Pay, at: float) -> None:
        members = self.groups[visit.key] if step.for_group else [visit.visit_id]
        in_hand: dict[str, int] = defaultdict(int)
        for vid in members:
            for sku, qty in self.outcomes[vid].held.items():
                in_hand[sku] += qty
        lines: dict[str, int] = {}
        for sku, qty in step.lines:
            room = in_hand[sku] - self.paid[visit.key][sku] - lines.get(sku, 0)
            if min(qty, room) > 0:
                lines[sku] = lines.get(sku, 0) + min(qty, room)
        if not lines:
            return
        if self.use_carts:
            held_unpaid = {s: in_hand[s] - self.paid[visit.key][s] for s in in_hand}
            self._pay_with_cart(visit, members, lines, held_unpaid, at)
            return
        self.ledger.record_pos_bill(
            store_id=self.store.store_id,
            counter_id="c1",
            billed_at=self.clock.now,
            lines=[(self.store.sku_id[sku], qty) for sku, qty in lines.items()],
            track_ids=self._bill_tracks(members),
        )
        self.trace.bills_sent += 1
        for sku, qty in lines.items():
            self.paid[visit.key][sku] += qty
            self.trace.bill_units[sku] = self.trace.bill_units.get(sku, 0) + qty
        self.trace.log.append(f"{at:8.1f} {visit.visit_id} pays {lines}")

    # -------------------------------------------------------- trolley cart at the counter

    def _pay_with_cart(
        self,
        visit: Visit,
        members: list[str],
        lines: dict[str, int],
        held_unpaid: dict[str, int],
        at: float,
    ):
        """The bill comes from the cart, not from the script. The trolley camera reports what it
        sees (with mistakes), the cashier deals with flagged lines, and what is billed is
        whatever the cart ended up holding. `lines` is what is visible in the trolley;
        `held_unpaid` is everything the people really hold and have not paid for (a hidden unit
        counts here but not in `lines`), which is what a customer can fairly be billed for."""
        svc, me = self.cartsvc, self.cashier
        self._trolley += 1
        cart_id = svc.open_cart(me, self.store.store_id, self._trolley)
        for track in self._bill_tracks(members):
            try:
                svc.link_track(cart_id, track)
            except CartConflict:
                pass
        self._trolley_camera(cart_id, lines)
        self._cashier_checks(cart_id, lines)
        try:
            bill = svc.generate_bill(me, cart_id)
        except (EmptyCart, NeedsCheck):
            svc.close_cart(me, cart_id, reason="nothing could be billed")
            self.trace.carts_not_billed += 1
            self.trace.log.append(f"{at:8.1f} {visit.visit_id} cart not billed, truth {lines}")
            return
        billed = {line.product: line.quantity for line in bill.lines}
        svc.record_payment(me, cart_id, "c1")
        svc.close_cart(me, cart_id)
        self.trace.bills_sent += 1
        self.trace.carts_paid += 1
        self.trace.bills_exact += billed == lines
        over = {
            s: n - held_unpaid.get(s, 0) for s, n in billed.items() if n > held_unpaid.get(s, 0)
        }
        self.trace.cart_over += sum(over.values())
        if over:
            self.trace.log.append(f"{at:8.1f} {visit.visit_id} OVERBILLED {over}")
        self.trace.cart_under += sum(max(n - billed.get(s, 0), 0) for s, n in lines.items())
        for sku, qty in billed.items():
            self.paid[visit.key][sku] += qty
            self.trace.bill_units[sku] = self.trace.bill_units.get(sku, 0) + qty
        self.trace.log.append(f"{at:8.1f} {visit.visit_id} pays {billed} (truth {lines})")

    def _trolley_camera(self, cart_id, lines: dict[str, int]) -> None:
        """What the trolley camera tells the cart about what is in the trolley."""
        n, names = self.noise, self.store.names
        for sku, qty in lines.items():
            seen = sum(1 for _ in range(qty) if self.rng.random() >= n.cart_miss)
            if seen and n.cart_count_error and self.rng.random() < n.cart_count_error:
                seen += 1
            if not seen:
                continue
            roll = self.rng.random()
            if roll < n.cart_unknown:
                self.cartsvc.camera_add(cart_id, None, seen, 0.9)
            elif roll < n.cart_unknown + n.cart_confuse:
                other = self.rng.choice([x for x in names if x != sku])
                sure = self.rng.choice((0.45, 0.7, 0.9, 0.95))
                self.cartsvc.camera_add(cart_id, self.store.sku_id[other], seen, sure)
            elif roll < n.cart_unknown + n.cart_confuse + n.cart_unsure:
                self.cartsvc.camera_add(
                    cart_id, self.store.sku_id[sku], seen, self.rng.uniform(0.35, 0.84)
                )
            else:
                self.cartsvc.camera_add(
                    cart_id, self.store.sku_id[sku], seen, self.rng.uniform(0.86, 0.99)
                )

    def _barcode(self, sku: str) -> str:
        with self.store.connect() as conn:
            return conn.execute(
                "SELECT barcode FROM sku WHERE sku_id = %s", (self.store.sku_id[sku],)
            ).fetchone()[0]

    def _cashier_checks(self, cart_id, truth: dict[str, int]) -> None:
        """A flagged line makes the cashier look at the trolley. A careful cashier then makes
        the cart match what is really there, and scans anything the cart still lacks. A
        careless one just taps through the flagged lines."""
        svc, me = self.cartsvc, self.cashier
        view = svc.get_cart(me, cart_id)
        flagged = [line for line in view.lines if line.check]
        if not flagged:
            return
        self.trace.cashier_checks += len(flagged)
        careful_all = True
        for line in flagged:
            careful = self.rng.random() < self.noise.cashier_accuracy
            careful_all = careful_all and careful
            if not careful:
                self.trace.cashier_blind += 1
                if line.product is None:
                    guess = self.rng.choice(self.store.names)
                    svc.fix_line(me, line.line_id, self._barcode(guess), line.quantity)
                else:
                    svc.confirm_line(me, line.line_id)
                continue
            if line.product is None:
                svc.remove_line(me, line.line_id, "an item the camera could not name")
                continue
            others = sum(
                x.quantity
                for x in view.lines
                if x.product == line.product and x.line_id != line.line_id
            )
            want = truth.get(line.product, 0) - others
            if want <= 0:
                svc.remove_line(me, line.line_id, "not in the trolley")
            elif want == line.quantity:
                svc.confirm_line(me, line.line_id)
            else:
                svc.set_quantity(me, line.line_id, want, "counted the trolley")
        if not careful_all:
            return
        have: dict[str, int] = defaultdict(int)
        for line in svc.get_cart(me, cart_id).lines:
            if line.product:
                have[line.product] += line.quantity
        for sku, qty in truth.items():  # looking at the trolley, the cashier scans what is missing
            if qty > have.get(sku, 0):
                svc.scan_item(me, cart_id, self._barcode(sku), qty - have.get(sku, 0))

    def _exit(self, visit: Visit, out: VisitOutcome, at: float) -> None:
        out.exited = True
        out.held_at_exit = {sku: n for sku, n in out.held.items() if n > 0}
        result = self.ledger.record_line_crossing(
            self._tracks[visit.visit_id][-1], "exit", "outbound", self.clock.now
        )
        if result.escalation:
            out.review_items = result.escalation.items
            out.review_entry_ids = result.escalation.entry_ids
            out.review_units = sum(n for _, n in result.escalation.items)
        self.trace.log.append(f"{at:8.1f} {visit.visit_id} leaves, review={out.review_units}")
        if self.desk and result.escalation:
            case_id = result.escalation.case_id
            self._push(at + DESK_SECONDS, _FOLLOW_UP, lambda: self._desk(visit, case_id))

    # ------------------------------------------------------------------ security desk

    def _group_unpaid(self, key: str) -> dict[str, int]:
        held: dict[str, int] = defaultdict(int)
        for vid in self.groups[key]:
            for sku, qty in self.outcomes[vid].held_at_exit.items():
                held[sku] += qty
        gone = {
            sku: held[sku] - self.paid[key][sku] - self.paid_after_stop[key][sku] for sku in held
        }
        return {sku: n for sku, n in gone.items() if n > 0}

    def _desk(self, visit: Visit, case_id) -> None:
        """The person is stopped at the exit and checked. What happens depends on the truth:
        they pay for what they carry, or nothing is found, or they cannot produce it."""
        detail = self.cases.get_case(self.reviewer, case_id)
        if detail.summary.state is not CaseState.OPEN:
            # a bill paid for every unit of the case before anyone got to the exit: it closed itself
            self._tally(
                "closed_before_check",
                f"{self._now():8.1f} {visit.visit_id} case was already {detail.summary.state}",
            )
            return
        self.cases.start_review(self.reviewer, case_id)
        if detail.tied_candidates > 1:
            # the camera could not tell people apart: a person must look at the video first
            self.trace.desk_stuck += 1
            return
        unpaid = self._group_unpaid(visit.key)
        stopped = f"{self._now():8.1f} {visit.visit_id}"
        if not unpaid:
            self.cases.resolve(
                self.reviewer, case_id, Outcome.FALSE_ALARM, "checked at the exit, nothing found"
            )
            self._tally("false_alarm", f"{stopped} stopped: nothing found")
        elif self.rng.random() < self.pay_when_stopped:
            members = self.groups[visit.key]
            self.ledger.record_pos_bill(
                store_id=self.store.store_id,
                counter_id="c1",
                billed_at=self.clock.now,
                lines=[(self.store.sku_id[s], n) for s, n in unpaid.items()],
                track_ids=self._bill_tracks(members),
            )
            self.trace.bills_sent += 1
            for sku, qty in unpaid.items():
                self.paid_after_stop[visit.key][sku] += qty
                self.trace.bill_units[sku] = self.trace.bill_units.get(sku, 0) + qty
            if self._case_is_open(case_id):  # the bill did not close it by itself
                self.cases.resolve(
                    self.reviewer, case_id, Outcome.LOSS_CONFIRMED, "bill did not match this case"
                )
                self._tally("loss_confirmed", f"{stopped} paid but case stayed open")
            else:
                self._tally("paid_after_check", f"{stopped} stopped and paid {unpaid}")
        else:
            self.cases.resolve(
                self.reviewer, case_id, Outcome.LOSS_CONFIRMED, "stopped at the exit, not produced"
            )
            self._tally("loss_confirmed", f"{stopped} stopped: units not produced {unpaid}")

    def _case_is_open(self, case_id) -> bool:
        state = self.cases.get_case(self.reviewer, case_id).summary.state
        return state in (CaseState.OPEN, CaseState.IN_REVIEW)

    def _tally(self, outcome: str, line: str) -> None:
        self.trace.desk_closed[outcome] = self.trace.desk_closed.get(outcome, 0) + 1
        self.trace.log.append(line)

    # --------------------------------------------------------------------- sensors

    def _candidates_near(self, sku: str, at: float) -> list[str]:
        seen: list[str] = []
        for start, end, vid in self._present[sku]:
            if start <= at <= end and vid not in seen:
                seen.append(vid)
        return seen

    def _score(self, taker: bool) -> float:
        sep = self.noise.tracker_separation
        mu = 0.5 + 0.45 * sep if taker else 0.5 - 0.45 * sep
        sigma = 0.02 + 0.13 * (1.0 - sep)
        return min(0.99, max(0.01, self.rng.gauss(mu, sigma)))

    def _changed(self, sku: str, at: float, *, takers: list[str]) -> None:
        """The rack changed for real. The tracker notes who was near; the camera may or may not
        notice, and its report arrives after a short delay."""
        if takers:
            # People who take within one camera report look equally likely: that is a true tie.
            shared = self._shared.setdefault(sku, self._score(True))
            for vid in takers:
                if self.rng.random() >= self.noise.tracker_dropout:
                    self._takers[sku].add(vid)
                    self._cands[sku][vid] = shared
        for vid in self._candidates_near(sku, at):
            if vid not in self._takers[sku]:
                score = self._score(False)
                self._cands[sku][vid] = max(score, self._cands[sku].get(vid, 0.0))
        if self.rng.random() >= self.noise.camera_miss:
            self._push(
                at + self.noise.camera_delay_s,
                _OBSERVE,
                lambda: self._report(sku, self.real[sku]),
            )

    def _report(self, sku: str, count: int, *, exact: bool = False) -> None:
        """The camera reports the rack's count. A change it missed shows up in the next report.
        `exact` is a staff recount (or the opening count): it has no count error."""
        shown = count
        if not exact and self.noise.count_error and self.rng.random() < self.noise.count_error:
            shown = max(0, count + self.rng.choice((-1, 1)))
        before = self._cam_last[sku]
        first = self.trace.camera_events < len(self.store.names)  # the opening counts
        if shown == before and not first:
            return
        waiting = self._cands.pop(sku, {})
        self._shared.pop(sku, None)
        self._takers.pop(sku, None)
        candidates = [Candidate(self._tracks[vid][-1], s) for vid, s in waiting.items()]
        result = self.ledger.ingest_shelf_event(
            self.store.lane_id[sku],
            ts=self.clock.now,
            count_before=before,
            count_after=shown,
            confidence=CONFIDENCE,
            source="simulator",
            candidates=self._dedupe(candidates),
        )
        self._cam_last[sku] = shown
        self.trace.camera_events += 1
        self.trace.drops_seen += result.drop

    @staticmethod
    def _dedupe(candidates: list[Candidate]) -> list[Candidate]:
        best: dict[UUID, Candidate] = {}
        for c in candidates:
            if c.track_id not in best or c.score > best[c.track_id].score:
                best[c.track_id] = c
        return list(best.values())

    # ----------------------------------------------------------------------- staff

    def _staff(self, at: float) -> None:
        """A staff round: units the ledger flagged as misplaced go back to their own rack."""
        if self.use_alerts:
            self._staff_alerts(careful=False)
            return
        for key in list(self._misplaced_known):
            found = self._misplaced_known[key]
            if found <= 0 or self.rng.random() >= self.noise.staff_find:
                continue
            self._return_misplaced(key, found)

    def _staff_alerts(self, *, careful: bool) -> None:
        """Floor staff work through the open alerts. `careful` (closing time) means they find
        everything that is really there."""
        svc, sid = self.alertsvc, self.store.store_id
        self.trace.alerts_escalated += svc.escalate_stale(sid)
        for alert in svc.list_alerts(self.floor, sid):
            key = (self._rack_name[alert.found_rack], alert.product)
            real = self._misplaced_real.get(key, 0)
            if real <= 0:  # nothing there (a wrong report, or already moved)
                if alert.state is AlertState.OPEN:
                    svc.cannot_find(self.floor, alert.alert_id, "looked, nothing on that rack")
                    self.trace.alerts_escalated += 1
                else:
                    svc.close_alert(self.boss, alert.alert_id, "checked, nothing there")
                    self.trace.alerts_closed += 1
                continue
            if not careful and self.rng.random() >= self.noise.staff_find:
                continue  # busy: it waits for the next round
            moved = min(real, alert.quantity)
            self.trace.units_moved += moved
            self._misplaced_real[key] -= moved
            self.real[key[1]] += moved
            self._changed(key[1], self._now(), takers=[])
            done = svc.mark_moved_back(self.floor, alert.alert_id, moved)
            if done.state is AlertState.FIXED:
                self.trace.alerts_fixed += 1
                born = self._alert_born.get(alert.alert_id, self._now())
                self.trace.fix_seconds.append(self._now() - born)

    def _return_misplaced(self, key: tuple[str, str], qty: int) -> None:
        sku = key[1]
        self._misplaced_known[key] -= qty
        self._misplaced_real[key] -= qty
        self.real[sku] += qty
        self.ledger.record_return(self.store.lane_id[sku], qty)
        self._changed(sku, self._now(), takers=[])

    def _now(self) -> float:
        return (self.clock.now - self.clock.at(0)).total_seconds()

    def _close(self) -> None:
        """Closing time: staff clear every misplaced unit, then every rack is recounted."""
        if self.use_alerts:
            for _ in range(3):  # open alerts, then the ones that went to the manager
                self._staff_alerts(careful=True)
            self.trace.alerts_left = len(self.alertsvc.list_alerts(self.floor, self.store.store_id))
        for key, qty in list(self._misplaced_real.items()):
            if qty <= 0:
                continue
            sku = key[1]
            known = max(self._misplaced_known.get(key, 0), 0)
            if known:
                self._return_misplaced(key, known)
            left = self._misplaced_real[key]
            if left > 0:  # the ledger never knew about these: they just reappear on the rack
                self._misplaced_real[key] = 0
                self.real[sku] += left
        recount = self.close_at + 600.0
        for name in self.store.names:
            self._push(recount, _OBSERVE, lambda n=name: self._report(n, self.real[n], exact=True))

    def audit(self):
        """The nightly audit runs after the shopping limit has passed, so stale units are swept."""
        later = self.close_at + 600.0 + (self.ledger._s.max_pending_minutes + 1) * 60.0
        self.clock.set(later)
        return self.ledger.run_daily_audit(self.store.store_id)
