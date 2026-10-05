"""Plays visits in a fake store against the real ledger.

The engine knows the truth (what people really do). The ledger is only told what a camera and
a tracker would report, with the noise from `NoiseConfig`. Everything is driven by two seeded
random streams (one for the plans, one for the noise), so a run can be repeated exactly and the
same plans can be replayed under different noise.
"""

from __future__ import annotations

import heapq
import random
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from uuid import UUID

from shelfledger.identity import IdentityService, connect_with
from shelfledger.ledger import Candidate, LedgerService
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


@dataclass
class RunTrace:
    """Counts the engine keeps so the referee can check the ledger never loses a unit."""

    drops_seen: int = 0
    camera_events: int = 0
    bills_sent: int = 0
    bill_units: dict[str, int] = field(default_factory=dict)
    skipped_picks: int = 0
    log: list[str] = field(default_factory=list)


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
    ) -> None:
        self.store = store
        self.noise = noise
        self.rng = random.Random(f"{seed}:noise")
        self.close_at = close_at
        self.staff_round = staff_round
        self.clock = SimClock()
        identity = IdentityService(connect_with(app_url), clock=self.clock)
        self.ledger = LedgerService(connect_with(app_url), identity, clock=self.clock)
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
        self._tracks[visit.visit_id].append(new_track)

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
        else:
            key = (step.wrong_lane, step.sku)
            self._misplaced_real[key] += qty
            seen = self.rng.random() < self.noise.misplace_detect
            if seen:
                self._push(at + delay, _FOLLOW_UP, lambda: self._flag_misplaced(key, qty, track))
            self.trace.log.append(
                f"{at:8.1f} {visit.visit_id} leaves {qty} x {step.sku} on {step.wrong_lane} rack"
            )

    def _flag_misplaced(self, key: tuple[str, str], qty: int, track: UUID) -> None:
        wrong, sku = key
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
        for key in list(self._misplaced_known):
            found = self._misplaced_known[key]
            if found <= 0 or self.rng.random() >= self.noise.staff_find:
                continue
            self._return_misplaced(key, found)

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
