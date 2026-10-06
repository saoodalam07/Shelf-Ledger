"""Runs whole simulated days and gathers the scorecards."""

from __future__ import annotations

from dataclasses import dataclass, field

from shelfledger.simulator.engine import Engine, Store
from shelfledger.simulator.model import NoiseConfig
from shelfledger.simulator.referee import Scorecard, score
from shelfledger.simulator.scenarios import plan_day

DAY_SECONDS = 4 * 3600.0


@dataclass
class DayResult:
    seed: int
    card: Scorecard
    log: list[str] = field(default_factory=list)


def run_day(
    app_url: str,
    seed: int,
    noise: NoiseConfig,
    *,
    visits: int = 60,
    only: str | None = None,
    desk: bool = False,
    carts: bool = False,
    rise_confirm: bool = True,
    alerts: bool = False,
) -> DayResult:
    """One simulated day in a brand-new fake store."""
    store = Store(app_url)
    plan = plan_day(seed, store.names, visits, only=only, day_seconds=DAY_SECONDS)
    close = max([DAY_SECONDS] + [v.exit_at + 60.0 for v in plan])
    engine = Engine(
        store,
        noise,
        seed,
        close_at=close,
        app_url=app_url,
        desk=desk,
        carts=carts,
        rise_confirm=rise_confirm,
        alerts=alerts,
    )
    engine.run(plan)
    report = engine.audit()
    return DayResult(seed, score(engine, report), engine.trace.log)


@dataclass
class Summary:
    days: int
    cards: list[Scorecard]

    def total(self, name: str) -> int:
        return sum(getattr(card, name) for card in self.cards)

    @property
    def recall(self) -> float:
        unpaid = self.total("unpaid_groups")
        hit = self.total("flagged_correctly") + self.total("tied_covered")
        return hit / unpaid if unpaid else 1.0

    @property
    def alert_fix_minutes(self) -> float:
        """Average minutes from the first sighting to the item being moved back."""
        fixed = self.total("alerts_fixed")
        return self.total("alert_fix_seconds") / fixed / 60.0 if fixed else 0.0

    @property
    def precision(self) -> float:
        raised = self.total("flagged_correctly") + self.total("false_alarms")
        return self.total("flagged_correctly") / raised if raised else 1.0

    @property
    def false_alarm_rate(self) -> float:
        honest = self.total("false_alarms") + self.total("quiet_honest")
        return self.total("false_alarms") / honest if honest else 0.0

    @property
    def unit_coverage(self) -> float:
        unpaid = self.total("unpaid_units")
        covered = sum(row["covered"] for c in self.cards for row in c.per_sku.values())
        return covered / unpaid if unpaid else 1.0

    @property
    def invariant_failures(self) -> list[str]:
        return [f for card in self.cards for f in card.invariant_failures]

    @property
    def audit_flagged_days(self) -> int:
        return sum(
            1
            for c in self.cards
            if c.audit_status.get("mismatch") or c.audit_status.get("incomplete")
        )


def run_campaign(
    app_url: str,
    seeds: range | list[int],
    noise: NoiseConfig,
    *,
    visits: int = 60,
    only: str | None = None,
    desk: bool = False,
    carts: bool = False,
    rise_confirm: bool = True,
    alerts: bool = False,
) -> Summary:
    cards = [
        run_day(
            app_url,
            seed,
            noise,
            visits=visits,
            only=only,
            desk=desk,
            carts=carts,
            rise_confirm=rise_confirm,
            alerts=alerts,
        ).card
        for seed in seeds
    ]
    return Summary(len(cards), cards)
