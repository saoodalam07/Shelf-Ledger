"""The library of shopping stories. Each builds the scripts of one or more people."""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass

from shelfledger.simulator.model import Browse, Exit, Pay, Pick, PutBack, Step, Visit


class Planner:
    """Hands out visit IDs and keeps random choices in one seeded place."""

    def __init__(self, rng: random.Random, products: list[str]) -> None:
        self.rng = rng
        self.products = products
        self._n = 0

    def visit(
        self, label: str, arrive: float, steps: list[Step], group: str | None = None
    ) -> Visit:
        self._n += 1
        return Visit(
            f"v{self._n:04d}", arrive, tuple(sorted(steps, key=lambda s: s.at)), label, group
        )

    def group_id(self) -> str:
        self._n += 1
        return f"g{self._n:04d}"

    def some(self, low: int, high: int) -> list[str]:
        return self.rng.sample(self.products, self.rng.randint(low, min(high, len(self.products))))

    def gap(self, low: float = 6.0, high: float = 40.0) -> float:
        return self.rng.uniform(low, high)


Scenario = Callable[[Planner, float], list[Visit]]


@dataclass(frozen=True)
class Spec:
    name: str
    build: Scenario
    weight: int  # how common it is in a normal day
    summary: str


def _shop(p: Planner, skus: list[str], start: float = 10.0):
    """Walk to each product and pick 1-3 units. Returns (steps, held, time of the last pick)."""
    steps: list[Step] = []
    held: dict[str, int] = {}
    t = start
    for sku in skus:
        qty = p.rng.randint(1, 3)
        steps.append(Pick(t, sku, qty))
        held[sku] = qty
        t += p.gap()
    return steps, held, t


def honest_basket(p: Planner, t0: float) -> list[Visit]:
    steps, held, t = _shop(p, p.some(1, 4))
    steps += [Pay(t + p.gap(20, 90), tuple(held.items())), Exit(t + p.gap(100, 140))]
    return [p.visit("honest_basket", t0, steps)]


def honest_after_browsing(p: Planner, t0: float) -> list[Visit]:
    skus = p.some(2, 4)
    steps: list[Step] = [Browse(5.0, skus[-1], 25.0)]
    shop, held, t = _shop(p, skus[:-1], start=40.0)
    steps += shop + [Pay(t + 30, tuple(held.items())), Exit(t + 60)]
    return [p.visit("honest_after_browsing", t0, steps)]


def window_shopper(p: Planner, t0: float) -> list[Visit]:
    sku = p.rng.choice(p.products)
    qty = p.rng.randint(1, 2)
    steps: list[Step] = [Pick(10.0, sku, qty), PutBack(10.0 + p.gap(15, 60), sku, qty)]
    steps.append(Exit(130.0))
    return [p.visit("window_shopper", t0, steps)]


def changed_mind_partial(p: Planner, t0: float) -> list[Visit]:
    sku = p.rng.choice(p.products)
    steps: list[Step] = [
        Pick(10.0, sku, 3),
        PutBack(10.0 + p.gap(15, 40), sku, 1),
        Pay(120.0, ((sku, 2),)),
        Exit(150.0),
    ]
    return [p.visit("changed_mind_partial", t0, steps)]


def walkout(p: Planner, t0: float) -> list[Visit]:
    steps, _, t = _shop(p, p.some(1, 3))
    steps.append(Exit(t + p.gap(10, 40)))
    return [p.visit("walkout", t0, steps)]


def partial_hide(p: Planner, t0: float) -> list[Visit]:
    skus = p.some(2, 3)
    steps: list[Step] = []
    t = 10.0
    pay: list[tuple[str, int]] = []
    for index, sku in enumerate(skus):
        qty = p.rng.randint(2, 3)
        steps.append(Pick(t, sku, qty))
        pay.append((sku, qty - 1 if index == 0 else qty))  # one unit of the first is not billed
        t += p.gap()
    steps += [Pay(t + 30, tuple(pay)), Exit(t + 70)]
    return [p.visit("partial_hide", t0, steps)]


def misplacer(p: Planner, t0: float) -> list[Visit]:
    sku, wrong = p.rng.sample(p.products, 2)
    steps: list[Step] = [
        Pick(10.0, sku),
        PutBack(10.0 + p.gap(20, 80), sku, wrong_lane=wrong),
        Exit(160.0),
    ]
    return [p.visit("misplacer", t0, steps)]


def bystander_pair(p: Planner, t0: float) -> list[Visit]:
    """An honest person and a walk-out at the same rack. Who reaches in first is random: when
    the taker is first, the honest person's later bill must not clear the taker's unit."""
    sku = p.rng.choice(p.products)
    taker_first = p.rng.random() < 0.5
    taker_at, honest_at = (12.0, 24.0) if taker_first else (24.0, 12.0)
    honest = p.visit(
        "bystander_honest",
        t0,
        [Browse(5.0, sku, 50.0), Pick(honest_at, sku), Pay(40.0, ((sku, 1),)), Exit(60.0)],
    )
    taker = p.visit(
        "bystander_taker", t0, [Browse(5.0, sku, 50.0), Pick(taker_at, sku), Exit(80.0)]
    )
    return [honest, taker]


def crowd_rush(p: Planner, t0: float) -> list[Visit]:
    """3-5 people crowd one rack. Most pay, one or two walk out."""
    sku = p.rng.choice(p.products)
    people = p.rng.randint(3, 5)
    walkers = set(p.rng.sample(range(people), p.rng.randint(1, 2)))
    visits = []
    for i in range(people):
        pick_at = 10.0 + i * p.gap(3.5, 9.0)
        steps: list[Step] = [Browse(5.0, sku, 60.0), Pick(pick_at, sku)]
        if i in walkers:
            steps.append(Exit(pick_at + p.gap(20, 50)))
        else:
            steps += [Pay(pick_at + 40 + i * 6, ((sku, 1),)), Exit(pick_at + 75 + i * 6)]
        visits.append(p.visit("crowd_rush", t0 + i * 1.5, steps))
    return visits


def simultaneous_pick(p: Planner, t0: float) -> list[Visit]:
    """Two people take from the same rack in the same second: the camera cannot tell them apart."""
    sku = p.rng.choice(p.products)
    honest = p.visit(
        "simultaneous_honest", t0, [Pick(15.0, sku), Pay(80.0, ((sku, 1),)), Exit(110.0)]
    )
    taker = p.visit("simultaneous_taker", t0, [Pick(15.0, sku), Exit(60.0)])
    return [honest, taker]


def family_cart(p: Planner, t0: float) -> list[Visit]:
    """Three people, one trolley, one bill."""
    group = p.group_id()
    members = p.rng.randint(2, 3)
    all_lines: dict[str, int] = {}
    visits = []
    for i in range(members):
        sku = p.products[(p.rng.randint(0, len(p.products) - 1) + i) % len(p.products)]
        qty = p.rng.randint(1, 2)
        all_lines[sku] = all_lines.get(sku, 0) + qty
        visits.append((i, sku, qty))
    out = []
    for i, sku, qty in visits:
        steps: list[Step] = [Pick(10.0 + i * 12.0, sku, qty)]
        if i == 0:
            steps.append(Pay(150.0, tuple(all_lines.items()), for_group=True))
        steps.append(Exit(190.0 + i * 3))
        out.append(p.visit("family_cart", t0 + i, steps, group=group))
    return out


def family_one_hides(p: Planner, t0: float) -> list[Visit]:
    """Like family_cart, but one unit never reaches the bill."""
    group = p.group_id()
    skus = p.some(2, 3)
    lines = {s: 2 for s in skus}
    lines[skus[0]] = 1
    out = []
    for i, sku in enumerate(skus):
        steps: list[Step] = [Pick(10.0 + i * 12.0, sku, 2)]
        if i == 0:
            steps.append(Pay(150.0, tuple(lines.items()), for_group=True))
        steps.append(Exit(190.0 + i * 3))
        out.append(p.visit("family_one_hides", t0 + i, steps, group=group))
    return out


SCENARIOS: dict[str, Spec] = {
    spec.name: spec
    for spec in (
        Spec("honest_basket", honest_basket, 40, "picks, pays everything, leaves"),
        Spec(
            "honest_after_browsing",
            honest_after_browsing,
            10,
            "stands at a rack, then shops and pays",
        ),
        Spec("window_shopper", window_shopper, 10, "picks, puts it back on its own rack, leaves"),
        Spec("changed_mind_partial", changed_mind_partial, 6, "picks 3, puts 1 back, pays 2"),
        Spec("walkout", walkout, 5, "picks and leaves without paying"),
        Spec("partial_hide", partial_hide, 5, "pays for all but one unit"),
        Spec("misplacer", misplacer, 6, "leaves a unit on the wrong rack, staff return it"),
        Spec("bystander_pair", bystander_pair, 5, "an honest customer and a walk-out at one rack"),
        Spec("crowd_rush", crowd_rush, 4, "3-5 people at one rack; some pay, some walk out"),
        Spec("simultaneous_pick", simultaneous_pick, 3, "two people take at the same second"),
        Spec("family_cart", family_cart, 6, "a group shares one trolley and one bill"),
        Spec("family_one_hides", family_one_hides, 3, "a group bill that misses one unit"),
    )
}


def plan_day(
    seed: int,
    products: list[str],
    visits: int,
    *,
    only: str | None = None,
    day_seconds: float = 4 * 3600.0,
) -> list[Visit]:
    """A reproducible day of shoppers. `only` plays a single scenario `visits` times."""
    rng = random.Random(f"{seed}:plan")
    planner = Planner(rng, products)
    chosen = [SCENARIOS[only]] if only else list(SCENARIOS.values())
    weights = [1 if only else spec.weight for spec in chosen]
    plan: list[Visit] = []
    for _ in range(visits):
        spec = rng.choices(chosen, weights)[0]
        plan.extend(spec.build(planner, rng.uniform(0.0, day_seconds - 900.0)))
    return plan
