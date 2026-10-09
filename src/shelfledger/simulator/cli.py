"""Command line: run simulated days and print how well the ledger did.

shelfledger-simulate scenarios
shelfledger-simulate run --days 5 --visits 60 --noise realistic
shelfledger-simulate sweep tracker_separation 1,0.8,0.6,0.4
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

from shelfledger.simulator.campaign import Summary, run_campaign
from shelfledger.simulator.model import NoiseConfig
from shelfledger.simulator.scenarios import SCENARIOS

PRESETS = {
    "perfect": NoiseConfig.perfect,
    "realistic": NoiseConfig.realistic,
    "harsh": NoiseConfig.harsh,
}
KNOBS = [f.name for f in dataclasses.fields(NoiseConfig)]


def _database_url() -> str:
    url = os.environ.get("APP_DATABASE_URL")
    if not url:
        sys.exit("APP_DATABASE_URL is not set. The simulator uses the app's own database role.")
    if not os.environ.get("IDENTITY_DATABASE_URL"):
        sys.exit("IDENTITY_DATABASE_URL is not set. Sign-in uses the identity database role.")
    return url.replace("postgresql+psycopg://", "postgresql://")


def describe(summary: Summary) -> dict[str, float | int]:
    def desk(outcome: str) -> int:
        return sum(card.desk_outcomes.get(outcome, 0) for card in summary.cards)

    return {
        "days": summary.days,
        "people_groups": summary.total("groups"),
        "unpaid_groups": summary.total("unpaid_groups"),
        "recall": round(summary.recall, 3),
        "precision": round(summary.precision, 3),
        "false_alarm_rate": round(summary.false_alarm_rate, 3),
        "tied_cases": summary.total("tied_covered"),
        "unpaid_units": summary.total("unpaid_units"),
        "units_in_review_at_exit": summary.total("reviewed_units"),
        "units_found_late_by_sweep": summary.total("late_units"),
        "days_audit_flagged": summary.audit_flagged_days,
        "safety_failures": len(summary.invariant_failures),
        **(
            {
                "carts_paid": summary.total("carts_paid"),
                "bills_exact": round(
                    summary.total("bills_exact") / max(summary.total("carts_paid"), 1), 3
                ),
                "overbilled_units": summary.total("overbilled_units"),
                "underbilled_units": summary.total("underbilled_units"),
                "cashier_checks": summary.total("cashier_checks"),
                "cashier_blind_taps": summary.total("cashier_blind"),
            }
            if any(card.carts_used for card in summary.cards)
            else {}
        ),
        **(
            {
                "alerts_opened": summary.total("alerts_opened"),
                "alerts_fixed_by_staff": summary.total("alerts_fixed"),
                "alerts_sent_to_manager": summary.total("alerts_escalated"),
                "alerts_closed_by_manager": summary.total("alerts_closed"),
                "phantom_alerts": summary.total("phantom_alerts"),
                "minutes_to_fix": round(summary.alert_fix_minutes, 1),
                "alerts_left_live": summary.total("alerts_left"),
            }
            if any(card.alerts_used for card in summary.cards)
            else {}
        ),
        **(
            {
                "handoffs_right": summary.total("handoffs"),
                "handoffs_wrong": summary.total("wrong_handoffs"),
            }
            if any(card.handoffs or card.wrong_handoffs for card in summary.cards)
            else {}
        ),
        **(
            {
                "desk_paid_after_check": desk("paid_after_check"),
                "desk_false_alarms_cleared": desk("false_alarm"),
                "desk_losses_confirmed": desk("loss_confirmed"),
                "desk_cases_left_for_a_person": summary.total("desk_stuck"),
            }
            if any(card.desk_used for card in summary.cards)
            else {}
        ),
    }


def _table(rows: list[tuple[str, dict[str, float | int]]]) -> str:
    keys = [
        "recall",
        "precision",
        "false_alarm_rate",
        "units_found_late_by_sweep",
        "safety_failures",
    ]
    if any("bills_exact" in data for _, data in rows):
        keys += ["bills_exact", "overbilled_units", "underbilled_units"]
    lines = [f"{'setting':28}" + "".join(f"{k:>26}" for k in keys)]
    for label, data in rows:
        lines.append(f"{label:28}" + "".join(f"{data[k]:>26}" for k in keys))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shelfledger-simulate", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("scenarios", help="list the shopping stories")

    run = sub.add_parser("run", help="simulate days and score the ledger")
    sweep = sub.add_parser("sweep", help="vary one sensor setting and watch the scores")
    sweep.add_argument("knob", choices=KNOBS)
    sweep.add_argument("values", help="comma separated, e.g. 1,0.8,0.6")
    for p in (run, sweep):
        p.add_argument("--days", type=int, default=3)
        p.add_argument("--visits", type=int, default=60, help="shopping stories per day")
        p.add_argument("--seed", type=int, default=0, help="first seed; each day adds one")
        p.add_argument("--scenario", choices=sorted(SCENARIOS), help="play only this story")
        p.add_argument("--json", action="store_true", help="machine readable output")
        p.add_argument(
            "--desk",
            action="store_true",
            help="a security reviewer stops and checks every flagged person at the exit",
        )
        p.add_argument(
            "--carts",
            action="store_true",
            help="bills come from trolley carts: a trolley camera plus a cashier",
        )
        p.add_argument(
            "--alerts",
            action="store_true",
            help="a wrong-rack item opens a shelf alert that floor staff work through",
        )
        p.add_argument(
            "--camera-only",
            action="store_true",
            help="put-backs count only when the camera sees them (the rack count does not help)",
        )
    run.add_argument("--noise", choices=sorted(PRESETS), default="realistic")
    sweep.add_argument("--base", choices=sorted(PRESETS), default="perfect")

    args = parser.parse_args(argv)
    if args.command == "scenarios":
        for spec in SCENARIOS.values():
            print(f"{spec.name:24} {spec.summary}")
        return 0

    url = _database_url()
    seeds = range(args.seed, args.seed + args.days)
    if args.command == "run":
        summary = run_campaign(
            url,
            seeds,
            PRESETS[args.noise](),
            visits=args.visits,
            only=args.scenario,
            desk=args.desk,
            carts=args.carts,
            rise_confirm=not args.camera_only,
            alerts=args.alerts,
        )
        data = describe(summary)
        print(json.dumps(data, indent=2) if args.json else _table([(args.noise, data)]))
        for failure in summary.invariant_failures[:10]:
            print("SAFETY FAILURE:", failure, file=sys.stderr)
        return 1 if summary.invariant_failures else 0

    rows = []
    failed = False
    base = PRESETS[args.base]()
    for text in args.values.split(","):
        noise = dataclasses.replace(base, **{args.knob: float(text)})
        summary = run_campaign(
            url,
            seeds,
            noise,
            visits=args.visits,
            only=args.scenario,
            desk=args.desk,
            carts=args.carts,
            rise_confirm=not args.camera_only,
            alerts=args.alerts,
        )
        rows.append((f"{args.knob}={text}", describe(summary)))
        failed = failed or bool(summary.invariant_failures)
    if args.json:
        print(json.dumps(dict(rows), indent=2))
    else:
        print(_table(rows))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
