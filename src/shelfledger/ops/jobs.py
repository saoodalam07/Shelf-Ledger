"""Housekeeping that must happen on a schedule: `shelfledger-jobs`.

    shelfledger-jobs                    run once and exit (for cron or a systemd timer)
    shelfledger-jobs --every 300        keep running, one round every 300 seconds
    shelfledger-jobs health --file F    exit 0 when the loop wrote F recently (for Docker)

One round does, each step on its own so one failure never blocks the others:
1. delete old one-time numbers (nonces) and long-ended sessions;
2. delete clip references past their retention date;
3. for every store: close units nobody was seen to take away (review cases, never accusations);
4. for every store: the daily stock audit, once per UTC day, from --audit-hour on.

Needs APP_DATABASE_URL and IDENTITY_DATABASE_URL, like the API. Exit codes: 0 all steps worked,
1 a step failed (the next round tries again), 2 wrong setup. A stop signal (SIGTERM, Ctrl+C)
finishes the round in progress and then ends.
"""

import argparse
import os
import signal
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from shelfledger.api.app import build_services
from shelfledger.api.common import Services
from shelfledger.api.settings import ApiSettings
from shelfledger.identity import connect_with

MIN_EVERY_SECONDS = 10


@dataclass
class RoundReport:
    nonces_deleted: int = 0
    sessions_deleted: int = 0
    clips_deleted: int = 0
    stores: int = 0
    stale_cases: int = 0
    audits: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures

    def line(self) -> str:
        text = (
            f"nonces={self.nonces_deleted} sessions={self.sessions_deleted} "
            f"clips={self.clips_deleted} stores={self.stores} stale_cases={self.stale_cases} "
            f"audits={self.audits}"
        )
        if self.failures:
            text += " FAILED: " + ", ".join(self.failures)
        return text


def audit_due(services: Services, store_id: str, now: datetime, audit_hour: int) -> bool:
    """True when it is past the audit hour (UTC) and this store has no audit yet today."""
    if now.astimezone(UTC).hour < audit_hour:
        return False
    day_start = now.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    with services.connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM stock_audit WHERE store_id = %s AND ran_at >= %s LIMIT 1",
            (store_id, day_start),
        ).fetchone()
    return row is None


def run_round(
    services: Services, *, now: Callable[[], datetime] | None = None, audit_hour: int = 0
) -> RoundReport:
    """One pass of all housekeeping. Never raises for a failing step: it is listed in the report
    by step name and error type only (no data)."""
    clock = now or (lambda: datetime.now(UTC))
    report = RoundReport()

    try:
        report.nonces_deleted, report.sessions_deleted = services.identity.purge_expired()
    except Exception as error:
        report.failures.append(f"purge_expired({type(error).__name__})")
    try:
        report.clips_deleted = services.cases.purge_expired_evidence()
    except Exception as error:
        report.failures.append(f"purge_evidence({type(error).__name__})")

    try:
        with services.connect() as conn:
            stores = [r[0] for r in conn.execute("SELECT DISTINCT store_id FROM lane ORDER BY 1")]
    except Exception as error:
        report.failures.append(f"list_stores({type(error).__name__})")
        return report
    report.stores = len(stores)
    for store_id in stores:
        try:
            if audit_due(services, store_id, clock(), audit_hour):
                audit_report = services.ledger.run_daily_audit(store_id)  # sweeps first
                report.audits += 1
                report.stale_cases += len(audit_report.escalations)
            else:
                report.stale_cases += len(services.ledger.sweep_stale(store_id))
        except Exception as error:
            report.failures.append(f"store:{store_id}({type(error).__name__})")
    return report


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(datetime.now(UTC).isoformat(), encoding="utf-8")
    os.utime(path)


def heartbeat_fresh(path: Path, max_age_seconds: float, *, now: float | None = None) -> bool:
    try:
        age = (time.time() if now is None else now) - path.stat().st_mtime
    except OSError:
        return False
    return 0 <= age <= max_age_seconds


def run_loop(
    services: Services,
    *,
    every: int,
    stop: threading.Event,
    audit_hour: int = 0,
    heartbeat: Path | None = None,
    log: Callable[[str], None] = print,
) -> int:
    """Rounds until `stop` is set. Returns 0, or 1 if the last round had a failure."""
    last_ok = True
    while not stop.is_set():
        report = run_round(services, audit_hour=audit_hour)
        last_ok = report.ok
        log(f"{datetime.now(UTC).isoformat(timespec='seconds')} jobs {report.line()}")
        if heartbeat is not None:
            try:
                touch(heartbeat)
            except OSError:
                log("jobs could not write the heartbeat file")
        stop.wait(every)
    return 0 if last_ok else 1


def _services() -> Services:
    app_url = os.environ.get("APP_DATABASE_URL")
    identity_url = os.environ.get("IDENTITY_DATABASE_URL")
    if not app_url or not identity_url:
        raise SystemExit("APP_DATABASE_URL and IDENTITY_DATABASE_URL must both be set.")
    return build_services(
        connect_with(app_url), ApiSettings(), identity_connect=connect_with(identity_url)
    )


def main(argv: list[str] | None = None, *, services: Services | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shelfledger-jobs",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command")
    health = sub.add_parser("health", help="exit 0 when the heartbeat file is recent")
    health.add_argument("--file", required=True)
    health.add_argument("--max-age", type=int, default=900, help="seconds (default 900)")
    parser.add_argument("--every", type=int, help="seconds between rounds; omit to run once")
    parser.add_argument(
        "--audit-hour", type=int, default=0, help="UTC hour from which the daily audit runs"
    )
    parser.add_argument("--heartbeat", help="file touched after every round (for health checks)")
    args = parser.parse_args(argv)

    if args.command == "health":
        return 0 if heartbeat_fresh(Path(args.file), args.max_age) else 1
    if args.every is not None and args.every < MIN_EVERY_SECONDS:
        print(f"Error: --every must be at least {MIN_EVERY_SECONDS} seconds.", file=sys.stderr)
        return 2
    if not 0 <= args.audit_hour <= 23:
        print("Error: --audit-hour must be between 0 and 23.", file=sys.stderr)
        return 2
    try:
        services = services or _services()
    except SystemExit as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    heartbeat = Path(args.heartbeat) if args.heartbeat else None

    if args.every is None:
        report = run_round(services, audit_hour=args.audit_hour)
        print(f"jobs {report.line()}")
        return 0 if report.ok else 1

    stop = threading.Event()
    for name in ("SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), lambda *_: stop.set())
    return run_loop(
        services, every=args.every, stop=stop, audit_hour=args.audit_hour, heartbeat=heartbeat
    )


if __name__ == "__main__":
    raise SystemExit(main())
