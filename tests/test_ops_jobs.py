"""The scheduled housekeeping: each step works, a failing step does not stop the others, the
daily audit runs once a day, and the loop stops cleanly."""

import os
import threading
import time
from datetime import timedelta
from types import SimpleNamespace

import psycopg
import pytest

from shelfledger.api import ApiSettings
from shelfledger.api.app import build_services
from shelfledger.identity import connect_with
from shelfledger.ops import jobs


@pytest.fixture
def services(migrated, app_url, identity_url, clock):
    return build_services(
        connect_with(app_url), ApiSettings(), clock, identity_connect=connect_with(identity_url)
    )


@pytest.fixture
def world(make_sku, make_lane, ledger, clock):
    sku = make_sku("Lays")
    lane = make_lane(sku, opening=10)
    return SimpleNamespace(sku=sku, lane=lane, ledger=ledger)


def audits_today(owner_url, store):
    with psycopg.connect(owner_url) as conn:
        return conn.execute(
            "SELECT count(DISTINCT run_id) FROM stock_audit WHERE store_id = %s", (store,)
        ).fetchone()[0]


def pick(world, clock):
    clock.advance(seconds=1)
    return world.ledger.ingest_shelf_event(
        world.lane,
        ts=clock.now,
        count_before=10,
        count_after=9,
        confidence=0.95,
        source="simulator",
        candidates=[],
    )


# ------------------------------------------------------------------ one round


def test_a_round_closes_old_pending_units_into_review_cases(services, world, clock, store):
    pick(world, clock)
    clock.advance(minutes=300)
    report = jobs.run_round(services, now=clock)
    assert report.ok and report.stale_cases >= 1 and report.stores >= 1
    assert report.audits >= 1  # the first round of the day also ran the audit
    again = jobs.run_round(services, now=clock)
    assert again.stale_cases == 0  # nothing new the second time


def test_a_round_removes_old_nonces_and_ended_sessions(services, clock, owner_url, make_user):
    user = make_user("cashier")
    with psycopg.connect(owner_url) as conn:
        device = conn.execute(
            "INSERT INTO device_registry (device_type, name) VALUES ('camera', %s) "
            "RETURNING device_id",
            (f"jobs-{os.urandom(4).hex()}",),
        ).fetchone()[0]
        for nonce, age in (("old", timedelta(days=2)), ("new", timedelta(0))):
            conn.execute(
                "INSERT INTO event_nonce (device_id, nonce, seen_at) VALUES (%s, %s, %s)",
                (device, nonce, clock.now - age),
            )
        for ended in (timedelta(days=400), None):
            conn.execute(
                "INSERT INTO user_session (user_id, token_hash, created_at, expires_at) "
                "VALUES (%s, %s, %s, %s)",
                (
                    user.user_id,
                    os.urandom(16).hex().encode(),
                    clock.now - timedelta(days=401),
                    clock.now - ended if ended else clock.now + timedelta(hours=1),
                ),
            )
    report = jobs.run_round(services, now=clock)
    assert report.ok and report.nonces_deleted >= 1 and report.sessions_deleted >= 1
    with psycopg.connect(owner_url) as conn:
        left = [
            r[0]
            for r in conn.execute("SELECT nonce FROM event_nonce WHERE device_id=%s", (device,))
        ]
        sessions = conn.execute(
            "SELECT count(*) FROM user_session WHERE user_id = %s", (user.user_id,)
        ).fetchone()[0]
    assert left == ["new"] and sessions == 1


def test_a_round_deletes_clips_past_their_date(services, world, clock, store, owner_url):
    pick(world, clock)
    clock.advance(minutes=300)
    jobs.run_round(services, now=clock)  # opens the case and its clip reference
    with psycopg.connect(owner_url) as conn:
        clips = conn.execute(
            "SELECT count(*) FROM evidence e JOIN case_record c USING (case_id) "
            "JOIN ledger_entry l USING (entry_id) JOIN shelf_event s USING (event_id) "
            "JOIN lane ln ON ln.lane_id = s.lane_id WHERE ln.store_id = %s",
            (store,),
        ).fetchone()[0]
    assert clips >= 1
    clock.advance(days=30)
    report = jobs.run_round(services, now=clock)
    assert report.clips_deleted >= clips
    with psycopg.connect(owner_url) as conn:
        left = conn.execute(
            "SELECT count(*) FROM evidence e JOIN case_record c USING (case_id) "
            "JOIN ledger_entry l USING (entry_id) JOIN shelf_event s USING (event_id) "
            "JOIN lane ln ON ln.lane_id = s.lane_id WHERE ln.store_id = %s",
            (store,),
        ).fetchone()[0]
    assert left == 0


def test_after_the_days_audit_every_round_still_sweeps(services, world, clock, store, owner_url):
    jobs.run_round(services, now=clock)  # today's audit is done
    pick(world, clock)
    clock.advance(minutes=300)
    report = jobs.run_round(services, now=clock)
    assert report.stale_cases == 1  # found by the plain sweep, and counted
    assert audits_today(owner_url, store) == 1  # no second audit the same day


# ------------------------------------------------------------------ daily audit


def test_the_audit_runs_once_per_day(services, world, clock, store, owner_url):
    jobs.run_round(services, now=clock)
    assert audits_today(owner_url, store) == 1
    jobs.run_round(services, now=clock)
    clock.advance(hours=1)
    jobs.run_round(services, now=clock)
    assert audits_today(owner_url, store) == 1  # same day: still one
    clock.advance(days=1)
    jobs.run_round(services, now=clock)
    assert audits_today(owner_url, store) == 2


def test_the_audit_waits_for_its_hour(services, world, clock, store, owner_url):
    clock.now = clock.now.replace(hour=10, minute=0)
    jobs.run_round(services, now=clock, audit_hour=18)
    assert audits_today(owner_url, store) == 0
    clock.now = clock.now.replace(hour=18)
    jobs.run_round(services, now=clock, audit_hour=18)
    assert audits_today(owner_url, store) == 1


def test_the_audit_hour_uses_utc(services, world, clock, store, owner_url):
    from datetime import timezone

    karachi = timezone(timedelta(hours=5))
    clock.now = clock.now.replace(hour=10).astimezone(karachi)  # 10:00 UTC shown as 15:00
    jobs.run_round(services, now=clock, audit_hour=12)
    assert audits_today(owner_url, store) == 0


def test_audit_is_per_store(services, make_sku, make_lane, clock, owner_url):
    a, b = "jobs-a-" + os.urandom(3).hex(), "jobs-b-" + os.urandom(3).hex()
    make_lane(make_sku("A"), store_id=a)
    jobs.run_round(services, now=clock)
    make_lane(make_sku("B"), store_id=b)
    jobs.run_round(services, now=clock)
    assert audits_today(owner_url, a) == 1 and audits_today(owner_url, b) == 1


# ------------------------------------------------------------------ failures


def test_a_failing_step_is_reported_and_the_rest_still_run(
    services, world, clock, store, owner_url, monkeypatch
):
    def boom():
        raise RuntimeError("secret detail 12345")

    monkeypatch.setattr(services.identity, "purge_expired", boom)
    monkeypatch.setattr(services.cases, "purge_expired_evidence", boom)
    report = jobs.run_round(services, now=clock)
    assert not report.ok
    assert report.failures[:2] == ["purge_expired(RuntimeError)", "purge_evidence(RuntimeError)"]
    assert "secret detail" not in report.line()  # only the error type is shown
    assert audits_today(owner_url, store) == 1  # the store step still ran


def test_one_bad_store_does_not_block_the_others(
    services, world, make_sku, make_lane, clock, store, owner_url, monkeypatch
):
    other = "jobs-x-" + os.urandom(3).hex()
    make_lane(make_sku("X"), store_id=other)
    real = services.ledger.run_daily_audit

    def flaky(store_id, **kwargs):
        if store_id == other:
            raise RuntimeError("nope")
        return real(store_id, **kwargs)

    monkeypatch.setattr(services.ledger, "run_daily_audit", flaky)
    report = jobs.run_round(services, now=clock)
    assert report.failures == [f"store:{other}(RuntimeError)"]
    assert audits_today(owner_url, store) == 1


def test_a_database_that_is_down_is_a_failure_not_a_crash(clock):
    dead = build_services(
        connect_with("postgresql://u:p@127.0.0.1:1/x"),
        ApiSettings(),
        clock,
        identity_connect=connect_with("postgresql://u:p@127.0.0.1:1/x"),
    )
    report = jobs.run_round(dead, now=clock)
    assert not report.ok and any(f.startswith("list_stores(") for f in report.failures)
    assert "u:p" not in report.line()


# ------------------------------------------------------------------ loop and health


def test_heartbeat_is_fresh_then_old(tmp_path):
    path = tmp_path / "sub" / "beat"
    assert not jobs.heartbeat_fresh(path, 60)  # missing file
    jobs.touch(path)
    assert jobs.heartbeat_fresh(path, 60)
    assert not jobs.heartbeat_fresh(path, 60, now=time.time() + 120)
    assert not jobs.heartbeat_fresh(path, 60, now=time.time() - 120)  # from the future


def test_loop_runs_rounds_and_stops_on_signal(services, tmp_path):
    stop = threading.Event()
    lines: list[str] = []

    def log(line):
        lines.append(line)
        if len(lines) == 2:
            stop.set()

    beat = tmp_path / "beat"
    status = jobs.run_loop(services, every=0, stop=stop, heartbeat=beat, log=log)
    assert status == 0 and len(lines) == 2 and beat.exists()
    assert all("jobs nonces=" in line for line in lines)


def test_loop_that_is_already_stopped_runs_nothing(services):
    stop = threading.Event()
    stop.set()
    assert jobs.run_loop(services, every=0, stop=stop, log=pytest.fail) == 0


def test_loop_stop_ends_the_wait_at_once(services):
    stop = threading.Event()
    started = time.monotonic()
    threading.Timer(0.3, stop.set).start()
    jobs.run_loop(services, every=60, stop=stop, log=lambda _: None)
    assert time.monotonic() - started < 10


def test_loop_returns_1_when_the_last_round_failed(services, monkeypatch):
    monkeypatch.setattr(services.identity, "purge_expired", lambda: 1 / 0)
    stop = threading.Event()
    assert jobs.run_loop(services, every=0, stop=stop, log=lambda _: stop.set()) == 1


def test_loop_survives_an_unwritable_heartbeat(services, tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    stop = threading.Event()
    lines = []
    jobs.run_loop(
        services,
        every=0,
        stop=stop,
        heartbeat=blocker / "beat",  # a file where a folder is needed
        log=lambda line: (lines.append(line), stop.set()),
    )
    assert any("heartbeat" in line for line in lines)


# ------------------------------------------------------------------ command line


def test_cli_once(services, world, capsys):
    assert jobs.main([], services=services) == 0
    assert capsys.readouterr().out.startswith("jobs nonces=")


def test_cli_once_exit_1_on_failure(services, monkeypatch, capsys):
    monkeypatch.setattr(services.identity, "purge_expired", lambda: 1 / 0)
    assert jobs.main([], services=services) == 1
    assert "FAILED" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args", [["--every", "9"], ["--every", "-1"], ["--audit-hour", "24"], ["--audit-hour", "-1"]]
)
def test_cli_rejects_silly_numbers(args, services, capsys):
    assert jobs.main(args, services=services) == 2
    assert "Error:" in capsys.readouterr().err


def test_cli_needs_both_database_urls(monkeypatch, capsys):
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    monkeypatch.setenv("IDENTITY_DATABASE_URL", "postgresql://x")
    assert jobs.main([]) == 2
    assert "must both be set" in capsys.readouterr().err


def test_cli_health_command(tmp_path):
    beat = tmp_path / "beat"
    assert jobs.main(["health", "--file", str(beat)]) == 1
    jobs.touch(beat)
    assert jobs.main(["health", "--file", str(beat), "--max-age", "60"]) == 0
    os.utime(beat, (time.time() - 3600, time.time() - 3600))
    assert jobs.main(["health", "--file", str(beat), "--max-age", "60"]) == 1


def test_sigterm_ends_the_real_process_cleanly(tmp_path, app_url, identity_url):
    """The actual command, in its own process: SIGTERM finishes the round and exits 0."""
    import signal
    import subprocess
    import sys

    beat = tmp_path / "beat"
    env = {
        **os.environ,
        "APP_DATABASE_URL": app_url,
        "IDENTITY_DATABASE_URL": identity_url,
    }
    proc = subprocess.Popen(
        [sys.executable, "-m", "shelfledger.ops.jobs", "--every", "3600", "--heartbeat", str(beat)],
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        for _ in range(100):  # wait for the first round
            if beat.exists():
                break
            time.sleep(0.1)
        assert beat.exists()
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=10) == 0
        assert "jobs nonces=" in proc.stdout.read()
    finally:
        if proc.poll() is None:
            proc.kill()
