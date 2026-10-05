"""The simulator: scripts are valid, runs repeat exactly, and the ledger matches the truth
in a world with perfect sensors."""

import dataclasses
import json
import random

import pytest

from shelfledger.simulator import SCENARIOS, NoiseConfig, Scorecard, cli, run_campaign, run_day
from shelfledger.simulator.engine import Engine, Store
from shelfledger.simulator.model import CATALOG, Exit, Pay, Pick, PutBack
from shelfledger.simulator.referee import score
from shelfledger.simulator.scenarios import Planner, plan_day

NAMES = [p.name for p in CATALOG]


# ------------------------------------------------------------------- noise settings


@pytest.mark.parametrize("knob", [f.name for f in dataclasses.fields(NoiseConfig)])
def test_noise_values_outside_range_are_refused(knob):
    bad = 31.0 if knob == "camera_delay_s" else 1.5
    with pytest.raises(ValueError):
        NoiseConfig(**{knob: bad})
    with pytest.raises(ValueError):
        NoiseConfig(**{knob: -0.1})


def test_presets_get_noisier():
    perfect, realistic, harsh = NoiseConfig.perfect(), NoiseConfig.realistic(), NoiseConfig.harsh()
    assert perfect.camera_miss == 0 and perfect.tracker_separation == 1
    assert 0 < realistic.camera_miss < harsh.camera_miss
    assert harsh.tracker_separation < realistic.tracker_separation < perfect.tracker_separation


# --------------------------------------------------------------------------- scripts


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_every_scenario_builds_valid_scripts(name):
    for seed in range(40):
        planner = Planner(random.Random(seed), NAMES)
        visits = SCENARIOS[name].build(planner, 100.0)
        assert visits
        for visit in visits:
            times = [step.at for step in visit.steps]
            assert times == sorted(times)
            assert (
                isinstance(visit.steps[-1], Exit)
                and sum(isinstance(s, Exit) for s in visit.steps) == 1
            )
            assert visit.arrive >= 100.0 and visit.label
            picked = {s.sku for s in visit.steps if isinstance(s, Pick)}
            for step in visit.steps:
                if isinstance(step, Pick):
                    assert step.sku in NAMES and step.qty >= 1
                if isinstance(step, PutBack):
                    assert step.sku in picked
                    assert step.wrong_lane is None or step.wrong_lane in NAMES
            for step in visit.steps:
                if isinstance(step, Pay) and not step.for_group:
                    assert {sku for sku, _ in step.lines} <= picked


def test_visit_ids_are_unique_across_a_day():
    plan = plan_day(1, NAMES, 80)
    assert len({v.visit_id for v in plan}) == len(plan)


def test_the_same_seed_gives_the_same_plan_and_another_seed_a_different_one():
    assert plan_day(5, NAMES, 30) == plan_day(5, NAMES, 30)
    assert plan_day(5, NAMES, 30) != plan_day(6, NAMES, 30)


def test_noise_does_not_change_the_plan():
    # Plans use their own random stream, so sweeps compare like with like.
    assert plan_day(3, NAMES, 25) == plan_day(3, NAMES, 25, only=None)


def test_a_single_scenario_can_be_played_alone():
    plan = plan_day(2, NAMES, 6, only="walkout")
    assert {v.label for v in plan} == {"walkout"}


# ------------------------------------------------------------------ exact repetition


def test_a_run_repeats_exactly(app_url):
    first = run_day(app_url, 11, NoiseConfig.realistic(), visits=25)
    second = run_day(app_url, 11, NoiseConfig.realistic(), visits=25)
    assert dataclasses.asdict(first.card) == dataclasses.asdict(second.card)
    assert first.log == second.log


def test_another_seed_gives_another_day(app_url):
    a = run_day(app_url, 1, NoiseConfig.perfect(), visits=25)
    b = run_day(app_url, 2, NoiseConfig.perfect(), visits=25)
    assert a.log != b.log


# ------------------------------------------------- perfect sensors: the ledger is exact


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_with_perfect_sensors_the_ledger_matches_the_truth(app_url, name):
    for seed in (0, 1):
        result = run_day(app_url, seed, NoiseConfig.perfect(), visits=8, only=name)
        assert result.card.deviations() == [], (name, seed)


def test_a_mixed_busy_day_with_perfect_sensors_is_exact(app_url):
    for seed in (20, 21):
        result = run_day(app_url, seed, NoiseConfig.perfect(), visits=70)
        assert result.card.deviations() == []
        assert result.card.unpaid_groups > 0  # the day really contained something to catch


def test_honest_shoppers_never_get_a_review(app_url):
    card = run_day(app_url, 3, NoiseConfig.perfect(), visits=20, only="honest_basket").card
    assert card.unpaid_units == 0 and card.reviewed_units == 0 and card.open_units == 0
    assert card.states.get("Cleared", 0) > 0


def test_walkouts_are_all_flagged_at_the_exit(app_url):
    card = run_day(app_url, 4, NoiseConfig.perfect(), visits=12, only="walkout").card
    assert card.unpaid_groups == card.flagged_correctly == 12
    assert card.reviewed_units == card.unpaid_units == card.open_units


def test_a_bystanders_bill_does_not_hide_the_takers_unit(app_url):
    card = run_day(app_url, 5, NoiseConfig.perfect(), visits=10, only="bystander_pair").card
    assert card.unpaid_groups == card.flagged_correctly == 10
    assert card.false_alarms == 0 and card.tied_alarms == 0


def test_units_on_the_wrong_rack_are_returned_not_reviewed(app_url):
    card = run_day(app_url, 6, NoiseConfig.perfect(), visits=10, only="misplacer").card
    assert card.states.get("Returned") == 10
    assert card.open_units == 0 and card.reviewed_units == 0


def test_a_trolley_group_is_judged_as_one(app_url):
    card = run_day(app_url, 7, NoiseConfig.perfect(), visits=8, only="family_cart").card
    assert card.groups == 8 and card.unpaid_groups == 0 and card.open_units == 0
    hides = run_day(app_url, 7, NoiseConfig.perfect(), visits=8, only="family_one_hides").card
    assert hides.unpaid_groups == 8 and hides.unpaid_units == 8


def test_two_people_taking_in_the_same_second_are_a_tie_not_a_wrong_accusation(app_url):
    card = run_day(app_url, 8, NoiseConfig.perfect(), visits=10, only="simultaneous_pick").card
    # the camera cannot tell them apart, so the case lists both; nothing is lost or invented
    assert card.tied_covered == card.tied_alarms == 10
    assert card.false_alarms == 0 and card.missed_at_exit == 0
    assert all(row["truth"] == row["open"] for row in card.per_sku.values())


# --------------------------------------------- imperfect sensors: safe, and measurably worse


def test_safety_rules_hold_even_with_very_bad_sensors(app_url):
    worst = NoiseConfig(
        tracker_separation=0.0,
        tracker_dropout=0.5,
        camera_miss=0.4,
        count_error=0.2,
        track_split=0.5,
        bill_link=0.2,
        putback_detect=0.2,
        misplace_detect=0.2,
        staff_find=0.2,
    )
    for seed in (30, 31):
        card = run_day(app_url, seed, worst, visits=60).card
        assert card.invariant_failures == []


def test_a_confused_tracker_hurts_precision_and_recall(app_url):
    sharp = run_campaign(app_url, range(40, 42), NoiseConfig.perfect(), visits=40)
    blind = run_campaign(app_url, range(40, 42), NoiseConfig(tracker_separation=0.0), visits=40)
    assert sharp.precision == 1.0 and sharp.recall == 1.0
    assert blind.recall < sharp.recall and blind.precision <= sharp.precision
    assert blind.invariant_failures == []


def test_missed_put_backs_cause_false_reviews(app_url):
    base = run_campaign(app_url, range(50, 52), NoiseConfig.perfect(), visits=40)
    noisy = run_campaign(app_url, range(50, 52), NoiseConfig(putback_detect=0.0), visits=40)
    assert base.false_alarm_rate == 0.0 and noisy.false_alarm_rate > 0.0


def test_a_camera_that_misses_changes_is_caught_by_the_audit(app_url):
    summary = run_campaign(app_url, range(60, 63), NoiseConfig(camera_miss=0.3), visits=50)
    assert summary.invariant_failures == []
    assert (
        summary.total("late_units") + summary.total("false_alarms") > 0
        or summary.audit_flagged_days > 0
    )


def test_lost_tracks_are_still_swept_into_review(app_url):
    summary = run_campaign(
        app_url, range(70, 73), NoiseConfig(track_split=1.0, bill_link=0.0), visits=40
    )
    assert summary.invariant_failures == []
    assert summary.total("late_units") > 0  # units of lost tracks reach review through the sweep


# --------------------------------------------------------------------- the referee


def _manual_day(app_url):
    store = Store(app_url)
    plan = plan_day(9, store.names, 6, only="walkout")
    engine = Engine(store, NoiseConfig.perfect(), 9, close_at=4 * 3600.0, app_url=app_url)
    engine.run(plan)
    return engine, engine.audit()


def test_the_referee_passes_a_clean_run(app_url):
    engine, report = _manual_day(app_url)
    assert score(engine, report).deviations() == []


def test_the_referee_notices_a_bill_nobody_sent(app_url):
    engine, report = _manual_day(app_url)
    with engine.store.connect() as conn:
        conn.execute(
            "INSERT INTO pos_bill (store_id, counter_id, billed_at) VALUES (%s, 'x', now())",
            (engine.store.store_id,),
        )
    assert any("bills exist" in f for f in score(engine, report).invariant_failures)


def test_the_referee_notices_accusing_wording(app_url):
    engine, report = _manual_day(app_url)
    with engine.store.connect() as conn:
        entry = conn.execute(
            "SELECT e.entry_id FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
            "JOIN lane l ON l.lane_id = s.lane_id WHERE l.store_id = %s LIMIT 1",
            (engine.store.store_id,),
        ).fetchone()[0]
        conn.execute(
            "INSERT INTO case_record (entry_id, reason, store_id, source) "
            "VALUES (%s, 'a thief took it', %s, 'sweep')",
            (entry, engine.store.store_id),
        )
    failures = score(engine, report).invariant_failures
    assert any("accusing" in f for f in failures)
    assert any("not worded" in f for f in failures)
    assert any("no audit-log entry" in f for f in failures)


def test_scorecard_maths():
    card = Scorecard(
        unpaid_groups=10,
        flagged_correctly=7,
        tied_covered=1,
        missed_at_exit=2,
        false_alarms=3,
        quiet_honest=87,
        unpaid_units=20,
        per_sku={"a": {"covered": 15}, "b": {"covered": 3}},
    )
    assert card.recall == pytest.approx(0.8)
    assert card.precision == pytest.approx(0.7)
    assert card.false_alarm_rate == pytest.approx(1 / 30)
    assert card.unit_coverage == pytest.approx(0.9)
    empty = Scorecard()
    assert empty.recall == empty.precision == empty.unit_coverage == 1.0
    assert empty.false_alarm_rate == 0.0


def test_deviations_name_every_kind_of_problem():
    card = Scorecard(
        missed_at_exit=1,
        over_units=2,
        late_units=3,
        unexplained_units=1,
        audit_status={"mismatch": 1},
        states={"Pending": 2},
        per_sku={"Lays": {"truth": 2, "open": 1}},
        invariant_failures=["boom"],
    )
    text = " | ".join(card.deviations())
    for part in ("boom", "missed=1", "over=2", "Lays", "late_units=3", "mismatch", "Pending"):
        assert part in text


# ------------------------------------------------------------------------------- CLI


def test_cli_lists_the_scenarios(capsys):
    assert cli.main(["scenarios"]) == 0
    out = capsys.readouterr().out
    assert all(name in out for name in SCENARIOS)


def test_cli_run_prints_json(capsys, app_url, monkeypatch):
    monkeypatch.setenv("APP_DATABASE_URL", app_url)
    code = cli.main(["run", "--days", "1", "--visits", "6", "--noise", "perfect", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["recall"] == 1.0 and data["safety_failures"] == 0


def test_cli_sweep_prints_a_row_per_value(capsys, app_url, monkeypatch):
    monkeypatch.setenv("APP_DATABASE_URL", app_url)
    code = cli.main(["sweep", "camera_miss", "0,0.2", "--days", "1", "--visits", "6"])
    out = capsys.readouterr().out
    assert code == 0 and "camera_miss=0" in out and "camera_miss=0.2" in out


def test_cli_needs_the_database_setting(monkeypatch):
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    with pytest.raises(SystemExit):
        cli.main(["run", "--days", "1"])


def test_cli_rejects_an_unknown_setting():
    with pytest.raises(SystemExit):
        cli.main(["sweep", "not_a_setting", "1"])


# ---------------------------------------------------- the security desk and the case service


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_with_a_desk_and_perfect_sensors_every_story_still_matches_the_truth(app_url, name):
    result = run_day(app_url, 0, NoiseConfig.perfect(), visits=8, only=name, desk=True)
    assert result.card.deviations() == [], name


def test_a_busy_day_with_a_desk_ends_with_every_flagged_person_checked(app_url):
    card = run_day(app_url, 20, NoiseConfig.perfect(), visits=70, desk=True).card
    assert card.deviations() == []
    assert card.exit_cases_untouched == 0
    assert card.case_states.get("Open", 0) == 0
    assert sum(card.desk_outcomes.values()) + card.desk_stuck == sum(card.case_states.values())


def test_people_who_pay_when_stopped_close_their_own_case(app_url):
    card = run_day(app_url, 4, NoiseConfig.perfect(), visits=12, only="walkout", desk=True).card
    assert card.desk_outcomes.get("paid_after_check", 0) > 0
    assert card.case_states.get("Closed") == card.desk_outcomes["paid_after_check"]


def test_a_tie_is_left_for_a_person_not_dismissed(app_url):
    card = run_day(
        app_url, 8, NoiseConfig.perfect(), visits=6, only="simultaneous_pick", desk=True
    ).card
    assert card.desk_stuck == 6 and card.case_states.get("InReview") == 6
    assert card.desk_outcomes.get("false_alarm", 0) == 0  # nobody was cleared by a guess


def test_false_alarms_are_dismissed_and_the_rack_count_makes_the_audit_agree(app_url):
    noisy = NoiseConfig(putback_detect=0.0)
    card = run_day(app_url, 51, noisy, visits=40, desk=True).card
    assert card.invariant_failures == []
    assert card.desk_outcomes.get("false_alarm", 0) > 0
    assert card.case_states.get("Dismissed", 0) == card.desk_outcomes["false_alarm"]


def test_the_desk_run_keeps_every_safety_rule_with_bad_sensors(app_url):
    worst = NoiseConfig.harsh()
    for seed in (30, 31):
        card = run_day(app_url, seed, worst, visits=50, desk=True).card
        assert card.invariant_failures == []


def test_cli_runs_with_a_desk(capsys, app_url, monkeypatch):
    monkeypatch.setenv("APP_DATABASE_URL", app_url)
    code = cli.main(
        ["run", "--days", "1", "--visits", "10", "--noise", "perfect", "--desk", "--json"]
    )
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and "desk_paid_after_check" in data and data["safety_failures"] == 0
