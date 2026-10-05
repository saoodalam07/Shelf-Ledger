"""Migration 0004 (cases): outcome rules, the case-change guard, evidence windows, downgrade."""

import uuid

import psycopg
import pytest
from alembic import command
from psycopg import errors


def _case_parts(conn):
    store = f"m-{uuid.uuid4().hex[:8]}"
    sku = conn.execute(
        "INSERT INTO sku (barcode, name, price) VALUES (%s, 'x', 1) RETURNING sku_id",
        (f"89{uuid.uuid4().int % 10**11:011d}",),
    ).fetchone()[0]
    lane = conn.execute(
        "INSERT INTO lane (store_id, rack_id, sku_id, opening_stock) VALUES (%s, 'R', %s, 5) "
        "RETURNING lane_id",
        (store, sku),
    ).fetchone()[0]
    event = conn.execute(
        "INSERT INTO shelf_event (lane_id, ts, count_before, count_after, confidence, source) "
        "VALUES (%s, now(), 5, 4, 0.9, 'simulator') RETURNING event_id",
        (lane,),
    ).fetchone()[0]
    entry = conn.execute(
        "INSERT INTO ledger_entry (event_id) VALUES (%s) RETURNING entry_id", (event,)
    ).fetchone()[0]
    user = conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES (%s, 'reviewer', %s, 'x') RETURNING user_id",
        (f"u{uuid.uuid4().hex[:8]}", store),
    ).fetchone()[0]
    return store, lane, entry, user


def _case(conn, entry, store, **extra):
    columns = {"entry_id": entry, "reason": "review needed", "store_id": store, "source": "sweep"}
    columns.update(extra)
    names = ", ".join(columns)
    marks = ", ".join(["%s"] * len(columns))
    return conn.execute(
        f"INSERT INTO case_record ({names}) VALUES ({marks}) RETURNING case_id",
        list(columns.values()),
    ).fetchone()[0]


def test_a_case_needs_a_store_and_a_known_source(owner_conn):
    _, _, entry, _ = _case_parts(owner_conn)
    with pytest.raises(errors.NotNullViolation):
        owner_conn.execute(
            "INSERT INTO case_record (entry_id, reason, source) VALUES (%s, 'x', 'sweep')",
            (entry,),
        )
    owner_conn.rollback()
    store, _, entry, _ = _case_parts(owner_conn)
    with pytest.raises(errors.CheckViolation):
        _case(owner_conn, entry, store, source="rumour")


def test_an_exit_case_has_an_exit_time_and_a_sweep_case_does_not(owner_conn):
    store, _, entry, _ = _case_parts(owner_conn)
    with pytest.raises(errors.CheckViolation):
        _case(owner_conn, entry, store, source="exit")
    owner_conn.rollback()
    store, _, entry, _ = _case_parts(owner_conn)
    with pytest.raises(errors.CheckViolation):
        _case(owner_conn, entry, store, source="sweep", exit_at="2026-10-05 12:00+00")


@pytest.mark.parametrize(
    ("state", "outcome"),
    [
        ("Closed", "false_alarm"),
        ("Dismissed", "paid_after_check"),
        ("Confirmed", "false_alarm"),
        ("Confirmed", None),
        ("Open", "false_alarm"),
    ],
)
def test_state_and_outcome_must_agree(owner_conn, state, outcome):
    store, _, entry, user = _case_parts(owner_conn)
    with pytest.raises(errors.CheckViolation):
        _case(
            owner_conn,
            entry,
            store,
            state=state,
            outcome=outcome,
            decision="d",
            decided_by=user,
            closed_at="2026-10-05 12:00+00",
            reviewer_id=user,
        )


def test_a_case_in_review_names_its_reviewer(owner_conn):
    store, _, entry, user = _case_parts(owner_conn)
    with pytest.raises(errors.CheckViolation):
        _case(owner_conn, entry, store, state="InReview")
    owner_conn.rollback()
    store, _, entry, user = _case_parts(owner_conn)
    _case(owner_conn, entry, store, state="InReview", reviewer_id=user)


def test_the_normal_path_is_allowed(owner_conn):
    store, _, entry, user = _case_parts(owner_conn)
    case = _case(owner_conn, entry, store)
    owner_conn.execute(
        "UPDATE case_record SET state = 'InReview', reviewer_id = %s WHERE case_id = %s",
        (user, case),
    )
    owner_conn.execute(
        "UPDATE case_record SET state = 'Dismissed', outcome = 'false_alarm', decision = 'ok', "
        "decided_by = %s, closed_at = now() WHERE case_id = %s",
        (user, case),
    )


def test_a_case_cannot_be_decided_without_a_review_even_by_the_owner(owner_conn):
    store, _, entry, user = _case_parts(owner_conn)
    case = _case(owner_conn, entry, store)
    with pytest.raises(errors.CheckViolation, match="illegal case change Open to Dismissed"):
        owner_conn.execute(
            "UPDATE case_record SET state = 'Dismissed', outcome = 'false_alarm', "
            "decision = 'ok', decided_by = %s, closed_at = now() WHERE case_id = %s",
            (user, case),
        )


def test_a_payment_may_close_an_open_case(owner_conn):
    store, _, entry, _ = _case_parts(owner_conn)
    case = _case(owner_conn, entry, store)
    owner_conn.execute(
        "UPDATE case_record SET state = 'Closed', outcome = 'paid_after_check', "
        "closed_at = now() WHERE case_id = %s",
        (case,),
    )


@pytest.mark.parametrize("change", ["state = 'InReview'", "decision = 'rewritten'", "reason = 'x'"])
def test_a_closed_case_never_changes(owner_conn, change):
    store, _, entry, user = _case_parts(owner_conn)
    case = _case(owner_conn, entry, store)
    owner_conn.execute(
        "UPDATE case_record SET state = 'Closed', outcome = 'paid_after_check', "
        "closed_at = now() WHERE case_id = %s",
        (case,),
    )
    with pytest.raises(errors.RestrictViolation, match="closed case cannot change"):
        owner_conn.execute(f"UPDATE case_record SET {change} WHERE case_id = %s", (case,))


def _clip(conn, case, lane, **extra):
    values = {
        "case_id": case,
        "kind": "pickup",
        "lane_id": lane,
        "clip_ref": "lane:x",
        "clip_start": "2026-10-05 12:00+00",
        "clip_end": "2026-10-05 12:01+00",
        "retain_until": "2026-11-05 12:00+00",
        "created_at": "2026-10-05 12:02+00",
    }
    values.update(extra)
    names = ", ".join(values)
    marks = ", ".join(["%s"] * len(values))
    conn.execute(f"INSERT INTO evidence ({names}) VALUES ({marks})", list(values.values()))


BAD_CLIPS = [
    ("lane", {"kind": "selfie"}),
    ("none", {}),  # a pick-up clip must say which lane's camera
    ("lane", {"kind": "exit"}),  # an exit clip has no lane
    ("lane", {"clip_end": "2026-10-05 12:00+00"}),  # zero length
    ("lane", {"clip_end": "2026-10-05 11:59+00"}),  # ends before it starts
    ("lane", {"retain_until": "2026-10-05 12:02+00"}),  # expires the moment it is made
]


def test_a_good_clip_is_accepted(owner_conn):
    store, lane, entry, _ = _case_parts(owner_conn)
    case = _case(owner_conn, entry, store)
    _clip(owner_conn, case, lane)
    _clip(owner_conn, case, None, kind="exit")


@pytest.mark.parametrize(("lane_use", "extra"), BAD_CLIPS)
def test_a_clip_needs_a_kind_a_camera_a_forward_window_and_an_expiry(owner_conn, lane_use, extra):
    store, lane, entry, _ = _case_parts(owner_conn)
    case = _case(owner_conn, entry, store)
    with pytest.raises(errors.CheckViolation):
        _clip(owner_conn, case, lane if lane_use == "lane" else None, **extra)


def test_app_user_can_work_with_cases_and_delete_only_expired_evidence_rows(app_conn, owner_conn):
    store, lane, entry, user = _case_parts(owner_conn)
    owner_conn.commit()
    case = _case(app_conn, entry, store)
    _clip(app_conn, case, lane)
    app_conn.execute("DELETE FROM evidence WHERE case_id = %s", (case,))
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM case_record WHERE case_id = %s", (case,))


def test_downgrade_to_0003_and_back(alembic_cfg, owner_url):
    with psycopg.connect(owner_url) as conn:
        store, lane, entry, _ = _case_parts(conn)
        case = _case(conn, entry, store)
        _clip(conn, case, lane)
    command.downgrade(alembic_cfg, "0003")
    with psycopg.connect(owner_url) as conn:
        columns = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name IN ('case_record', 'evidence')"
            ).fetchall()
        }
        assert not columns & {"store_id", "source", "outcome", "closed_at", "kind", "clip_start"}
        assert conn.execute(
            "SELECT count(*) FROM case_record WHERE case_id = %s", (case,)
        ).fetchone() == (1,)
        assert conn.execute(
            "SELECT count(*) FROM pg_proc WHERE proname = 'case_record_check_change'"
        ).fetchone() == (0,)
    command.upgrade(alembic_cfg, "head")
    with psycopg.connect(owner_url) as conn:
        row = conn.execute(
            "SELECT store_id, source FROM case_record WHERE case_id = %s", (case,)
        ).fetchone()
        assert row == (store, "sweep")  # an older case keeps its place and is called a sweep case
        assert conn.execute(
            "SELECT kind, clip_end > clip_start FROM evidence WHERE case_id = %s", (case,)
        ).fetchone() == ("pickup", True)
