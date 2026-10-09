"""The catalog tool: strict reading of the file, all-or-nothing saving, safe repeats."""

import json
import uuid
from decimal import Decimal

import pytest

from shelfledger.identity import connect_with
from shelfledger.ops import catalog
from shelfledger.ops.catalog import CatalogError


def code() -> str:
    return "T" + uuid.uuid4().hex[:12]


def csv_text(*lines: str, header: str = "barcode,name,price,rack,opening_stock") -> str:
    return "\n".join([header, *lines]) + "\n"


# ----------------------------------------------------------------- reading the file


def test_reads_a_good_file():
    rows = catalog.parse_csv(csv_text("111,Lays Masala,50.5,R1,24", "222,Surf,300,R2,10"))
    assert [r.barcode for r in rows] == ["111", "222"]
    assert rows[0].price == Decimal("50.50")
    assert rows[0].rack == "R1" and rows[0].opening_stock == 24
    assert rows[1].price == Decimal("300.00")


def test_header_is_case_and_space_tolerant_and_excel_mark_is_ignored():
    rows = catalog.parse_csv(chr(0xFEFF) + " Barcode , NAME,Price\n1,A,1\n")
    assert rows[0].rack is None and rows[0].opening_stock is None


def test_rack_without_stock_means_zero():
    rows = catalog.parse_csv("barcode,name,price,rack\n1,A,1,R1\n")
    assert rows[0].opening_stock == 0


def test_blank_lines_are_skipped():
    rows = catalog.parse_csv("barcode,name,price\n\n1,A,1\n,,\n")
    assert len(rows) == 1


@pytest.mark.parametrize(
    "text, fragment",
    [
        ("", "empty"),
        ("barcode,name,price\n", "no products"),
        ("barcode,name\n1,A\n", "Missing column"),
        ("barcode,name,price,colour\n1,A,1,red\n", "Unknown column"),
        ("barcode,name,price,price\n1,A,1,1\n", "repeated"),
        ("barcode,name,price\n1,A\n", "expected 3 columns"),
        ("barcode,name,price\n1,A,1,9\n", "expected 3 columns"),
        ("barcode,name,price\n a b ,A,1\n", "barcode"),
        ("barcode,name,price\n,A,1\n", "barcode"),
        ("barcode,name,price\n" + "9" * 65 + ",A,1\n", "barcode"),
        ("barcode,name,price\n1,,1\n", "name"),
        ("barcode,name,price\n1," + "x" * 121 + ",1\n", "name"),
        ("barcode,name,price\n1,bad\x07name,1\n", "name"),
        ("barcode,name,price\n1,A,abc\n", "not a number"),
        ("barcode,name,price\n1,A,-1\n", "price"),
        ("barcode,name,price\n1,A,NaN\n", "price"),
        ("barcode,name,price\n1,A,Infinity\n", "price"),
        ("barcode,name,price\n1,A,1.005\n", "2 decimals"),
        ("barcode,name,price\n1,A,99999999999\n", "price"),
        ("barcode,name,price,rack\n1,A,1,bad rack\n", "rack"),
        ("barcode,name,price,rack,opening_stock\n1,A,1,R1,-3\n", "opening_stock"),
        ("barcode,name,price,rack,opening_stock\n1,A,1,R1,2.5\n", "opening_stock"),
        ("barcode,name,price,rack,opening_stock\n1,A,1,R1,1000001\n", "opening_stock"),
        ("barcode,name,price,rack,opening_stock\n1,A,1,R1,٣\n", "opening_stock"),
        ("barcode,name,price,rack,opening_stock\n1,A,1,,5\n", "needs a rack"),
        ("barcode,name,price\n1,A,1\n1,B,2\n", "already on line 2"),
        ("barcode,name,price,rack\n1,A,1,R1\n2,B,2,R1\n", "One rack holds one product"),
    ],
)
def test_bad_files_are_refused_with_a_clear_message(text, fragment):
    with pytest.raises(CatalogError) as error:
        catalog.parse_csv(text)
    assert fragment in str(error.value)


def test_bad_line_is_named():
    with pytest.raises(CatalogError, match="Line 3"):
        catalog.parse_csv("barcode,name,price\n1,A,1\n2,B,oops\n")


def test_too_big_file_is_refused():
    with pytest.raises(CatalogError, match="bigger"):
        catalog.parse_csv("barcode,name,price\n" + "1,A,1\n" * 300_000)


def test_too_many_rows_is_refused(monkeypatch):
    monkeypatch.setattr(catalog, "MAX_ROWS", 3)
    text = "barcode,name,price\n" + "".join(f"{i},A,1\n" for i in range(4))
    with pytest.raises(CatalogError, match="More than 3"):
        catalog.parse_csv(text)


def test_unbalanced_quote_is_refused_not_crashed():
    with pytest.raises(CatalogError):
        catalog.parse_csv('barcode,name,price\n1,"A,1\n')


def test_same_rack_with_same_product_twice_is_a_duplicate_barcode():
    with pytest.raises(CatalogError, match="already on line"):
        catalog.parse_csv("barcode,name,price,rack\n1,A,1,R1\n1,A,1,R1\n")


@pytest.mark.parametrize("bad", ["", "a b", "x" * 65, "a/b", "a;b", "é"])
def test_store_name_is_checked(bad):
    with pytest.raises(CatalogError):
        catalog.check_store(bad)


# ----------------------------------------------------------------- saving


@pytest.fixture
def connect(migrated, app_url):
    return connect_with(app_url)


def db_one(connect, sql, params=()):
    with connect() as conn:
        return conn.execute(sql, params).fetchone()


def audit_count(connect, action):
    return db_one(connect, "SELECT count(*) FROM audit_log WHERE action = %s", (action,))[0]


def test_import_creates_products_and_lanes(connect, store):
    a, b = code(), code()
    rows = catalog.parse_csv(csv_text(f"{a},Lays,50,R1,24", f"{b},Surf,300.50,R2,0"))
    out = catalog.import_catalog(connect, store, rows)
    assert [(o.sku, o.lane) for o in out] == [("created", "created")] * 2
    assert db_one(connect, "SELECT name, price FROM sku WHERE barcode=%s", (b,)) == (
        "Surf",
        Decimal("300.50"),
    )
    assert db_one(
        connect, "SELECT count(*), sum(opening_stock) FROM lane WHERE store_id=%s", (store,)
    ) == (2, 24)


def test_importing_the_same_file_again_changes_nothing(connect, store):
    rows = catalog.parse_csv(csv_text(f"{code()},Lays,50,R1,24"))
    catalog.import_catalog(connect, store, rows)
    before = audit_count(connect, "catalog.import")
    out = catalog.import_catalog(connect, store, rows)
    assert [(o.sku, o.lane) for o in out] == [("unchanged", "unchanged")]
    assert audit_count(connect, "catalog.import") == before  # nothing changed, nothing audited
    assert db_one(connect, "SELECT count(*) FROM lane WHERE store_id=%s", (store,))[0] == 1


def test_changed_price_is_updated_and_audited(connect, store):
    c = code()
    catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{c},Lays,50,R1,5")))
    before = audit_count(connect, "catalog.sku.update")
    out = catalog.import_catalog(
        connect, store, catalog.parse_csv(csv_text(f"{c},Lays Big,60,R1,5"))
    )
    assert out[0].sku == "updated"
    assert db_one(connect, "SELECT name, price FROM sku WHERE barcode=%s", (c,)) == (
        "Lays Big",
        Decimal("60.00"),
    )
    assert audit_count(connect, "catalog.sku.update") == before + 1
    reason = db_one(
        connect,
        "SELECT reason FROM audit_log WHERE action='catalog.sku.update' ORDER BY log_id DESC",
    )[0]
    assert "50.00" in reason and "60.00" in reason


def test_opening_stock_of_an_existing_lane_is_never_rewritten(connect, store):
    c = code()
    catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{c},Lays,50,R1,5")))
    out = catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{c},Lays,50,R1,99")))
    assert out[0].lane == "kept" and "5" in out[0].note and "99" in out[0].note
    assert db_one(connect, "SELECT opening_stock FROM lane WHERE store_id=%s", (store,))[0] == 5


def test_a_rack_cannot_switch_to_another_product(connect, store):
    catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{code()},Lays,50,R1,5")))
    with pytest.raises(CatalogError, match="already holds another product"):
        catalog.import_catalog(
            connect, store, catalog.parse_csv(csv_text(f"{code()},Surf,60,R1,5"))
        )


def test_failure_in_the_middle_saves_nothing(connect, store):
    good, other = code(), code()
    catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{other},Lays,50,R1,5")))
    new_rows = catalog.parse_csv(
        csv_text(f"{good},New thing,10,R2,3", f"{code()},Clash,10,R1,3")  # R1 is taken
    )
    with pytest.raises(CatalogError):
        catalog.import_catalog(connect, store, new_rows)
    assert db_one(connect, "SELECT count(*) FROM sku WHERE barcode=%s", (good,))[0] == 0
    assert db_one(connect, "SELECT count(*) FROM lane WHERE store_id=%s", (store,))[0] == 1


def test_dry_run_saves_and_audits_nothing(connect, store):
    c = code()
    before = audit_count(connect, "catalog.import")
    out = catalog.import_catalog(
        connect, store, catalog.parse_csv(csv_text(f"{c},Lays,50,R1,5")), dry_run=True
    )
    assert out[0].sku == "created"
    assert db_one(connect, "SELECT count(*) FROM sku WHERE barcode=%s", (c,))[0] == 0
    assert audit_count(connect, "catalog.import") == before


def test_import_is_audited_with_counts(connect, store):
    before = audit_count(connect, "catalog.import")
    catalog.import_catalog(
        connect, store, catalog.parse_csv(csv_text(f"{code()},A,1,R1,1", f"{code()},B,2,R2,1"))
    )
    assert audit_count(connect, "catalog.import") == before + 1
    reason, obj = db_one(
        connect,
        "SELECT reason, object FROM audit_log WHERE action='catalog.import' ORDER BY log_id DESC",
    )
    assert obj == f"store:{store}"
    assert "sku_created=2" in reason and "lane_created=2" in reason


def test_a_product_without_a_rack_gets_no_lane(connect, store):
    c = code()
    out = catalog.import_catalog(
        connect, store, catalog.parse_csv(f"barcode,name,price\n{c},Milk,20\n")
    )
    assert (out[0].sku, out[0].lane) == ("created", "none")
    assert catalog.list_catalog(connect, store) == []


def test_same_product_can_stand_in_two_stores(connect, store):
    c = code()
    other = store + "-b"
    catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{c},Lays,50,R1,5")))
    out = catalog.import_catalog(connect, other, catalog.parse_csv(csv_text(f"{c},Lays,50,R1,7")))
    assert (out[0].sku, out[0].lane) == ("unchanged", "created")


def test_hostile_text_is_stored_as_plain_text(connect, store):
    c = code()
    name = "x'); DROP TABLE sku;--"
    catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f'{c},"{name}",1,R1,1')))
    assert db_one(connect, "SELECT name FROM sku WHERE barcode=%s", (c,))[0] == name


def test_list_gives_ids_for_the_camera_config(connect, store):
    a, b = code(), code()
    catalog.import_catalog(
        connect, store, catalog.parse_csv(csv_text(f"{b},Surf,300,R2,10", f"{a},Lays,50,R1,24"))
    )
    items = catalog.list_catalog(connect, store)
    assert [i["rack"] for i in items] == ["R1", "R2"]
    first = items[0]
    assert first["barcode"] == a and first["price"] == "50.00" and first["opening_stock"] == 24
    uuid.UUID(first["sku_id"])
    uuid.UUID(first["lane_id"])


def test_list_is_limited_to_one_store(connect, store):
    catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{code()},A,1,R1,1")))
    assert catalog.list_catalog(connect, store + "-other") == []


# ----------------------------------------------------------------- the command line


def run(args, connect, capsys):
    status = catalog.main(args, connect=connect)
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def test_cli_import_and_list(tmp_path, connect, store, capsys):
    path = tmp_path / "p.csv"
    c = code()
    path.write_text(csv_text(f"{c},Lays,50,R1,24"), encoding="utf-8")
    status, out, _ = run(["import", str(path), "--store", store], connect, capsys)
    assert status == 0 and "product created, rack created" in out and "1 row(s) checked." in out
    status, out, _ = run(["list", "--store", store, "--json"], connect, capsys)
    assert status == 0 and json.loads(out)[0]["barcode"] == c
    status, out, _ = run(["list", "--store", store], connect, capsys)
    assert status == 0 and "lane_id=" in out and "1 lane(s)" in out


def test_cli_dry_run_says_so(tmp_path, connect, store, capsys):
    path = tmp_path / "p.csv"
    path.write_text(csv_text(f"{code()},Lays,50,R1,24"), encoding="utf-8")
    status, out, _ = run(["import", str(path), "--store", store, "--dry-run"], connect, capsys)
    assert status == 0 and "nothing saved" in out
    assert catalog.list_catalog(connect, store) == []


def test_cli_reports_file_problems_with_exit_1(tmp_path, connect, store, capsys):
    path = tmp_path / "p.csv"
    path.write_text("barcode,name,price\n1,A,oops\n", encoding="utf-8")
    status, _, err = run(["import", str(path), "--store", store], connect, capsys)
    assert status == 1 and err.startswith("Error: Line 2")
    status, _, err = run(["import", str(tmp_path / "nope.csv"), "--store", store], connect, capsys)
    assert status == 1 and "Cannot read" in err


def test_cli_refuses_a_file_that_is_not_utf8(tmp_path, connect, store, capsys):
    path = tmp_path / "p.csv"
    path.write_bytes(b"barcode,name,price\n1,Caf\xe9,1\n")
    status, _, err = run(["import", str(path), "--store", store], connect, capsys)
    assert status == 1 and "UTF-8" in err


def test_cli_refuses_a_bad_store_name(tmp_path, connect, capsys):
    path = tmp_path / "p.csv"
    path.write_text(csv_text(f"{code()},A,1,R1,1"), encoding="utf-8")
    status, _, err = run(["import", str(path), "--store", "bad name"], connect, capsys)
    assert status == 1 and "Store name" in err


def test_cli_needs_the_database_url(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("APP_DATABASE_URL", raising=False)
    path = tmp_path / "p.csv"
    path.write_text(csv_text("1,A,1,R1,1"), encoding="utf-8")
    assert catalog.main(["import", str(path), "--store", "s"]) == 2
    assert "APP_DATABASE_URL" in capsys.readouterr().err


def test_cli_unreachable_database_is_a_plain_message(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("APP_DATABASE_URL", "postgresql://u:p@127.0.0.1:1/x")
    path = tmp_path / "p.csv"
    path.write_text(csv_text("1,A,1,R1,1"), encoding="utf-8")
    assert catalog.main(["import", str(path), "--store", "s"]) == 2
    err = capsys.readouterr().err
    assert "cannot reach the database" in err and "u:p" not in err


def test_cli_reads_standard_input_with_a_dash(connect, store, capsys, monkeypatch):
    import io

    class Stdin:
        buffer = io.BytesIO(csv_text(f"{code()},Lays,50,R1,24").encode())

    monkeypatch.setattr("sys.stdin", Stdin)
    status, out, _ = run(["import", "-", "--store", store], connect, capsys)
    assert status == 0 and "1 row(s) checked." in out
    assert len(catalog.list_catalog(connect, store)) == 1


def test_cli_standard_input_problems_are_clean(connect, store, capsys, monkeypatch):
    import io

    class Stdin:
        buffer = io.BytesIO(b"barcode,name,price\n1,Caf\xe9,1\n")

    monkeypatch.setattr("sys.stdin", Stdin)
    status, _, err = run(["import", "-", "--store", store], connect, capsys)
    assert status == 1 and "UTF-8" in err

    class Big:
        buffer = io.BytesIO(b"x" * (catalog.MAX_FILE_BYTES + 5))

    monkeypatch.setattr("sys.stdin", Big)
    status, _, err = run(["import", "-", "--store", store], connect, capsys)
    assert status == 1 and "bigger" in err


def test_imports_of_one_store_wait_for_each_other(connect, store, app_url):
    """While another import of the same store holds the store's lock, this one must wait."""
    import threading

    import psycopg

    holder = psycopg.connect(app_url)
    holder.execute("SELECT pg_advisory_xact_lock(%s)", (catalog.lock_key(store),))
    finished = threading.Event()

    def work():
        catalog.import_catalog(connect, store, catalog.parse_csv(csv_text(f"{code()},A,1,R1,1")))
        finished.set()

    thread = threading.Thread(target=work)
    thread.start()
    try:
        assert not finished.wait(0.7)  # still waiting
        holder.rollback()  # lock released
        assert finished.wait(10)
    finally:
        holder.close()
        thread.join(10)
    assert len(catalog.list_catalog(connect, store)) == 1


def test_imports_of_other_stores_do_not_wait(connect, store, app_url):
    import psycopg

    holder = psycopg.connect(app_url)
    holder.execute("SELECT pg_advisory_xact_lock(%s)", (catalog.lock_key(store + "-x"),))
    try:
        out = catalog.import_catalog(
            connect, store, catalog.parse_csv(csv_text(f"{code()},A,1,R1,1"))
        )
        assert out[0].lane == "created"
    finally:
        holder.close()


def test_the_lock_number_fits_the_database_and_differs_per_store():
    a, b = catalog.lock_key("s1"), catalog.lock_key("s2")
    assert a != b and 0 <= a < 2**63 and catalog.lock_key("s1") == a
