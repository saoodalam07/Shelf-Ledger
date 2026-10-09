"""Products and racks from a CSV file: `shelfledger-catalog`.

    shelfledger-catalog import products.csv --store s1 [--dry-run]   (use - to read standard input)
    shelfledger-catalog list --store s1 [--json]

CSV columns (first line is the header, any order):
    barcode, name, price                (required)
    rack, opening_stock                 (optional: a rack gives the product a lane in the store)

Rules, so a typing mistake cannot hurt:
- Everything is checked before anything is written, and written in one go: all or nothing.
- Running the same file again changes nothing. A changed name or price is updated (and audited).
- The opening stock of a lane is the starting point of the ledger arithmetic, so it is never
  rewritten silently: a different number for an existing lane is reported and left alone.
- One rack holds one product of a store; the same rack with another product is refused.
- Every run that changes something leaves a row in the audit log.

The database URL comes from APP_DATABASE_URL (the app's own role); no password is typed here.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import psycopg

from shelfledger.identity import audit
from shelfledger.identity.db import ConnectionFactory, connect_with

MAX_FILE_BYTES = 1_000_000
MAX_ROWS = 10_000
MAX_STOCK = 1_000_000
BOM = chr(0xFEFF)
MAX_PRICE = Decimal("9999999999.99")

_CODE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_RACK = re.compile(r"^[A-Za-z0-9._-]{1,32}$")
_STORE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_REQUIRED = ("barcode", "name", "price")
_OPTIONAL = ("rack", "opening_stock")


class CatalogError(Exception):
    """The file or the request is wrong; the message says where."""


@dataclass(frozen=True)
class Row:
    line: int
    barcode: str
    name: str
    price: Decimal
    rack: str | None
    opening_stock: int | None


@dataclass(frozen=True)
class Outcome:
    line: int
    barcode: str
    sku: str  # "created" | "updated" | "unchanged"
    lane: str  # "created" | "unchanged" | "kept" | "none"
    note: str = ""


def check_store(store_id: str) -> str:
    if not _STORE.match(store_id or ""):
        raise CatalogError("Store name may use letters, digits, '.', '_' and '-' (up to 64).")
    return store_id


def parse_csv(text: str) -> list[Row]:
    if len(text.encode("utf-8")) > MAX_FILE_BYTES:
        raise CatalogError(f"File is bigger than {MAX_FILE_BYTES} bytes.")
    text = text.removeprefix(BOM)  # Excel adds this mark in front
    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration:
        raise CatalogError("File is empty.") from None
    except csv.Error as error:
        raise CatalogError(f"Not a readable CSV file: {error}") from None
    names = [h.strip().lower() for h in header]
    unknown = [n for n in names if n not in _REQUIRED + _OPTIONAL]
    if unknown:
        raise CatalogError(f"Unknown column(s): {', '.join(unknown)}.")
    if len(set(names)) != len(names):
        raise CatalogError("A column name is repeated in the header.")
    missing = [n for n in _REQUIRED if n not in names]
    if missing:
        raise CatalogError(f"Missing column(s): {', '.join(missing)}.")
    rows: list[Row] = []
    seen: dict[str, int] = {}
    racks: dict[str, tuple[int, str]] = {}
    try:
        for record in reader:
            line = reader.line_num
            if not any(cell.strip() for cell in record):
                continue  # blank line
            if len(record) != len(names):
                raise CatalogError(
                    f"Line {line}: expected {len(names)} columns, got {len(record)}."
                )
            cells = {n: c.strip() for n, c in zip(names, record, strict=True)}
            row = _row(line, cells)
            if row.barcode in seen:
                raise CatalogError(
                    f"Line {line}: barcode {row.barcode} is already on line {seen[row.barcode]}."
                )
            seen[row.barcode] = line
            if row.rack is not None:
                if row.rack in racks and racks[row.rack][1] != row.barcode:
                    raise CatalogError(
                        f"Line {line}: rack {row.rack} already holds another product "
                        f"(line {racks[row.rack][0]}). One rack holds one product."
                    )
                racks[row.rack] = (line, row.barcode)
            rows.append(row)
            if len(rows) > MAX_ROWS:
                raise CatalogError(f"More than {MAX_ROWS} products in one file.")
    except csv.Error as error:
        raise CatalogError(f"Not a readable CSV file: {error}") from None
    if not rows:
        raise CatalogError("The file has a header but no products.")
    return rows


def _row(line: int, cells: dict[str, str]) -> Row:
    def bad(what: str) -> CatalogError:
        return CatalogError(f"Line {line}: {what}")

    barcode = cells["barcode"]
    if not _CODE.match(barcode):
        raise bad("barcode may use letters, digits, '.', '_' and '-' (1 to 64).")
    name = cells["name"]
    if not name or len(name) > 120 or any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise bad("name must be 1 to 120 characters, with no control characters.")
    try:
        price = Decimal(cells["price"])
    except InvalidOperation:
        raise bad(f"price {cells['price']!r} is not a number.") from None
    if not price.is_finite() or price < 0 or price > MAX_PRICE:
        raise bad("price must be a normal amount of 0 or more.")
    if price != price.quantize(Decimal("0.01")):
        raise bad("price may have at most 2 decimals.")
    rack = cells.get("rack") or None
    if rack is not None and not _RACK.match(rack):
        raise bad("rack may use letters, digits, '.', '_' and '-' (1 to 32).")
    stock_text = cells.get("opening_stock") or None
    stock = None
    if stock_text is not None:
        if not stock_text.isascii() or not stock_text.isdigit() or int(stock_text) > MAX_STOCK:
            raise bad(f"opening_stock must be a whole number from 0 to {MAX_STOCK}.")
        stock = int(stock_text)
        if rack is None:
            raise bad("opening_stock needs a rack.")
    if rack is not None and stock is None:
        stock = 0
    return Row(line, barcode, name, price.quantize(Decimal("0.01")), rack, stock)


def lock_key(store_id: str) -> int:
    """The number that makes imports of one store wait for each other."""
    digest = hashlib.sha256(f"catalog:{store_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1  # fits a signed 64-bit number


def import_catalog(
    connect: ConnectionFactory, store_id: str, rows: list[Row], *, dry_run: bool = False
) -> list[Outcome]:
    check_store(store_id)
    outcomes: list[Outcome] = []
    try:
        with connect() as conn:
            # one import per store at a time: two at once could both see a rack as free
            conn.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key(store_id),))
            for row in rows:
                outcomes.append(_apply(conn, store_id, row))
            changed = [o for o in outcomes if "created" in (o.sku, o.lane) or o.sku == "updated"]
            if dry_run:
                conn.rollback()
            elif changed:
                audit.record(
                    conn,
                    action="catalog.import",
                    object=f"store:{store_id}",
                    reason=(
                        f"rows={len(rows)} sku_created={_count(outcomes, 'sku', 'created')} "
                        f"sku_updated={_count(outcomes, 'sku', 'updated')} "
                        f"lane_created={_count(outcomes, 'lane', 'created')}"
                    ),
                )
    except psycopg.errors.UniqueViolation:
        raise CatalogError(
            "Someone changed the catalog at the same moment. Nothing was saved; run it again."
        ) from None
    return outcomes


def _count(outcomes: list[Outcome], field: str, value: str) -> int:
    return sum(1 for o in outcomes if getattr(o, field) == value)


def _apply(conn: psycopg.Connection, store_id: str, row: Row) -> Outcome:
    found = conn.execute(
        "SELECT sku_id, name, price FROM sku WHERE barcode = %s FOR UPDATE", (row.barcode,)
    ).fetchone()
    if found is None:
        sku_id = conn.execute(
            "INSERT INTO sku (barcode, name, price) VALUES (%s, %s, %s) RETURNING sku_id",
            (row.barcode, row.name, row.price),
        ).fetchone()[0]
        sku = "created"
    else:
        sku_id, old_name, old_price = found
        if old_name == row.name and old_price == row.price:
            sku = "unchanged"
        else:
            conn.execute(
                "UPDATE sku SET name = %s, price = %s WHERE sku_id = %s",
                (row.name, row.price, sku_id),
            )
            audit.record(
                conn,
                action="catalog.sku.update",
                object=f"sku:{sku_id}",
                reason=f"{old_name!r} {old_price} -> {row.name!r} {row.price}",
            )
            sku = "updated"
    if row.rack is None:
        return Outcome(row.line, row.barcode, sku, "none")
    lane = conn.execute(
        "SELECT sku_id, opening_stock FROM lane WHERE store_id = %s AND rack_id = %s "
        "ORDER BY created_at LIMIT 1",
        (store_id, row.rack),
    ).fetchone()
    if lane is None:
        conn.execute(
            "INSERT INTO lane (store_id, rack_id, sku_id, opening_stock) VALUES (%s, %s, %s, %s)",
            (store_id, row.rack, sku_id, row.opening_stock),
        )
        return Outcome(row.line, row.barcode, sku, "created")
    if lane[0] != sku_id:
        raise CatalogError(
            f"Line {row.line}: rack {row.rack} of store {store_id} already holds another product."
        )
    if lane[1] != row.opening_stock:
        return Outcome(
            row.line,
            row.barcode,
            sku,
            "kept",
            f"rack {row.rack} already starts at {lane[1]}, not changed to {row.opening_stock}",
        )
    return Outcome(row.line, row.barcode, sku, "unchanged")


def list_catalog(connect: ConnectionFactory, store_id: str) -> list[dict]:
    """Every product with its rack lane(s) in a store; products without a lane here are left out."""
    check_store(store_id)
    with connect() as conn:
        rows = conn.execute(
            "SELECT s.sku_id, s.barcode, s.name, s.price, l.lane_id, l.rack_id, l.opening_stock "
            "FROM lane l JOIN sku s ON s.sku_id = l.sku_id WHERE l.store_id = %s "
            "ORDER BY l.rack_id, s.barcode",
            (store_id,),
        ).fetchall()
    return [
        {
            "sku_id": str(r[0]),
            "barcode": r[1],
            "name": r[2],
            "price": str(r[3]),
            "lane_id": str(r[4]),
            "rack": r[5],
            "opening_stock": r[6],
        }
        for r in rows
    ]


def _read_file(path: str) -> str:
    if path == "-":  # standard input, so a container can be fed from the host
        raw = sys.stdin.buffer.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise CatalogError(f"File is bigger than {MAX_FILE_BYTES} bytes.")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            raise CatalogError("File is not UTF-8 text. Save it as 'CSV UTF-8'.") from None
    target = Path(path)
    try:
        if target.stat().st_size > MAX_FILE_BYTES:
            raise CatalogError(f"File is bigger than {MAX_FILE_BYTES} bytes.")
        return target.read_text(encoding="utf-8")
    except OSError as error:
        raise CatalogError(f"Cannot read {path}: {error.strerror or error}") from None
    except UnicodeDecodeError:
        raise CatalogError("File is not UTF-8 text. Save it as 'CSV UTF-8'.") from None


def main(argv: list[str] | None = None, *, connect: ConnectionFactory | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shelfledger-catalog",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    imp = sub.add_parser("import", help="add or update products (and racks) from a CSV file")
    imp.add_argument("file")
    imp.add_argument("--store", required=True)
    imp.add_argument("--dry-run", action="store_true", help="check everything, save nothing")
    lst = sub.add_parser("list", help="show the products and racks of a store")
    lst.add_argument("--store", required=True)
    lst.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    if connect is None:
        url = os.environ.get("APP_DATABASE_URL")
        if not url:
            print("Error: APP_DATABASE_URL is not set.", file=sys.stderr)
            return 2
        connect = connect_with(url)
    try:
        if args.command == "import":
            rows = parse_csv(_read_file(args.file))
            outcomes = import_catalog(connect, args.store, rows, dry_run=args.dry_run)
            for o in outcomes:
                extra = f"  ({o.note})" if o.note else ""
                print(f"line {o.line}: {o.barcode}  product {o.sku}, rack {o.lane}{extra}")
            tail = " (dry run: nothing saved)" if args.dry_run else ""
            print(f"{len(outcomes)} row(s) checked{tail}.")
            return 0
        items = list_catalog(connect, args.store)
        if args.json:
            print(json.dumps(items, indent=2))
        else:
            for i in items:
                print(
                    f"{i['rack']:<8} {i['barcode']:<16} {i['price']:>9}  "
                    f"stock {i['opening_stock']:<5} {i['name']}\n"
                    f"         sku_id={i['sku_id']}  lane_id={i['lane_id']}"
                )
            print(f"{len(items)} lane(s) in store {args.store}.")
        return 0
    except CatalogError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except psycopg.OperationalError:
        print(
            "Error: cannot reach the database. Is it running, and is the URL right?",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
