"""products.json: the products you test with, each with a fixed ID.

The camera works with product IDs (UUIDs), not names. This file is the one place where a name
you recognise ("Dairy Milk") is tied to the ID the settings, the photo folders and the truth file
all use. It is made once and only ever added to, so an ID never changes under you.
"""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID, uuid4

from shelfledger.testkit.common import KitError, clean_name, write_text_atomic

MAX_PRODUCTS = 500
MAX_FILE_BYTES = 256 * 1024
_VERSION = 1


def _key(name: str) -> str:
    return name.casefold()


def slug(name: str) -> str:
    """A product name as the short, safe class name a detector is trained with: lower case,
    letters and digits, words joined by a dash ("Nimcos Salty Sticks" -> "nimcos-salty-sticks")."""
    import re

    return re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-")


def load_products(path: str | Path) -> dict[str, UUID]:
    """name -> ID, in the order they were added."""
    p = Path(path)
    try:
        size = p.stat().st_size
        raw = p.read_bytes() if size <= MAX_FILE_BYTES else b""
    except FileNotFoundError:
        raise KitError(
            f"{p.name} was not found. Make it with: shelfledger-testkit products add"
        ) from None
    except OSError:
        raise KitError(f"{p.name} cannot be read.") from None
    if size > MAX_FILE_BYTES:
        raise KitError(f"{p.name} is too large.")
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:  # includes a file that is not UTF-8 text
        raise KitError(f"{p.name} is not valid JSON.") from None
    if not isinstance(data, dict) or data.get("version") != _VERSION:
        raise KitError(f"{p.name} is not a products file this kit made.")
    rows = data.get("products")
    if not isinstance(rows, list) or len(rows) > MAX_PRODUCTS:
        raise KitError(f"{p.name} has no usable product list.")
    out: dict[str, UUID] = {}
    seen_keys: set[str] = set()
    seen_ids: set[UUID] = set()
    for n, row in enumerate(rows, start=1):
        if not isinstance(row, dict) or set(row) != {"name", "sku_id"}:
            raise KitError(f"{p.name}: product {n} must have exactly a name and a sku_id.")
        name = clean_name(row["name"], f"product {n} name")
        try:
            sku = UUID(str(row["sku_id"]))
        except ValueError:
            raise KitError(f"{p.name}: product {n} has a sku_id that is not a UUID.") from None
        if _key(name) in seen_keys:
            raise KitError(f'{p.name}: "{name}" is listed twice.')
        if sku in seen_ids:
            raise KitError(f"{p.name}: two products share one sku_id.")
        seen_keys.add(_key(name))
        seen_ids.add(sku)
        out[name] = sku
    return out


def save_products(path: str | Path, products: dict[str, UUID]) -> None:
    body = {
        "version": _VERSION,
        "products": [{"name": n, "sku_id": str(u)} for n, u in products.items()],
    }
    write_text_atomic(Path(path), json.dumps(body, indent=2, ensure_ascii=False) + "\n")


def add_products(products: dict[str, UUID], names: list[str]) -> list[str]:
    """Add the names that are new (a name is the same whatever its capital letters). Returns the
    names that were added; the ones already there keep their ID."""
    added: list[str] = []
    known = {_key(n) for n in products}
    for raw in names:
        name = clean_name(raw, "product name")
        if _key(name) in known:
            continue
        if len(products) >= MAX_PRODUCTS:
            raise KitError(f"At most {MAX_PRODUCTS} products.")
        products[name] = uuid4()
        known.add(_key(name))
        added.append(name)
    return added


def find_product(products: dict[str, UUID], name: str) -> tuple[str, UUID]:
    """The product called `name` (capital letters do not matter), or an error that lists the
    names that do exist, so a typo is easy to spot."""
    wanted = _key(" ".join(str(name).split()))
    for known, sku in products.items():
        if _key(known) == wanted:
            return known, sku
    listing = ", ".join(products) or "none yet"
    raise KitError(f'No product called "{name}". Products: {listing}.')
