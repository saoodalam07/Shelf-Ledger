"""A ready-made demo store to click through: `shelfledger-demo`.

    SHELFLEDGER_DEMO=1 shelfledger-demo [--url http://127.0.0.1:8000]

It makes a NEW store (nothing existing is touched), five users with random passwords that are
printed once and kept nowhere, five products on five racks, and one camera. Then the camera
tells a short story through the real signed-event API, exactly as a real camera would:

1. A customer takes Lays and Dairy Milk into trolley 1. The Lays are counted by themselves
   (the camera is sure). The Dairy Milk the camera is unsure about, so it waits for the cashier.
2. Someone leaves a Dairy Milk on the Surf rack: floor staff get a "wrong rack" alert.
3. Another customer takes a biscuit pack and walks to the exit with no bill: a "review needed"
   case is opened for a person to look at. Nothing is charged and nobody is accused.

It only runs when SHELFLEDGER_DEMO=1 is set, and only talks to this machine (http://127.0.0.1)
or an https address. Use it on a demo setup, never on a store you really run: it adds fake
users and fake data (the audit log keeps them forever, by design).

Needs APP_DATABASE_URL and IDENTITY_DATABASE_URL, like the API. Two-step sign-in must be off on
the API (the demo compose file does that); otherwise the admin cannot sign in here.
Exit codes: 0 done, 1 a step failed, 2 wrong setup.
"""

import argparse
import json
import os
import secrets
import sys
from base64 import urlsafe_b64encode
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from shelfledger.identity import IdentityService, connect_with, generate_device_keypair
from shelfledger.identity.errors import IdentityError
from shelfledger.identity.passwords import generate_temporary_password
from shelfledger.ops import catalog
from shelfledger.vision import events
from shelfledger.vision.sender import (
    DeviceClient,
    SenderError,
    TransportError,
    UrllibTransport,
    check_base_url,
)

DEFAULT_URL = "http://127.0.0.1:8000"
ROLES = ("cashier", "floor_staff", "manager", "reviewer")

PRODUCTS = (  # barcode suffix, name, price, rack, opening stock
    ("01", "Lays Masala 30g", "30.00", "R1", 24),
    ("02", "Dairy Milk 40g", "120.00", "R2", 12),
    ("03", "Surf Excel 500g", "310.00", "R3", 10),
    ("04", "Biscuit Pack", "45.00", "R4", 20),
    ("05", "Milk 1L", "280.00", "R5", 15),
)


class DemoError(Exception):
    """A step of the demo did not work; the message says which one."""


@dataclass(frozen=True)
class DemoResult:
    store_id: str
    users: dict[str, tuple[str, str]]  # role -> (username, password)
    trolley_no: int
    case_opened: bool
    alert_opened: bool
    cart_units: int
    cart_needs_check: int


def demo_enabled(env: dict[str, str] | None = None) -> bool:
    return (os.environ if env is None else env).get("SHELFLEDGER_DEMO") == "1"


class _Http:
    """JSON over the hardened transport (no redirects, bounded answers, TLS checked)."""

    def __init__(self, base_url: str, transport: UrllibTransport | None = None) -> None:
        self.base = check_base_url(base_url)
        self._t = transport or UrllibTransport()

    def call(self, method: str, path: str, payload: dict | None = None, token: str | None = None):
        headers = {"Accept": "application/json"}
        body = None
        if payload is not None:
            body = json.dumps(payload).encode()
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            return self._t.request(method, self.base + path, headers, body, 10.0)
        except TransportError:
            raise DemoError(
                f"Cannot reach the server at {self.base}. Is the API running?"
            ) from None


def _need(response, step: str, ok: tuple[int, ...] = (200, 201, 204)) -> dict:
    if response.status not in ok:
        detail = ""
        if response.body:
            detail = str(response.body.get("code") or response.body.get("error") or "")[:60]
        raise DemoError(f"{step} failed (HTTP {response.status} {detail}).".replace(" )", ")"))
    return response.body or {}


def run_demo(
    app_url: str,
    identity_url: str,
    base_url: str = DEFAULT_URL,
    *,
    transport: UrllibTransport | None = None,
    out=print,
) -> DemoResult:
    http = _Http(base_url, transport)
    _need(http.call("GET", "/readyz"), "Checking the server")

    tag = secrets.token_hex(3)
    store_id = f"demo-{tag}"
    passwords = {"admin": generate_temporary_password(f"admin-{tag}")}
    users = {"admin": (f"admin-{tag}", passwords["admin"])}
    try:
        IdentityService(connect_with(identity_url)).bootstrap_admin(
            username=users["admin"][0], password=passwords["admin"], store_id=store_id
        )
    except IdentityError as error:
        raise DemoError(f"Could not create the demo admin: {error}") from None

    login = _need(
        http.call(
            "POST",
            "/v1/auth/login",
            {"username": users["admin"][0], "password": passwords["admin"]},
        ),
        "Admin sign-in",
    )
    if login["user"]["pending"]:
        raise DemoError(
            "The admin has to finish two-step sign-in first, so the demo cannot go on. "
            "Start the API with two-step sign-in off (docker-compose.demo.yml does this)."
        )
    token = login["token"]

    for role in ROLES:
        name, password = f"{role.replace('_', '-')}-{tag}", generate_temporary_password(role)
        _need(
            http.call(
                "POST",
                "/v1/admin/users",
                {
                    "username": name,
                    "password": password,
                    "role": role,
                    "temporary_password": False,
                },
                token,
            ),
            f"Creating the {role}",
        )
        users[role] = (name, password)

    private, public = generate_device_keypair()
    registered = _need(
        http.call(
            "POST",
            "/v1/admin/devices",
            {
                "name": f"demo-camera-{tag}",
                "device_type": "camera",
                "public_key": urlsafe_b64encode(public).decode().rstrip("="),
            },
            token,
        ),
        "Registering the camera",
    )
    camera = DeviceClient(http.base, UUID(registered["device_id"]), private, transport=transport)

    lines = ["barcode,name,price,rack,opening_stock"] + [
        f"D{tag}{suffix},{name},{price},{rack},{stock}"
        for suffix, name, price, rack, stock in PRODUCTS
    ]
    try:
        catalog.import_catalog(
            connect_with(app_url), store_id, catalog.parse_csv("\n".join(lines) + "\n")
        )
    except catalog.CatalogError as error:
        raise DemoError(f"Could not load the products: {error}") from None
    shelf = {i["name"]: i for i in catalog.list_catalog(connect_with(app_url), store_id)}
    lays, choc, surf, biscuit = (
        shelf[n] for n in ("Lays Masala 30g", "Dairy Milk 40g", "Surf Excel 500g", "Biscuit Pack")
    )

    cashier = _need(
        http.call(
            "POST",
            "/v1/auth/login",
            {"username": users["cashier"][0], "password": users["cashier"][1]},
        ),
        "Cashier sign-in",
    )["token"]
    trolley = 1
    cart_id = _need(
        http.call("POST", "/v1/carts", {"trolley_no": trolley}, cashier), "Opening trolley 1"
    )["cart_id"]

    def send(event: events.OutEvent, step: str) -> dict:
        return _need(camera.post(event.payload), step, ok=(200,))

    def now() -> datetime:
        return datetime.now(UTC)

    # 1. an honest-looking trip: Lays sure, Dairy Milk unsure
    buyer = UUID(send(events.track_open(now()), "Camera: new person")["track_id"])
    linked = send(events.cart_link_track(trolley, buyer, now()), "Camera: person pushes trolley 1")
    if not linked.get("accepted"):
        raise DemoError("The trolley did not accept the camera's link. Something is wrong.")
    send(
        events.shelf_count(UUID(lays["lane_id"]), now(), 24, 22, 0.95, [(buyer, 0.9)], now()),
        "Camera: Lays leave their rack",
    )
    send(
        events.cart_add(trolley, UUID(lays["sku_id"]), 2, 0.97, None, now()),
        "Camera: 2 Lays in the trolley",
    )
    send(
        events.shelf_count(UUID(choc["lane_id"]), now(), 12, 11, 0.9, [(buyer, 0.9)], now()),
        "Camera: Dairy Milk leaves its rack",
    )
    send(
        events.cart_add(trolley, UUID(choc["sku_id"]), 1, 0.55, None, now()),
        "Camera: unsure about one product",
    )

    # 2. a Dairy Milk left on the Surf rack
    sighting = send(
        events.shelf_sighting(UUID(surf["lane_id"]), UUID(choc["sku_id"]), 1, None, now()),
        "Camera: product on the wrong rack",
    )

    # 3. a biscuit pack leaves with nobody billing it
    walker = UUID(send(events.track_open(now()), "Camera: another person")["track_id"])
    send(
        events.shelf_count(UUID(biscuit["lane_id"]), now(), 20, 19, 0.95, [(walker, 0.9)], now()),
        "Camera: biscuits leave their rack",
    )
    crossing = send(
        events.line_crossing(walker, "exit", "outbound", now(), now()),
        "Camera: person at the exit",
    )

    view = _need(http.call("GET", f"/v1/carts/{cart_id}", token=cashier), "Reading the trolley")
    result = DemoResult(
        store_id=store_id,
        users=users,
        trolley_no=trolley,
        case_opened=bool(crossing.get("review_opened")),
        alert_opened=bool(sighting.get("is_new")),
        cart_units=int(view.get("units", 0)),
        cart_needs_check=int(view.get("needs_check", 0)),
    )
    if not (result.case_opened and result.alert_opened and result.cart_needs_check == 1):
        raise DemoError("The story did not end the way it should. Something is wrong.")
    _print_summary(result, http.base, out)
    return result


def _print_summary(result: DemoResult, base: str, out) -> None:
    out(f"\nDemo store: {result.store_id}")
    out(f"Open {base}/ in a browser and sign in. The passwords are shown only now:\n")
    for role, (name, password) in result.users.items():
        out(f"  {role:<12} {name:<22} {password}")
    out(
        "\nWhat to look at:\n"
        f"  cashier      trolley {result.trolley_no}: {result.cart_units} unit(s) counted, "
        f"{result.cart_needs_check} line waiting for you to confirm or fix\n"
        "  floor_staff  one 'wrong rack' alert: a Dairy Milk on the Surf rack\n"
        "  reviewer     one 'review needed' case: a biscuit pack left without a bill\n"
        "  manager      the same cases, the stock and the ledger\n"
        "  admin        users and cameras\n"
    )


def main(argv: list[str] | None = None, *, transport: UrllibTransport | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="shelfledger-demo",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--url", default=DEFAULT_URL, help=f"the API (default {DEFAULT_URL})")
    args = parser.parse_args(argv)
    if not demo_enabled():
        print(
            "Error: the demo adds fake users and data. Set SHELFLEDGER_DEMO=1 to run it, "
            "and only on a demo setup.",
            file=sys.stderr,
        )
        return 2
    app_url, identity_url = (
        os.environ.get("APP_DATABASE_URL"),
        os.environ.get("IDENTITY_DATABASE_URL"),
    )
    if not app_url or not identity_url:
        print(
            "Error: APP_DATABASE_URL and IDENTITY_DATABASE_URL must both be set.", file=sys.stderr
        )
        return 2
    try:
        run_demo(app_url, identity_url, args.url, transport=transport)
    except SenderError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2
    except DemoError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
