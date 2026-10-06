"""Cart service: the live bill of a numbered trolley, from camera to payment.

Rules this module keeps (SRS M1):
- Nobody is charged for something a person has not looked at. A line the camera is sure about
  (High) counts by itself. A line it is not sure about, or cannot name, waits for the cashier,
  and the bill cannot be generated until every such line has been confirmed or fixed.
- A second witness guards the customer: if the cart holds more units of a product than the rack
  cameras say this customer took, those lines also wait for the cashier. The reverse (the racks
  saw more than the cart holds) is only a hint, because the exit-line check already covers it.
- The cashier can fix the bill but cannot hide a pick: removing or lowering a line needs a
  written reason, and the unbilled units stay in the ledger, so the exit line still alerts.
- A generated bill is frozen (the database enforces it). To change it, the cashier reopens it,
  and that is audited. A paid bill never changes.
- Payment is recorded together with the bill in one transaction: the bill, the cart turning
  Paid and the ledger clearing the customer's units all succeed or all fail. Paying twice is
  impossible.
- Hints are always worded as "check", never as an accusation. Anonymous track IDs never leave
  this module.
"""

import math
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from typing import NamedTuple
from uuid import UUID

import psycopg

from shelfledger.carts.errors import (
    CartConflict,
    EmptyCart,
    InvalidCartChange,
    InvalidInput,
    NeedsCheck,
    UnknownCart,
    UnknownLine,
    UnknownProduct,
)
from shelfledger.carts.models import (
    BillLine,
    BillView,
    CameraResult,
    CartSettings,
    CartState,
    CartSummary,
    CartView,
    LineClass,
    LineView,
    Payment,
)
from shelfledger.identity import audit
from shelfledger.identity.db import ConnectionFactory
from shelfledger.identity.models import Actor
from shelfledger.identity.roles import Permission
from shelfledger.identity.service import IdentityService
from shelfledger.ledger.service import LedgerService

_MIN_REASON, _MAX_REASON = 3, 200
_MAX_TROLLEY = 9999
_EDITABLE = (CartState.OPEN, CartState.MANUAL)


def _utcnow() -> datetime:
    return datetime.now(UTC)


class _Cart(NamedTuple):
    cart_id: UUID
    store_id: str
    trolley_no: int
    state: CartState
    manual: bool
    opened_at: datetime
    total: Decimal | None
    bill_id: UUID | None
    late_events: int


def _quantity(value: int, limit: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= limit:
        raise InvalidInput(f"Quantity must be a whole number from 1 to {limit}.")
    return value


def _reason(text: str | None, *, required: bool = True) -> str | None:
    if text is None or not text.strip():
        if required:
            raise InvalidInput(f"A reason of {_MIN_REASON} to {_MAX_REASON} characters is needed.")
        return None
    text = text.strip()
    if not _MIN_REASON <= len(text) <= _MAX_REASON:
        raise InvalidInput(f"A reason of {_MIN_REASON} to {_MAX_REASON} characters is needed.")
    return text


class CartService:
    def __init__(
        self,
        connect: ConnectionFactory,
        identity: IdentityService,
        ledger: LedgerService,
        *,
        clock: Callable[[], datetime] = _utcnow,
        settings: CartSettings | None = None,
    ) -> None:
        self._connect = connect
        self._identity = identity
        self._ledger = ledger
        self._clock = clock
        self._settings = settings or CartSettings()

    # ------------------------------------------------------------------ helpers

    def _classify(self, confidence: float, has_sku: bool) -> LineClass:
        if not has_sku:
            return LineClass.UNKNOWN
        s = self._settings
        if confidence >= s.high:
            return LineClass.HIGH
        if confidence >= s.medium:
            return LineClass.MEDIUM
        if confidence >= s.low:
            return LineClass.LOW
        return LineClass.UNKNOWN

    @staticmethod
    def _load(conn: psycopg.Connection, cart_id: UUID, *, lock: bool = False) -> _Cart:
        row = conn.execute(
            "SELECT cart_id, store_id, trolley_no, state, manual, opened_at, total, bill_id, "
            "late_events FROM trolley_cart WHERE cart_id = %s" + (" FOR UPDATE" if lock else ""),
            (cart_id,),
        ).fetchone()
        if row is None:
            raise UnknownCart("Cart not found.")
        return _Cart(row[0], row[1], row[2], CartState(row[3]), *row[4:])

    def _enter(
        self,
        conn: psycopg.Connection,
        actor: Actor,
        permission: Permission,
        cart_id: UUID,
        ip: str | None,
        *,
        lock: bool = True,
    ) -> _Cart:
        """Role check first (strangers learn nothing, not even whether a cart exists), then the
        store check. Only refusals are audited here: allowed changes write their own, more
        detailed, audit row."""
        obj = f"cart:{cart_id}"
        self._identity.authorize(actor, permission, object=obj, audit_allowed=False, ip=ip)
        cart = self._load(conn, cart_id, lock=lock)
        self._identity.authorize(
            actor, permission, object=obj, store_id=cart.store_id, audit_allowed=False, ip=ip
        )
        return cart

    def _enter_line(
        self,
        conn: psycopg.Connection,
        actor: Actor,
        permission: Permission,
        line_id: UUID,
        ip: str | None,
    ) -> tuple[_Cart, tuple]:
        self._identity.authorize(
            actor, permission, object=f"cart_line:{line_id}", audit_allowed=False, ip=ip
        )
        row = conn.execute(
            "SELECT cart_id FROM cart_line WHERE line_id = %s", (line_id,)
        ).fetchone()
        if row is None:
            raise UnknownLine("Cart line not found.")
        cart = self._enter(conn, actor, permission, row[0], ip)  # locks the cart first
        line = conn.execute(
            "SELECT line_id, sku_id, quantity, confidence, confidence_class, source, confirmed_by "
            "FROM cart_line WHERE line_id = %s FOR UPDATE",
            (line_id,),
        ).fetchone()
        if line is None:  # removed while we waited for the lock
            raise UnknownLine("Cart line not found.")
        return cart, line

    @staticmethod
    def _require_editable(cart: _Cart) -> None:
        if cart.state in _EDITABLE:
            return
        if cart.state is CartState.FINALISED:
            raise InvalidCartChange("The bill is generated. Reopen the cart to change it.")
        if cart.state is CartState.PAID:
            raise InvalidCartChange("This cart is already paid.")
        raise InvalidCartChange("This cart is closed.")

    @staticmethod
    def _audit(conn, actor: Actor | None, action: str, cart_id: UUID, detail: str, ip=None) -> None:
        audit.record(
            conn,
            action=action,
            object=f"cart:{cart_id}",
            user_id=actor.user_id if actor else None,
            reason=detail,
            ip=ip,
        )

    @staticmethod
    def _sku_by_barcode(conn: psycopg.Connection, barcode: str) -> tuple[UUID, str]:
        row = conn.execute(
            "SELECT sku_id, name FROM sku WHERE barcode = %s", (str(barcode).strip(),)
        ).fetchone()
        if row is None:
            raise UnknownProduct("No product has this barcode.")
        return row[0], row[1]

    # ------------------------------------------------------------------ the view

    def _view(self, conn: psycopg.Connection, cart: _Cart) -> CartView:
        rows = conn.execute(
            "SELECT l.line_id, l.sku_id, s.name, g.name, l.quantity, l.confidence, "
            "l.confidence_class, l.source, l.confirmed_by, l.unit_price, s.price "
            "FROM cart_line l LEFT JOIN sku s ON s.sku_id = l.sku_id "
            "LEFT JOIN sku g ON g.sku_id = l.guess_sku_id "
            "WHERE l.cart_id = %s ORDER BY l.seq",
            (cart.cart_id,),
        ).fetchall()
        tracks = [
            r[0]
            for r in conn.execute(
                "SELECT track_id FROM cart_track WHERE cart_id = %s", (cart.cart_id,)
            ).fetchall()
        ]
        rack = self._ledger.units_held_by(conn, cart.store_id, tracks) if tracks else None
        in_cart: dict[UUID, int] = defaultdict(int)
        for row in rows:
            if row[1] is not None:
                in_cart[row[1]] += row[4]
        over = {sku for sku, n in in_cart.items() if rack is not None and n > rack.get(sku, 0)}
        frozen = cart.state is not CartState.OPEN and cart.state is not CartState.MANUAL
        lines: list[LineView] = []
        units, total = 0, Decimal(0)
        for (
            line_id, sku_id, name, guess, qty, conf, klass, source, confirmed_by, locked, price,
        ) in rows:  # fmt: skip
            line_class = LineClass(klass)
            confirmed = confirmed_by is not None
            check = None
            if not confirmed:
                if sku_id is None:
                    check = "The camera could not tell the product. Pick it."
                elif line_class in (LineClass.MEDIUM, LineClass.LOW):
                    check = "The camera is not sure. Confirm or fix it."
                elif sku_id in over:
                    check = "The rack cameras saw fewer units taken than the cart holds. Check."
            counted = sku_id is not None and check is None
            unit = locked if (frozen and locked is not None) else price
            if counted:
                units += qty
                total += Decimal(unit) * qty
            lines.append(
                LineView(
                    line_id=line_id,
                    sku_id=sku_id,
                    product=name,
                    guess=guess,
                    quantity=qty,
                    line_class=line_class,
                    confidence=float(conf),
                    source=source,
                    confirmed=confirmed,
                    check=check,
                    unit_price=Decimal(locked) if locked is not None else None,
                    counted=counted,
                )
            )
        notes = self._notes(conn, cart, tracks, rack, in_cart)
        return CartView(
            cart_id=cart.cart_id,
            store_id=cart.store_id,
            trolley_no=cart.trolley_no,
            state=cart.state,
            manual=cart.manual,
            opened_at=cart.opened_at,
            lines=tuple(lines),
            units=units,
            total=total,
            needs_check=sum(1 for line in lines if line.needs_check),
            late_events=cart.late_events,
            tracks_linked=len(tracks),
            notes=notes,
            bill_id=cart.bill_id,
        )

    @staticmethod
    def _notes(conn, cart: _Cart, tracks, rack, in_cart) -> tuple[str, ...]:
        notes: list[str] = []
        if cart.manual and cart.state is not CartState.CLOSED:
            notes.append("Manual mode: camera changes to this cart are ignored.")
        if cart.late_events and cart.state is CartState.FINALISED:
            notes.append(
                f"The camera saw {cart.late_events} change(s) after the bill was generated. "
                "Reopen the cart and check the trolley."
            )
        if cart.state in _EDITABLE or cart.state is CartState.FINALISED:
            if not tracks:
                notes.append(
                    "No person is tied to this trolley yet. The rack check is off, and paying "
                    "now cannot match the bill to the units taken from the racks."
                )
            elif rack:
                names = dict(
                    conn.execute(
                        "SELECT sku_id, name FROM sku WHERE sku_id = ANY(%s)", (list(rack),)
                    ).fetchall()
                )
                for sku_id, seen in sorted(rack.items(), key=lambda kv: names.get(kv[0], "")):
                    held = in_cart.get(sku_id, 0)
                    if seen > held:
                        notes.append(
                            f"The rack cameras saw {seen - held} more {names.get(sku_id, 'unit')} "
                            "taken than the cart holds. Check the trolley."
                        )
        return tuple(notes)

    # ------------------------------------------------------------------ reading

    def get_cart(self, actor: Actor, cart_id: UUID, *, ip: str | None = None) -> CartView:
        with self._connect() as conn:
            cart = self._enter(conn, actor, Permission.CART_VIEW, cart_id, ip, lock=False)
            return self._view(conn, cart)

    def list_carts(
        self, actor: Actor, store_id: str, *, ip: str | None = None
    ) -> list[CartSummary]:
        """Every live cart of the store (not closed), by trolley number."""
        obj = f"store:{store_id}"
        self._identity.authorize(
            actor, Permission.CART_VIEW, object=obj, store_id=store_id, audit_allowed=False, ip=ip
        )
        with self._connect() as conn:
            ids = conn.execute(
                "SELECT cart_id FROM trolley_cart WHERE store_id = %s AND state <> 'Closed' "
                "ORDER BY trolley_no",
                (store_id,),
            ).fetchall()
            out = []
            for (cart_id,) in ids:
                view = self._view(conn, self._load(conn, cart_id))
                out.append(
                    CartSummary(
                        cart_id=view.cart_id,
                        trolley_no=view.trolley_no,
                        state=view.state,
                        units=view.units,
                        total=view.total,
                        needs_check=view.needs_check,
                        late_events=view.late_events,
                        opened_at=view.opened_at,
                    )
                )
            return out

    # ------------------------------------------------------- opening and closing

    def open_cart(
        self, actor: Actor, store_id: str, trolley_no: int, *, ip: str | None = None
    ) -> UUID:
        if (
            not isinstance(trolley_no, int)
            or isinstance(trolley_no, bool)
            or not 1 <= trolley_no <= _MAX_TROLLEY
        ):
            raise InvalidInput(f"Trolley number must be from 1 to {_MAX_TROLLEY}.")
        obj = f"store:{store_id}"
        self._identity.authorize(
            actor, Permission.CART_EDIT, object=obj, audit_allowed=False, ip=ip
        )
        self._identity.authorize(
            actor,
            Permission.CART_EDIT,
            object=obj,
            store_id=store_id,
            audit_allowed=False,
            ip=ip,
        )
        with self._connect() as conn:
            try:
                with conn.transaction():
                    cart_id = conn.execute(
                        "INSERT INTO trolley_cart (store_id, trolley_no, opened_at, opened_by) "
                        "VALUES (%s, %s, %s, %s) RETURNING cart_id",
                        (store_id, trolley_no, self._clock(), actor.user_id),
                    ).fetchone()[0]
            except psycopg.errors.UniqueViolation:
                raise CartConflict(f"Trolley {trolley_no} already has an open cart.") from None
            self._audit(conn, actor, "cart.opened", cart_id, f"trolley {trolley_no}", ip)
            return cart_id

    def close_cart(
        self, actor: Actor, cart_id: UUID, *, reason: str | None = None, ip: str | None = None
    ) -> None:
        """The trolley is free again. A paid cart just closes. Closing a cart that was not paid
        is a cancellation: a reason is needed, and the units taken from the racks stay in the
        ledger, so the exit line still alerts if the person walks out with them."""
        with self._connect() as conn:
            cart = self._enter(conn, actor, Permission.CART_EDIT, cart_id, ip)
            if cart.state is CartState.CLOSED:
                raise InvalidCartChange("This cart is already closed.")
            paid = cart.state is CartState.PAID
            why = _reason(reason, required=not paid)
            conn.execute(
                "UPDATE trolley_cart SET state = 'Closed', closed_at = %s, close_reason = %s "
                "WHERE cart_id = %s",
                (self._clock(), why, cart_id),
            )
            action = "cart.closed" if paid else "cart.cancelled"
            self._audit(conn, actor, action, cart_id, why or "paid", ip)

    # ------------------------------------------------------------- the cashier

    def scan_item(
        self, actor: Actor, cart_id: UUID, barcode: str, quantity: int = 1, *, ip: str | None = None
    ) -> UUID:
        """The cashier scans a product. Always counted: a person put their eyes on it."""
        quantity = _quantity(quantity, self._settings.max_line_quantity)
        with self._connect() as conn:
            cart = self._enter(conn, actor, Permission.CART_EDIT, cart_id, ip)
            self._require_editable(cart)
            sku_id, name = self._sku_by_barcode(conn, barcode)
            now = self._clock()
            row = conn.execute(
                "SELECT line_id, quantity FROM cart_line WHERE cart_id = %s AND sku_id = %s "
                "AND source = 'cashier_scan' ORDER BY seq LIMIT 1 FOR UPDATE",
                (cart_id, sku_id),
            ).fetchone()
            if row is not None:
                new_qty = row[1] + quantity
                _quantity(new_qty, self._settings.max_line_quantity)
                conn.execute(
                    "UPDATE cart_line SET quantity = %s WHERE line_id = %s", (new_qty, row[0])
                )
                line_id = row[0]
            else:
                line_id = conn.execute(
                    "INSERT INTO cart_line (cart_id, sku_id, quantity, confidence, "
                    "confidence_class, source, confirmed_by, confirmed_at, created_at) "
                    "VALUES (%s, %s, %s, 1, 'High', 'cashier_scan', %s, %s, %s) RETURNING line_id",
                    (cart_id, sku_id, quantity, actor.user_id, now, now),
                ).fetchone()[0]
            self._audit(conn, actor, "cart.line.scanned", cart_id, f"{name} x{quantity}", ip)
            return line_id

    def confirm_line(self, actor: Actor, line_id: UUID, *, ip: str | None = None) -> None:
        """The cashier looked at the trolley and the line is right as it stands."""
        with self._connect() as conn:
            cart, line = self._enter_line(conn, actor, Permission.CART_EDIT, line_id, ip)
            self._require_editable(cart)
            _, sku_id, qty, _, klass, _, confirmed_by = line
            if sku_id is None:
                raise InvalidInput("The camera could not tell this product. Pick it with fix_line.")
            if confirmed_by is not None:
                return
            conn.execute(
                "UPDATE cart_line SET confirmed_by = %s, confirmed_at = %s WHERE line_id = %s",
                (actor.user_id, self._clock(), line_id),
            )
            self._audit(
                conn, actor, "cart.line.confirmed", cart.cart_id, f"{klass} line x{qty}", ip
            )

    def fix_line(
        self,
        actor: Actor,
        line_id: UUID,
        barcode: str,
        quantity: int | None = None,
        *,
        ip: str | None = None,
    ) -> UUID:
        """The cashier says what the product really is (and optionally how many). The camera's
        line is replaced by the cashier's line; what the camera said stays in the audit trail."""
        with self._connect() as conn:
            cart, line = self._enter_line(conn, actor, Permission.CART_EDIT, line_id, ip)
            self._require_editable(cart)
            _, old_sku, old_qty, _, old_class, _, _ = line
            qty = _quantity(
                old_qty if quantity is None else quantity, self._settings.max_line_quantity
            )
            sku_id, name = self._sku_by_barcode(conn, barcode)
            old_name = "unknown"
            if old_sku is not None:
                old_name = conn.execute(
                    "SELECT name FROM sku WHERE sku_id = %s", (old_sku,)
                ).fetchone()[0]
            now = self._clock()
            conn.execute("DELETE FROM cart_line WHERE line_id = %s", (line_id,))
            new_id = conn.execute(
                "INSERT INTO cart_line (cart_id, sku_id, quantity, confidence, confidence_class, "
                "source, confirmed_by, confirmed_at, created_at) "
                "VALUES (%s, %s, %s, 1, 'High', 'cashier_fix', %s, %s, %s) RETURNING line_id",
                (cart.cart_id, sku_id, qty, actor.user_id, now, now),
            ).fetchone()[0]
            self._audit(
                conn,
                actor,
                "cart.line.fixed",
                cart.cart_id,
                f"{old_class} {old_name} x{old_qty} -> {name} x{qty}",
                ip,
            )
            return new_id

    def set_quantity(
        self,
        actor: Actor,
        line_id: UUID,
        quantity: int,
        reason: str | None = None,
        *,
        ip: str | None = None,
    ) -> None:
        """The cashier counted a different number. Lowering needs a reason, because quietly
        shrinking a bill is how a cashier could hide a pick. The line then counts as checked."""
        quantity = _quantity(quantity, self._settings.max_line_quantity)
        with self._connect() as conn:
            cart, line = self._enter_line(conn, actor, Permission.CART_EDIT, line_id, ip)
            self._require_editable(cart)
            _, sku_id, old_qty, _, _, _, _ = line
            if sku_id is None:
                raise InvalidInput("Pick the product first with fix_line.")
            why = _reason(reason, required=quantity < old_qty)
            conn.execute(
                "UPDATE cart_line SET quantity = %s, "
                "confirmed_by = COALESCE(confirmed_by, %s), "
                "confirmed_at = COALESCE(confirmed_at, %s) WHERE line_id = %s",
                (quantity, actor.user_id, self._clock(), line_id),
            )
            detail = f"x{old_qty} -> x{quantity}" + (f": {why}" if why else "")
            self._audit(conn, actor, "cart.line.quantity_changed", cart.cart_id, detail, ip)

    def remove_line(
        self, actor: Actor, line_id: UUID, reason: str, *, ip: str | None = None
    ) -> None:
        why = _reason(reason)
        with self._connect() as conn:
            cart, line = self._enter_line(conn, actor, Permission.CART_EDIT, line_id, ip)
            self._require_editable(cart)
            _, sku_id, qty, _, klass, source, _ = line
            conn.execute("DELETE FROM cart_line WHERE line_id = %s", (line_id,))
            self._audit(
                conn,
                actor,
                "cart.line.removed",
                cart.cart_id,
                f"{source} {klass} line x{qty}: {why}",
                ip,
            )

    def switch_to_manual(
        self, actor: Actor, cart_id: UUID, reason: str, *, ip: str | None = None
    ) -> None:
        """The camera is not trustworthy for this trolley (dark, blocked, broken). From now on
        camera reports are ignored and the cashier scans. Cannot go back."""
        why = _reason(reason)
        with self._connect() as conn:
            cart = self._enter(conn, actor, Permission.CART_EDIT, cart_id, ip)
            if cart.state is not CartState.OPEN:
                self._require_editable(cart)
                raise InvalidCartChange("This cart is already in manual mode.")
            conn.execute(
                "UPDATE trolley_cart SET state = 'Manual', manual = true WHERE cart_id = %s",
                (cart_id,),
            )
            self._audit(conn, actor, "cart.manual", cart_id, why, ip)

    # ---------------------------------------------------------- bill and payment

    def generate_bill(self, actor: Actor, cart_id: UUID, *, ip: str | None = None) -> BillView:
        """Freeze the bill. Refused while any line still waits for the cashier."""
        with self._connect() as conn:
            cart = self._enter(conn, actor, Permission.BILL_GENERATE, cart_id, ip)
            self._require_editable(cart)
            view = self._view(conn, cart)
            if view.needs_check:
                raise NeedsCheck(view.needs_check)
            counted = [line for line in view.lines if line.counted]
            if not counted:
                raise EmptyCart("There is nothing to bill. Close the cart if the trolley is empty.")
            now = self._clock()
            conn.execute(
                "UPDATE cart_line SET unit_price = s.price FROM sku s "
                "WHERE s.sku_id = cart_line.sku_id AND cart_line.cart_id = %s",
                (cart_id,),
            )
            # the bill is built from the frozen prices, so it adds up whatever happens to the
            # catalogue price a moment later
            rows = conn.execute(
                "SELECT s.name, sum(l.quantity), l.unit_price FROM cart_line l "
                "JOIN sku s ON s.sku_id = l.sku_id WHERE l.cart_id = %s "
                "GROUP BY l.sku_id, s.name, l.unit_price ORDER BY s.name, l.sku_id",
                (cart_id,),
            ).fetchall()
            bill_lines = tuple(
                BillLine(name, int(qty), Decimal(price), Decimal(price) * int(qty))
                for name, qty, price in rows
            )
            total = sum((line.subtotal for line in bill_lines), Decimal(0))
            conn.execute(
                "UPDATE trolley_cart SET state = 'Finalised', finalised_at = %s, "
                "finalised_by = %s, total = %s, late_events = 0 WHERE cart_id = %s",
                (now, actor.user_id, total, cart_id),
            )
            self._audit(
                conn,
                actor,
                "cart.finalised",
                cart_id,
                f"{sum(line.quantity for line in bill_lines)} unit(s), total {total}",
                ip,
            )
            return BillView(cart_id=cart_id, lines=bill_lines, total=total)

    def reopen(self, actor: Actor, cart_id: UUID, reason: str, *, ip: str | None = None) -> None:
        """Change a generated bill before it is paid (the customer added something)."""
        why = _reason(reason)
        with self._connect() as conn:
            cart = self._enter(conn, actor, Permission.BILL_GENERATE, cart_id, ip)
            if cart.state is not CartState.FINALISED:
                if cart.state in _EDITABLE:
                    raise InvalidCartChange("The bill is not generated yet.")
                raise InvalidCartChange(
                    "This cart is already paid." if cart.state is CartState.PAID else "Closed."
                )
            conn.execute(
                "UPDATE trolley_cart SET state = %s, finalised_at = NULL, finalised_by = NULL, "
                "total = NULL, late_events = 0 WHERE cart_id = %s",
                ("Manual" if cart.manual else "Open", cart_id),
            )
            conn.execute("UPDATE cart_line SET unit_price = NULL WHERE cart_id = %s", (cart_id,))
            self._audit(conn, actor, "cart.reopened", cart_id, why, ip)

    def record_payment(
        self,
        actor: Actor,
        cart_id: UUID,
        counter_id: str,
        *,
        external_ref: str | None = None,
        ip: str | None = None,
    ) -> Payment:
        """The customer paid at the counter. Records the bill for stock and clears the units the
        racks saw this customer take, in one transaction. The payment itself (card, cash) stays
        in the POS: nothing about it is stored here."""
        counter = (counter_id or "").strip() if isinstance(counter_id, str) else ""
        if not 1 <= len(counter) <= 64:
            raise InvalidInput("A counter name of 1 to 64 characters is needed.")
        if external_ref is not None and not 1 <= len(external_ref) <= 100:
            raise InvalidInput("The POS reference must be 1 to 100 characters.")
        with self._connect() as conn:
            cart = self._enter(conn, actor, Permission.BILL_GENERATE, cart_id, ip)
            if cart.state is not CartState.FINALISED:
                if cart.state is CartState.PAID:
                    raise InvalidCartChange("This cart is already paid.")
                if cart.state is CartState.CLOSED:
                    raise InvalidCartChange("This cart is closed.")
                raise InvalidCartChange("Generate the bill before taking payment.")
            lines = conn.execute(
                "SELECT sku_id, sum(quantity) FROM cart_line WHERE cart_id = %s "
                "AND sku_id IS NOT NULL GROUP BY sku_id",
                (cart_id,),
            ).fetchall()
            tracks = [
                r[0]
                for r in conn.execute(
                    "SELECT track_id FROM cart_track WHERE cart_id = %s", (cart_id,)
                ).fetchall()
            ]
            now = self._clock()
            result = self._ledger.record_pos_bill_in(
                conn,
                store_id=cart.store_id,
                counter_id=counter,
                billed_at=now,
                lines=[(sku, int(qty)) for sku, qty in lines],
                external_ref=external_ref,
                cart_id=cart_id,
                track_ids=tracks or None,
                ip=ip,
            )
            conn.execute(
                "UPDATE trolley_cart SET state = 'Paid', paid_at = %s, bill_id = %s "
                "WHERE cart_id = %s",
                (now, result.bill_id, cart_id),
            )
            self._audit(
                conn,
                actor,
                "cart.paid",
                cart_id,
                f"bill {result.bill_id}, total {cart.total}, cleared {result.cleared}",
                ip,
            )
            return Payment(
                cart_id=cart_id,
                bill_id=result.bill_id,
                total=cart.total,
                cleared=result.cleared,
                shortfall=result.shortfall,
                attributed=result.attributed,
            )

    # ------------------------------------------- the camera (trusted gateway side)
    # These calls come from the edge gateway after it verified the device's signature
    # (IdentityService.verify_event). They carry no user and never raise because a cashier
    # took over: a report that cannot be used is answered with accepted=False.

    def live_cart(self, store_id: str, trolley_no: int) -> UUID | None:
        """The cart a camera should write to for this trolley number, if any."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT cart_id FROM trolley_cart WHERE store_id = %s AND trolley_no = %s "
                "AND state <> 'Closed'",
                (store_id, trolley_no),
            ).fetchone()
            return row[0] if row else None

    def link_track(self, cart_id: UUID, track_id: UUID) -> bool:
        """Tie an anonymous person-track to this trolley (the camera saw them push it). Several
        tracks can belong to one trolley (the tracker may lose and re-find a person, or a
        family shares it). Returns False if it was already tied to this cart."""
        with self._connect() as conn:
            cart = self._load(conn, cart_id, lock=True)
            if cart.state in (CartState.PAID, CartState.CLOSED):
                raise InvalidCartChange("This cart can no longer take new people.")
            track = conn.execute(
                "SELECT store_id FROM person_track WHERE track_id = %s", (track_id,)
            ).fetchone()
            if track is None:
                raise InvalidInput("Unknown person track.")
            if track[0] != cart.store_id:
                raise InvalidInput("The person track belongs to another store.")
            try:
                with conn.transaction():
                    row = conn.execute(
                        "INSERT INTO cart_track (cart_id, track_id, linked_at) "
                        "VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING track_id",
                        (cart_id, track_id, self._clock()),
                    ).fetchone()
            except psycopg.errors.UniqueViolation:
                self._audit(
                    conn, None, "cart.track.conflict", cart_id, "person is tied to another cart"
                )
                conn.commit()  # keep the audit row although the call fails
                raise CartConflict("This person is already tied to another unpaid cart.") from None
            return row is not None

    def camera_add(
        self,
        cart_id: UUID,
        sku_id: UUID | None,
        quantity: int,
        confidence: float,
        *,
        guess_sku_id: UUID | None = None,
    ) -> CameraResult:
        """The trolley camera saw `quantity` units go in. It names the product with some
        confidence, or None if it cannot. Sure enough (High) counts by itself; otherwise the
        line waits for the cashier."""
        quantity = _quantity(quantity, self._settings.max_line_quantity)
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, int | float)
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise InvalidInput("Confidence must be a number from 0 to 1.")
        with self._connect() as conn:
            cart = self._load(conn, cart_id, lock=True)
            refused = self._camera_refusal(conn, cart)
            if refused:
                return CameraResult(accepted=False, reason=refused)
            klass = self._classify(float(confidence), sku_id is not None)
            guess = guess_sku_id or sku_id  # keep the camera's idea as a hint even when unsure
            keep_sku = sku_id if klass is not LineClass.UNKNOWN else None
            try:
                with conn.transaction():
                    line_id = conn.execute(
                        "INSERT INTO cart_line (cart_id, sku_id, guess_sku_id, quantity, "
                        "confidence, confidence_class, source, created_at) "
                        "VALUES (%s, %s, %s, %s, %s, %s, 'camera', %s) RETURNING line_id",
                        (
                            cart_id,
                            keep_sku,
                            guess,
                            quantity,
                            round(float(confidence), 3),
                            klass.value,
                            self._clock(),
                        ),
                    ).fetchone()[0]
            except psycopg.errors.ForeignKeyViolation:
                raise UnknownProduct("The camera named a product that does not exist.") from None
            return CameraResult(accepted=True, line_id=line_id, line_class=klass)

    def camera_remove(self, cart_id: UUID, sku_id: UUID, quantity: int) -> CameraResult:
        """The trolley camera saw `quantity` units of a product taken back out. Lines the
        cashier confirmed are reduced last. Units that were never in the cart are reported as
        `unmatched` and audited: the cashier will see a leftover line to check, never a
        silent change."""
        quantity = _quantity(quantity, self._settings.max_line_quantity)
        with self._connect() as conn:
            cart = self._load(conn, cart_id, lock=True)
            refused = self._camera_refusal(conn, cart)
            if refused:
                return CameraResult(accepted=False, reason=refused)
            rows = conn.execute(
                "SELECT line_id, quantity FROM cart_line WHERE cart_id = %s AND sku_id = %s "
                "ORDER BY (confirmed_by IS NOT NULL), seq DESC FOR UPDATE",
                (cart_id, sku_id),
            ).fetchall()
            left = quantity
            for line_id, have in rows:
                if left <= 0:
                    break
                take = min(have, left)
                if take == have:
                    conn.execute("DELETE FROM cart_line WHERE line_id = %s", (line_id,))
                else:
                    conn.execute(
                        "UPDATE cart_line SET quantity = %s WHERE line_id = %s",
                        (have - take, line_id),
                    )
                left -= take
            if left:
                self._audit(
                    conn,
                    None,
                    "cart.camera.unmatched_removal",
                    cart_id,
                    f"{left} unit(s) seen taken out were not in the cart",
                )
            return CameraResult(accepted=True, unmatched=left)

    @staticmethod
    def _camera_refusal(conn: psycopg.Connection, cart: _Cart) -> str | None:
        """Why a camera report cannot change this cart, or None when it can."""
        if cart.state is CartState.OPEN:
            return None
        if cart.state is CartState.MANUAL:
            return "manual mode"
        if cart.state is CartState.FINALISED:
            # The customer changed the trolley after the bill was generated: let the cashier know.
            conn.execute(
                "UPDATE trolley_cart SET late_events = late_events + 1 WHERE cart_id = %s",
                (cart.cart_id,),
            )
            return "bill already generated"
        return "cart closed" if cart.state is CartState.CLOSED else "already paid"
