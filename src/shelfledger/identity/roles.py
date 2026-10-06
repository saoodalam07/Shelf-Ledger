"""Roles and permissions (SEC-IAM). Deny by default.

A role can do only what is listed for it below. Anything not listed is refused, including
every permission added in the future until someone deliberately grants it.

Separation of duties:
- admin manages users, devices and can read the audit log, but cannot see evidence or
  decide theft-review cases.
- ml_engineer sees model metrics only. No customer-related data.
- cashier and floor_staff cannot see or decide cases.
- floor_staff puts stock on racks; only the manager receives stock or writes it off.
- floor_staff moves a misplaced product back and says when it cannot be found; only the manager
  closes a shelf alert without the product being moved.
"""

from enum import StrEnum
from types import MappingProxyType


class Role(StrEnum):
    # values match the CHECK constraint on user_account.role
    CASHIER = "cashier"
    FLOOR_STAFF = "floor_staff"
    MANAGER = "manager"
    REVIEWER = "reviewer"
    ADMIN = "admin"
    ML_ENGINEER = "ml_engineer"


class Permission(StrEnum):
    CART_VIEW = "cart.view"
    CART_EDIT = "cart.edit"
    BILL_GENERATE = "bill.generate"
    SHELF_ALERT_VIEW = "shelf_alert.view"
    SHELF_ALERT_RESOLVE = "shelf_alert.resolve"
    SHELF_ALERT_CLOSE = "shelf_alert.close"
    EXIT_ALERT_VIEW = "exit_alert.view"
    LEDGER_VIEW = "ledger.view"
    CASE_VIEW = "case.view"
    CASE_REVIEW = "case.review"
    CASE_DECIDE = "case.decide"
    EVIDENCE_VIEW = "evidence.view"
    SKU_MANAGE = "sku.manage"
    STOCK_RECEIVE = "stock.receive"
    STOCK_RESTOCK = "stock.restock"
    STOCK_WRITE_OFF = "stock.write_off"
    USER_MANAGE = "user.manage"
    DEVICE_MANAGE = "device.manage"
    AUDIT_VIEW = "audit.view"
    MODEL_VIEW_METRICS = "model.view_metrics"
    MODEL_MANAGE = "model.manage"


_P = Permission

ROLE_PERMISSIONS = MappingProxyType(
    {
        Role.CASHIER: frozenset({_P.CART_VIEW, _P.CART_EDIT, _P.BILL_GENERATE, _P.EXIT_ALERT_VIEW}),
        Role.FLOOR_STAFF: frozenset(
            {_P.SHELF_ALERT_VIEW, _P.SHELF_ALERT_RESOLVE, _P.EXIT_ALERT_VIEW, _P.STOCK_RESTOCK}
        ),
        Role.MANAGER: frozenset(
            {
                _P.CART_VIEW,
                _P.SHELF_ALERT_VIEW,
                _P.SHELF_ALERT_CLOSE,
                _P.EXIT_ALERT_VIEW,
                _P.LEDGER_VIEW,
                _P.CASE_VIEW,
                _P.CASE_REVIEW,
                _P.CASE_DECIDE,
                _P.EVIDENCE_VIEW,
                _P.SKU_MANAGE,
                _P.STOCK_RECEIVE,
                _P.STOCK_RESTOCK,
                _P.STOCK_WRITE_OFF,
                _P.AUDIT_VIEW,
                _P.MODEL_VIEW_METRICS,
            }
        ),
        Role.REVIEWER: frozenset(
            {_P.LEDGER_VIEW, _P.CASE_VIEW, _P.CASE_REVIEW, _P.CASE_DECIDE, _P.EVIDENCE_VIEW}
        ),
        Role.ADMIN: frozenset({_P.USER_MANAGE, _P.DEVICE_MANAGE, _P.AUDIT_VIEW}),
        Role.ML_ENGINEER: frozenset({_P.MODEL_VIEW_METRICS, _P.MODEL_MANAGE}),
    }
)


def permissions_for(role: Role) -> frozenset[Permission]:
    """Permissions of a role. An unknown role gets none."""
    return ROLE_PERMISSIONS.get(role, frozenset())


def is_allowed(role: Role, permission: Permission) -> bool:
    return permission in permissions_for(role)
