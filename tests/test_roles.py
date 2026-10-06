"""Role permissions are an exact table: any change here must be deliberate."""

import pytest

from shelfledger.identity.roles import (
    ROLE_PERMISSIONS,
    Permission,
    Role,
    is_allowed,
    permissions_for,
)

P = Permission

EXPECTED = {
    Role.CASHIER: {P.CART_VIEW, P.CART_EDIT, P.BILL_GENERATE, P.EXIT_ALERT_VIEW},
    Role.FLOOR_STAFF: {
        P.SHELF_ALERT_VIEW,
        P.SHELF_ALERT_RESOLVE,
        P.EXIT_ALERT_VIEW,
        P.STOCK_RESTOCK,
    },
    Role.MANAGER: {
        P.CART_VIEW,
        P.SHELF_ALERT_VIEW,
        P.SHELF_ALERT_CLOSE,
        P.EXIT_ALERT_VIEW,
        P.LEDGER_VIEW,
        P.CASE_VIEW,
        P.CASE_REVIEW,
        P.CASE_DECIDE,
        P.EVIDENCE_VIEW,
        P.SKU_MANAGE,
        P.STOCK_RECEIVE,
        P.STOCK_RESTOCK,
        P.STOCK_WRITE_OFF,
        P.AUDIT_VIEW,
        P.MODEL_VIEW_METRICS,
    },
    Role.REVIEWER: {P.LEDGER_VIEW, P.CASE_VIEW, P.CASE_REVIEW, P.CASE_DECIDE, P.EVIDENCE_VIEW},
    Role.ADMIN: {P.USER_MANAGE, P.DEVICE_MANAGE, P.AUDIT_VIEW},
    Role.ML_ENGINEER: {P.MODEL_VIEW_METRICS, P.MODEL_MANAGE},
}


@pytest.mark.parametrize("role", list(Role))
def test_permissions_match_the_table_exactly(role):
    assert set(permissions_for(role)) == EXPECTED[role]


def test_every_role_is_in_the_table():
    assert set(ROLE_PERMISSIONS) == set(Role)


@pytest.mark.parametrize("role", list(Role))
@pytest.mark.parametrize("permission", list(Permission))
def test_is_allowed_agrees_with_the_table(role, permission):
    assert is_allowed(role, permission) == (permission in EXPECTED[role])


def test_unknown_role_is_denied_everything():
    assert permissions_for("superuser") == frozenset()
    assert not is_allowed("superuser", Permission.USER_MANAGE)


def test_permission_table_cannot_be_changed_at_runtime():
    with pytest.raises(TypeError):
        ROLE_PERMISSIONS[Role.CASHIER] = frozenset(Permission)
    assert isinstance(ROLE_PERMISSIONS[Role.CASHIER], frozenset)


# Separation of duties (SRS section 11)


def test_admin_cannot_decide_cases_or_see_evidence():
    assert not is_allowed(Role.ADMIN, Permission.CASE_DECIDE)
    assert not is_allowed(Role.ADMIN, Permission.EVIDENCE_VIEW)
    assert not is_allowed(Role.ADMIN, Permission.CASE_VIEW)


def test_only_admin_manages_users_and_devices():
    for role in Role:
        assert is_allowed(role, Permission.USER_MANAGE) == (role is Role.ADMIN)
        assert is_allowed(role, Permission.DEVICE_MANAGE) == (role is Role.ADMIN)


def test_only_manager_and_reviewer_decide_cases():
    deciders = {r for r in Role if is_allowed(r, Permission.CASE_DECIDE)}
    assert deciders == {Role.MANAGER, Role.REVIEWER}


def test_floor_staff_and_cashier_never_touch_cases_or_evidence():
    for role in (Role.CASHIER, Role.FLOOR_STAFF):
        for permission in (
            Permission.CASE_VIEW,
            Permission.CASE_REVIEW,
            Permission.CASE_DECIDE,
            Permission.EVIDENCE_VIEW,
            Permission.LEDGER_VIEW,
        ):
            assert not is_allowed(role, permission)


def test_ml_engineer_has_no_customer_related_access():
    for permission in (
        Permission.CASE_VIEW,
        Permission.EVIDENCE_VIEW,
        Permission.LEDGER_VIEW,
        Permission.CART_VIEW,
        Permission.AUDIT_VIEW,
    ):
        assert not is_allowed(Role.ML_ENGINEER, permission)


def test_only_cashier_generates_bills():
    for role in Role:
        assert is_allowed(role, Permission.BILL_GENERATE) == (role is Role.CASHIER)


def test_permission_names_are_unique_and_dotted():
    values = [p.value for p in Permission]
    assert len(values) == len(set(values))
    assert all("." in v and v == v.lower() for v in values)


def test_only_manager_receives_stock_or_writes_it_off():
    for role in Role:
        assert is_allowed(role, Permission.STOCK_RECEIVE) == (role is Role.MANAGER)
        assert is_allowed(role, Permission.STOCK_WRITE_OFF) == (role is Role.MANAGER)


def test_floor_staff_and_manager_restock_racks():
    restockers = {r for r in Role if is_allowed(r, Permission.STOCK_RESTOCK)}
    assert restockers == {Role.FLOOR_STAFF, Role.MANAGER}
