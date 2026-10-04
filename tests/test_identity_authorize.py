"""Permission checks: deny by default, store scoping, and audit of both outcomes."""

import pytest

from shelfledger.identity import Actor, PermissionDenied, Role
from shelfledger.identity.roles import Permission


def _actor(login, make_user, role, **kwargs):
    return login(make_user(role, **kwargs)).actor


def test_allowed_action_is_audited_under_the_permission_name(service, make_user, login, audit_rows):
    actor = _actor(login, make_user, "manager")
    service.authorize(actor, Permission.CASE_DECIDE, object="case:42", reason="clip reviewed")
    rows = audit_rows(user_id=actor.user_id, action="case.decide")
    assert rows == [("case.decide", "case:42", "clip reviewed", actor.user_id)]


def test_denied_action_raises_and_is_audited(service, make_user, login, audit_rows):
    actor = _actor(login, make_user, "cashier")
    with pytest.raises(PermissionDenied):
        service.authorize(actor, Permission.CASE_DECIDE, object="case:42")
    rows = audit_rows(user_id=actor.user_id, action="permission.denied")
    assert len(rows) == 1
    assert rows[0][1] == "case:42"
    assert "case.decide" in rows[0][2] and "cashier" in rows[0][2]
    assert audit_rows(user_id=actor.user_id, action="case.decide") == []


def test_denial_message_does_not_explain_the_rule(service, make_user, login):
    actor = _actor(login, make_user, "cashier")
    with pytest.raises(PermissionDenied) as caught:
        service.authorize(actor, Permission.USER_MANAGE, object="x")
    assert "cashier" not in str(caught.value) and "user.manage" not in str(caught.value)


@pytest.mark.parametrize("role", list(Role))
@pytest.mark.parametrize("permission", list(Permission))
def test_service_decision_matches_the_role_table(service, role, permission):
    from shelfledger.identity.roles import is_allowed

    actor = Actor(user_id=None, username="x", role=role, store_id="s")  # type: ignore[arg-type]
    if is_allowed(role, permission):
        service.authorize(actor, permission, object="o", audit_allowed=False)
    else:
        with pytest.raises(PermissionDenied):
            service.authorize(actor, permission, object="o")


def test_staff_cannot_act_in_another_store(service, make_user, login, audit_rows, store):
    actor = _actor(login, make_user, "manager")
    service.authorize(actor, Permission.CASE_DECIDE, object="case:1", store_id=store)
    with pytest.raises(PermissionDenied):
        service.authorize(actor, Permission.CASE_DECIDE, object="case:2", store_id="other-store")
    denied = audit_rows(user_id=actor.user_id, action="permission.denied")
    assert len(denied) == 1 and "store mismatch" in denied[0][2]


def test_audit_can_be_skipped_for_allowed_actions_only(service, make_user, login, audit_rows):
    actor = _actor(login, make_user, "cashier")
    service.authorize(actor, Permission.CART_VIEW, object="cart:1", audit_allowed=False)
    assert audit_rows(user_id=actor.user_id, action="cart.view") == []
    with pytest.raises(PermissionDenied):
        service.authorize(actor, Permission.CASE_VIEW, object="case:1", audit_allowed=False)
    assert len(audit_rows(user_id=actor.user_id, action="permission.denied")) == 1
