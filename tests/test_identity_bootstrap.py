"""Creating the first admin of a store, from the service and from the command line."""

import getpass
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from shelfledger.identity import Conflict, InvalidInput, PasswordPolicyError, Role
from shelfledger.identity.bootstrap import main

PASSWORD = "first admin of the store 99"


def _name():
    return f"adm{uuid.uuid4().hex[:8]}"


def test_bootstrap_creates_an_admin_who_can_log_in(service, store, audit_rows, db_value):
    name = _name()
    user_id = service.bootstrap_admin(username=name, password=PASSWORD, store_id=store)
    actor = service.login(name, PASSWORD).actor
    assert actor.user_id == user_id and actor.role is Role.ADMIN and actor.store_id == store
    assert db_value(
        "SELECT password_hash FROM user_account WHERE user_id = %s", user_id
    ).startswith("$argon2id$")
    rows = audit_rows(user_id=user_id, action="user.bootstrap_admin")
    assert len(rows) == 1 and rows[0][1] == f"user_account:{user_id}"


def test_second_bootstrap_in_the_same_store_is_refused_and_audited(service, store, audit_rows):
    service.bootstrap_admin(username=_name(), password=PASSWORD, store_id=store)
    with pytest.raises(Conflict):
        service.bootstrap_admin(username=_name(), password=PASSWORD, store_id=store)
    assert len(audit_rows(action="user.bootstrap_refused", object_like=f"store:{store}")) == 1


def test_another_store_can_have_its_own_first_admin(service, store):
    service.bootstrap_admin(username=_name(), password=PASSWORD, store_id=store)
    service.bootstrap_admin(username=_name(), password=PASSWORD, store_id=f"{store}-b")


def test_bootstrap_rejects_weak_passwords_and_bad_names(service, store, db_value):
    with pytest.raises(PasswordPolicyError):
        service.bootstrap_admin(username=_name(), password="short", store_id=store)
    with pytest.raises(InvalidInput):
        service.bootstrap_admin(username="Bad Name!", password=PASSWORD, store_id=store)
    with pytest.raises(InvalidInput):
        service.bootstrap_admin(username=_name(), password=PASSWORD, store_id="bad store!")
    assert db_value("SELECT count(*) FROM user_account WHERE store_id = %s", store) == 0


def test_bootstrap_with_a_taken_username_is_a_conflict(service, store):
    name = _name()
    service.bootstrap_admin(username=name, password=PASSWORD, store_id=store)
    with pytest.raises(Conflict):
        service.bootstrap_admin(username=name, password=PASSWORD, store_id=f"{store}-b")


def test_racing_bootstraps_create_exactly_one_admin(service, store, db_value):
    def attempt(_):
        try:
            service.bootstrap_admin(username=_name(), password=PASSWORD, store_id=store)
        except Conflict:
            return "refused"
        return "created"

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(attempt, range(6)))
    assert outcomes.count("created") == 1 and outcomes.count("refused") == 5
    assert db_value("SELECT count(*) FROM user_account WHERE store_id = %s", store) == 1


# --------------------------------------------------------------------- CLI


def _type_passwords(monkeypatch, *typed):
    answers = iter(typed)
    monkeypatch.setattr(getpass, "getpass", lambda prompt="": next(answers))


def test_cli_creates_an_admin(monkeypatch, capsys, app_url, store, db_value):
    monkeypatch.setenv("APP_DATABASE_URL", app_url)
    _type_passwords(monkeypatch, PASSWORD, PASSWORD)
    name = _name()
    assert main(["--username", name, "--store", store]) == 0
    assert "Admin created" in capsys.readouterr().out
    assert db_value("SELECT role FROM user_account WHERE username = %s", name) == "admin"


def test_cli_stops_when_passwords_differ(monkeypatch, capsys, app_url, store, db_value):
    monkeypatch.setenv("APP_DATABASE_URL", app_url)
    _type_passwords(monkeypatch, PASSWORD, PASSWORD + "x")
    assert main(["--username", _name(), "--store", store]) == 1
    assert "do not match" in capsys.readouterr().err
    assert db_value("SELECT count(*) FROM user_account WHERE store_id = %s", store) == 0


def test_cli_shows_a_clean_error_for_a_weak_password(monkeypatch, capsys, app_url, store):
    monkeypatch.setenv("APP_DATABASE_URL", app_url)
    _type_passwords(monkeypatch, "short", "short")
    assert main(["--username", _name(), "--store", store]) == 1
    err = capsys.readouterr().err
    assert "at least 12" in err and "Traceback" not in err


def test_cli_needs_the_database_url(monkeypatch, capsys, store):
    monkeypatch.delenv("IDENTITY_DATABASE_URL", raising=False)
    assert main(["--username", _name(), "--store", store]) == 2
    assert "IDENTITY_DATABASE_URL" in capsys.readouterr().err


def test_password_is_never_a_command_line_argument():
    with pytest.raises(SystemExit):
        main(["--username", "x", "--store", "s", "--password", "secret"])
