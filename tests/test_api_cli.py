"""The production entry point: what it demands from the environment before it starts."""

import pytest

from shelfledger.api.cli import MFA_ROLES, make_mfa_key, read_environment
from shelfledger.identity import Role, generate_mfa_key, parse_mfa_key

KEY = generate_mfa_key()


def test_by_default_managers_and_admins_must_use_two_step_and_need_a_key():
    key, settings = read_environment({"MFA_ENCRYPTION_KEY": KEY})
    assert key == parse_mfa_key(KEY)
    assert settings.mfa_required_roles == MFA_ROLES == {Role.MANAGER, Role.ADMIN}


def test_it_refuses_to_start_when_two_step_is_required_but_has_no_key():
    with pytest.raises(SystemExit) as stopped:
        read_environment({})
    assert "MFA_ENCRYPTION_KEY" in str(stopped.value)
    with pytest.raises(SystemExit):
        read_environment({"MFA_ENCRYPTION_KEY": "   "})


def test_turning_the_requirement_off_needs_no_key_but_a_key_still_enables_the_option():
    key, settings = read_environment({"SHELFLEDGER_MFA_REQUIRED": "0"})
    assert key is None and settings.mfa_required_roles == frozenset()
    key, settings = read_environment({"SHELFLEDGER_MFA_REQUIRED": "0", "MFA_ENCRYPTION_KEY": KEY})
    assert key is not None and settings.mfa_required_roles == frozenset()


@pytest.mark.parametrize("bad", ["short", KEY[:-1], KEY + "AAAA", "!" * 43])
def test_a_key_that_is_not_32_bytes_stops_the_start(bad):
    with pytest.raises(SystemExit) as stopped:
        read_environment({"MFA_ENCRYPTION_KEY": bad})
    assert "not usable" in str(stopped.value)
    assert bad not in str(stopped.value)  # a key is never echoed


def test_any_value_other_than_zero_keeps_it_required():
    for value in ["1", "true", "", "yes"]:
        _, settings = read_environment(
            {"SHELFLEDGER_MFA_REQUIRED": value, "MFA_ENCRYPTION_KEY": KEY}
        )
        assert settings.mfa_required_roles == MFA_ROLES


def test_the_key_maker_prints_a_usable_key(capsys):
    make_mfa_key()
    printed = capsys.readouterr().out.strip()
    assert len(parse_mfa_key(printed)) == 32


def test_the_app_will_not_be_built_without_the_identity_database(monkeypatch):
    from shelfledger.api import create_app

    monkeypatch.delenv("IDENTITY_DATABASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="IDENTITY_DATABASE_URL"):
        create_app("postgresql://x:y@localhost/none")
