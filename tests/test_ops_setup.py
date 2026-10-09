"""make-env and check-env: random secrets, no overwriting, mistakes found without leaking values."""

import os
import stat

import pytest

from shelfledger.ops import setup
from shelfledger.ops.setup import SetupError, check_env, parse_env


@pytest.fixture
def good():
    return parse_env(setup.render_env())


def problems(values, **kw):
    return check_env(values, **kw)


# ------------------------------------------------------------------ making the file


def test_a_made_file_passes_its_own_check(good):
    assert problems(good) == []


def test_every_secret_is_random_and_different_each_time():
    a, b = parse_env(setup.render_env()), parse_env(setup.render_env())
    for key in (*setup.PASSWORD_KEYS, "MFA_ENCRYPTION_KEY"):
        assert a[key] != b[key]
    assert len({a[k] for k in setup.PASSWORD_KEYS}) == 4
    assert all(len(a[k]) == 48 for k in setup.PASSWORD_KEYS)  # 192 bits as hex


def test_the_file_is_written_owner_only_and_never_overwritten(tmp_path, capsys):
    target = tmp_path / ".env"
    assert setup.main(["make-env", "--out", str(target)]) == 0
    out = capsys.readouterr().out
    text = target.read_text()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    for value in parse_env(text).values():
        if len(value) >= 16:
            assert value not in out  # secrets are never printed
    assert setup.main(["make-env", "--out", str(target)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert target.read_text() == text  # untouched


def test_a_symlink_in_the_way_is_not_followed(tmp_path, capsys):
    victim = tmp_path / "victim"
    victim.write_text("keep me")
    link = tmp_path / ".env"
    link.symlink_to(victim)
    assert setup.main(["make-env", "--out", str(link)]) == 1
    assert victim.read_text() == "keep me"


def test_an_unwritable_place_is_a_plain_error(tmp_path, capsys):
    assert setup.main(["make-env", "--out", str(tmp_path / "nope" / ".env")]) == 1
    assert "Cannot write" in capsys.readouterr().err


# ------------------------------------------------------------------ reading the file


def test_parse_handles_comments_quotes_and_blank_lines():
    values = parse_env("# c\n\nA=1\nB = \"two words\"\nC='x'\nD=\n")
    assert values == {"A": "1", "B": "two words", "C": "x", "D": ""}


@pytest.mark.parametrize("bad", ["just words", "lower=case", "=novalue", "1A=x"])
def test_parse_rejects_lines_that_are_not_settings(bad):
    with pytest.raises(SetupError, match="Line 1"):
        parse_env(bad)


# ------------------------------------------------------------------ finding mistakes


@pytest.mark.parametrize("key", setup.REQUIRED)
def test_each_missing_key_is_found(good, key):
    del good[key]
    assert any(p.startswith(f"{key} is missing") for p in problems(good))


def test_the_shipped_example_file_is_refused():
    from pathlib import Path

    text = (Path(__file__).resolve().parents[1] / ".env.example").read_text()
    found = problems(parse_env(text))
    assert any("placeholder" in p for p in found)
    assert any("MFA_ENCRYPTION_KEY" in p for p in found)


@pytest.mark.parametrize(
    "bad",
    [
        "pa ss word 1234567890",
        "p@ss/word:1234567890x",
        "ünïcode-password-xx",
        "pass@word1234567890",
        "pass:word1234567890",
        "pass/word1234567890",
        "pass%word1234567890",
    ],
)
def test_passwords_that_break_an_address_are_found(good, bad):
    good["APP_USER_PASSWORD"] = bad
    assert any("break a connection address" in p for p in problems(good))


def test_short_passwords_are_found(good):
    good["IDENTITY_USER_PASSWORD"] = "short"
    assert any("shorter than" in p for p in problems(good))


def test_reused_passwords_are_found(good):
    good["APP_USER_PASSWORD"] = good["IDENTITY_USER_PASSWORD"]
    assert any("same as" in p for p in problems(good))


def test_an_address_with_the_wrong_password_is_found(good):
    good["APP_DATABASE_URL"] = good["APP_DATABASE_URL"].replace(good["APP_USER_PASSWORD"], "x" * 40)
    assert any("does not match APP_USER_PASSWORD" in p for p in problems(good))


def test_an_address_with_the_wrong_role_is_found(good):
    good["APP_DATABASE_URL"] = good["APP_DATABASE_URL"].replace("app_user", "migration_owner")
    assert any("must connect as app_user" in p for p in problems(good))


def test_an_address_for_another_database_is_found(good):
    good["IDENTITY_DATABASE_URL"] = good["IDENTITY_DATABASE_URL"].rsplit("/", 1)[0] + "/other"
    assert any("different database" in p for p in problems(good))


def test_a_bad_two_step_key_is_found(good):
    good["MFA_ENCRYPTION_KEY"] = "not-a-key"
    assert any("MFA_ENCRYPTION_KEY is not a valid key" in p for p in problems(good))


def test_the_key_may_be_missing_only_when_two_step_is_off(good):
    del good["MFA_ENCRYPTION_KEY"]
    assert any("two-step sign-in is required" in p for p in problems(good))
    good["SHELFLEDGER_MFA_REQUIRED"] = "0"
    assert problems(good) == []


def test_the_two_step_switch_must_be_0_or_1(good):
    good["SHELFLEDGER_MFA_REQUIRED"] = "yes"
    assert any("must be 1 or 0" in p for p in problems(good))


def test_database_and_user_names_are_checked(good):
    good["POSTGRES_DB"] = "Bad Name; DROP"
    assert any("POSTGRES_DB may use only" in p for p in problems(good))


def test_a_file_others_can_read_is_found(good):
    assert any("Other users" in p for p in problems(good, mode=0o644))
    assert problems(good, mode=0o600) == []


def test_messages_never_contain_a_secret(good):
    good["APP_USER_PASSWORD"] = "bad password with spaces SECRET123"
    good["MFA_ENCRYPTION_KEY"] = "SECRETKEY456"
    text = "\n".join(problems(good))
    assert "SECRET123" not in text and "SECRETKEY456" not in text


def test_check_command_exit_codes_and_output(tmp_path, capsys):
    target = tmp_path / ".env"
    setup.make_env(target)
    capsys.readouterr()
    assert setup.main(["check-env", "--file", str(target)]) == 0
    assert "looks right" in capsys.readouterr().out
    os.chmod(target, 0o644)
    assert setup.main(["check-env", "--file", str(target)]) == 1
    assert "PROBLEM: Other users" in capsys.readouterr().out
    assert setup.main(["check-env", "--file", str(tmp_path / "missing")]) == 1
    assert "Cannot read" in capsys.readouterr().err
    target.write_text("junk line")
    assert setup.main(["check-env", "--file", str(target)]) == 1
    assert "Line 1" in capsys.readouterr().err
