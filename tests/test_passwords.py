"""Password hashing and policy."""

import pytest

from shelfledger.identity.errors import PasswordPolicyError
from shelfledger.identity.passwords import (
    MAX_LENGTH,
    MIN_LENGTH,
    burn_time,
    hash_password,
    needs_rehash,
    validate_password,
    verify_password,
)

GOOD = "correct horse battery staple"


def test_hash_is_argon2id_and_never_contains_the_password():
    hashed = hash_password(GOOD)
    assert hashed.startswith("$argon2id$")
    assert GOOD not in hashed


def test_same_password_gets_a_different_hash_each_time():
    assert hash_password(GOOD) != hash_password(GOOD)


def test_correct_password_verifies_and_wrong_one_does_not():
    hashed = hash_password(GOOD)
    assert verify_password(hashed, GOOD) is True
    assert verify_password(hashed, GOOD + "x") is False
    assert verify_password(hashed, "") is False


def test_garbage_hash_is_a_failed_check_not_a_crash():
    assert verify_password("not-a-hash", GOOD) is False
    assert verify_password("", GOOD) is False


def test_oversized_password_is_refused_without_hashing():
    hashed = hash_password(GOOD)
    assert verify_password(hashed, "a" * (MAX_LENGTH + 1)) is False


def test_equivalent_unicode_forms_are_the_same_password():
    composed = "café au lait 2026!"
    decomposed = "café au lait 2026!"
    assert composed != decomposed
    assert verify_password(hash_password(composed), decomposed) is True


def test_fresh_hash_does_not_need_rehash():
    assert needs_rehash(hash_password(GOOD)) is False


def test_burn_time_never_raises():
    burn_time("anything")
    burn_time("a" * 1000)


def test_good_password_is_accepted():
    validate_password(GOOD, "alice")


def test_too_short_is_rejected():
    with pytest.raises(PasswordPolicyError, match=str(MIN_LENGTH)):
        validate_password("abcdefghijk")  # 11 characters


def test_too_long_is_rejected():
    with pytest.raises(PasswordPolicyError):
        validate_password("ab12" * 40)


@pytest.mark.parametrize("weak", ["password1234", "PASSWORD1234", "123456789012", "qwertyuiop12"])
def test_common_passwords_are_rejected(weak):
    with pytest.raises(PasswordPolicyError, match="common"):
        validate_password(weak)


def test_few_distinct_characters_are_rejected():
    with pytest.raises(PasswordPolicyError, match="few"):
        validate_password("abababababab")


def test_password_containing_username_is_rejected():
    with pytest.raises(PasswordPolicyError, match="username"):
        validate_password("my-AliceSmith-secret", "alicesmith")


def test_short_usernames_do_not_trigger_the_username_rule():
    validate_password("my-ab-secret-phrase", "ab")


def test_length_is_counted_after_normalisation():
    # 12 "ﬁ" ligatures normalise to 24 characters, which is long enough
    validate_password("ﬁ" * 12 + "xyz!")
