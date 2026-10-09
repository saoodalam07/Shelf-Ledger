"""Two-step code maths, recovery codes and sealing of the secret. No database needed."""

import base64

import pytest

from shelfledger.identity import mfa

RFC_SECRET = b"12345678901234567890"  # the test secret of RFC 6238, appendix B

# (unix time, expected 8-digit code) from RFC 6238 appendix B (SHA-1)
RFC_VECTORS = [
    (59, "94287082"),
    (1111111109, "07081804"),
    (1111111111, "14050471"),
    (1234567890, "89005924"),
    (2000000000, "69279037"),
    (20000000000, "65353130"),
]


@pytest.mark.parametrize(("when", "eight"), RFC_VECTORS)
def test_codes_match_the_rfc_6238_test_vectors(when, eight):
    step = mfa.step_at(when)
    assert mfa.code_for_step(RFC_SECRET, step, digits=8) == eight
    assert mfa.code_for_step(RFC_SECRET, step) == eight[-6:]  # our 6-digit codes


def test_the_window_accepts_the_neighbouring_steps_only():
    now = 1_700_000_000
    step = mfa.step_at(now)
    for offset, accepted in [(-2, False), (-1, True), (0, True), (1, True), (2, False)]:
        code = mfa.code_for_step(RFC_SECRET, step + offset)
        found = mfa.matching_step(RFC_SECRET, code, now)
        assert (found == step + offset) if accepted else (found is None)


def test_a_wrong_code_or_a_malformed_one_never_matches():
    now = 1_700_000_000
    good = mfa.code_for_step(RFC_SECRET, mfa.step_at(now))
    wrong = "000000" if good != "000000" else "000001"
    assert mfa.matching_step(RFC_SECRET, wrong, now) is None
    for bad in [
        "",
        "12345",
        "1234567",
        "abcdef",
        "12 34 5x",
        None,
        123456,
        "١٢٣٤٥٦",
        "12345\n6\n7",
    ]:
        assert mfa.matching_step(RFC_SECRET, bad, now) is None


def test_spaces_in_a_typed_code_are_fine():
    now = 1_700_000_000
    code = mfa.code_for_step(RFC_SECRET, mfa.step_at(now))
    spaced = f"{code[:3]} {code[3:]}"
    assert mfa.matching_step(RFC_SECRET, spaced, now) == mfa.step_at(now)


def test_the_secret_text_is_what_authenticator_apps_expect():
    secret = mfa.new_secret()
    text = mfa.secret_text(secret)
    assert len(secret) == 20 and "=" not in text and text == text.upper()
    assert base64.b32decode(text + "=" * (-len(text) % 8)) == secret
    assert mfa.group_text(text).replace(" ", "") == text


def test_the_otpauth_link_names_the_issuer_and_settings():
    uri = mfa.otpauth_uri(RFC_SECRET, "rana.m")
    assert uri.startswith("otpauth://totp/ShelfLedger%3Arana.m?")
    for part in ["issuer=ShelfLedger", "digits=6", "period=30", "algorithm=SHA1"]:
        assert part in uri
    assert mfa.secret_text(RFC_SECRET) in uri
    # a name with odd characters cannot break out of the label
    assert "&" not in mfa.otpauth_uri(RFC_SECRET, "a&b=c").split("?")[0]


def test_recovery_codes_are_distinct_readable_and_hashed():
    codes = mfa.new_recovery_codes()
    assert len(codes) == 8 and len(set(codes)) == 8
    for code in codes:
        assert len(code) == 11 and code[5] == "-"
        assert mfa.clean_recovery_code(code) == code
        assert not set(code) & set("01lio")
    digests = {mfa.recovery_digest(c) for c in codes}
    assert len(digests) == 8 and all(len(d) == 32 for d in digests)


def test_typed_recovery_codes_are_forgiven_but_not_guessed():
    assert mfa.clean_recovery_code(" K3M9X Q7WP2 ") == "k3m9x-q7wp2"
    assert mfa.clean_recovery_code("k3m9xq7wp2") == "k3m9x-q7wp2"
    for bad in ["", "k3m9x-q7wp", "k3m9x-q7wp2x", "k3m9x-q7wp0", "123456", None]:
        assert mfa.clean_recovery_code(bad) is None


def test_a_recovery_code_is_not_a_valid_authenticator_code_and_back():
    assert mfa.clean_code("k3m9x-q7wp2") is None
    assert mfa.clean_recovery_code("123456") is None


def test_sealed_secrets_open_only_with_the_right_key_and_owner():
    key = base64.urlsafe_b64decode(mfa.generate_mfa_key() + "=")
    secret, owner = mfa.new_secret(), b"u" * 16
    sealed = mfa.seal(key, secret, owner)
    assert secret not in sealed
    assert mfa.unseal(key, sealed, owner) == secret
    with pytest.raises(mfa.SecretUnreadable):
        mfa.unseal(b"k" * 32, sealed, owner)  # another key
    with pytest.raises(mfa.SecretUnreadable):
        mfa.unseal(key, sealed, b"v" * 16)  # copied onto somebody else's row
    tampered = bytearray(sealed)
    tampered[-1] ^= 1
    with pytest.raises(mfa.SecretUnreadable):
        mfa.unseal(key, bytes(tampered), owner)
    for junk in [b"", b"\x01", b"\x02" + sealed[1:], sealed[:20]]:
        with pytest.raises(mfa.SecretUnreadable):
            mfa.unseal(key, junk, owner)


def test_sealing_twice_gives_different_bytes():
    key, owner, secret = b"k" * 32, b"u" * 16, mfa.new_secret()
    assert mfa.seal(key, secret, owner) != mfa.seal(key, secret, owner)


def test_the_key_text_round_trips_and_bad_keys_are_refused():
    text = mfa.generate_mfa_key()
    assert len(text) == 43 and len(mfa.parse_mfa_key(text)) == 32
    assert mfa.parse_mfa_key(f"  {text}\n") == mfa.parse_mfa_key(text)
    for bad in ["", "short", text[:-1], text + "AAAA", "!" * 43, None]:
        with pytest.raises(ValueError):
            mfa.parse_mfa_key(bad)
