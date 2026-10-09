"""Run the API: `shelfledger-api`.

Settings come from the environment:
- APP_DATABASE_URL: the app_user connection (required).
- IDENTITY_DATABASE_URL: the identity_user connection (required): sign-in, sessions, device keys.
- MFA_ENCRYPTION_KEY: 32 random bytes as 43 base64url characters, sealing the two-step secrets
  (make one with `shelfledger-make-mfa-key`). Required while two-step sign-in is required.
- SHELFLEDGER_MFA_REQUIRED: "1" (default) makes managers and admins use two-step sign-in;
  "0" makes it optional for everyone.
- SHELFLEDGER_HOST (default 127.0.0.1), SHELFLEDGER_PORT (default 8000) and SHELFLEDGER_DOCS=1 to
  serve /docs while developing.
Put a TLS-terminating proxy in front and tell uvicorn which proxy to trust
(--forwarded-allow-ips) only through that proxy's own settings.
"""

import os
import sys

from shelfledger.api.app import create_app
from shelfledger.api.settings import ApiSettings
from shelfledger.identity import IdentitySettings, Role, parse_mfa_key

MFA_ROLES = frozenset({Role.MANAGER, Role.ADMIN})


def read_environment(env: dict[str, str] | None = None) -> tuple[bytes | None, IdentitySettings]:
    """The two-step key and identity settings from the environment. Exits with a clear message
    when the setup would leave required two-step sign-in without a key."""
    env = os.environ if env is None else env
    required = env.get("SHELFLEDGER_MFA_REQUIRED", "1") != "0"
    raw_key = env.get("MFA_ENCRYPTION_KEY", "").strip()
    key = None
    if raw_key:
        try:
            key = parse_mfa_key(raw_key)
        except ValueError as error:
            sys.exit(f"MFA_ENCRYPTION_KEY is not usable: {error}")
    if required and key is None:
        sys.exit(
            "MFA_ENCRYPTION_KEY is not set, but managers and admins must use two-step sign-in. "
            "Make a key with shelfledger-make-mfa-key, or set SHELFLEDGER_MFA_REQUIRED=0."
        )
    return key, IdentitySettings(mfa_required_roles=MFA_ROLES if required else frozenset())


def main() -> None:
    import uvicorn

    if not os.environ.get("APP_DATABASE_URL"):
        sys.exit("APP_DATABASE_URL is not set. The API uses the app's own database role.")
    if not os.environ.get("IDENTITY_DATABASE_URL"):
        sys.exit("IDENTITY_DATABASE_URL is not set. Sign-in uses the identity database role.")
    key, identity_settings = read_environment()
    settings = ApiSettings(docs_enabled=os.environ.get("SHELFLEDGER_DOCS") == "1")
    uvicorn.run(
        create_app(settings=settings, mfa_key=key, identity_settings=identity_settings),
        host=os.environ.get("SHELFLEDGER_HOST", "127.0.0.1"),
        port=int(os.environ.get("SHELFLEDGER_PORT", "8000")),
        server_header=False,
    )


def make_mfa_key() -> None:
    """Print a new two-step encryption key. Keep it secret and back it up: without it the
    stored authenticator secrets cannot be opened."""
    from shelfledger.identity import generate_mfa_key

    print(generate_mfa_key())


if __name__ == "__main__":
    main()
