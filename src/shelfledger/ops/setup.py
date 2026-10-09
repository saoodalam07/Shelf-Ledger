"""Make and check the `.env` file that holds every secret: `python -m shelfledger.ops.setup`.

    python -m shelfledger.ops.setup make-env [--out .env]
    python -m shelfledger.ops.setup check-env [--file .env]

make-env writes a NEW file with random passwords and a fresh two-step key, readable by you only.
It never overwrites an existing file: the database keeps the passwords it was first started
with, so replacing them by accident would lock you out. It never prints a secret.

check-env reads a file and says what is wrong, without ever printing a value: missing or
placeholder entries, passwords that break a connection address, the same password used twice,
a bad two-step key, a connection address whose password does not match, a file other people
on the machine can read.
"""

import argparse
import os
import re
import secrets
import stat
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from shelfledger.identity import generate_mfa_key, parse_mfa_key

PASSWORD_KEYS = (
    "POSTGRES_PASSWORD",
    "MIGRATION_OWNER_PASSWORD",
    "APP_USER_PASSWORD",
    "IDENTITY_USER_PASSWORD",
)
# connection address -> (the role it must use, the variable that holds that role's password)
URL_KEYS = {
    "MIGRATION_DATABASE_URL": ("migration_owner", "MIGRATION_OWNER_PASSWORD"),
    "APP_DATABASE_URL": ("app_user", "APP_USER_PASSWORD"),
    "IDENTITY_DATABASE_URL": ("identity_user", "IDENTITY_USER_PASSWORD"),
}
REQUIRED = ("POSTGRES_USER", "POSTGRES_DB", *PASSWORD_KEYS, *URL_KEYS, "SHELFLEDGER_MFA_REQUIRED")
MIN_PASSWORD = 16
_URL_SAFE = re.compile(r"^[A-Za-z0-9._~-]+$")
_NAME = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")
_PLACEHOLDER = re.compile(r"replace[-_ ]?me|changeme|change[-_]me|example|your[-_]", re.IGNORECASE)


class SetupError(Exception):
    pass


def parse_env(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            raise SetupError(f"Line {number}: expected NAME=value.")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[key] = value
    return values


def render_env(user: str = "shelfledger_admin", database: str = "shelfledger") -> str:
    def password() -> str:
        return secrets.token_hex(24)  # 192 bits, letters and digits only: safe inside an address

    admin, owner, app, identity = (password() for _ in range(4))
    host = "127.0.0.1:5432"  # for tools run on this machine; the containers use their own
    return f"""# Written by shelfledger.ops.setup. Never commit this file or send it to anyone.
# Back up MFA_ENCRYPTION_KEY: without it the stored authenticator secrets cannot be opened.
# The database keeps the passwords it was first started with: changing them here later does
# not change them there.

POSTGRES_USER={user}
POSTGRES_PASSWORD={admin}
POSTGRES_DB={database}

MIGRATION_OWNER_PASSWORD={owner}
APP_USER_PASSWORD={app}
IDENTITY_USER_PASSWORD={identity}

MIGRATION_DATABASE_URL=postgresql+psycopg://migration_owner:{owner}@{host}/{database}
APP_DATABASE_URL=postgresql+psycopg://app_user:{app}@{host}/{database}
IDENTITY_DATABASE_URL=postgresql+psycopg://identity_user:{identity}@{host}/{database}

MFA_ENCRYPTION_KEY={generate_mfa_key()}
SHELFLEDGER_MFA_REQUIRED=1
"""


def make_env(path: Path) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL  # fails if the file is already there
    try:
        fd = os.open(path, flags, 0o600)
    except FileExistsError:
        raise SetupError(
            f"{path} already exists, so nothing was changed. The database keeps the passwords it "
            "started with; delete the file yourself only if you also delete the database."
        ) from None
    except OSError as error:
        raise SetupError(f"Cannot write {path}: {error.strerror or error}") from None
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(render_env())


def check_env(values: dict[str, str], *, mode: int | None = None) -> list[str]:
    """Every problem found, in plain words. Values are never part of a message."""
    problems: list[str] = []
    for key in REQUIRED:
        value = values.get(key, "")
        if not value:
            problems.append(f"{key} is missing or empty.")
        elif _PLACEHOLDER.search(value):
            problems.append(f"{key} still has a placeholder value.")
    for key in ("POSTGRES_USER", "POSTGRES_DB"):
        if values.get(key) and not _NAME.match(values[key]):
            problems.append(f"{key} may use only lower-case letters, digits and '_'.")
    seen: dict[str, str] = {}
    for key in PASSWORD_KEYS:
        value = values.get(key, "")
        if not value:
            continue
        if not _URL_SAFE.match(value):
            problems.append(
                f"{key} has characters that break a connection address. "
                "Use letters, digits, '.', '_', '~' and '-' only."
            )
        if len(value) < MIN_PASSWORD:
            problems.append(f"{key} is shorter than {MIN_PASSWORD} characters.")
        if value in seen:
            problems.append(f"{key} is the same as {seen[value]}. Every role needs its own.")
        seen.setdefault(value, key)
    for key, (role, pass_key) in URL_KEYS.items():
        url = values.get(key, "")
        if not url:
            continue
        try:
            parts = urlsplit(url)
            user, password = unquote(parts.username or ""), unquote(parts.password or "")
        except ValueError:
            problems.append(f"{key} is not a readable address.")
            continue
        if user != role:
            problems.append(f"{key} must connect as {role}.")
        elif values.get(pass_key) and password != values[pass_key]:
            problems.append(f"The password inside {key} does not match {pass_key}.")
        db = parts.path.lstrip("/")
        if values.get("POSTGRES_DB") and db != values["POSTGRES_DB"]:
            problems.append(f"{key} points at a different database than POSTGRES_DB.")
    required = values.get("SHELFLEDGER_MFA_REQUIRED", "1") != "0"
    if values.get("SHELFLEDGER_MFA_REQUIRED") not in ("0", "1", None, ""):
        problems.append("SHELFLEDGER_MFA_REQUIRED must be 1 or 0.")
    key_text = values.get("MFA_ENCRYPTION_KEY", "")
    if key_text:
        try:
            parse_mfa_key(key_text)
        except ValueError:
            problems.append("MFA_ENCRYPTION_KEY is not a valid key. Make one with make-env.")
    elif required:
        problems.append("MFA_ENCRYPTION_KEY is missing, but two-step sign-in is required.")
    if mode is not None and mode & (stat.S_IRWXG | stat.S_IRWXO):
        problems.append("Other users of this machine can read the file. Run: chmod 600 .env")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m shelfledger.ops.setup",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("make-env", help="write a new .env with random secrets")
    make.add_argument("--out", default=".env")
    check = sub.add_parser("check-env", help="find mistakes in an existing .env")
    check.add_argument("--file", default=".env")
    args = parser.parse_args(argv)
    try:
        if args.command == "make-env":
            make_env(Path(args.out))
            print(
                f"Wrote {args.out} with new random secrets (not shown). Back up "
                "MFA_ENCRYPTION_KEY somewhere safe, and keep the file out of git."
            )
            return 0
        path = Path(args.file)
        try:
            text = path.read_text(encoding="utf-8")
            mode = path.stat().st_mode if os.name == "posix" else None
        except OSError as error:
            raise SetupError(f"Cannot read {path}: {error.strerror or error}") from None
        problems = check_env(parse_env(text), mode=mode)
    except SetupError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    for problem in problems:
        print(f"PROBLEM: {problem}")
    if not problems:
        print("The file looks right.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
