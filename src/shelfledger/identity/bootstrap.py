"""Create the first admin of a store from the command line.

    shelfledger-bootstrap-admin --username owner1 --store s1

The password is typed at a hidden prompt, never passed as an argument (arguments show up in
process lists and shell history). The database URL comes from IDENTITY_DATABASE_URL
(the identity role).
"""

import argparse
import getpass
import os
import sys

from shelfledger.identity.db import connect_with
from shelfledger.identity.errors import IdentityError
from shelfledger.identity.service import IdentityService


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create the first admin of a store.")
    parser.add_argument("--username", required=True)
    parser.add_argument("--store", required=True)
    args = parser.parse_args(argv)

    url = os.environ.get("IDENTITY_DATABASE_URL")
    if not url:
        print("Error: IDENTITY_DATABASE_URL is not set.", file=sys.stderr)
        return 2

    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        print("Error: the two passwords do not match.", file=sys.stderr)
        return 1

    service = IdentityService(connect_with(url))
    try:
        user_id = service.bootstrap_admin(
            username=args.username, password=password, store_id=args.store
        )
    except IdentityError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Admin created: {user_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
