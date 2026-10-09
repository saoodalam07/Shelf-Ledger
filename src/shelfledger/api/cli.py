"""Run the API: `shelfledger-api`.

Settings come from the environment: APP_DATABASE_URL (the app_user connection, required),
SHELFLEDGER_HOST (default 127.0.0.1), SHELFLEDGER_PORT (default 8000) and SHELFLEDGER_DOCS=1 to
serve /docs while developing. Put a TLS-terminating proxy in front and tell uvicorn which
proxy to trust (--forwarded-allow-ips) only through that proxy's own settings.
"""

import os
import sys

from shelfledger.api.app import create_app
from shelfledger.api.settings import ApiSettings


def main() -> None:
    import uvicorn

    if not os.environ.get("APP_DATABASE_URL"):
        sys.exit("APP_DATABASE_URL is not set. The API uses the app's own database role.")
    settings = ApiSettings(docs_enabled=os.environ.get("SHELFLEDGER_DOCS") == "1")
    uvicorn.run(
        create_app(settings=settings),
        host=os.environ.get("SHELFLEDGER_HOST", "127.0.0.1"),
        port=int(os.environ.get("SHELFLEDGER_PORT", "8000")),
        server_header=False,
    )


if __name__ == "__main__":
    main()
