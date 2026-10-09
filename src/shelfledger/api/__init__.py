"""HTTP API: the door between the screens and cameras and the services.

It adds no business rules of its own. It checks who is asking (a login session for people, a
signature for cameras), checks the shape of the request, calls one service method and turns the
answer or the error into a safe response. Every rule that matters lives in the services and the
database, so the API cannot be used to get around it.
"""

from shelfledger.api.app import create_app
from shelfledger.api.settings import ApiSettings

__all__ = ["ApiSettings", "create_app"]
