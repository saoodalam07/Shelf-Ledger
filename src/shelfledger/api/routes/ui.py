"""The web app: a few static files served from memory.

Only files found in the static folder at start-up can be asked for, by their exact name, so a
request path never touches the file system. The app runs on the same address as the API, so it
needs no cross-origin access. Its content-security policy allows scripts and styles from this
address only (no inline code), and talks to this address only.
"""

import hashlib
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, Response

router = APIRouter(include_in_schema=False)

STATIC = Path(__file__).resolve().parent.parent / "static"
_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}
UI_CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)


def _load() -> dict[str, tuple[bytes, str, str]]:
    found: dict[str, tuple[bytes, str, str]] = {}
    if not STATIC.is_dir():
        return found
    for path in sorted(STATIC.rglob("*")):
        if path.is_file() and path.suffix in _TYPES:
            body = path.read_bytes()
            etag = '"' + hashlib.sha256(body).hexdigest()[:20] + '"'
            found[path.relative_to(STATIC).as_posix()] = (body, _TYPES[path.suffix], etag)
    return found


FILES = _load()


@router.get("/")
def root() -> RedirectResponse:
    return RedirectResponse("/app/", status_code=307)


@router.get("/app")
def without_slash() -> RedirectResponse:
    return RedirectResponse("/app/", status_code=308)


@router.api_route("/app/{name:path}", methods=["GET", "HEAD"])
def asset(name: str, request: Request) -> Response:
    entry = FILES.get(name or "index.html")
    if entry is None:
        return Response(status_code=404, content=b"Not found", media_type="text/plain")
    body, content_type, etag = entry
    headers = {
        "Content-Security-Policy": UI_CSP,
        "Cache-Control": "no-cache",  # keep a copy, but ask whether it changed every time
        "ETag": etag,
    }
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers=headers)
    return Response(content=body, media_type=content_type, headers=headers)
