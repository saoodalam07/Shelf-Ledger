"""The web app as the server hands it out, and the rules its code must keep."""

import re
from pathlib import Path
from typing import get_args

import pytest
from ui_words import dictionary

from shelfledger.alerts import AlertState, Resolution
from shelfledger.api.routes import admin as admin_routes
from shelfledger.api.routes import ui
from shelfledger.carts import CartState
from shelfledger.cases import CaseState, Outcome
from shelfledger.identity import Role

STATIC = Path(ui.STATIC)
JS = sorted((STATIC / "js").glob("*.js"))
WANTED = {"index.html", "style.css"} | {f"js/{p.name}" for p in JS}


# ------------------------------------------------------------------------- serving


def test_the_app_is_served_at_app_and_root_redirects_there(client):
    assert client.get("/", follow_redirects=False).status_code == 307
    assert client.get("/", follow_redirects=False).headers["location"] == "/app/"
    moved = client.get("/app", follow_redirects=False)
    assert moved.status_code == 308 and moved.headers["location"] == "/app/"
    page = client.get("/app/")
    assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
    assert "<title>ShelfLedger</title>" in page.text


def test_every_file_of_the_app_is_served_with_the_right_type(client):
    found = {p.relative_to(STATIC).as_posix() for p in STATIC.rglob("*") if p.is_file()}
    assert found == WANTED  # nothing unplanned sits in the static folder
    kinds = {".js": "text/javascript", ".css": "text/css", ".html": "text/html"}
    for name in sorted(found):
        response = client.get(f"/app/{name}")
        assert response.status_code == 200, name
        assert response.headers["content-type"].startswith(kinds[Path(name).suffix]), name
        assert response.content == (STATIC / name).read_bytes()


def test_the_page_has_its_own_strict_content_security_policy(client):
    for name in ("", "style.css", "js/main.js"):
        policy = client.get(f"/app/{name}").headers["content-security-policy"]
        assert policy == ui.UI_CSP
    for directive in (
        "default-src 'none'",
        "script-src 'self'",
        "style-src 'self'",
        "connect-src 'self'",
        "base-uri 'none'",
        "form-action 'none'",
        "frame-ancestors 'none'",
    ):
        assert directive in ui.UI_CSP
    assert "unsafe" not in ui.UI_CSP and "*" not in ui.UI_CSP and "http" not in ui.UI_CSP


def test_the_other_safe_headers_still_apply_to_the_app(client):
    response = client.get("/app/")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert "camera=()" in response.headers["permissions-policy"]
    assert len(response.headers["x-request-id"]) >= 8


def test_the_api_keeps_its_own_locked_down_policy(client):
    assert (
        "default-src 'none'; frame-ancestors 'none'"
        == (client.get("/healthz").headers["content-security-policy"])
    )
    assert client.get("/healthz").headers["cache-control"] == "no-store"


def test_a_screen_asks_the_server_whether_it_changed(client):
    first = client.get("/app/js/main.js")
    assert first.headers["cache-control"] == "no-cache"
    again = client.get("/app/js/main.js", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304 and again.content == b""
    assert again.headers["content-security-policy"] == ui.UI_CSP
    stale = client.get("/app/js/main.js", headers={"If-None-Match": '"old"'})
    assert stale.status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/app/nothing.js",
        "/app/js/",
        "/app/js",
        "/app/../pyproject.toml",
        "/app/%2e%2e/pyproject.toml",
        "/app/js/%2e%2e/%2e%2e/api/app.py",
        "/app/..%2fapp.py",
        "/app/index.html%00.js",
        "/app/js/main.js/",
        "/app//etc/passwd",
        "/app/static/index.html",
    ],
)
def test_nothing_outside_the_list_is_served(client, path):
    response = client.get(path, follow_redirects=False)
    assert response.status_code in (307, 308, 404), (path, response.status_code)
    if response.status_code == 404:
        assert "root" not in response.text and "import " not in response.text


def test_the_app_only_answers_get(client):
    for method in ("post", "put", "delete", "patch"):
        assert getattr(client, method)("/app/").status_code == 405
    assert client.head("/app/").status_code == 200


def test_the_app_does_not_need_a_sign_in_to_load_but_its_data_does(client):
    assert client.get("/app/").status_code == 200
    assert client.get("/v1/carts").status_code == 401


# --------------------------------------------------------- what the code must never do


def _sources():
    return {p.name: p.read_text() for p in JS} | {
        "index.html": (STATIC / "index.html").read_text(),
        "style.css": (STATIC / "style.css").read_text(),
    }


@pytest.mark.parametrize(
    "pattern",
    [
        r"\.innerHTML",
        r"\.outerHTML",
        r"insertAdjacentHTML",
        r"document\.write",
        r"\beval\s*\(",
        r"new\s+Function",
        r"setTimeout\s*\(\s*['\"`]",
        r"javascript:",
        r"\bdata:text/html",
        r"\bimportScripts\b",
    ],
)
def test_the_code_never_turns_text_into_markup_or_code(pattern):
    for name, source in _sources().items():
        assert not re.search(pattern, source), (name, pattern)


def test_the_page_has_no_inline_code_and_no_outside_addresses():
    page = (STATIC / "index.html").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", page)  # every script is a file
    assert not re.search(r"<style", page)
    assert not re.search(r"\bstyle\s*=", page)
    assert not re.search(r"\bon[a-z]+\s*=", page)
    for name, source in _sources().items():
        assert not re.search(r"https?://", source), name  # no font, script or image from elsewhere


def test_the_token_is_kept_for_the_tab_only():
    core = (STATIC / "js" / "core.js").read_text()
    assert "sessionStorage" in core
    for name, source in _sources().items():
        assert "localStorage.setItem('sl-token'" not in source, name
        assert not re.search(r"localStorage[^;\n]*token", source, re.I), name


def test_every_screen_has_a_mount_function_and_main_knows_it():
    main = (STATIC / "js" / "main.js").read_text()
    for name in ("carts", "cases", "alerts", "racks", "stock", "users", "devices"):
        assert "export function mount" in (STATIC / "js" / f"{name}.js").read_text()
        assert f"from './{name}.js'" in main


# ------------------------------------------------------------------------- the words


def test_english_and_roman_urdu_have_the_same_words_and_blanks():
    d = dictionary()
    assert d["en"].keys() == d["ur"].keys()
    assert len(d["en"]) > 250
    for key, text in d["en"].items():
        assert text.strip() and d["ur"][key].strip(), key
        assert set(re.findall(r"\{(\w+)\}", text)) == set(re.findall(r"\{(\w+)\}", d["ur"][key])), (
            key
        )


def test_every_word_the_code_asks_for_exists():
    words = dictionary()["en"]
    asked = set()
    for path in JS:
        if path.name == "i18n.js":
            continue
        source = path.read_text()
        asked |= set(re.findall(r"\bt\('([^']+)'", source))
        for pair in re.findall(r"\bt\((?:[^()']*\?\s*)?'([^']+)'\s*:\s*'([^']+)'", source):
            asked |= set(pair)
    asked -= {"key"}  # the example in a comment
    prefixes = {k for k in asked if k.endswith(".")}
    missing = sorted(k for k in asked - prefixes if k not in words)
    assert not missing, missing


def test_the_words_follow_the_backend_lists():
    """A new role, state or outcome on the server must get words before the tests pass."""
    words = dictionary()
    device_types = get_args(admin_routes.DeviceIn.model_fields["device_type"].annotation)
    expected = (
        [f"role.{r.value}" for r in Role]
        + [f"state.{s.value}" for s in CartState]
        + [f"cstate.{s.value}" for s in CaseState]
        + [f"astate.{s.value}" for s in AlertState]
        + [f"outcome.{o.value}" for o in Outcome]
        + [f"outcome.{o.value}.help" for o in Outcome]
        + [f"res.{r.value}" for r in Resolution]
        + [f"dtype.{d}" for d in device_types]
        + [f"dstate.{s}" for s in ("active", "degraded", "revoked")]
        + [f"src.{s}" for s in ("camera", "scan", "fix")]
        + [f"nav.{n}" for n in ("carts", "cases", "alerts", "racks", "stock", "users", "devices")]
    )
    for lang in ("en", "ur"):
        assert not [k for k in expected if k not in words[lang]], lang


def test_a_review_is_never_worded_as_an_accusation():
    banned = re.compile(
        r"\b(thief|thieves|theft|stole|stolen|steal|shoplift|criminal|guilty|caught)", re.I
    )
    for lang, table in dictionary().items():
        for key, text in table.items():
            assert not banned.search(text), (lang, key, text)
    for key in ("cstate.Open", "astate.Open"):
        assert dictionary()["en"][key] == "Review needed"
        assert dictionary()["ur"][key] == "Review needed"


def test_the_menu_of_each_role_matches_what_the_server_allows():
    """The menu only hides screens; this checks it never offers one the role cannot use."""
    main = (STATIC / "js" / "main.js").read_text()
    block = main.split("const MENU = {")[1].split("};")[0]
    menu = {
        role: re.findall(r"'(\w+)'", items)
        for role, items in re.findall(r"(\w+):\s*\[([^\]]*)\]", block)
    }
    assert set(menu) == {r.value for r in Role}
    assert menu["cashier"] == ["carts"]
    assert menu["floor_staff"] == ["alerts", "racks"]
    assert menu["admin"] == ["users", "devices"]
    assert menu["ml_engineer"] == []
    assert "stock" not in menu["floor_staff"] and "cases" not in menu["floor_staff"]
    assert "cases" not in menu["cashier"] and "users" not in menu["manager"]


def test_a_route_may_set_only_its_cache_and_content_policy_never_the_other_safe_headers():
    from fastapi import FastAPI, Response
    from starlette.testclient import TestClient

    from shelfledger.api.middleware import SafetyMiddleware
    from shelfledger.api.settings import ApiSettings

    app = FastAPI()
    app.add_middleware(SafetyMiddleware, settings=ApiSettings())

    @app.get("/try")
    def _try(response: Response):
        for name in (
            "cache-control",
            "content-security-policy",
            "x-frame-options",
            "x-content-type-options",
            "referrer-policy",
            "permissions-policy",
        ):
            response.headers[name] = "ROUTE"
        return {}

    got = TestClient(app).get("/try").headers
    assert got["cache-control"] == "ROUTE"
    assert got["content-security-policy"] == "ROUTE"
    assert got["x-frame-options"] == "DENY"
    assert got["x-content-type-options"] == "nosniff"
    assert got["referrer-policy"] == "no-referrer"
    assert got["permissions-policy"].startswith("camera=()")
