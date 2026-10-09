"""Reads the two word lists out of the web app's i18n.js without running it."""

import re
from pathlib import Path

from shelfledger.api.routes import ui

I18N = Path(ui.STATIC) / "js" / "i18n.js"


def dictionary():
    """Read the two word lists out of i18n.js without running it."""
    source = (I18N).read_text()
    literals: list[str] = []

    def keep(match):
        literals.append(match.group(1).replace("\\'", "'"))
        return f"\x00{len(literals) - 1}\x00"

    flat = re.sub(r"'((?:[^'\\\n]|\\.)*)'", keep, re.sub(r"//[^\n]*", "", source))
    out = {}
    for name in ("en", "ur"):
        block = flat.split(f"const {name} = {{")[1].split("\n};")[0]
        pairs = re.findall(r"(\x00\d+\x00|[A-Za-z_]\w*)\s*:\s*\x00(\d+)\x00", block)
        table = {}
        for key, value in pairs:
            key = literals[int(key.strip("\x00"))] if key.startswith("\x00") else key
            assert key not in table, f"{name}: {key} appears twice"
            table[key] = literals[int(value)]
        out[name] = table
    return out
