"""Small things every part of the kit shares."""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path


class KitError(ValueError):
    """Something the person can fix. The message says what to do; it never carries file contents."""


MAX_NAME = 60
# characters Windows does not allow in a folder name, plus control characters
_BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
_RESERVED = {
    "con",
    "prn",
    "aux",
    "nul",
    *(f"com{i}" for i in range(1, 10)),
    *(f"lpt{i}" for i in range(1, 10)),
}


def clean_name(raw: str, what: str = "name") -> str:
    """A product name that is safe as a folder name on Windows, Mac and Linux."""
    if not isinstance(raw, str):
        raise KitError(f"The {what} must be text.")
    text = unicodedata.normalize("NFC", " ".join(raw.split()))
    if not text:
        raise KitError(f"The {what} is empty.")
    if len(text) > MAX_NAME:
        raise KitError(f"The {what} is longer than {MAX_NAME} characters.")
    if _BAD_NAME.search(text):
        raise KitError(f'The {what} "{text}" has a character that cannot be in a folder name.')
    if text.endswith(".") or text.split(".")[0].lower() in _RESERVED:
        raise KitError(f'The {what} "{text}" cannot be used as a folder name on Windows.')
    if text.startswith("_"):
        raise KitError(f'The {what} "{text}" must not start with "_" (kept for "_unknown").')
    return text


def write_text_atomic(path: Path, text: str, *, overwrite: bool = True) -> None:
    """Write the file completely or not at all, so a crash never leaves half a file."""
    path = Path(path)
    if not overwrite and path.exists():
        raise KitError(f"{path.name} already exists. Choose another name or remove it first.")
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise KitError(f"Could not write {path.name}. Is the folder writable?") from None
