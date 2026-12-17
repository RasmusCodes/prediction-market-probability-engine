"""Read the Kalshi settings from ``.env`` for ``pmpe daemon`` and ``pmpe reconcile``.

On Linux, systemd loads ``.env`` through ``EnvironmentFile=`` (deploy/pmpe.service). A terminal, Windows included,
has nothing that does, so both commands call ``load_env_file`` before they read the environment:

* the file is ``.env`` in the pmpe home: the repository root, or PMPE_HOME when that is set;
* only ``KALSHI_*`` names are read; every other line is skipped;
* a variable already in the environment wins: the file never overrides the shell or systemd;
* blank lines and lines starting with ``#`` or ``;`` are skipped, ``export NAME=value`` is accepted, a `` #``
  comment after a value is dropped unless it sits inside quotes, and one pair of matching quotes around a value is
  removed. Backslashes stay as typed, so a Windows path needs no escaping (quote a path that contains `` #``);
* UTF-8 (with or without a byte-order mark) and UTF-16 with a byte-order mark are read: Notepad and the ``>``
  redirect of Windows PowerShell 5.1 write those;
* ``PMPE_NO_DOTENV=1`` turns the loader off. The test suite sets it, so no test reads a real ``.env``.

Values are never printed or logged; the callers log the names that were set.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import MutableMapping

from ..paths import paths

__all__ = ["ENV_PREFIX", "EnvFileError", "load_env_file", "parse_env_text"]

ENV_PREFIX = "KALSHI_"
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_COMMENT = re.compile(r"\s+#.*\Z")


class EnvFileError(ValueError):
    """The .env file exists but cannot be read as text."""


def parse_env_text(text: str) -> dict[str, str]:
    """NAME -> value for every well-formed ``NAME=value`` line (a later line wins)."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "#;":
            continue
        if line.startswith(("export ", "export\t")):
            line = line[7:].lstrip()
        name, sep, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if not sep or not _NAME.match(name):
            continue
        if not _quoted(value):                  # a " #" comment counts only outside quotes
            value = _COMMENT.sub("", value)
        if _quoted(value):
            value = value[1:-1]
        out[name] = value
    return out


def _quoted(value: str) -> bool:
    return len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'"


def _decode(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise EnvFileError(".env is not UTF-8 or UTF-16 text: save it again as UTF-8") from None


def load_env_file(path: str | Path | None = None, environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Set the ``KALSHI_*`` variables from ``path`` (default: ``.env`` in the pmpe home) that the environment does not
    have yet. Returns the names it set, never the values: [] when the file is missing or the loader is off."""
    e = os.environ if environ is None else environ
    if e.get("PMPE_NO_DOTENV", "") not in ("", "0"):
        return []
    p = Path(path) if path is not None else paths().home / ".env"
    if not p.is_file():
        return []
    try:
        raw = p.read_bytes()
    except OSError as exc:
        raise EnvFileError(f".env could not be read ({type(exc).__name__})") from None
    done = []
    for name, value in parse_env_text(_decode(raw)).items():
        if name.startswith(ENV_PREFIX) and name not in e:
            e[name] = value
            done.append(name)
    return done
