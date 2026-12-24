"""The env file (`.env` next to config.json; SHORTS_ENV_FILE names another) as a small credential store, shared by connect.py (Zernio key)
and youtube_connect.py (Google sign-in). Standard library only; this module never prints a value.

Reads follow dotenv rules for the last assignment of a name. Writes keep every other line, are atomic
(temp file in the same folder, then rename) and leave the file mode 0600. A symlinked env file is
written through the link, so the link survives.
"""

from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path

# Absolute on purpose: a cron job's HOME and working folder are not the ones you set it up in.
ENV_FILE = Path(os.environ.get("SHORTS_ENV_FILE") or Path(os.environ.get("SHORTS_CONFIG") or Path(__file__).resolve().parent / "config.json").parent / ".env")

# A value safe to write as one NAME=value line: no whitespace, quotes or line breaks. Wide enough for a
# Google refresh token ("1//0g…"), client id ("….apps.googleusercontent.com") and client secret ("GOCSPX-…").
SAFE_VALUE = re.compile(r"[A-Za-z0-9_.\-/+=]{8,512}")
_NAME = re.compile(r"[A-Z][A-Z0-9_]*")


def _assignment(line: str) -> tuple[str, str] | None:
    name, sep, rest = line.strip().removeprefix("export ").partition("=")
    return (name.strip(), rest) if sep else None


def read_env_value(name: str, env_file: Path = ENV_FILE) -> str | None:
    """The last `name=` assignment in the env file; None without the file, the line or a value."""
    try:
        text = env_file.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    found = None
    for line in text.splitlines():
        parsed = _assignment(line)
        if parsed and parsed[0] == name:
            value = parsed[1].strip()
            if len(value) >= 2 and value[0] in "\"'" and value[-1] == value[0]:
                value = value[1:-1]
            else:
                value = value.split(" #", 1)[0].strip()  # dotenv inline comment
            found = value or None
    return found


def write_env_values(path: Path, values: dict[str, str]) -> None:
    """Set each NAME in the env file (first existing line replaced, repeats dropped, new names appended)."""
    for name, value in values.items():
        if not _NAME.fullmatch(name) or not SAFE_VALUE.fullmatch(value):  # no line break or quote can reach the file
            raise ValueError(f"refusing to store a malformed value for {name}")
    target = Path(os.path.realpath(path))
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        lines = []
    kept: list[str] = []
    placed: set[str] = set()
    for line in lines:
        parsed = _assignment(line)
        if parsed and parsed[0] in values:
            if parsed[0] not in placed:
                kept.append(f"{parsed[0]}={values[parsed[0]]}")
                placed.add(parsed[0])
            continue
        kept.append(line)
    kept.extend(f"{name}={value}" for name, value in values.items() if name not in placed)
    fd, temp = tempfile.mkstemp(prefix=".env.", suffix=".tmp", dir=target.parent)  # created 0600
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write("\n".join(kept) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(temp, 0o600)
        os.replace(temp, target)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise
