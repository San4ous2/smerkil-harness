"""Prompt history that outlives the process (plain text, one entry per line)."""
import os
from pathlib import Path
from typing import List

LIMIT = 500
ENV = "SMERKIL_HISTORY"


def path() -> Path:
    custom = os.environ.get(ENV)
    return Path(custom) if custom else Path.home() / ".smerkil" / "history"


def load(limit: int = LIMIT) -> List[str]:
    try:
        lines = path().read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    out: List[str] = []
    for line in lines[-limit:]:
        if line.strip() and (not out or out[-1] != line):
            out.append(line)
    return out[-limit:]


def append(text: str, limit: int = LIMIT) -> None:
    text = " ".join(text.split())  # one physical line per entry
    if not text:
        return
    target = path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        entries = load(limit - 1)
        if entries and entries[-1] == text:
            return
        entries.append(text)
        tmp = target.with_suffix(".tmp")
        tmp.write_text("\n".join(entries[-limit:]) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except OSError:
        pass
