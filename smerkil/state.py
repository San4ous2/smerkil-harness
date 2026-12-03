"""Tiny persistent state for the terminal UI (what the user has already seen)."""
import json
import os
from pathlib import Path
from typing import Any, Dict

ENV = "SMERKIL_STATE_DIR"


def state_dir() -> Path:
    custom = os.environ.get(ENV)
    return Path(custom) if custom else Path.home() / ".smerkil"


def state_path() -> Path:
    return state_dir() / "state.json"


def load() -> Dict[str, Any]:
    try:
        data = json.loads(state_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save(data: Dict[str, Any]) -> None:
    path = state_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def banner_seen() -> bool:
    """Has the big first-run poster been shown on this machine?"""
    forced = os.environ.get("SMERKIL_BANNER", "").strip().lower()
    if forced in ("1", "true", "yes", "always"):
        return False
    if forced in ("0", "false", "no", "never"):
        return True
    return bool(load().get("banner_seen"))


def mark_banner_seen() -> None:
    data = load()
    if data.get("banner_seen"):
        return
    data["banner_seen"] = True
    save(data)
