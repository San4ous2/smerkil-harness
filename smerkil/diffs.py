"""Unified diffs for file edits, plus a tiny cache so the UI can show them.

The tool returns a short human line to the model; the actual patch travels
sideways: `write_file` stashes the diff under a token, the result carries
`[diff:ab12cd34]`, and the terminal UI looks the patch up and paints it. That
keeps a 400-line diff out of the model's context while still showing it to the
person watching.
"""
import difflib
import secrets
from collections import OrderedDict
from typing import Optional, Tuple

MAX_DIFFS = 16
_cache: "OrderedDict[str, str]" = OrderedDict()


def unified(old: str, new: str, name: str, context: int = 2) -> str:
    """Unified diff of two texts, or "" when they are identical."""
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    if old_lines == new_lines:
        return ""
    out = list(difflib.unified_diff(old_lines, new_lines,
                                    fromfile=f"a/{name}", tofile=f"b/{name}",
                                    n=context, lineterm=""))
    # difflib omits the "\ No newline" markers; add them so a missing trailing
    # newline reads as a change instead of looking identical
    if old and not old.endswith("\n") and new.endswith("\n"):
        out.append("\\ No newline at end of file (old)")
    return "\n".join(out)


def remember(diff: str) -> str:
    token = secrets.token_hex(4)
    _cache[token] = diff
    while len(_cache) > MAX_DIFFS:
        _cache.popitem(last=False)
    return token


def fetch(token: str) -> Optional[str]:
    return _cache.get(token)


def strip_token(text: str) -> Tuple[str, Optional[str]]:
    """Split `line [diff:ab12cd34]` into the clean line and the token."""
    import re

    match = re.search(r"\s*\[diff:([0-9a-f]+)\]\s*$", text or "")
    if not match:
        return text, None
    return (text[:match.start()].rstrip(), match.group(1))


def stats(diff: str) -> Tuple[int, int]:
    added = sum(1 for line in diff.splitlines()
                if line.startswith("+") and not line.startswith("+++"))
    removed = sum(1 for line in diff.splitlines()
                  if line.startswith("-") and not line.startswith("---"))
    return added, removed
