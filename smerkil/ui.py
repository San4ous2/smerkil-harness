"""Terminal UI toolkit for smerkil: theme, boxes, streaming renderer, spinner,
arrow-key menus. Stdlib only; degrades gracefully on dumb terminals and on
Windows consoles that can't draw box characters.

Everything a command prints should go through Console so that one switch
(NO_COLOR / non-TTY / --plain) turns the whole thing monochrome.
"""
from __future__ import annotations

import os
import random
import shutil
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# ---------------- platform plumbing ----------------
_ANSI_READY = False


def enable_ansi() -> bool:
    """Turn on VT processing on Windows consoles; returns True when ANSI is
    usable. On POSIX this is a no-op that reports support."""
    global _ANSI_READY
    if _ANSI_READY:
        return True
    if os.name == "nt":  # pragma: no cover - Windows only
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            for handle in (-11, -12):  # stdout, stderr
                h = kernel32.GetStdHandle(handle)
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(h, ctypes.byref(mode)):
                    kernel32.SetConsoleMode(h, mode.value | 0x0004)
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
                except Exception:
                    pass
        except Exception:
            return False
    _ANSI_READY = True
    return True


def terminal_width(default: int = 92) -> int:
    try:
        return max(40, min(shutil.get_terminal_size((default, 24)).columns, 200))
    except Exception:
        return default


def _win_raw_input() -> Optional[Callable[[], None]]:
    """Read keys one at a time on Windows, like termios cbreak does on POSIX.

    A cooked console hands its buffer over only after Enter and echoes every
    key itself, which both doubles the text in the framed prompt and makes a
    paste submit on its first newline. Returns a restore callable, or None when
    the console cannot be switched (no tty, redirected streams, no kernel32).
    """
    if os.name != "nt":                       # pragma: no cover - Windows only
        return None
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)    # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return None
        saved = mode.value
        ENABLE_PROCESSED_INPUT, ENABLE_LINE_INPUT, ENABLE_ECHO_INPUT = 0x1, 0x2, 0x4
        if not kernel32.SetConsoleMode(
                handle, saved & ~(ENABLE_PROCESSED_INPUT | ENABLE_LINE_INPUT | ENABLE_ECHO_INPUT)):
            return None
    except Exception:                          # pragma: no cover - Windows only
        return None

    def restore() -> None:                     # pragma: no cover - Windows only
        try:
            kernel32.SetConsoleMode(handle, saved)
        except Exception:
            pass

    return restore


def supports_unicode() -> bool:
    enc = (getattr(sys.stdout, "encoding", "") or "").lower()
    if "utf" in enc:
        return True
    if os.name == "nt" and os.environ.get("WT_SESSION"):
        return True
    try:
        "─│├╮".encode(enc or "ascii")
        return True
    except Exception:
        return False


# ---------------- theme ----------------
class Theme:
    """ANSI styling. Every method is a no-op when colour is disabled, so call
    sites never need to branch."""

    def __init__(self, enabled: Optional[bool] = None, unicode_ok: Optional[bool] = None):
        if enabled is None:
            enabled = (sys.stdout.isatty() and os.environ.get("TERM", "") != "dumb"
                       and not os.environ.get("NO_COLOR"))
        self.enabled = bool(enabled)
        self.unicode = supports_unicode() if unicode_ok is None else bool(unicode_ok)
        self.width = terminal_width()
        ct = (os.environ.get("COLORTERM") or "").lower()
        self.truecolor = ct in ("truecolor", "24bit") or os.environ.get("WT_SESSION") is not None

    # ---- palette: the site's dark-navy + green scheme ----
    # site tokens: bg #0A101F, primary #22C55E, border #35476B, muted #A8B6CC
    PALETTE = {
        "accent": "#22C55E",   # the brand green
        "mint": "#4ADE80",
        "leaf": "#86EFAC",
        "sky": "#7DD3FC",
        "text": "#F8FAFC",
        "muted": "#A8B6CC",
        "faint": "#53658A",
        "warn": "#FBBF24",
        "err": "#EF4444",
    }

    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    @staticmethod
    def _nearest256(r: int, g: int, b: int) -> int:
        """Map an RGB triple onto the xterm-256 cube/greyscale ramp."""
        levels = (0, 95, 135, 175, 215, 255)
        cube = [min(range(6), key=lambda i: abs(levels[i] - v)) for v in (r, g, b)]
        idx = 16 + 36 * cube[0] + 6 * cube[1] + cube[2]
        cube_dist = sum((levels[cube[i]] - v) ** 2 for i, v in enumerate((r, g, b)))
        grey_i = min(range(24), key=lambda i: abs(8 + i * 10 - (r + g + b) // 3))
        grey = 8 + grey_i * 10
        grey_dist = (grey - r) ** 2 + (grey - g) ** 2 + (grey - b) ** 2
        return 232 + grey_i if grey_dist < cube_dist else idx

    def _code(self, hexcolor: str) -> str:
        cached = getattr(self, "_code_cache", {})
        if hexcolor in cached:
            return cached[hexcolor]
        r, g, b = (int(hexcolor[i:i + 2], 16) for i in (1, 3, 5))
        code = (f"38;2;{r};{g};{b}" if self.truecolor
                else f"38;5;{self._nearest256(r, g, b)}")
        cached[hexcolor] = code
        self._code_cache = cached
        return code

    def rgb(self, hexcolor: str, t: str) -> str:
        return self._wrap(self._code(hexcolor), t)

    def _code_bg(self, hexcolor: str) -> str:
        cached = getattr(self, "_bg_cache", {})
        if hexcolor in cached:
            return cached[hexcolor]
        r, g, b = (int(hexcolor[i:i + 2], 16) for i in (1, 3, 5))
        code = (f"48;2;{r};{g};{b}" if self.truecolor
                else f"48;5;{self._nearest256(r, g, b)}")
        cached[hexcolor] = code
        self._bg_cache = cached
        return code

    def rgb_bg(self, hexcolor: str, t: str) -> str:
        return self._wrap(self._code_bg(hexcolor), t)

    def accent(self, t: str) -> str:
        return self.rgb(self.PALETTE["accent"], t)     # #22C55E

    def accent2(self, t: str) -> str:
        return self.rgb(self.PALETTE["leaf"], t)       # #86EFAC

    def text(self, t: str) -> str:
        return self.rgb(self.PALETTE["text"], t)

    def muted(self, t: str) -> str:
        return self.rgb(self.PALETTE["muted"], t)

    def faint(self, t: str) -> str:
        return self.rgb(self.PALETTE["faint"], t)

    def ok(self, t: str) -> str:
        return self.rgb(self.PALETTE["mint"], t)

    def warn(self, t: str) -> str:
        return self.rgb(self.PALETTE["warn"], t)

    def err(self, t: str) -> str:
        return self.rgb(self.PALETTE["err"], t)

    def gradient(self, text: str, start: str = "#4ADE80", end: str = "#16A34A") -> str:
        """Per-character colour ramp, the way the site's headings fade."""
        if not self.enabled or not text:
            return text
        a = [int(start[i:i + 2], 16) for i in (1, 3, 5)]
        b = [int(end[i:i + 2], 16) for i in (1, 3, 5)]
        n = max(1, len(text) - 1)
        out = []
        for i, ch in enumerate(text):
            if ch == " ":
                out.append(ch)
                continue
            t = i / n
            col = "#%02X%02X%02X" % tuple(round(a[k] + (b[k] - a[k]) * t) for k in range(3))
            out.append(self.rgb(col, ch))
        return "".join(out)

    def mix(self, a: str, b: str, t: float) -> str:
        """Blend two #RRGGBB colours; `t` 0 = a, 1 = b."""
        ca = [int(a[i:i + 2], 16) for i in (1, 3, 5)]
        cb = [int(b[i:i + 2], 16) for i in (1, 3, 5)]
        t = 0.0 if t < 0 else 1.0 if t > 1 else t
        return "#%02X%02X%02X" % tuple(round(ca[k] + (cb[k] - ca[k]) * t)
                                      for k in range(3))

    def bold(self, t: str) -> str:
        return self._wrap("1", t)

    def italic(self, t: str) -> str:
        return self._wrap("3", t)

    def dim(self, t: str) -> str:
        return self._wrap("2", t)

    # box drawing with an ASCII fallback
    def glyph(self, name: str) -> str:
        uni = {"tl": "╭", "tr": "╮", "bl": "╰", "br": "╯", "h": "─", "v": "│",
               "tee": "├", "dot": "·", "bullet": "•", "arrow": "›", "diamond": "◆",
               "spark": "✦", "check": "✓", "cross": "✗", "gear": "⚙",
               "star": "✻", "branch": "⎿", "pill": "▌", "ring": "◯",
               "bar_on": "█", "bar_off": "░", "mark": "▌", "cursor": "▮"}
        asc = {"tl": "+", "tr": "+", "bl": "+", "br": "+", "h": "-", "v": "|",
               "tee": "+", "dot": ".", "bullet": "*", "arrow": ">", "diamond": "*",
               "spark": "*", "check": "+", "cross": "x", "gear": "*",
               "star": "*", "branch": "\\", "pill": "|", "ring": "o",
               "bar_on": "#", "bar_off": ".", "mark": "|", "cursor": "_"}
        return (uni if self.unicode else asc).get(name, "?")


# ---------------- mascot ----------------
# Smerk: the chips packet. Born from a misheard lyric ("Ernest merkil" ->
# "чипсы смеркил"), so the mascot is a bag of chips with a permanent smirk.
# Same 22x24 sprite as the site icon; the terminal draws it with half blocks,
# so one cell = two pixels and the aspect ratio stays square.
MASCOT_PIXELS = (
    "..AAAAAAAAAAAAAAAAAA..",
    "..A.A.A.A.A.A.A.A.A...",
    ".AAAAAAAAAAAAAAAAAAAA.",
    ".AAAAAAAAAAAAAAAAAAAA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBWWWWBBBBWWWWBBBA.",
    ".ACBBWWWWBBBBWWWWBBBA.",
    ".ACBBWDDWBBBBWDDWBBBA.",
    ".ACBBWDDWBBBBWDDWBBBA.",
    ".ACBBWWWWBBBBWWWWBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBBBBBBBBBBBBDBBBA.",
    ".ACBBBBDDDDDDDDDDBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".ACBBBBBBBBBBBBBBBBBA.",
    ".AAAAAAAAAAAAAAAAAAAA.",
    ".AAAAAAAAAAAAAAAAAAAA.",
    "..A.A.A.A.A.A.A.A.A...",
    "..AAAAAAAAAAAAAAAAAA..",
)
MASCOT_COLORS = {
    ".": None,          # transparent
    "A": "#0F3D22",     # outline / crimped seal
    "B": "#22C55E",     # brand green
    "C": "#4ADE80",     # highlight down the left edge
    "D": "#062A17",     # eyes, pupils, smirk
    "W": "#EAF7EF",     # eye whites
}
# panel edges are lit from the top, so a box reads as a raised card instead of
# four identical grey lines
# stay inside the xterm-256 green cube when blending: dark greens below #166534
# quantise to the grey ramp and the panel turns monochrome on 256-colour terms
EDGE_TOP = "#2E9E63"
EDGE_SIDE = "#1B7A42"
EDGE_BOTTOM = "#166534"

MASCOT_W = len(MASCOT_PIXELS[0])
MASCOT_H = len(MASCOT_PIXELS)
MASCOT_FACE = "(¬‿¬)"  # one-line version for the chat header
FACE_FRAMES = {"open": MASCOT_FACE, "blink": "(-‿-)", "wink": "(¬‿-)",
               "chomp": "(¬o¬)"}
FACE_ASCII = {"open": "(-_-)", "blink": "(-_-)", "wink": "(-_-)", "chomp": "(-o-)"}
MASCOT_FRAMES = ("open", "blink", "wink", "chomp")


def mascot_grid(kind: str = "open") -> List[str]:
    """The sprite with a different expression, derived from the one master grid
    so every frame stays pixel-identical everywhere else.

    open  - as drawn
    blink - both eyes shut (a dark lid line where the whites were)
    wink  - left eye open, right eye shut
    chomp - smirk opened up into a crunching mouth
    """
    grid = [list(row) for row in MASCOT_PIXELS]
    if kind == "open" or kind not in MASCOT_FRAMES:
        return ["".join(row) for row in grid]
    whites = [(y, x) for y in range(MASCOT_H) for x in range(MASCOT_W)
              if grid[y][x] == "W"]
    if not whites:                      # no eyes in this grid: nothing to do
        return ["".join(row) for row in grid]
    ey0 = min(y for y, _ in whites)
    ey1 = max(y for y, _ in whites)
    ex0 = min(x for _, x in whites)
    ex1 = max(x for _, x in whites)
    middle = (ex0 + ex1 + 1) // 2       # seam between the two eyes
    lid = (ey0 + ey1) // 2              # closed eye sits on the middle row

    dark = [(y, x) for y in range(MASCOT_H) for x in range(MASCOT_W)
            if grid[y][x] == "D"]
    mouth = [(y, x) for y, x in dark if y > ey1]

    def shut(lo: int, hi: int) -> None:
        for y in range(ey0, ey1 + 1):
            for x in range(lo, hi + 1):
                if grid[y][x] in "WD":
                    grid[y][x] = "D" if y == lid else "B"

    if kind == "blink":
        shut(ex0, ex1)
    elif kind == "wink":
        shut(middle, ex1)
    elif kind == "chomp" and mouth:
        my0 = max(y for y, _ in mouth)
        mx0, mx1 = min(x for _, x in mouth), max(x for _, x in mouth)
        for y in (my0 + 1, my0 + 2):
            if y < MASCOT_H - 3:
                for x in range(mx0, mx1 + 1):
                    if grid[y][x] in "BC":
                        grid[y][x] = "D"
    return ["".join(row) for row in grid]

# ---------------- console ----------------
def brief_error(text: object, limit: int = 100) -> str:
    """Turn `LLM unreachable after 4 attempts: HTTP 404: [{"error": {"code":
    404, "message": "..."}}]` into `HTTP 404: This model ... is no longer
    available`, trimmed to `limit` columns."""
    import json
    import re as _re

    raw = " ".join(str(text).split())
    status = _re.search(r"\bHTTP (\d{3})\b", raw)
    prefix = f"HTTP {status.group(1)}: " if status else ""
    message = ""
    for candidate in _re.findall(r"[\[{].*", raw):
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, list) and data:
            data = data[0]
        if isinstance(data, dict):
            err = data.get("error", data)
            if isinstance(err, dict):
                message = str(err.get("message") or err.get("detail") or "")
            elif isinstance(err, str):
                message = err
        if message:
            break
    if not message:
        m = _re.search(r'"message"\s*:\s*"([^"]{4,})"', raw)
        if m:
            message = " ".join(m.group(1).split())
    if not message:
        body = raw
        if status:
            body = raw.split(status.group(0), 1)[-1].lstrip(" :")
        body = body.replace('{"error":', "").strip(" :,\"{}[]")
        message = body
    out = (prefix + message).strip()
    if len(out) > limit:
        out = out[: limit - 1].rstrip(" ,:;") + "…"
    return out


def brief_path(path: object, keep: int = 3) -> str:
    """`/home/u/.hermes/…/agents/default` — a long path that still fits a row."""
    import os as _os
    raw = str(path)
    home = _os.path.expanduser("~")
    if home and raw.startswith(home):
        raw = "~" + raw[len(home):]
    parts = [p for p in raw.split("/") if p]
    if len(parts) <= keep + 2:
        return raw
    tail = "/".join(parts[-(keep - 1):])
    head = parts[0]
    return f"{head}/…/{tail}"


class Console:
    def __init__(self, theme: Optional[Theme] = None, stream=None):
        self.theme = theme or Theme()
        self.stream = stream or sys.stdout
        self._progress_active = False
        self._banner_rows: List[str] = []      # text rows, no box: animation base
        self._banner_lines: List[str] = []     # what was actually printed
        self._mascot_slot: Optional[tuple] = None
        self.blink_every = 26.0        # idle face blink interval, seconds
        self.first_blink = 14.0        # first blink after the prompt appears
        self._face = "open"
        self._next_blink = 0.0
        self._face_until = 0.0

    # ---- primitives ----
    def write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except UnicodeEncodeError:
            enc = getattr(self.stream, "encoding", "ascii") or "ascii"
            self.stream.write(text.encode(enc, errors="replace").decode(enc, "replace"))
            self.stream.flush()
        except Exception:
            pass

    def line(self, text: str = "") -> None:
        self.write(text + "\n")

    def clear_progress(self) -> None:
        if self._progress_active:
            self.write("\r" + " " * max(1, self.theme.width - 2) + "\r")
            self._progress_active = False

    # ---- blocks ----
    def visible_len(self, text: str) -> int:
        import re
        return len(re.sub(r"\033\[[0-9;]*m", "", text))

    def clip(self, text: str, limit: int) -> str:
        """Cut to `limit` visible columns, keeping colour codes intact."""
        import re
        out, shown = [], 0
        for part in re.split(r"(\033\[[0-9;]*m)", text):
            if part.startswith("\033["):
                out.append(part)
                continue
            room = limit - shown
            if room <= 0:
                break
            out.append(part[:room])
            shown += min(len(part), room)
        return "".join(out)

    def rule(self, label: str = "", width: Optional[int] = None) -> None:
        w = min(width or self.theme.width, self.theme.width)
        h = self.theme.glyph("h")
        if not label:
            self.line(self.theme.faint(h * w))
            return
        head = f"{h}{h} {label} "
        self.line(self.theme.faint(head + h * max(0, w - self.visible_len(head))))

    def _box_lines(self, title: str, rows: Sequence[str], width: Optional[int] = None,
                   footer: str = "") -> List[str]:
        total = min(width or self.theme.width, self.theme.width)
        if self.theme.width > 24:
            total = min(total, self.theme.width - 2)  # a little breathing room
        total = max(total, 12)
        inner = total - 6  # "│  " + inner + "  │"
        tl, tr, bl, br = (self.theme.glyph(k) for k in ("tl", "tr", "bl", "br"))
        h, v = self.theme.glyph("h"), self.theme.glyph("v")
        top_edge, side_edge, bottom_edge = EDGE_TOP, EDGE_SIDE, EDGE_BOTTOM
        label = f" {self.clip(title, inner - 2)} " if title else ""
        head = self.theme.rgb(top_edge, tl + h)
        tail = self.theme.rgb(top_edge, h * max(0, total - 3 - self.visible_len(label)) + tr)
        mid = self.theme.accent(self.theme.bold(label)) if label else ""
        lines = [head + mid + tail]
        side = self.theme.rgb(side_edge, v)
        for row in rows:
            row = self.clip(row, inner)
            lines.append(side + "  " + row +
                         " " * max(0, inner - self.visible_len(row)) + "  " + side)
        if footer:
            foot = self.clip(footer, inner)
            lines.append(side + "  " + self.theme.muted(foot) +
                         " " * max(0, inner - self.visible_len(foot)) + "  " + side)
        lines.append(self.theme.rgb(bottom_edge, bl + h * max(0, total - 2) + br))
        return lines

    def box(self, title: str, rows: Sequence[str], width: Optional[int] = None,
            footer: str = "") -> None:
        """Rounded panel with a title baked into the top border.

        Every line it prints is exactly `total` columns wide, so the frame
        never wraps in a terminal that is exactly that wide.
        """
        for line in self._box_lines(title, rows, width, footer):
            self.line(line)

    def banner(self, version: str, model: str = "", endpoint: str = "",
               agent: str = "", workspace: str = "", extra: Sequence[str] = ()) -> None:
        t = self.theme
        if not t.unicode:
            # piped/log mode: one plain header line instead of ASCII art
            bits = [f"smerkil {version}"]
            if agent:
                bits.append(f"agent {agent}")
            if model:
                bits.append(f"model {model}")
            if endpoint:
                bits.append(f"endpoint {endpoint}")
            if workspace:
                bits.append(f"workdir {workspace}")
            self.line(" · ".join(bits))
            self.line()
            return
        rows: List[str] = []
        logo = ["  ███████╗███╗   ███╗███████╗██████╗ ██╗  ██╗██╗██╗     ",
                "  ██╔════╝████╗ ████║██╔════╝██╔══██╗██║ ██╔╝██║██║     ",
                "  ███████╗██╔████╔██║█████╗  ██████╔╝█████╔╝ ██║██║     ",
                "  ╚════██║██║╚██╔╝██║██╔══╝  ██╔══██╗██╔═██╗ ██║██║     ",
                "  ███████║██║ ╚═╝ ██║███████╗██║  ██║██║  ██╗██║███████╗",
                "  ╚══════╝╚═╝     ╚═╝╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═╝╚══════╝"]
        if not t.unicode:
            logo = ["   ____  __  __ ___ ___  _  __ ___ _     ",
                    "  / __| |  \\/  | __| _ \\| |/ /|_ _| |    ",
                    "  \\__ \\ | |\\/| | _||   /| ' <  | || |__  ",
                    "  |___/ |_|  |_|___|_|_\\|_|\\_\\|___|____|"]
        rows.extend(self.logo_rows(logo))
        meta = [f"{t.muted('version')}  {t.text(version)}"]
        if agent:
            meta.append(f"{t.muted('agent')}    {t.text(agent)}")
        if model:
            meta.append(f"{t.muted('model')}    {t.accent2(model)}")
        if endpoint:
            meta.append(f"{t.muted('endpoint')} {t.text(endpoint)}")
        if workspace:
            meta.append(f"{t.muted('workdir')}  {t.text(workspace)}")
        meta.extend(extra)
        rows.append("")
        rows.extend(meta)
        self._banner_rows = list(rows)
        self._banner_lines = self._box_lines("", self._with_mascot(rows))
        for line in self._banner_lines:
            self.line(line)

    # the figlet "ANSI Shadow" font draws each letter as a solid face plus an
    # offset outline; colouring those two families apart is what makes it read
    # as extruded instead of as one flat green blob
    LOGO_SHADOW = "╔╗╚╝║═╠╣╦╩╬"

    def logo_rows(self, logo: Sequence[str]) -> List[str]:
        """Bright faces over a deep-green extrusion, lit from the top."""
        t = self.theme
        if not t.enabled:
            return list(logo)
        out: List[str] = []
        n = max(1, len(logo) - 1)
        for i, line in enumerate(logo):
            face = t.mix("#8BF7BC", "#22C55E", i / n)
            shade = t.mix("#1B7A42", "#166534", i / n)
            line_out = []
            for ch in line:
                if ch == " ":
                    line_out.append(ch)
                elif ch in self.LOGO_SHADOW:
                    line_out.append(t.rgb(shade, ch))
                else:
                    line_out.append(t.rgb(face, ch))
            out.append("".join(line_out))
        return out

    def _mascot_rows(self, kind: str = "open") -> List[str]:
        """Half-block render of the sprite: two pixel rows per text row, so the
        art keeps its square look. Returns [] when colour/unicode is off."""
        t = self.theme
        if not t.unicode or not t.enabled:
            return []
        grid = mascot_grid(kind)
        cols = [x for y in range(MASCOT_H) for x in range(MASCOT_W)
                if grid[y][x] != "."]
        rows_idx = [y for y in range(MASCOT_H) for x in range(MASCOT_W)
                    if grid[y][x] != "."]
        x0, x1 = min(cols), max(cols)
        y0, y1 = min(rows_idx), max(rows_idx)
        out: List[str] = []
        for y in range(y0, y1 + 1, 2):
            cells = []
            for x in range(x0, x1 + 1):
                top = MASCOT_COLORS[grid[y][x]]
                bot = MASCOT_COLORS[grid[y + 1][x]] if y + 1 <= y1 else None
                if top is None and bot is None:
                    cells.append(" ")
                elif top is None:
                    cells.append(t.rgb(bot, "▄"))  # type: ignore[arg-type]
                elif bot is None:
                    cells.append(t.rgb(top, "▀"))
                elif top == bot:
                    cells.append(t.rgb(top, "█"))
                else:
                    cells.append(t.rgb(top, t.rgb_bg(bot, "▀")))
            out.append("".join(cells))
        return out

    def _compose(self, rows: Sequence[str], art: Sequence[str]) -> List[str]:
        """Place the sprite to the right of the text rows (shared by the banner
        and by every animation frame, so they line up pixel for pixel)."""
        out = list(rows)
        if not art:
            self._mascot_slot = None
            return out
        pad = max(self.visible_len(r) for r in out)
        art_w = self.visible_len(art[0])
        if self.theme.width < pad + art_w + 9:   # 3 cols gap, 6 cols of chrome
            self._mascot_slot = None
            return out
        self._mascot_slot = (pad, 0)
        # the sprite may be taller than the text block: pad with blank rows so
        # the packet is never clipped (a half bag looks broken)
        while len(out) < len(art):
            out.append("")
        offset = (len(out) - len(art)) // 2
        self._mascot_slot = (pad, offset)
        for i in range(len(out)):
            j = i - offset
            if 0 <= j < len(art):
                gap = pad - self.visible_len(out[i]) + 3
                out[i] = out[i] + " " * gap + art[j]
        return out

    def face_frame(self, kind: str = "open") -> str:
        """One-line Smerk face; empty when the terminal can't draw glyphs."""
        t = self.theme
        if not (t.unicode and t.enabled):
            return ""
        return t.ok(FACE_FRAMES.get(kind, MASCOT_FACE))

    def idle_tick(self) -> bool:
        """Advance the idle face clock. Returns True when the face changed and
        the caller should repaint. Blinks for ~150 ms every `blink_every` s."""
        now = time.time()
        if self._face != "open":
            if now >= self._face_until:
                self._face = "open"
                return True
            return False
        if now >= self._next_blink:
            self._face = "blink"
            self._face_until = now + 0.16
            self._next_blink = now + self.blink_every + random.uniform(-4.0, 6.0)
            return True
        return False

    def arm_idle_blink(self, first_after: float = 14.0) -> None:
        self._face = "open"
        self._next_blink = time.time() + first_after

    def _with_mascot(self, rows: Sequence[str]) -> List[str]:
        """Put Smerk to the right of the banner text when the terminal is wide
        enough; otherwise leave the rows alone (no half-drawn mascot)."""
        return self._compose(rows, self._mascot_rows())

    def mascot_intro(self, delay: float = 0.10, cycles: int = 2) -> None:
        """Blink, wink and crunch once after the banner is printed, then settle
        on the open frame. Repaints only the banner block, so scrollback above
        it stays intact. Silent on pipes and non-unicode terminals."""
        t = self.theme
        if not (t.enabled and t.unicode) or not self._banner_rows:
            return
        try:
            if not sys.stdout.isatty():
                return
        except (AttributeError, ValueError):
            return
        base = self._banner_rows
        seq = ["blink", "open", "wink", "open", "chomp", "open"] * cycles
        total = len(self._banner_lines)
        if not total:
            return
        try:
            if shutil.get_terminal_size().lines < total + 2:
                return          # a short window would scroll and smear the box
        except Exception:
            return
        try:
            for kind in seq:
                lines = self._box_lines("", self._compose(base, self._mascot_rows(kind)))
                if len(lines) != total:
                    continue
                sys.stdout.write(f"\033[{total}A")
                for line in lines:
                    sys.stdout.write("\r\033[K" + line + "\n")
                sys.stdout.flush()
                time.sleep(delay)
        except Exception:
            return

    def status(self, model: str, prompt_tokens: int, completion_tokens: int,
               usd: float, elapsed: float, turns: int = 0, tools: int = 0) -> None:
        t = self.theme
        parts = [t.accent2(model or "?"),
                 f"{t.muted('tok')} {t.text(f'{prompt_tokens}in/{completion_tokens}out')}",
                 f"{t.muted('usd')} {t.text(f'${usd:.4f}')}",
                 f"{t.muted('time')} {t.text(f'{elapsed:.1f}s')}"]
        if turns:
            parts.append(f"{t.muted('turns')} {t.text(str(turns))}")
        if tools:
            parts.append(f"{t.muted('tools')} {t.text(str(tools))}")
        self.line("  " + t.faint("  " + t.glyph("dot") + "  ").join(parts))

    def budget_bar(self, used: int, limit: int, label: str = "tokens",
                   width: int = 24) -> None:
        t = self.theme
        ratio = 0.0 if limit <= 0 else min(1.0, max(0.0, used / limit))
        filled = int(round(ratio * width))
        bar = t.accent(t.glyph("bar_on") * filled) + t.faint(t.glyph("bar_off") * (width - filled))
        colour = t.err if ratio > 0.9 else (t.warn if ratio > 0.7 else t.ok)
        self.line(f"  {t.muted(label)} {bar} {colour(f'{ratio*100:.0f}%')} "
                  f"{t.faint(f'({used}/{limit})')}")

    # ---- prompt / message rendering ----
    def user_prompt(self) -> None:
        t = self.theme
        self.write("\n" + t.accent(t.bold(t.glyph("arrow"))) + " ")

    # ---- framed prompt (Claude-Code style) ----
    def input_box(self, hint: str = "", title: str = "smerkil",
                  history: Optional[List[str]] = None,
                  completer: Optional[Callable[[str], Optional[str]]] = None) -> str:
        """Read a message inside a rounded frame — one line, or many pasted ones.

        Draws `╭─ smerkil ──╮ │ › text │ ╰──╯` and redraws on every keystroke.
        Bracketed paste (POSIX) and a burst heuristic (Windows, terminals that
        don't advertise it) make a pasted block land in the buffer as-is instead
        of submitting on the first newline; Enter outside a paste sends it.
        Falls back to a plain prompt on pipes, dumb terminals and no-Unicode.
        """
        t = self.theme
        keeper = history if history is not None else []
        interactive = (t.enabled and sys.stdin.isatty() and sys.stdout.isatty()
                       and os.environ.get("TERM", "") != "dumb")
        if not interactive:
            self.user_prompt()
            return input("")
        # POSIX gives us termios/tty; Windows has neither, and the console
        # reads keys through msvcrt instead (see poll() below).
        posix = os.name == "posix"
        if posix:
            import termios
            import tty

        width = max(30, t.width)
        text_room = max(12, width - 6)  # "│ › " + text + " │"
        max_rows = 12                   # a 300-line paste must not eat the screen
        arrow = t.accent(t.glyph("arrow"))
        cursor = t.accent(t.glyph("cursor"))
        buf: List[str] = []
        caret = 0                   # index into buf, not into a rendered row
        caret_on = True             # the block blinks while you sit still
        blink_at = 0.0
        hist_idx = len(keeper)
        draft = ""
        painted = 0

        def spans() -> List[Tuple[int, int]]:
            """Visual rows as [start, end) slices of the flat buffer text.

            Word wrapping has to keep the buffer index of every character, or
            the caret could not be drawn in the middle of a wrapped line.
            """
            text = "".join(buf)
            out: List[Tuple[int, int]] = []
            i = 0
            line_start = 0
            n = len(text)
            while i < n:
                if text[i] == "\n":
                    out.append((line_start, i))
                    i += 1
                    line_start = i
                    continue
                if i - line_start >= text_room:
                    brk = text.rfind(" ", line_start, i)
                    if brk <= line_start:
                        out.append((line_start, i))
                        line_start = i
                        continue
                    out.append((line_start, brk))
                    line_start = brk + 1
                    i = line_start
                    continue
                i += 1
            out.append((line_start, n))
            return out

        def block(cursor_on: bool = True) -> List[str]:
            h, v = t.glyph("h"), t.glyph("v")
            side = t.rgb(EDGE_SIDE, v)
            face = self.face_frame(self._face)
            label = f" {face} {title} " if (face and title) else (
                f" {face} " if face else (f" {title} " if title else ""))
            used = self.visible_len(label)
            lines = [t.rgb(EDGE_TOP, t.glyph("tl") + h) + t.accent(label)
                     + t.rgb(EDGE_TOP, h * max(0, width - 3 - used) + t.glyph("tr"))]
            spans_ = spans()
            hidden = max(0, len(spans_) - max_rows)
            shown = spans_[hidden:]
            text = "".join(buf)
            # Which visible row owns the caret? The last one that contains it.
            caret_row = None
            for idx, (s, e) in enumerate(spans_):
                if s <= caret <= e:
                    caret_row = idx
            if hidden:
                note = f"… {hidden} earlier line(s)"
                lines.append(side + " " + t.faint(note) + " " * max(
                    0, width - 4 - len(note)) + " " + side)
            for i, (s, e) in enumerate(shown):
                chunk = text[s:e]
                prefix = arrow + " " if (hidden == 0 and i == 0) else "  "
                col = None
                if cursor_on and caret_row == hidden + i:
                    col = caret - s
                if col is None:
                    body = prefix + t.text(chunk)
                    used = self.visible_len(prefix + chunk)
                else:
                    body = (prefix + t.text(chunk[:col]) + cursor
                            + t.text(chunk[col:]))
                    used = self.visible_len(prefix + chunk) + 1
                pad = width - 4 - used
                lines.append(side + " " + body + " " * max(0, pad) + " " + side)
            lines.append(t.rgb(EDGE_BOTTOM, t.glyph("bl") + h * (width - 2) + t.glyph("br")))
            if hint:
                lines.append("  " + hint)
            return lines

        def redraw() -> None:
            nonlocal painted
            lines = block(caret_on)
            if painted:
                if painted > 1:
                    self.write(f"\033[{painted - 1}A")
                self.write("\r")
                for i in range(painted):
                    self.write("\033[2K")
                    if i < painted - 1:
                        self.write("\n")
                if painted > 1:
                    self.write(f"\033[{painted - 1}A")
                self.write("\r")
            # No newline after the last row: the console cursor has to stay
            # inside the frame, otherwise it blinks on the empty line below.
            self.write("\r\n".join(lines))
            painted = len(lines)

        import codecs
        import time as _time
        from collections import deque

        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        pending: "deque[str]" = deque()

        if posix:
            # Read the raw fd, not sys.stdin: a buffered reader would hide
            # already received keystrokes and make pastes crawl.
            fd = sys.stdin.fileno()
            saved = termios.tcgetattr(fd)

            def poll(timeout: float) -> Optional[str]:
                """Next character, or None when nothing arrived in `timeout` s."""
                while not pending:
                    try:
                        import select
                        if not select.select([fd], [], [], timeout)[0]:
                            return None
                    except (ImportError, OSError, ValueError):
                        return sys.stdin.read(1)
                    try:
                        chunk = os.read(fd, 65536)
                    except OSError:
                        return None
                    if not chunk:
                        return ""
                    pending.extend(decoder.decode(chunk))
                return pending.popleft()
        else:
            fd = -1
            saved = None

            def poll(timeout: float) -> Optional[str]:
                """Windows: msvcrt has no timeouts, so spin on kbhit().

                Arrow keys arrive as a two-byte prefix; they are re-encoded as
                the ANSI escape sequence the loop below already understands.
                """
                import msvcrt

                deadline = None if timeout is None else _time.time() + timeout
                while not pending:
                    if msvcrt.kbhit():
                        ch = msvcrt.getwch()
                        if ch in ("\x00", "\xe0"):
                            code = msvcrt.getwch()
                            seq = {"H": "[A", "P": "[B", "K": "[D", "M": "[C",
                                   "G": "[H", "O": "[F", "S": "[3~"}.get(code, "")
                            pending.extend(seq)
                            if not seq:
                                return ""
                            return "\x1b"
                        if ch == "\x1a":     # Ctrl+Z is EOF on Windows
                            return "\x04"
                        return ch
                    if deadline is not None and _time.time() >= deadline:
                        return None
                    _time.sleep(0.005)
                return pending.popleft()

        def add_text(raw: str) -> None:
            """Insert pasted text literally: newlines are content, not submits."""
            nonlocal caret
            text = raw.replace("\r\n", "\n").replace("\r", "\n")
            text = text.replace("\t", "    ")
            if text:
                buf[caret:caret] = list(text)
                caret += len(text)

        def read_paste() -> str:
            """Everything up to the bracketed-paste end marker."""
            chunks: List[str] = []
            while True:
                ch = poll(0.5)
                if ch in (None, ""):
                    break
                chunks.append(ch)
                if "".join(chunks[-6:]) == "\x1b[201~":
                    return "".join(chunks[:-6])
            return "".join(chunks)

        def drain() -> None:
            """Move every key the terminal has already queued into `pending`.

            A pasted block lands in the console buffer in one go, so this is
            what separates "there is more of this paste" from "Enter, and the
            user is waiting" without guessing from timing. Arrow keys come back
            as a two-byte prefix on Windows and are re-encoded as ANSI.
            """
            if posix:
                try:
                    import select
                except ImportError:
                    return
                while True:
                    try:
                        if not select.select([fd], [], [], 0)[0]:
                            return
                        chunk = os.read(fd, 65536)
                    except (OSError, ValueError):
                        return
                    if not chunk:
                        return
                    pending.extend(decoder.decode(chunk))
            else:
                import msvcrt
                while msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\x00", "\xe0"):
                        seq = {"H": "[A", "P": "[B", "K": "[D", "M": "[C",
                               "G": "[H", "O": "[F", "S": "[3~"}.get(msvcrt.getwch(), "")
                        if seq:
                            pending.append("\x1b")
                            pending.extend(seq)
                    elif ch == "\x1a":       # Ctrl+Z is EOF on Windows
                        pending.append("\x04")
                    else:
                        pending.append(ch)

        def more_ready(wait: float = 0.0) -> bool:
            """True when another key is already queued (a paste, not Enter).

            A human's Enter arrives alone; a pasted block arrives as a burst. On
            Windows the grace `wait` covers a console that hands the block over
            in a few pieces.
            """
            if pending:
                return True
            if posix:
                if wait <= 0:
                    return False
                try:
                    import select
                    return bool(select.select([fd], [], [], wait)[0])
                except (ImportError, OSError, ValueError):
                    return False
            try:
                import msvcrt
                if wait <= 0:
                    return bool(msvcrt.kbhit())
                end = _time.time() + wait
                while _time.time() < end:
                    if msvcrt.kbhit():
                        return True
                    _time.sleep(0.003)
                return bool(msvcrt.kbhit())
            except Exception:
                return False

        restore_console = None if posix else _win_raw_input()
        try:
            if posix:
                tty.setcbreak(fd)
            # Hide the real console cursor: it would blink on the row under the
            # frame and fight with the green block inside it.
            self.write("\033[?25l")
            if posix:
                # Ask the terminal to fence pastes, so a pasted "\n" can never
                # be mistaken for Enter.
                self.write("\033[?2004h")
            self.arm_idle_blink(self.first_blink)
            redraw()
            # Repainting after every character turns a long paste into a crawl:
            # the screen is refreshed once the burst has been swallowed.
            dirty = False
            last_nl = False
            paste_done = False
            while True:
                if dirty and not more_ready():
                    redraw()
                    dirty = False
                drain()
                ch = poll(0.25)
                if ch is None:
                    # The block cursor blinks on its own clock; Smerk blinks on
                    # a slow one, so a waiting prompt is never a dead image.
                    now_ = _time.time()
                    if now_ >= blink_at:
                        blink_at = now_ + 0.53
                        caret_on = not caret_on
                        redraw()
                    elif self.idle_tick():
                        redraw()
                    continue
                caret_on = True
                blink_at = _time.time() + 0.53
                if ch == "":
                    raise EOFError
                # Everything the terminal had already queued now sits in
                # `pending`: more of it means a paste, an empty queue means a
                # human pressed Enter.
                burst = bool(pending) or more_ready(0.015)
                if ch in ("\r", "\n"):
                    if ch == "\n" and last_nl:
                        last_nl = False            # the LF of a pasted CRLF pair
                        continue
                    # Inside a paste a line break is content; after a fenced
                    # paste the next one is the user's Enter, whatever the
                    # terminal still had queued behind it.
                    if burst and not paste_done:
                        buf.insert(caret, "\n")
                        caret += 1
                        last_nl = True
                        dirty = True
                        continue
                    if dirty:
                        # Show the text you typed — with its cursor — before it
                        # is repainted as a sent message.
                        redraw()
                        dirty = False
                    break
                last_nl = False
                paste_done = False
                if ch == "\x03":
                    raise KeyboardInterrupt
                if ch == "\t":
                    if completer is not None:
                        try:
                            proposal = completer("".join(buf))
                        except Exception:
                            proposal = None
                        if proposal and proposal != "".join(buf):
                            buf = list(proposal)
                            caret = len(buf)
                            dirty = True
                    continue
                if ch == "\x04":
                    if not buf:
                        raise EOFError
                    continue
                if ch in ("\x7f", "\x08"):
                    if caret > 0:
                        del buf[caret - 1]
                        caret -= 1
                elif ch == "\x01":              # Ctrl+A / Ctrl+E: start / end
                    caret = 0
                elif ch == "\x05":
                    caret = len(buf)
                elif ch == "\x1b":
                    seq = ""
                    while len(seq) < 7:
                        nxt = poll(0.02)
                        if not nxt:
                            break
                        seq += nxt
                        if nxt == "~" or nxt.isalpha():
                            break
                    if seq == "[200~":
                        add_text(read_paste())
                        # The paste is over: the next Enter submits, even if it
                        # was already queued behind the end marker.
                        paste_done = True
                        dirty = True
                    elif seq == "[A" and keeper:
                        if hist_idx == len(keeper):
                            draft = "".join(buf)
                        hist_idx = max(0, hist_idx - 1)
                        buf = list(keeper[hist_idx])
                        caret = len(buf)
                    elif seq == "[B" and keeper:
                        hist_idx = min(len(keeper), hist_idx + 1)
                        buf = list(draft if hist_idx == len(keeper) else keeper[hist_idx])
                        caret = len(buf)
                    elif seq in ("[D", "D"):
                        caret = max(0, caret - 1)
                    elif seq in ("[C", "C"):
                        caret = min(len(buf), caret + 1)
                    elif seq in ("[H", "H", "[1~", "[7~"):
                        caret = 0
                    elif seq in ("[F", "F", "[4~", "[8~"):
                        caret = len(buf)
                    elif seq == "[3~":
                        if caret < len(buf):
                            del buf[caret]
                    else:
                        continue
                elif ch.isprintable():
                    buf.insert(caret, ch)
                    caret += 1
                dirty = True
        finally:
            if posix:
                self.write("\033[?2004l")
            self.write("\033[?25h")
            if restore_console is not None:
                restore_console()
            if posix and saved is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        text = "".join(buf).rstrip("\r\n")
        # final paint without the block cursor
        if painted:
            if painted > 1:
                self.write(f"\033[{painted - 1}A")
            self.write("\r")
            for i in range(painted):
                self.write("\033[2K")
                if i < painted - 1:
                    self.write("\n")
            if painted > 1:
                self.write(f"\033[{painted - 1}A")
            self.write("\r")
        final = block(cursor_on=False)
        self.write("\r\n".join(final) + "\r\n")
        return text

    def you(self, text: str) -> None:
        t = self.theme
        self.line()
        self.line(t.accent(t.bold(t.glyph("arrow"))) + " " + t.bold(text))

    def agent_header(self, name: str = "smerkil") -> None:
        t = self.theme
        face = t.accent(MASCOT_FACE) if t.unicode else t.accent("(-_-)")
        self.line()
        self.line(face + " " + t.text(t.bold(name)))

    def tool_start(self, name: str, args: str = "", note: str = "") -> None:
        """`⏺ tool(args)` — the call line, bullet green like a live status."""
        t = self.theme
        body = t.bold(name)
        if args:
            body += t.faint("(" + args + ")")
        if note:
            body += t.faint("  " + note)
        self.line(self.clip(t.accent(t.glyph("pill")) + " " + body, t.width - 1))

    def notify(self, message: str) -> None:
        """Let the terminal raise its hand (OSC 9) when a long turn lands."""
        if not self.theme.enabled or os.environ.get("SMERKIL_NOTIFY", "1") == "0":
            return
        try:
            self.write(f"\033]9;{message}\007")
        except Exception:
            pass

    def diff(self, patch_text: str, indent: str = "    ",
             max_lines: int = 26) -> None:
        """Paint a unified diff: green adds, red removes, dim context."""
        t = self.theme
        lines = [l for l in patch_text.splitlines()
                 if not l.startswith(("+++", "---"))]
        if not t.enabled:
            for line in lines[:max_lines]:
                self.line(indent + line)
            if len(lines) > max_lines:
                self.line(indent + f"... {len(lines) - max_lines} more line(s)")
            return
        shown, hidden = lines[:max_lines], len(lines) - max_lines
        added = t.rgb("#4ADE80", "+")
        removed = t.rgb("#F87171", "-")
        for line in shown:
            if line.startswith("@@"):
                self.line(indent + t.faint(self.clip(line, t.width - len(indent))))
            elif line.startswith("+"):
                self.line(indent + added + t.rgb("#4ADE80",
                                                 self.clip(line[1:], t.width - len(indent) - 1)))
            elif line.startswith("-"):
                self.line(indent + removed + t.rgb("#F87171",
                                                   self.clip(line[1:], t.width - len(indent) - 1)))
            else:
                body = line[1:] if line.startswith(" ") else line
                self.line(indent + " " + t.muted(self.clip(body, t.width - len(indent) - 1)))
        if hidden > 0:
            self.line(indent + t.faint(f"… {hidden} more line(s)"))

    def tool_end(self, name: str, ok: bool, summary: str = "", ms: float = 0.0) -> None:
        """`  ⎿  summary` — the branch under the call, dimmed."""
        t = self.theme
        mark = t.ok(t.glyph("check") + " ") if ok else t.err(t.glyph("cross") + " ")
        timing = t.faint(f"  {ms:.0f}ms") if ms else ""
        prefix = "  " + t.glyph("branch") + "  " + t.glyph("check") + " "
        room = t.width - 1 - self.visible_len(prefix) - self.visible_len(timing)
        text = self.clip(summary or name, max(16, room))
        self.line("  " + t.faint(t.glyph("branch") + "  ") + mark +
                  t.muted(text) + timing)

    def error(self, text: str) -> None:
        """One readable line: provider JSON unwrapped to its `message`, then
        clipped to the terminal so it can never wrap into the next row."""
        t = self.theme
        flat = brief_error(text, max(20, self.theme.width - 8))
        self.line()
        self.line(t.err(t.bold(t.glyph("cross") + " ")) + t.err(flat))

    def hint(self, text: str) -> None:
        self.line(self.theme.muted(text))

    # ---- spinner ----
    def spinner(self, message: str = "thinking"):
        return ProgressLine(self, message)

    def menu(self, title: str, options: Sequence[str], default: int = 0,
             footer: str = "") -> int:
        return select_option(self, title, options, default=default, footer=footer)

    def ask(self, label: str, default: str = "", secret: bool = False,
            validate: Optional[Callable[[str], Optional[str]]] = None) -> str:
        return ask_text(self, label, default=default, secret=secret, validate=validate)

    def confirm(self, label: str, default: bool = True) -> bool:
        return ask_confirm(self, label, default=default)


# ---------------- progress line ----------------
class ProgressLine:
    """Claude-Code-style status line: a rotating star, rotating verbs and a
    shimmer sweeping across the label while the model works."""

    FRAMES = "\u273b\u2736\u2733\u2722\u00b7"
    ASCII_FRAMES = "|/-\\"
    VERBS = (
        "Thinking", "Pondering", "Cogitating", "Noodling", "Percolating",
        "Ruminating", "Synthesizing", "Weaving", "Wrangling", "Whirring",
        "Crunching", "Mulling", "Conjuring", "Finagling", "Puttering",
        "Deliberating", "Distilling", "Forging", "Germinating", "Spinning",
        "Chewing", "Seasoning", "Rustling the bag", "Snacking", "Sharing the bag",
    )
    SHADES = ("#22C55E", "#4ADE80", "#BBF7D0")   # dim -> mid -> highlight

    def __init__(self, console: Console, message: str = ""):
        self.console = console
        self.verb = message or ""
        self._fixed = bool(message)          # explicit label wins over the rotation
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = time.time()
        self.elapsed = 0.0
        self._verb = random.choice(self.VERBS)
        self._verb_at = 0.0

    @property
    def message(self) -> str:
        return self.verb

    @message.setter
    def message(self, value: str) -> None:
        self.verb = value
        self._fixed = True

    def start(self) -> "ProgressLine":
        if not self.console.theme.enabled or not sys.stdout.isatty():
            # non-TTY (pipes, CI): a static line, no animation
            self.console.line(self.console.theme.muted(f"  {self.verb or self._verb}…"))
            return self
        self._start = time.time()
        self._verb_at = self._start
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def _shimmer(self, text: str, phase: float) -> str:
        t = self.console.theme
        if not t.enabled:
            return text
        n = max(1, len(text))
        band = 4.0
        centre = (phase % (n + 2 * band)) - band
        out = []
        for i, ch in enumerate(text):
            if ch == " ":
                out.append(ch)
                continue
            d = abs(i - centre)
            shade = self.SHADES[2] if d <= 1.5 else self.SHADES[1] if d <= 3.5 else self.SHADES[0]
            out.append(t.rgb(shade, ch))
        return "".join(out)

    def _spin(self) -> None:
        t = self.console.theme
        frames = self.FRAMES if t.unicode else self.ASCII_FRAMES
        i = 0
        while not self._stop.is_set():
            now = time.time()
            if not self._fixed and now - self._verb_at > 2.6:
                self._verb = random.choice(self.VERBS)
                self._verb_at = now
            label = self.verb or self._verb
            # Smerk chews while the model thinks: one line, three ticks per bite
            face = self.console.face_frame("chomp" if (i // 3) % 2 else "open")
            frame = face or t.ok(frames[i % len(frames)])
            body = self._shimmer(label, i * 0.55) if t.unicode else t.muted(label)
            elapsed = now - self._start
            clock = t.faint(f"{elapsed:.1f}s")
            text = f"  {frame} {body}… {clock}"
            self.console._progress_active = True
            # Clear the whole row before repainting: a shorter clock must not
            # leave digits from the previous frame behind ("29.9s" under "22.3s").
            self.console.write("\r\033[2K" + self.console.clip(text, t.width - 1))
            i += 1
            self._stop.wait(0.09)
        self.console.clear_progress()

    def set_message(self, message: str) -> None:
        self.message = message

    def stop(self) -> float:
        self.elapsed = time.time() - self._start
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.console.clear_progress()
        return self.elapsed

    def __enter__(self) -> "ProgressLine":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()


# ---------------- streaming markdown-lite renderer ----------------
class StreamView:
    """Renders streamed model output with word wrap and light markdown styling.

    Lines are styled once complete (so `**bold**` that arrives in two chunks
    still renders); very long lines are flushed progressively to keep output
    lively. Fenced code blocks are dimmed and never re-wrapped into prose.
    """

    def __init__(self, console: Console, indent: str = "  "):
        self.console = console
        self.indent = indent
        self.pending = ""
        self.in_code = False
        self.code_lang = ""
        self.highlighter = None
        self.col = 0
        self.wrote_anything = False

    # ---- incremental input ----
    def feed(self, piece: str) -> None:
        self.pending += piece
        while True:
            if "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                self._emit_line(line)
                continue
            limit = self._width()
            if len(self.pending) > limit * 2:
                # long unbroken stream: emit a wrapped chunk now
                cut = self.pending.rfind(" ", 0, limit)
                cut = cut if cut > limit // 2 else limit
                head, self.pending = self.pending[:cut], self.pending[cut:]
                self._emit_line(head)
                continue
            break

    def flush(self) -> None:
        if self.pending:
            self._emit_line(self.pending)
            self.pending = ""

    def _width(self) -> int:
        return max(20, self.console.theme.width - len(self.indent) - 2)

    def _emit_line(self, raw_line: str) -> None:
        t = self.console.theme
        c = self.console
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            self.in_code = not self.in_code
            if self.in_code:
                lang = stripped[3:].strip()
                self.code_lang = lang
                from .highlight import make_highlighter
                self.highlighter = make_highlighter(lang, t)
                c.line(self.indent + t.faint(t.glyph("tl") + t.glyph("h") * 2 +
                                            (f" {lang} " if lang else "")))
            else:
                c.line(self.indent + t.faint(t.glyph("bl") + t.glyph("h") * 2))
                self.highlighter = None
            self.wrote_anything = True
            return
        if self.in_code:
            for chunk in self._wrap(raw_line, self._width()):
                body = (self.highlighter.paint(chunk)
                        if self.highlighter is not None else chunk)
                c.line(self.indent + t.faint(t.glyph("v") + " ") + body)
            self.wrote_anything = True
            return
        for chunk in self._wrap(raw_line, self._width()):
            c.line(self.indent + self._inline(chunk))
        self.wrote_anything = True

    def _wrap(self, line: str, width: int) -> List[str]:
        if len(line) <= width:
            return [line]
        words = line.split(" ")
        out: List[str] = []
        cur = ""
        for word in words:
            candidate = f"{cur} {word}".strip()
            if len(candidate) <= width:
                cur = candidate
                continue
            if cur:
                out.append(cur)
            while len(word) > width:  # hard-break unbreakable tokens
                out.append(word[:width])
                word = word[width:]
            cur = word
        if cur or not out:
            out.append(cur)
        return out

    def _inline(self, line: str) -> str:
        """Light markdown → ANSI: headings, bullets, bold, inline code, links."""
        import re
        t = self.console.theme
        indent = ""
        probe = line.lstrip()
        lead = line[: len(line) - len(probe)]
        if probe.startswith("#"):
            level = len(probe) - len(probe.lstrip("#"))
            body = probe[level:].lstrip()
            return lead + t.bold(t.accent(body[:1].upper() + body[1:]))
        if re.match(r"^([-*+])\s+", probe):
            indent = t.accent(t.glyph("bullet")) + " "
            probe = re.sub(r"^([-*+])\s+", "", probe)
        elif re.match(r"^\d+[.)]\s+", probe):
            num = re.match(r"^(\d+)[.)]\s+", probe)
            indent = num.group(1) + ". "  # type: ignore[union-attr]
            probe = probe[num.end():]      # type: ignore[union-attr]
        elif probe.startswith(">"):
            indent = t.faint(t.glyph("v") + " ")
            probe = probe.lstrip("> ").strip()
        text = probe
        # links: [label](url) → label (url)
        text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)",
                      lambda m: f"{m.group(1)} {t.faint(m.group(2))}", text)
        text = re.sub(r"`([^`]+)`", lambda m: t.accent(m.group(1)), text)
        text = re.sub(r"\*\*([^*]+)\*\*", lambda m: t.bold(m.group(1)), text)
        text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", lambda m: t.italic(m.group(1)), text)
        if not t.enabled:
            text = re.sub(r"```", "", text)
        return lead + indent + text


# ---------------- interactive widgets ----------------
def _read_key() -> str:
    """One raw keypress: 'up' / 'down' / 'enter' / 'esc' / the character."""
    if os.name == "nt":  # pragma: no cover - Windows only
        import msvcrt

        ch = msvcrt.getch()
        if ch in (b"\xe0", b"\x00"):
            nxt = msvcrt.getch()
            return {"H": "up", "P": "down"}.get(nxt.decode(errors="ignore"), "")
        if ch in (b"\r", b"\n"):
            return "enter"
        if ch == b"\x1b":
            return "esc"
        if ch == b"\x03":
            raise KeyboardInterrupt
        return ch.decode(errors="ignore")
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            rest = ""
            try:
                import select

                if select.select([sys.stdin], [], [], 0.05)[0]:
                    rest = sys.stdin.read(2)
            except Exception:
                rest = ""
            return {"[A": "up", "[B": "down"}.get(rest, "esc")
        if ch in ("\r", "\n"):
            return "enter"
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "\x04":
            return "esc"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def select_option(console: Console, title: str, options: Sequence[str],
                  default: int = 0, footer: str = "") -> int:
    """Arrow-key list. Falls back to a numbered prompt when raw mode is
    unavailable (pipes, CI, dumb terminals)."""
    t = console.theme
    interactive = (sys.stdin.isatty() and sys.stdout.isatty()
                   and os.environ.get("TERM", "") != "dumb")
    if not interactive:
        console.line(t.bold(title))
        for i, opt in enumerate(options, 1):
            console.line(f"  {i}) {opt}")
        while True:
            raw = input(f"{t.muted('choice')} [{default + 1}]: ").strip() or str(default + 1)
            if raw.isdigit() and 1 <= int(raw) <= len(options):
                return int(raw) - 1
            console.line(t.err("invalid choice"))
    idx = default
    console.line(t.bold(title))
    if footer:
        console.line(t.muted(footer))
    rendered = 0

    def draw() -> None:
        nonlocal rendered
        if rendered:
            console.write(f"\033[{rendered}A")
        for i, opt in enumerate(options):
            marker = t.accent(t.glyph("arrow")) if i == idx else " "
            body = t.accent(t.bold(opt)) if i == idx else t.text(opt)
            console.write("\033[2K" + f"  {marker} {body}\n")
        console.write("\033[2K" + t.faint("  ↑/↓ move · enter select") + "\n")
        rendered = len(options) + 1

    draw()
    while True:
        key = _read_key()
        if key in ("up", "k"):
            idx = (idx - 1) % len(options)
        elif key in ("down", "j"):
            idx = (idx + 1) % len(options)
        elif key == "enter":
            return idx
        elif key in ("esc", "q"):
            return default
        elif key.isdigit():
            n = int(key)
            if 1 <= n <= len(options):
                return n - 1
        else:
            continue
        draw()


def ask_text(console: Console, label: str, default: str = "", secret: bool = False,
             validate: Optional[Callable[[str], Optional[str]]] = None) -> str:
    t = console.theme
    while True:
        shown = f" {t.faint(f'[{default}]')}" if default and not secret else ""
        console.write(f"  {t.accent('?')} {t.bold(label)}{shown} {t.muted('›')} ")
        try:
            if secret:
                import getpass

                value = getpass.getpass("")
            else:
                value = input()
        except EOFError:
            return default
        value = value.strip() or default
        if validate is not None:
            problem = validate(value)
            if problem:
                console.line("  " + t.err(problem))
                continue
        return value


def ask_confirm(console: Console, label: str, default: bool = True) -> bool:
    t = console.theme
    hint = "Y/n" if default else "y/N"
    console.write(f"  {t.accent('?')} {t.bold(label)} {t.muted(f'[{hint}]')} ")
    try:
        raw = input().strip().lower()
    except EOFError:
        return default
    if not raw:
        return default
    return raw in ("y", "yes", "д", "да")


# ---------------- convenience ----------------
def console_from_env(plain: bool = False) -> Console:
    """Piped output gets no colour and no box-drawing — logs stay parseable."""
    enable_ansi()
    tty = sys.stdout.isatty()
    theme = Theme(enabled=False if plain else None)
    if plain or not tty:
        theme.enabled = False
        theme.unicode = False
    return Console(theme)


def summarize_args(args_json: str, limit: int = 64) -> str:
    """`{"path": "a.py", "mode": "r"}` → `path=a.py mode=r` (for tool lines)."""
    import json
    text = (args_json or "").strip()
    if not text:
        return ""
    try:
        data = json.loads(text)
    except Exception:
        return text[:limit]
    if not isinstance(data, dict):
        return text[:limit]
    parts = []
    for k, v in data.items():
        sval = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        sval = sval.replace("\n", "⏎")
        if len(sval) > 40:
            sval = sval[:37] + "…"
        parts.append(f"{k}={sval}")
    out = " ".join(parts)
    return out[:limit] + ("…" if len(out) > limit else "")


def summarize_result(result: str, ok: bool = True, limit: int = 70) -> str:
    """Short human summary of a tool result for the result line."""
    import json
    text = (result or "").strip()
    if not text:
        return "(empty)"
    try:
        data = json.loads(text)
    except Exception:
        first = text.splitlines()[0]
        return first[:limit] + ("…" if len(first) > limit else "")
    if isinstance(data, dict):
        if data.get("error"):
            return "error: " + str(data["error"])[:limit]
        for key in ("entries", "files", "items", "results", "matches"):
            if isinstance(data.get(key), list):
                return f"{len(data[key])} item(s)"
        for key in ("summary", "message", "path", "stdout", "output", "result"):
            if data.get(key):
                value = str(data[key]).splitlines()[0]
                return value[:limit] + ("…" if len(value) > limit else "")
        keys = ", ".join(list(data)[:4])
        return f"{{{keys}}}" if keys else "(ok)"
    if isinstance(data, list):
        return f"{len(data)} item(s)"
    return text[:limit]
