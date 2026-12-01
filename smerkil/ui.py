"""Terminal UI toolkit for smerkil: theme, boxes, streaming renderer, spinner,
arrow-key menus. Stdlib only; degrades gracefully on dumb terminals and on
Windows consoles that can't draw box characters.

Everything a command prints should go through Console so that one switch
(NO_COLOR / non-TTY / --plain) turns the whole thing monochrome.
"""
from __future__ import annotations

import os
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

    # raw colour helpers (256-colour palette stays readable in most terminals)
    def _wrap(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def accent(self, t: str) -> str:
        return self._wrap("38;5;79", t)          # mint / teal

    def accent2(self, t: str) -> str:
        return self._wrap("38;5;141", t)         # violet

    def text(self, t: str) -> str:
        return self._wrap("38;5;252", t)

    def muted(self, t: str) -> str:
        return self._wrap("38;5;245", t)

    def faint(self, t: str) -> str:
        return self._wrap("38;5;240", t)

    def ok(self, t: str) -> str:
        return self._wrap("38;5;78", t)

    def warn(self, t: str) -> str:
        return self._wrap("38;5;221", t)

    def err(self, t: str) -> str:
        return self._wrap("38;5;203", t)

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
               "bar_on": "█", "bar_off": "░"}
        asc = {"tl": "+", "tr": "+", "bl": "+", "br": "+", "h": "-", "v": "|",
               "tee": "+", "dot": ".", "bullet": "*", "arrow": ">", "diamond": "*",
               "spark": "*", "check": "+", "cross": "x", "gear": "*",
               "bar_on": "#", "bar_off": "."}
        return (uni if self.unicode else asc).get(name, "?")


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


class Console:
    def __init__(self, theme: Optional[Theme] = None, stream=None):
        self.theme = theme or Theme()
        self.stream = stream or sys.stdout
        self._progress_active = False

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

    def box(self, title: str, rows: Sequence[str], width: Optional[int] = None,
            footer: str = "") -> None:
        """Rounded panel with a title baked into the top border.

        Every line it prints is exactly `total` columns wide, so the frame
        never wraps in a terminal that is exactly that wide.
        """
        total = min(width or self.theme.width, self.theme.width)
        if self.theme.width > 24:
            total = min(total, self.theme.width - 2)  # a little breathing room
        total = max(total, 12)
        inner = total - 6  # "│  " + inner + "  │"
        tl, tr, bl, br = (self.theme.glyph(k) for k in ("tl", "tr", "bl", "br"))
        h, v = self.theme.glyph("h"), self.theme.glyph("v")
        label = f" {self.clip(title, inner - 2)} " if title else ""
        top = (tl + h + self.theme.accent(self.theme.bold(label)) +
               h * max(0, total - 3 - self.visible_len(label)) + tr)
        self.line(self.theme.faint(top))
        for row in rows:
            row = self.clip(row, inner)
            self.line(self.theme.faint(v) + "  " + row +
                      " " * max(0, inner - self.visible_len(row)) + "  " +
                      self.theme.faint(v))
        if footer:
            foot = self.clip(footer, inner)
            self.line(self.theme.faint(v) + "  " + self.theme.muted(foot) +
                      " " * max(0, inner - self.visible_len(foot)) + "  " +
                      self.theme.faint(v))
        self.line(self.theme.faint(bl + h * max(0, total - 2) + br))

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
        rows.extend(t.accent(l) for l in logo)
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
        self.box("", rows)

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

    def you(self, text: str) -> None:
        t = self.theme
        self.line()
        self.line(t.accent(t.bold(t.glyph("arrow"))) + " " + t.bold(text))

    def agent_header(self, name: str = "smerkil") -> None:
        t = self.theme
        self.write("\n" + t.accent2(t.glyph("diamond")) + " " +
                   t.accent2(t.bold(name)) + t.faint("  "))

    def tool_start(self, name: str, args: str = "", note: str = "") -> None:
        t = self.theme
        self.line("  " + t.faint(t.glyph("tee") + t.glyph("h") + " ") +
                  t.accent(t.glyph("gear") + " " + name) +
                  (t.faint("  " + note) if note else "") +
                  (t.faint("  " + args) if args else ""))

    def tool_end(self, name: str, ok: bool, summary: str = "", ms: float = 0.0) -> None:
        t = self.theme
        mark = t.ok(t.glyph("check")) if ok else t.err(t.glyph("cross"))
        timing = t.faint(f" {ms:.0f}ms") if ms else ""
        self.line("  " + t.faint(t.glyph("v") + "  ") + mark + " " +
                  t.muted(summary or name) + timing)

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
    """Single-line spinner with elapsed time. Use as a context manager."""

    FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
    ASCII_FRAMES = "|/-\\"

    def __init__(self, console: Console, message: str = "thinking"):
        self.console = console
        self.message = message
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = time.time()
        self.elapsed = 0.0

    def start(self) -> "ProgressLine":
        if not self.console.theme.enabled or not sys.stdout.isatty():
            # non-TTY (pipes, CI): a static line, no animation
            self.console.line(self.console.theme.muted(f"  {self.message}…"))
            return self
        self._start = time.time()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()
        return self

    def _spin(self) -> None:
        frames = self.FRAMES if self.console.theme.unicode else self.ASCII_FRAMES
        i = 0
        while not self._stop.is_set():
            frame = frames[i % len(frames)]
            elapsed = time.time() - self._start
            text = f"  {frame} {self.message}  {elapsed:.1f}s"
            self.console._progress_active = True
            self.console.write("\r" + self.console.theme.muted(text[: self.console.theme.width - 1]))
            i += 1
            self._stop.wait(0.08)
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
                c.line(self.indent + t.faint(t.glyph("tl") + t.glyph("h") * 2 +
                                            (f" {lang} " if lang else "")))
            else:
                c.line(self.indent + t.faint(t.glyph("bl") + t.glyph("h") * 2))
            self.wrote_anything = True
            return
        if self.in_code:
            for chunk in self._wrap(raw_line, self._width()):
                c.line(self.indent + t.faint(t.glyph("v") + " ") + t.text(chunk))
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
