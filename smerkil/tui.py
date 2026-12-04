"""The smerkil chat TUI: banner, streaming prose, tool call rail, status line,
slash commands. Stdlib only.

The agent stays a plain library object — this module only listens to its
callbacks (on_token / on_event) and paints. If the terminal is not a TTY,
everything degrades to plain text so pipes and CI keep working.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .agent import Agent, AgentRunError
from .llm import Cancelled
from .budget import Budget
from .config import AgentConfig
from .providers import detect_provider, load_credentials, mask_key
from . import diffs, history as history_store
from .ui import (Console, ProgressLine, StreamView, brief_path, summarize_args,
                 summarize_result)

@contextlib.contextmanager
def muted_echo():
    """Silence the tty's own echo while a turn is running, so keys typed in the
    meantime cannot chew through the spinner line. Best effort, POSIX only."""
    stream = getattr(sys, "stdin", None)
    if stream is None or not stream.isatty() or os.name != "posix":
        yield
        return
    try:
        import termios
        fd = stream.fileno()
        saved = termios.tcgetattr(fd)
    except Exception:
        yield
        return
    try:
        quiet = termios.tcgetattr(fd)
        quiet[3] &= ~(termios.ECHO)
        termios.tcsetattr(fd, termios.TCSADRAIN, quiet)
        yield
    finally:
        try:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        except Exception:
            pass


COMMANDS = [
    ("/help", "show this list"),
    ("/model [name]", "show or switch the model (writes agent.yaml)"),
    ("/endpoint [url]", "show or change the base URL (any OpenAI-compatible)"),
    ("/setup", "re-run the provider wizard (key, endpoint, model)"),
    ("/tools", "list tools this agent may call"),
    ("/tokens", "token + dollar usage for this session"),
    ("/status", "endpoint, model, workspace, key source"),
    ("/verbose", "toggle full tool results"),
    ("/clear", "forget the conversation (keep durable memory)"),
    ("/exit", "leave"),
]


class _KeyWatch:
    """Listen for Esc Esc while a turn streams, so generation can be stopped.

    POSIX waits in select() on the raw stdin fd. Windows has no termios and a
    blocked msvcrt.getwch() could not be woken when the turn ends, so there it
    spins on kbhit() and leaves as soon as the stop event is set.
    """

    ESC_WINDOW = 1.2          # seconds allowed between the two presses

    def __init__(self, on_double_escape):
        self._on_double_escape = on_double_escape
        self._stop = threading.Event()
        self._last_esc = 0.0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "_KeyWatch":
        stream = getattr(sys, "stdin", None)
        if stream is None or not stream.isatty():
            return self
        target = self._loop_posix if os.name == "posix" else self._loop_win
        self._thread = threading.Thread(target=target, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=0.5)
            self._thread = None

    def _hit(self) -> None:
        now = time.time()
        if self._last_esc and now - self._last_esc <= self.ESC_WINDOW:
            self._last_esc = 0.0
            self._on_double_escape()
        else:
            self._last_esc = now

    def _loop_posix(self) -> None:
        import select
        import termios
        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        attrs = termios.tcgetattr(fd)
        attrs[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG)
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSADRAIN, attrs)
        try:
            while not self._stop.is_set():
                if not select.select([fd], [], [], 0.05)[0]:
                    continue
                try:
                    ch = os.read(fd, 1)
                except OSError:
                    return
                if ch == b"\x1b":
                    self._hit()
                elif ch == b"\x03":
                    # ISIG is off while streaming: Ctrl+C arrives as a byte,
                    # so keep it working as "stop this turn" (one press).
                    self._on_double_escape()
        finally:
            try:
                termios.tcsetattr(fd, termios.TCSADRAIN, saved)
            except Exception:
                pass

    def _loop_win(self) -> None:
        import msvcrt
        while not self._stop.is_set():
            if msvcrt.kbhit():
                ch = msvcrt.getwch()
                if ch in ("\x00", "\xe0"):       # arrow / function-key prefix
                    if msvcrt.kbhit():
                        msvcrt.getwch()
                elif ch == "\x1b":
                    self._hit()
            self._stop.wait(0.02)


class ChatSession:
    def __init__(self, console: Console, agent_dir: Path, cfg: AgentConfig,
                 max_turns: int = 8, show_banner: bool = True):
        self.console = console
        self.agent_dir = Path(agent_dir)
        self.cfg = cfg
        self.workspace = self.agent_dir / "workspace"
        self.max_turns = max_turns
        self.history: List[Dict[str, Any]] = []
        self.verbose = False
        self.last_usage: Dict[str, Any] = {}
        self.turns_with_tools = 0
        self._spinner: Optional[ProgressLine] = None
        self._stream: Optional[StreamView] = None
        self.agent: Optional[Agent] = None
        if show_banner:
            self.show_banner()

    # ---------------- lifecycle ----------------
    def build_agent(self) -> Agent:
        """(Re)create the agent — used after /model or /endpoint changes."""
        if self.agent is not None:
            try:
                self.agent.mcp.close()
            except Exception:
                pass
        agent = Agent(self.cfg, self.workspace,
                      on_token=self._on_token if self.console.theme.enabled else None,
                      on_event=self._on_event if self.console.theme.enabled else None)
        agent.session_budget = Budget(self.cfg.guardrails.max_tokens,
                                      self.cfg.guardrails.max_usd).model(self.cfg.model)
        shell_tool = agent.tools.get("run_shell")
        if shell_tool is not None and self.console.theme.enabled:
            shell_tool.on_line = lambda line: self.console.write(
                self.console.theme.faint("      | " + line + "\n"))
        self.agent = agent
        return agent

    def close(self) -> None:
        self._stop_spinner()
        if self.agent is not None:
            try:
                self.agent.mcp.close()
            except Exception:
                pass

    # ---------------- painting ----------------
    def show_banner(self) -> None:
        t = self.console.theme
        provider = detect_provider(self.cfg.base_url)
        key_env = self.cfg.api_key_env
        have_key = bool(os.environ.get(key_env)) or key_env in load_credentials(self.agent_dir)
        if not have_key and key_env:
            from .providers import lookup_api_key
            have_key = bool(lookup_api_key(key_env, self.agent_dir))
        extra = [f"{t.muted('provider')} {t.text(provider['label'] if provider else 'custom')}"
                 if provider else f"{t.muted('provider')} {t.text('custom endpoint')}",
                 f"{t.muted('api key')}  " + (t.ok(f"{key_env} ✓") if have_key
                                              else t.err(f"{key_env} missing — run: smerkil init"))]
        self.console.banner(
            version=_version(),
            model=self.cfg.model,
            endpoint=self.cfg.base_url,
            agent=self.cfg.name,
            workspace=str(self.agent_dir),
            extra=extra,
        )
        self.console.mascot_intro()
        self.console.hint(f"  type a message, or {t.accent('/help')} for commands "
                          f"{t.faint('/exit to leave')}")
        self.console.line()

    def _start_spinner(self, message: str = "thinking") -> None:
        if not self.console.theme.enabled:
            return
        self._stop_spinner()
        self._spinner = self.console.spinner(message).start()

    def _stop_spinner(self) -> None:
        if self._spinner is not None:
            self._spinner.stop()
            self._spinner = None

    # ---------------- agent callbacks ----------------
    def _on_token(self, piece: str) -> None:
        if self._spinner is not None:
            self._stop_spinner()
            self.console.agent_header()
        if self._stream is None:
            self._stream = StreamView(self.console)
        self._stream.feed(piece)

    def _on_event(self, kind: str, payload: Dict[str, Any]) -> None:
        t = self.console.theme
        c = self.console
        if kind == "turn_start":
            self._start_spinner("")
        elif kind == "tool_start":
            self._stop_spinner()
            if self._stream is not None:
                self._stream.flush()
            note = summarize_args(payload.get("args", ""))
            c.tool_start(payload.get("name", "?"), note)
            self.turns_with_tools += 1
            self._start_spinner(f"{payload.get('name', 'tool')}")
        elif kind == "tool_end":
            self._stop_spinner()
            ok = bool(payload.get("ok", True))
            result = str(payload.get("result", ""))
            clean, token = diffs.strip_token(result)
            c.tool_end(payload.get("name", "?"), ok,
                       summarize_result(clean, ok), ms=0.0 if ok else 0.0)
            if token:
                patch_text = diffs.fetch(token)
                if patch_text:
                    c.diff(patch_text)
            if self.verbose:
                for line in str(payload.get("result", "")).splitlines()[:12]:
                    c.line("      " + t.faint(line[:c.theme.width - 8]))
            self._start_spinner("")
        elif kind == "usage":
            self.last_usage = payload
        elif kind == "final":
            self._stop_spinner()
            if self._stream is not None:
                self._stream.flush()
                self._stream = None

    def _heal_history(self) -> None:
        """Drop a half-finished tool round so the next request stays valid.

        Interrupting mid-turn can leave an assistant message that announces
        tool calls whose results never arrived; providers reject that shape.
        """
        while self.history:
            last = self.history[-1]
            role = last.get("role")
            if role == "tool" or (role == "assistant" and last.get("tool_calls")):
                self.history.pop()
            else:
                break

    # ---------------- one turn ----------------
    def submit(self, message: str) -> None:
        t = self.console.theme
        agent = self.agent or self.build_agent()
        self._stream = None
        started = time.time()
        self.console.line()
        self._start_spinner("")
        cancel = threading.Event()
        watch: Optional[_KeyWatch] = None
        try:
            # muted_echo() rewrites the tty mode, so the watcher has to take it
            # over afterwards — otherwise canonical mode comes back and Esc
            # just sits in the line buffer until Enter.
            with muted_echo():
                watch = _KeyWatch(cancel.set).start()
                result = agent.run(message, max_turns=self.max_turns,
                                   history=self.history, cancel=cancel)
        except Cancelled:
            # Esc Esc: drop the half-read stream, keep the session alive
            self._stop_spinner()
            if self._stream is not None:
                self._stream.flush()
                self._stream = None
            self._heal_history()
            self.console.line()
            self.console.hint(f"  {t.muted('stopped')} — nothing after this ran. "
                              f"{t.faint('ask again, or /exit to leave')}")
            return
        except KeyboardInterrupt:
            # ctrl-c ends the turn, not the session
            self._stop_spinner()
            if self._stream is not None:
                self._stream.flush()
                self._stream = None
            self._heal_history()
            self.console.line()
            self.console.hint(f"  {t.muted('interrupted')} — nothing after this ran. "
                              f"{t.faint('ask again, or /exit to leave')}")
            return
        except AgentRunError as e:
            self._stop_spinner()
            self.console.error(f"model call failed: {e}")
            low = str(e).lower()
            if "no longer available" in low or "not found" in low:
                self.console.hint("  this model is gone — pick another: /model <name>, "
                                  "or browse with /model")
            elif "429" in low or "rate limit" in low or "quota" in low:
                self.console.hint("  rate limited — wait a moment, or switch model: /model")
            else:
                self.console.hint("  check /status and /endpoint, then retry — "
                                  "or run: smerkil doctor")
            if self.history and self.history[-1].get("role") == "user":
                self.history.pop()  # keep the transcript usable
            return
        finally:
            if watch is not None:
                watch.stop()
            self._stop_spinner()
        elapsed = time.time() - started
        if self._stream is None and (not self.console.theme.enabled or not result):
            # non-TTY or no streamed tokens: print the answer ourselves
            self.console.line()
            self.console.line(StreamView(self.console)._inline(str(result)))
        elif self._stream is not None:
            self._stream.flush()
            self._stream = None
        self.console.line()
        if elapsed >= 8:
            self.console.notify(f"smerkil · answered in {elapsed:.0f}s")
        usage = self.last_usage
        sb = getattr(agent, "session_budget", None)
        self.console.status(
            usage.get("model", self.cfg.model),
            getattr(sb, "prompt_tokens", usage.get("prompt_tokens", 0)),
            getattr(sb, "completion_tokens", usage.get("completion_tokens", 0)),
            getattr(sb, "usd_spent", usage.get("usd", 0.0)),
            elapsed,
        )

    # ---------------- slash commands ----------------
    def handle_command(self, raw: str) -> bool:
        """Returns False when the session should end."""
        t = self.console.theme
        c = self.console
        cmd, _, arg = raw.strip().partition(" ")
        cmd = cmd.lower()
        arg = arg.strip()

        if cmd in ("/exit", "/quit", "/q"):
            return False
        if cmd in ("/help", "/?"):
            c.line()
            width = max(len(n) for n, _ in COMMANDS) + 2
            c.box("commands", [t.accent(name) + " " * (width - len(name)) + t.muted(desc)
                               for name, desc in COMMANDS])
            return True
        if cmd in ("/clear", "/reset"):
            self.history.clear()
            c.hint("  conversation cleared (durable memory untouched)")
            return True
        if cmd == "/verbose":
            self.verbose = not self.verbose
            c.hint(f"  verbose tool results: {'on' if self.verbose else 'off'}")
            return True
        if cmd == "/tools":
            agent = self.agent or self.build_agent()
            names = sorted(agent.tools)
            c.line()
            c.box(f"tools ({len(names)})", ["  ".join(names[i:i + 3])
                                            for i in range(0, len(names), 3)])
            return True
        if cmd == "/tokens":
            sb = getattr(self.agent, "session_budget", None)
            c.line()
            if sb is not None:
                c.budget_bar(sb.prompt_tokens + sb.completion_tokens,
                             max(1, sb.max_tokens), label="session tokens")
                c.line(f"  {t.muted('usd')} {t.text(f'${sb.usd_spent:.4f}')}"
                       f" {t.faint(f'(limit ${sb.max_usd})')}")
            else:
                c.hint("  no usage recorded yet")
            return True
        if cmd in ("/status", "/status?"):
            provider = detect_provider(self.cfg.base_url)
            from .providers import lookup_api_key
            key = lookup_api_key(self.cfg.api_key_env, self.agent_dir)
            pairs = [
                ("agent", f"{t.text(self.cfg.name)}  "
                          f"{t.muted(brief_path(str(self.agent_dir)))}"),
                ("provider", t.text(provider["label"] if provider else "custom")),
                ("endpoint", t.accent(self.cfg.base_url)),
                ("model", t.accent2(self.cfg.model)),
                ("api key", (f"{t.text(self.cfg.api_key_env)} {t.muted(mask_key(key))}"
                             if key else
                             f"{t.err(self.cfg.api_key_env + ' missing')}")),
                ("tools", t.text(str(len((self.agent or self.build_agent()).tools)))),
                ("workspace", t.text(brief_path(str(self.workspace)))),
                ("history", t.text(f"{len(self.history)} message(s)")),
            ]
            if self.cfg.fallback_models:
                pairs.append(("fallbacks", t.text(", ".join(self.cfg.fallback_models))))
            pad = max(len(k) for k, _ in pairs)
            rows = [f"{t.muted(k.ljust(pad))}  {v}" for k, v in pairs]
            c.line()
            c.box("status", rows)
            return True
        if cmd in ("/model", "/endpoint", "/base-url", "/url"):
            if not arg:
                key = "model" if cmd == "/model" else "base_url"
                value = self.cfg.model if cmd == "/model" else self.cfg.base_url
                c.hint(f"  {key}: {value}")
                c.hint(f"  change with: {cmd} <value>")
                return True
            try:
                self.reconfigure(cmd, arg)
            except Exception as e:
                c.error(f"could not apply change: {e}")
            return True
        if cmd == "/setup":
            from .setup import run_wizard
            self._stop_spinner()
            run_wizard(c, agent_dir=self.agent_dir, name=self.cfg.name)
            self.reload_config()
            return True
        c.hint(f"  unknown command: {cmd} — try /help")
        return True

    def reload_config(self) -> None:
        from .config import load_config_text
        data = load_config_text((self.agent_dir / "agent.yaml").read_text(encoding="utf-8"))
        self.cfg = AgentConfig.from_dict(data, self.cfg.name, self.agent_dir)
        self.build_agent()
        self.hint_line(f"now using {self.cfg.model} @ {self.cfg.base_url}")

    def reconfigure(self, cmd: str, arg: str) -> None:
        from .providers import normalize_base_url, update_agent_yaml
        cfg_path = self.agent_dir / "agent.yaml"
        if cmd == "/model":
            update_agent_yaml(cfg_path, {"model": arg})
        else:
            url = normalize_base_url(arg)
            if not url:
                raise ValueError("empty URL")
            update_agent_yaml(cfg_path, {"base_url": url})
            provider = detect_provider(url)
            if provider and provider.get("key_env") and provider["key_env"] != self.cfg.api_key_env:
                from .providers import lookup_api_key
                if lookup_api_key(provider["key_env"], self.agent_dir):
                    update_agent_yaml(cfg_path, {"api_key_env": provider["key_env"]})
        self.reload_config()

    def hint_line(self, text: str) -> None:
        self.console.hint("  " + text)

    # ---------------- tab completion ----------------
    def _complete(self, text: str) -> Optional[str]:
        """Tab: finish /commands, then file names in the working directory."""
        stripped = text.lstrip()
        lead = text[:len(text) - len(stripped)]
        if stripped.startswith("/") and " " not in stripped:
            names = [name.split(" ")[0] for name, _ in COMMANDS]
            matches = [n for n in names if n.startswith(stripped)]
            if len(matches) == 1:
                return lead + matches[0] + " "
            return lead + _common_prefix(matches) if len(matches) > 1 and \
                len(_common_prefix(matches)) > len(stripped) else None
        head, sep, word = text.rpartition(" ")
        root = Path.cwd()
        try:
            entries = sorted(p.name + ("/" if p.is_dir() else "")
                             for p in root.iterdir())
        except OSError:
            return None
        matches = [e for e in entries if e.startswith(word)]
        if not matches:
            return None
        if len(matches) == 1:
            return head + sep + matches[0]
        common = _common_prefix(matches)
        if len(common) > len(word):
            return head + sep + common
        return None

    # ---------------- main loop ----------------
    def run(self) -> int:
        t = self.console.theme
        history: List[str] = history_store.load()
        hint = (f"{t.accent('/help')} {t.muted('commands')}   "
                f"{t.muted('/exit')} {t.muted('to leave')}   "
                f"{t.muted('↑↓')} {t.muted('history')}")
        ctrl_c_at = 0.0
        try:
            while True:
                try:
                    raw = self.console.input_box(
                        hint=hint, title=f"smerkil · {self.cfg.model}",
                        history=history, completer=self._complete).rstrip()
                except EOFError:
                    self.console.line()
                    break
                except KeyboardInterrupt:
                    # opencode-style: one Ctrl+C arms the exit, the next
                    # one within two seconds actually leaves.
                    now = time.time()
                    self.console.line()
                    if now - ctrl_c_at <= 2.0:
                        break
                    ctrl_c_at = now
                    self.console.hint(
                        f"  {t.muted('press ctrl-c again to exit, or /exit')}")
                    continue
                text = raw.strip()
                if not text:
                    continue
                if text not in history:
                    history.append(text)
                history_store.append(text)
                if text.startswith("/"):
                    if not self.handle_command(text):
                        break
                    continue
                self.submit(text)
        finally:
            self.close()
        return 0


def _common_prefix(items: List[str]) -> str:
    if not items:
        return ""
    prefix = items[0]
    for item in items[1:]:
        i = 0
        while i < len(prefix) and i < len(item) and prefix[i] == item[i]:
            i += 1
        prefix = prefix[:i]
        if not prefix:
            return ""
    return prefix


def _version() -> str:
    from . import __version__
    return __version__


def _make_agent_dir(agent_dir: Path, name: str) -> Path:
    from .setup import scaffold
    scaffold(agent_dir, name)
    return agent_dir
