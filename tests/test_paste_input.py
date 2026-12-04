"""Pasting a block of code into the framed prompt.

A big paste is a burst of keys with line breaks inside it. Those line breaks are
content, not Enter: only a lone Enter (a human pressing return, or the end of a
bracketed paste) may submit the message. The prompt also has to keep the block
readable — a 300-line paste is drawn as a window, not as 300 rows of frame.
"""

import io
import os
import pty
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from smerkil.config import AgentConfig
from smerkil.tui import ChatSession
from smerkil.ui import Console, Theme

BLOCK = "import pygame\n\npygame.mixer.init(frequency=22050)\nprint('ok')\n"


class _FakeMsvcrt(types.ModuleType):
    def __init__(self, keys):
        super().__init__("msvcrt")
        self._queue = list(keys)
        self.kbhit = lambda: bool(self._queue)

    def getwch(self):
        return self._queue.pop(0)


def _console():
    t = Theme()
    t.width = 80
    t.enabled = True
    t.unicode = False
    stream = io.StringIO()
    cfg = AgentConfig(name="default", model="m", base_url="https://example.test/v1")
    chat = ChatSession(Console(t, stream=stream), Path(tempfile.mkdtemp()), cfg,
                       show_banner=False)
    return chat.console, stream


def _tty_streams():
    tty = mock.Mock()
    tty.isatty.return_value = True
    return tty


class WindowsPaste(unittest.TestCase):
    """Windows has no bracketed paste: the burst heuristic has to carry it."""

    def _run(self, keys):
        console, stream = _console()
        fake = _FakeMsvcrt(keys)
        env = {k: v for k, v in os.environ.items() if k != "TERM"}
        with mock.patch.dict(sys.modules, {"msvcrt": fake}), \
                mock.patch.object(os, "name", "nt"), \
                mock.patch.object(sys, "stdin", _tty_streams()), \
                mock.patch.object(sys, "stdout", _tty_streams()), \
            mock.patch.dict(os.environ, env, clear=True):
                text = console.input_box(title="smerkil", history=[])
        return text, stream.getvalue()

    def test_pasted_block_keeps_its_newlines(self):
        # Every "\r" inside the paste is a line break, not a submit.
        text, _ = self._run(list(BLOCK.replace("\n", "\r")) + ["\r"])
        self.assertEqual(text, BLOCK.rstrip("\n"))

    def test_long_paste_is_drawn_as_a_window(self):
        # 40 pasted lines must not push 40 rows of frame up the screen.
        block = [f"line {i}" for i in range(40)]
        text, out = self._run(list("\r".join(block)) + ["\r"])
        self.assertEqual(text, "\n".join(block))
        self.assertIn("earlier line(s)", out)

    def test_enter_alone_still_submits(self):
        self.assertEqual(self._run(list("hi\r"))[0], "hi")

    def test_paste_of_a_single_long_line(self):
        line = "x = [" + ", ".join(str(i) for i in range(400)) + "]"
        self.assertEqual(self._run(list(line + "\r"))[0], line)


class PosixPaste(unittest.TestCase):
    """POSIX terminals fence pastes with \x1b[200~ … \x1b[201~."""

    def _run(self, payload: bytes):
        console, stream = _console()
        master, slave = pty.openpty()
        stdin = os.fdopen(slave, "r", encoding="utf-8", buffering=1, errors="replace")
        env = {k: v for k, v in os.environ.items() if k != "TERM"}

        def writer():
            # The prompt flushes stale keystrokes when it takes the terminal;
            # write once it is listening, like a real paste.
            time.sleep(0.3)
            os.write(master, payload)

        try:
            threading.Thread(target=writer, daemon=True).start()
            with mock.patch.object(sys, "stdin", stdin), \
                    mock.patch.object(sys, "stdout", _tty_streams()), \
                    mock.patch.dict(os.environ, env, clear=True):
                text = console.input_box(title="smerkil", history=[])
        finally:
            stdin.close()
            os.close(master)
        return text, stream.getvalue()

    def test_bracketed_paste_becomes_multiline_text(self):
        fenced = "\x1b[200~" + BLOCK + "\x1b[201~"
        text, _ = self._run(fenced.encode() + b"\r")
        self.assertEqual(text, BLOCK.rstrip("\n"))

    def test_frame_is_turned_off_again(self):
        _, out = self._run(("\x1b[200~abc\x1b[201~").encode() + b"\r")
        self.assertIn("\x1b[?2004h", out)
        self.assertIn("\x1b[?2004l", out)


if __name__ == "__main__":
    unittest.main()
