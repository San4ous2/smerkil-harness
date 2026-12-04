"""The framed prompt must work on Windows, where termios does not exist.

Windows consoles deliver keys through msvcrt; arrow keys arrive as a two-byte
prefix that has to be re-encoded as ANSI so the shared line editor still edits
and walks history the same way it does on POSIX.
"""

import io
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from smerkil.config import AgentConfig
from smerkil.tui import ChatSession
from smerkil.ui import Console, Theme


class _FakeMsvcrt(types.ModuleType):
    def __init__(self, keys):
        super().__init__("msvcrt")
        self._queue = list(keys)
        self.kbhit = lambda: bool(self._queue)

    def getwch(self):
        return self._queue.pop(0)


def _session():
    t = Theme()
    t.width = 80
    t.enabled = True
    t.unicode = False
    stream = io.StringIO()
    cfg = AgentConfig(name="default", model="m", base_url="https://example.test/v1")
    chat = ChatSession(Console(t, stream=stream), Path(tempfile.mkdtemp()), cfg,
                       show_banner=False)
    return chat.console, stream


class WindowsPrompt(unittest.TestCase):
    def _run(self, keys, history=None):
        console, _ = _session()
        fake = _FakeMsvcrt(keys)
        tty_stdin = mock.Mock()
        tty_stdin.isatty.return_value = True
        tty_stdout = mock.Mock()
        tty_stdout.isatty.return_value = True
        env = {k: v for k, v in os.environ.items() if k != "TERM"}
        with mock.patch.dict(sys.modules, {"msvcrt": fake}), \
                mock.patch.object(os, "name", "nt"), \
                mock.patch.object(sys, "stdin", tty_stdin), \
                mock.patch.object(sys, "stdout", tty_stdout), \
                mock.patch.dict(os.environ, env, clear=True):
            return console.input_box(title="smerkil", history=history or [])

    def test_typing_and_backspace(self):
        # h, i, backspace, i, Enter -> "hi"
        self.assertEqual(self._run(list("hi\x08i\r")), "hi")

    def test_arrow_up_walks_history(self):
        # \x00 H is how Windows encodes ArrowUp; it must behave like \x1b[A
        self.assertEqual(self._run(["\x00", "H", "\r"], history=["earlier"]), "earlier")

    def test_ctrl_z_is_eof(self):
        # Same contract as Ctrl+D on POSIX: the caller sees EOF, not a hang.
        with self.assertRaises(EOFError):
            self._run(["\x1a"])


class FrameCursor(unittest.TestCase):
    """The green block has to be the only cursor while the box is open."""

    def runTest(self):  # pragma: no cover - placeholder
        pass

    def _paint(self, keys):
        console, stream = _session()
        fake = _FakeMsvcrt(keys)
        tty_stdin = mock.Mock()
        tty_stdin.isatty.return_value = True
        tty_stdout = mock.Mock()
        tty_stdout.isatty.return_value = True
        env = {k: v for k, v in os.environ.items() if k != "TERM"}
        with mock.patch.dict(sys.modules, {"msvcrt": fake}), \
                mock.patch.object(os, "name", "nt"), \
                mock.patch.object(sys, "stdin", tty_stdin), \
                mock.patch.object(sys, "stdout", tty_stdout), \
                mock.patch.dict(os.environ, env, clear=True):
            console.input_box(title="smerkil", history=[])
        return stream.getvalue()

    def test_native_cursor_is_hidden_and_restored(self):
        out = self._paint(list("hi\r"))
        self.assertIn("\x1b[?25l", out)
        self.assertIn("\x1b[?25h", out)

    def test_block_cursor_sits_inside_the_frame(self):
        console, _ = _session()
        out = self._paint(list("hi\r"))
        glyph = console.theme.glyph("cursor")
        self.assertTrue(any("hi" in line and glyph in line for line in out.split("\n")))

    def test_no_empty_row_under_the_frame(self):
        # The console cursor used to park on a blank line below the box and
        # blink there next to the green block: the redraw wrote a newline after
        # the bottom border. Now it rewinds to the frame's own top row.
        out = self._paint(list("hi\x08\r"))
        self.assertIn("\x1b[2A\r", out)


if __name__ == "__main__":
    unittest.main()
