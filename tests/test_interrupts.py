"""Stopping a turn, leaving the prompt, and not stacking clock digits.

Three behaviours Sasha asked for, each one previously missing: Esc Esc (or one
Ctrl+C) aborts a streaming answer, a second Ctrl+C leaves the session instead of
typing /exit, and the status clock repaints its whole row so "29.9s" can never
sit on top of "22.3s".
"""

import io
import threading
import time
import unittest
from unittest import mock

from smerkil.config import AgentConfig
from smerkil.llm import Cancelled, LLMClient
from smerkil.tui import ChatSession, _KeyWatch
from smerkil.ui import Console, ProgressLine, Theme


def _console():
    t = Theme()
    t.width = 80
    t.enabled = True
    t.unicode = False
    stream = io.StringIO()
    return Console(t, stream=stream), stream


def _session():
    console, stream = _console()
    cfg = AgentConfig(name="default", model="m", base_url="https://example.test/v1")
    chat = ChatSession(console, console_path(), cfg, show_banner=False)
    return chat, stream


def console_path():
    import tempfile
    from pathlib import Path
    return Path(tempfile.mkdtemp())


class ClockRow(unittest.TestCase):
    def test_each_frame_clears_the_row(self):
        console, stream = _console()
        spinner = ProgressLine(console, "")
        with mock.patch("sys.stdout") as out:
            out.isatty.return_value = True
            spinner.start()
            time.sleep(0.25)
            spinner.stop()
        painted = stream.getvalue()
        self.assertIn("\x1b[2K", painted)
        self.assertGreater(painted.count("\x1b[2K"), 1)


class CancelStream(unittest.TestCase):
    def _sse(self, chunks):
        """A response object good enough for LLMClient._read_sse."""
        resp = mock.Mock()
        resp.headers = {"Content-Type": "text/event-stream"}
        queue = list(chunks)

        def read(n):
            return queue.pop(0) if queue else b""

        resp.read1.side_effect = read
        return resp

    def test_pre_set_event_raises_before_reading(self):
        client = LLMClient("https://example.test/v1", "k")
        client.cancel = threading.Event()
        client.cancel.set()
        resp = self._sse([b""])
        with self.assertRaises(Cancelled):
            client._read_sse(resp, None)

    def test_clear_event_streams_normally(self):
        client = LLMClient("https://example.test/v1", "k")
        client.cancel = threading.Event()
        body = (b'data: {"choices":[{"delta":{"content":"hi"},"index":0}],'
                b'"model":"m"}\n\n')
        out = client._read_sse(self._sse([body, b"data: [DONE]\n\n", b""]), None)
        self.assertEqual(out["choices"][0]["message"]["content"], "hi")


class Read1(unittest.TestCase):
    """The SSE loop must use read1(), not read(n).

    http.client buffers read(n) until n bytes arrive, so on a chunked body the
    first token would sit in the socket until the answer ended — and the cancel
    check would never run.
    """

    def test_stream_reads_do_not_wait_for_a_full_buffer(self):
        client = LLMClient("https://example.test/v1", "k")
        resp = mock.Mock()
        resp.headers = {"Content-Type": "text/event-stream"}
        resp.read.side_effect = AssertionError("read(n) buffers the whole body")
        body = (b'data: {"choices":[{"delta":{"content":"hi"},"index":0}],'
                b'"model":"m"}\n\n')
        queue = [body, b"", b""]
        resp.read1.side_effect = lambda n: queue.pop(0) if queue else b""
        seen = []
        client._read_sse(resp, seen.append)
        self.assertEqual(seen, ["hi"])


class DoubleEscape(unittest.TestCase):
    def test_two_quick_presses_fire(self):
        hits = []
        watch = _KeyWatch(lambda: hits.append(1))
        watch._hit()
        watch._hit()
        self.assertEqual(hits, [1])

    def test_single_press_does_not_fire(self):
        hits = []
        watch = _KeyWatch(lambda: hits.append(1))
        watch._hit()
        self.assertEqual(hits, [])

    def test_slow_second_press_restarts_the_window(self):
        hits = []
        watch = _KeyWatch(lambda: hits.append(1))
        watch._hit()
        watch._last_esc -= _KeyWatch.ESC_WINDOW + 0.5
        watch._hit()
        self.assertEqual(hits, [])


class CtrlCTwice(unittest.TestCase):
    def test_second_ctrl_c_leaves(self):
        chat, stream = _session()
        presses = [KeyboardInterrupt(), KeyboardInterrupt()]

        def interrupt(*a, **k):
            raise presses.pop(0)

        with mock.patch.object(chat.console, "input_box", side_effect=interrupt):
            self.assertEqual(chat.run(), 0)
        self.assertEqual(presses, [], "the loop should stop after the second press")
        self.assertIn("ctrl-c again", stream.getvalue())

    def test_slow_second_press_does_not_leave(self):
        chat, stream = _session()
        state = {"n": 0}

        def interrupt(*a, **k):
            state["n"] += 1
            if state["n"] == 3:
                raise EOFError()
            time.sleep(2.2)
            raise KeyboardInterrupt()

        with mock.patch.object(chat.console, "input_box", side_effect=interrupt):
            self.assertEqual(chat.run(), 0)
        # two separate presses, two seconds apart: still here, then EOF left
        self.assertEqual(state["n"], 3)


if __name__ == "__main__":
    unittest.main()
