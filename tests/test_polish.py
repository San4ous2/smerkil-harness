import io
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from smerkil import highlight, history
from smerkil.ui import Console, StreamView, Theme

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(s):
    return ANSI.sub("", s)


def themed(enabled=True, width=80):
    t = Theme()
    t.width = width
    t.unicode = True
    t.enabled = enabled
    t.truecolor = True
    return t


class Highlight(unittest.TestCase):
    def test_plain_mode_returns_the_line_verbatim(self):
        self.assertEqual(highlight.paint("def x(): pass", "python", themed(False)),
                         "def x(): pass")

    def test_python_keywords_and_strings_get_colour(self):
        out = highlight.paint('def go():\n    return "hi"  # done', "python", themed())
        self.assertNotEqual(plain(out), "")
        self.assertEqual(plain(out), 'def go():\n    return "hi"  # done')
        self.assertIn("\x1b[38;2;125;211;252m", out)   # keyword blue
        self.assertIn("\x1b[38;2;154;230;180m", out)   # string green

    def test_comments_dimmed(self):
        out = highlight.paint("x = 1  # note", "python", themed())
        self.assertIn("\x1b[38;2;83;101;138m", out)  # faint grey-blue

    def test_numbers(self):
        out = highlight.paint("n = 42", "python", themed())
        self.assertIn("\x1b[38;2;251;191;36m", out)

    def test_unknown_language_still_highlights_strings(self):
        out = highlight.paint('say "hi"', "brainfuck", themed())
        self.assertIn("\x1b[38;2;154;230;180m", out)

    def test_aliases_resolve(self):
        for alias in ("py", "py3", "ts", "bash", "rs"):
            highlight.paint("x", alias, themed())  # must not raise

    def test_empty_line_untouched(self):
        self.assertEqual(highlight.paint("   ", "python", themed()), "   ")


class CodeBlockRendering(unittest.TestCase):
    def render(self, chunks):
        t = themed()
        stream = io.StringIO()
        view = StreamView(Console(t, stream=stream))
        for chunk in chunks:
            view.feed(chunk)
        view.flush()
        return stream.getvalue()

    def test_fence_opens_with_language_label(self):
        out = plain(self.render(["```python\n", "x = 1\n", "```\n"]))
        self.assertIn("python", out)
        self.assertIn("x = 1", out)

    def test_code_inside_fence_is_highlighted(self):
        raw = self.render(["```python\n", "x = 42\n", "```\n"])
        self.assertIn("\x1b[38;2;251;191;36m", raw)

    def test_prose_still_has_no_highlight_colours(self):
        raw = self.render(["just words here\n"])
        self.assertNotIn("\x1b[38;2;251;191;36m", raw)
        self.assertIn("just words here", plain(raw))


class History(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.target = Path(self.tmp) / "history"
        self.env = mock.patch.dict(os.environ, {history.ENV: str(self.target)})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_empty_on_first_run(self):
        self.assertEqual(history.load(), [])

    def test_append_and_load_survives(self):
        history.append("first")
        history.append("second")
        self.assertEqual(history.load(), ["first", "second"])

    def test_duplicates_of_the_last_entry_collapse(self):
        history.append("same")
        history.append("same")
        self.assertEqual(history.load(), ["same"])

    def test_newlines_never_split_an_entry(self):
        history.append("line one\nline two")
        self.assertEqual(history.load(), ["line one line two"])

    def test_blank_is_ignored(self):
        history.append("   ")
        self.assertEqual(history.load(), [])

    def test_limit_keeps_the_newest(self):
        for i in range(history.LIMIT + 20):
            history.append(f"entry {i}")
        entries = history.load()
        self.assertEqual(len(entries), history.LIMIT)
        self.assertEqual(entries[-1], f"entry {history.LIMIT + 19}")


class Notify(unittest.TestCase):
    def make(self, **env):
        t = themed()
        stream = io.StringIO()
        with mock.patch.dict(os.environ, env):
            Console(t, stream=stream).notify("done")
        return stream.getvalue()

    def test_osc9_is_emitted(self):
        self.assertEqual(self.make(), "\033]9;done\007")

    def test_env_can_silence_it(self):
        self.assertEqual(self.make(SMERKIL_NOTIFY="0"), "")

    def test_silent_when_colour_is_off(self):
        t = themed(False)
        stream = io.StringIO()
        Console(t, stream=stream).notify("done")
        self.assertEqual(stream.getvalue(), "")
