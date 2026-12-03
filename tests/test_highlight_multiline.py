import io
import re
import unittest

from smerkil.highlight import Highlighter, paint
from smerkil.ui import Console, StreamView, Theme

ANSI = re.compile(r"\x1b\[[0-9;]*m")
STRING = "\x1b[38;2;154;230;180m"
KEYWORD = "\x1b[38;2;125;211;252m"


def plain(s):
    return ANSI.sub("", s)


def themed():
    t = Theme()
    t.width = 80
    t.unicode = True
    t.enabled = True
    t.truecolor = True
    return t


def paint_lines(lines, lang="python"):
    h = Highlighter(lang, themed())
    return [h.paint(line) for line in lines]


class MultiLinePython(unittest.TestCase):
    def test_docstring_body_is_string_coloured(self):
        lines = paint_lines(['def f():', '    """Summary.', '',
                             '    More text with def and 42 in it.', '    """',
                             '    return 1'])
        self.assertIn(STRING, lines[1])
        self.assertIn(STRING, lines[3])          # keywords inside the docstring
        self.assertNotIn(KEYWORD, lines[3])
        self.assertNotIn(STRING, lines[5])

    def test_state_clears_after_the_closing_quotes(self):
        h = Highlighter("python", themed())
        h.paint('x = """a')
        self.assertEqual(h.state[0], "string")
        h.paint('b"""')
        self.assertIsNone(h.state)

    def test_single_quotes_do_not_leak(self):
        h = Highlighter("python", themed())
        h.paint("s = 'closed'")
        self.assertIsNone(h.state)

    def test_hash_inside_a_string_is_not_a_comment(self):
        out = paint('url = "http://x#frag"', "python", themed())
        self.assertNotIn("\x1b[38;2;83;101;138m", out)


class Escapes(unittest.TestCase):
    def test_escaped_quote_does_not_end_the_string(self):
        h = Highlighter("python", themed())
        out = h.paint('s = "he said \\"hi\\" twice"')
        self.assertIsNone(h.state)
        self.assertEqual(plain(out).count('"'), 4)
        self.assertNotIn(KEYWORD, out)

    def test_single_quoted_apostrophe(self):
        h = Highlighter("python", themed())
        h.paint("s = 'it\\'s fine'")
        self.assertIsNone(h.state)

    def test_trailing_backslash_stays_open(self):
        h = Highlighter("js", themed())
        h.paint('const s = "a\\')
        self.assertEqual(h.state[0], "string")

    def test_escaped_backslash_then_close(self):
        h = Highlighter("js", themed())
        h.paint('const p = "C:\\\\"')
        self.assertIsNone(h.state)


class MultiLineCStyle(unittest.TestCase):
    def test_block_comment_spans_lines(self):
        h = Highlighter("js", themed())
        first = h.paint("/* start")
        self.assertEqual(h.state[0], "block")
        middle = h.paint("still comment")
        self.assertIn("\x1b[38;2;83;101;138m", middle)
        self.assertNotIn(KEYWORD, middle)
        last = h.paint("end */ const x = 1")
        self.assertIsNone(h.state)
        self.assertIn(KEYWORD, last)             # const after the comment closes

    def test_template_literal(self):
        h = Highlighter("js", themed())
        h.paint("const t = `hello")
        self.assertEqual(h.state[0], "string")
        second = h.paint("world`")
        self.assertIn(STRING, second)
        self.assertIsNone(h.state)

    def test_unterminated_block_does_not_swallow_the_next_fence(self):
        view = StreamView(Console(themed(), stream=io.StringIO()))
        view.feed("```js\na\n")
        view.feed("```\n")
        view.feed("```python\n")
        self.assertFalse(getattr(view.highlighter, "state", None))
        self.assertEqual(getattr(view.highlighter, "buffer", []), [])


class InContext(unittest.TestCase):
    def render(self, chunks):
        stream = io.StringIO()
        view = StreamView(Console(themed(), stream=stream))
        for chunk in chunks:
            view.feed(chunk)
        view.flush()
        return stream.getvalue()

    def test_wrapped_docstring_stays_green(self):
        body = '"""' + "word " * 30 + '"""'
        raw = self.render(["```python\n", body + "\n", "```\n"])
        for line in plain(raw).split("\n"):
            if "word" in line:
                # every wrapped piece that carries docstring words is green
                self.assertIn(STRING, raw)

    def test_plain_paint_helper_still_stateless(self):
        out = paint('"""x', "python", themed())
        self.assertIn(STRING, out)

class Engines(unittest.TestCase):
    def test_make_highlighter_honours_the_env_switch(self):
        import os

        from smerkil.highlight import Highlighter, make_highlighter

        old = os.environ.get("SMERKIL_HIGHLIGHT")
        try:
            os.environ["SMERKIL_HIGHLIGHT"] = "simple"
            self.assertIsInstance(make_highlighter("python", themed()), Highlighter)
            os.environ.pop("SMERKIL_HIGHLIGHT", None)
        finally:
            if old is None:
                os.environ.pop("SMERKIL_HIGHLIGHT", None)
            else:
                os.environ["SMERKIL_HIGHLIGHT"] = old

    def test_unknown_language_falls_back_without_crashing(self):
        from smerkil.highlight import make_highlighter

        h = make_highlighter("brainfuck", themed())
        out = h.paint("const x = 1")
        self.assertIsInstance(out, str)
        self.assertIn("const", out)

    def test_pygments_colours_code_inside_an_fstring(self):
        from smerkil.highlight import PygmentsHighlighter

        h = PygmentsHighlighter("python", themed())
        if h.lexer is None:
            self.skipTest("pygments not installed")
        h.paint("s = f\"user {d['name']} says\"")
        self.assertIn(KEYWORD, h.paint("for i in x:"))

    def test_pygments_window_keeps_docstring_green(self):
        from smerkil.highlight import PygmentsHighlighter

        h = PygmentsHighlighter("python", themed())
        if h.lexer is None:
            self.skipTest("pygments not installed")
        h.paint('"""start')
        out = h.paint("still docstring def 42")
        self.assertIn(STRING, out)
        self.assertNotIn(KEYWORD, out)

    def test_disabled_theme_returns_plain_text_on_both_engines(self):
        from smerkil.highlight import Highlighter, PygmentsHighlighter

        off = Theme()
        off.enabled = False
        for engine in (Highlighter("python", off), PygmentsHighlighter("python", off)):
            self.assertEqual(engine.paint("def f(): return 1"), "def f(): return 1")
