import io
import re
import tempfile
import unittest
from pathlib import Path

from smerkil import diffs
from smerkil.tools import Sandbox, WriteFile
from smerkil.ui import Console, Theme

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(s):
    return ANSI.sub("", s)


class Unified(unittest.TestCase):
    def test_identical_text_has_no_diff(self):
        self.assertEqual(diffs.unified("a\nb\n", "a\nb\n", "x.py"), "")

    def test_edit_shows_only_the_changed_line(self):
        text = diffs.unified("a\nb\nc\n", "a\nbee\nc\n", "x.py")
        self.assertIn("-b", text)
        self.assertIn("+bee", text)
        self.assertNotIn("-a", text)
        added, removed = diffs.stats(text)
        self.assertEqual((added, removed), (1, 1))

    def test_creation_is_all_additions(self):
        text = diffs.unified("", "one\ntwo\n", "new.txt")
        self.assertEqual(diffs.stats(text), (2, 0))

    def test_token_roundtrip(self):
        token = diffs.remember("@@ -1 +1 @@\n-a\n+b")
        self.assertEqual(diffs.fetch(token), "@@ -1 +1 @@\n-a\n+b")
        clean, found = diffs.strip_token(f"wrote 3 chars to x (+1 −1) [diff:{token}]")
        self.assertEqual(found, token)
        self.assertEqual(clean, "wrote 3 chars to x (+1 −1)")

    def test_strip_without_token_leaves_text_alone(self):
        self.assertEqual(diffs.strip_token("plain"), ("plain", None))

    def test_cache_is_bounded(self):
        for _ in range(diffs.MAX_DIFFS + 5):
            diffs.remember("+x")
        self.assertEqual(len(diffs._cache), diffs.MAX_DIFFS)


class WriteFileEmitsDiff(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.tool = WriteFile(Sandbox(Path(self.dir), strict=True))

    def test_new_file_reports_the_token(self):
        out = self.tool.run(path="hello.txt", content="hi\n")
        self.assertIn("wrote 3 chars to hello.txt", out)
        self.assertIn("(+1 −0)", out)
        _, token = diffs.strip_token(out)
        self.assertTrue(token)
        self.assertIn("+hi", diffs.fetch(token))

    def test_rewrite_shows_the_change(self):
        self.tool.run(path="a.txt", content="one\ntwo\n")
        out = self.tool.run(path="a.txt", content="one\nTWO\n")
        _, token = diffs.strip_token(out)
        patch = diffs.fetch(token)
        self.assertIn("-two", patch)
        self.assertIn("+TWO", patch)

    def test_same_content_writes_no_diff(self):
        self.tool.run(path="a.txt", content="same\n")
        out = self.tool.run(path="a.txt", content="same\n")
        self.assertNotIn("[diff:", out)


class DiffPainting(unittest.TestCase):
    def paint(self, text, width=80):
        t = Theme()
        t.width = width
        t.unicode = True
        t.enabled = True
        t.truecolor = True
        stream = io.StringIO()
        Console(t, stream=stream).diff(text)
        return stream.getvalue()

    def test_adds_and_removes_get_their_own_colour(self):
        out = self.paint("@@ -1 +1 @@\n-old\n+new\n context")
        lines = out.split("\n")
        self.assertIn("\x1b[38;2;74;222;128m", lines[2])   # +new in green
        self.assertIn("\x1b[38;2;248;113;113m", lines[1])  # -old in red
        self.assertIn("context", lines[3])
        self.assertEqual(plain(lines[2]).strip(), "+new")

    def test_file_headers_are_not_printed(self):
        out = self.paint("--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b")
        self.assertNotIn("+++", plain(out))
        self.assertNotIn("---", plain(out))

    def test_long_diffs_are_truncated(self):
        body = "\n".join(f"+line {i}" for i in range(60))
        out = plain(self.paint(body, width=80))
        self.assertIn("more line(s)", out)
        self.assertLessEqual(len(out.split("\n")), 28)

    def test_plain_terminal_gets_raw_lines(self):
        t = Theme()
        t.enabled = False
        stream = io.StringIO()
        Console(t, stream=stream).diff("@@ -1 +1 @@\n-a\n+b")
        self.assertNotIn("\x1b[", stream.getvalue())
        self.assertIn("+b", stream.getvalue())
