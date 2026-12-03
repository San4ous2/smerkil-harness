import io
import os
import re
import tempfile
import unittest
from unittest import mock

from smerkil import state as ui_state
from smerkil.ui import Console, Theme

ANSI = re.compile(r"\x1b\[[0-9;]*m")


def plain(s: str) -> str:
    return ANSI.sub("", s)


def make_console(width: int = 100, unicode: bool = True, enabled: bool = True):
    t = Theme()
    t.width = width
    t.unicode = unicode
    t.enabled = enabled
    t.truecolor = True
    stream = io.StringIO()
    return Console(t, stream=stream), stream


def header(width: int = 100, **kw) -> list:
    console, stream = make_console(width, **kw)
    console.header("0.12.0", model="deepseek-v4.1-flash", agent="default",
                   workspace=os.path.expanduser("~/.smerkil/agents/default"))
    return [plain(l) for l in stream.getvalue().split("\n")]


class Header(unittest.TestCase):
    def test_three_rows_plus_a_blank_line(self):
        lines = header()
        self.assertEqual(len([l for l in lines if l.strip()]), 3)
        self.assertEqual(lines[-1], "")

    def test_no_frame_glyphs(self):
        out = "\n".join(header())
        for glyph in "╭╮╰╯│─┌┐└┘":
            self.assertNotIn(glyph, out)

    def test_art_is_square_and_short(self):
        console, stream = make_console()
        console.header("0.12.0", model="m", agent="a", workspace="/tmp/x")
        rows = [plain(l) for l in stream.getvalue().split("\n") if l.strip()]
        widths = {len(r.split("   ")[0]) for r in rows}
        self.assertEqual(widths, {11})  # two leading spaces + nine columns
        self.assertLessEqual(len(rows), 3)

    def test_facts_appear_once(self):
        out = "\n".join(header())
        self.assertEqual(out.count("smerkil 0.12.0"), 1)
        self.assertEqual(out.count("0.12.0"), 1)
        self.assertIn("deepseek-v4.1-flash · default", out)

    def test_home_is_shortened(self):
        out = "\n".join(header())
        home = os.path.expanduser("~")
        self.assertNotIn(home, out)
        self.assertIn("~/.smerkil/agents/default", out)

    def test_ascii_fallback_is_one_line(self):
        lines = [l for l in header(unicode=False) if l.strip()]
        self.assertEqual(len(lines), 1)
        self.assertIn("smerkil 0.12.0", lines[0])
        self.assertNotIn("▐", lines[0])

    def test_no_colour_no_art(self):
        lines = [l for l in header(enabled=False) if l.strip()]
        self.assertEqual(len(lines), 1)


class State(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.env = mock.patch.dict(os.environ, {ui_state.ENV: self.dir}, clear=False)
        self.env.start()
        os.environ.pop("SMERKIL_BANNER", None)

    def tearDown(self):
        self.env.stop()

    def test_first_run_has_not_seen_the_poster(self):
        self.assertFalse(ui_state.banner_seen())

    def test_marking_is_persistent_and_idempotent(self):
        ui_state.mark_banner_seen()
        ui_state.mark_banner_seen()
        self.assertTrue(ui_state.banner_seen())
        with open(ui_state.state_path(), encoding="utf-8") as fh:
            self.assertIn("banner_seen", fh.read())

    def test_corrupt_state_is_ignored(self):
        with open(ui_state.state_path(), "w", encoding="utf-8") as fh:
            fh.write("{not json")
        self.assertEqual(ui_state.load(), {})
        self.assertFalse(ui_state.banner_seen())

    def test_env_can_force_or_suppress_the_poster(self):
        os.environ["SMERKIL_BANNER"] = "0"
        self.assertTrue(ui_state.banner_seen())
        os.environ["SMERKIL_BANNER"] = "1"
        self.assertFalse(ui_state.banner_seen())
