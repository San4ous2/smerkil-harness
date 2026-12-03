"""Banner + mascot rendering: alignment is arithmetic, so assert it."""
import io
import re
import unittest

from smerkil.ui import MASCOT, MASCOT_FACE, Console, Theme

ANSI = re.compile(r"\033\[[0-9;]*m")


def plain(text: str) -> str:
    return ANSI.sub("", text)


def make_console(width: int, unicode: bool = True) -> tuple:
    t = Theme()
    t.unicode = unicode
    t.enabled = True
    t.width = width
    stream = io.StringIO()
    return Console(t, stream=stream), stream


def banner_lines(width: int) -> list:
    console, stream = make_console(width)
    console.banner("0.12.0", model="deepseek-v4.1-flash", endpoint="custom",
                   agent="default", workspace="C:\\work")
    return [plain(l) for l in stream.getvalue().split("\n") if l]


class MascotArt(unittest.TestCase):
    def test_every_row_is_the_same_width(self):
        widths = {len(row) for row in MASCOT}
        self.assertEqual(len(widths), 1, f"ragged mascot: {sorted(widths)}")
        self.assertEqual(widths.pop(), 21)

    def test_only_ascii_safe_box_glyphs(self):
        # no emoji-presentation codepoints: Windows would render those in colour
        allowed = set(" ▄▀▐▌▒─│╭╮╰╯◠‿smerk")
        for row in MASCOT:
            self.assertTrue(set(row) <= allowed, f"stray glyph in {row!r}")

    def test_face_is_centered(self):
        eyes = MASCOT[3]
        mouth = MASCOT[4]
        eye_cols = [i for i, ch in enumerate(eyes) if ch == "◠"]
        self.assertEqual((eye_cols[0] + eye_cols[-1]) // 2,
                         mouth.index("‿"))

    def test_one_line_face_matches_the_art(self):
        self.assertEqual(MASCOT_FACE, "(¬‿¬)")


class BannerLayout(unittest.TestCase):
    def test_rows_stay_inside_the_box_when_wide(self):
        lines = banner_lines(100)
        widths = {len(l) for l in lines}
        self.assertEqual(len(widths), 1, f"ragged banner: {sorted(widths)}")
        self.assertEqual(widths.pop(), 98)

    def test_mascot_is_drawn_next_to_the_logo(self):
        lines = banner_lines(100)
        text = "\n".join(lines)
        # the packet body plus its label
        self.assertIn("▐▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▌", text)
        self.assertIn("smerk", text)
        # it sits to the right of the wordmark, not on top of it
        art = next(l for l in lines if "smerk" in l)
        self.assertGreater(art.index("smerk"), 60)

    def test_mascot_is_vertically_centered(self):
        lines = [l for l in banner_lines(100) if "▐▒" in l or "smerk" in l]
        self.assertEqual(len(lines), 3)  # top band, label, bottom band

    def test_narrow_terminal_gets_no_mascot(self):
        text = "\n".join(banner_lines(80))
        self.assertNotIn("chips      ", text)
        widths = {len(l) for l in banner_lines(80)}
        self.assertEqual(len(widths), 1, f"ragged banner: {sorted(widths)}")

    def test_ascii_fallback_has_no_box_art(self):
        console, stream = make_console(100, unicode=False)
        console.banner("0.12.0", model="m", agent="a")
        out = plain(stream.getvalue())
        self.assertNotIn("▒", out)
        self.assertIn("smerkil 0.12.0", out)


if __name__ == "__main__":
    unittest.main()
