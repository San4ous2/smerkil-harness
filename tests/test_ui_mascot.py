"""Banner + mascot rendering: alignment is arithmetic, so assert it."""
import io
import re
import unittest

from smerkil.ui import (MASCOT_COLORS, MASCOT_FACE, MASCOT_H, MASCOT_PIXELS,
                        MASCOT_W, Console, Theme)

ANSI = re.compile(r"\033\[[0-9;]*m")


def plain(text: str) -> str:
    return ANSI.sub("", text)


def make_console(width: int, unicode: bool = True, enabled: bool = True) -> tuple:
    t = Theme()
    t.unicode = unicode
    t.enabled = enabled
    t.truecolor = True
    t.width = width
    stream = io.StringIO()
    return Console(t, stream=stream), stream


def banner_lines(width: int) -> list:
    return [plain(l) for l in raw_banner(width)]


def raw_banner(width: int) -> list:
    console, stream = make_console(width)
    console.banner("0.12.0", model="deepseek-v4.1-flash", endpoint="custom",
                   agent="default", workspace="C:\\work")
    return [l for l in stream.getvalue().split("\n") if l]


class Sprite(unittest.TestCase):
    def test_grid_is_rectangular(self):
        self.assertEqual(len({len(r) for r in MASCOT_PIXELS}), 1)
        self.assertEqual(MASCOT_W, 22)
        self.assertEqual(MASCOT_H % 2, 0)  # two pixel rows per text row

    def test_every_pixel_has_a_colour_or_is_transparent(self):
        for row in MASCOT_PIXELS:
            for ch in row:
                self.assertIn(ch, MASCOT_COLORS, f"unknown pixel {ch!r}")

    def test_eyes_mirror_about_the_centre(self):
        eye_row = MASCOT_PIXELS[9]
        whites = [i for i, ch in enumerate(eye_row) if ch == "W"]
        self.assertEqual(whites[0] + whites[-1], MASCOT_W - 1)

    def test_face_is_centered(self):
        self.assertEqual(MASCOT_FACE, "(¬‿¬)")


class SpriteRows(unittest.TestCase):
    def test_sprite_is_one_row_per_pixel_pair(self):
        console, _ = make_console(100)
        rows = console._mascot_rows()
        self.assertTrue(rows)
        # the render crops the transparent margin, so it stays one text row
        # per two pixel rows
        self.assertLessEqual(len(rows), MASCOT_H // 2)
        self.assertGreaterEqual(len(rows), MASCOT_H // 2 - 1)

    def test_rows_are_equal_width_and_drawn_with_half_blocks(self):
        console, _ = make_console(100)
        rows = console._mascot_rows()
        widths = {console.visible_len(r) for r in rows}
        self.assertEqual(len(widths), 1, f"ragged sprite: {sorted(widths)}")
        body = plain("".join(rows))
        self.assertTrue(set(body) <= set(" ▀▄█"), f"stray glyph: {set(body)}")

    def test_no_colour_no_sprite(self):
        console, _ = make_console(100, enabled=False)
        self.assertEqual(console._mascot_rows(), [])

    def test_ascii_mode_has_no_sprite(self):
        console, _ = make_console(100, unicode=False)
        self.assertEqual(console._mascot_rows(), [])


class BannerLayout(unittest.TestCase):
    def test_rows_stay_inside_the_box_when_wide(self):
        lines = banner_lines(100)
        widths = {len(l) for l in lines}
        self.assertEqual(len(widths), 1, f"ragged banner: {sorted(widths)}")
        self.assertEqual(widths.pop(), 98)

    def test_mascot_is_drawn_in_the_right_hand_half(self):
        # the sprite is the only thing using a background colour
        sprite = [l for l in raw_banner(100) if "\033[48;" in l]
        self.assertTrue(sprite, "no sprite in the banner")
        col = len(plain(sprite[0][:sprite[0].index("\033[48;")]))
        # it sits to the right of the wordmark (41 columns) and the meta text
        self.assertGreaterEqual(col, 41)

    def test_box_still_closes_under_the_mascot(self):
        lines = banner_lines(100)
        self.assertTrue(lines[-1].startswith("╰") or lines[-1].startswith("╭"))

    def test_narrow_terminal_gets_no_mascot(self):
        raw = raw_banner(64)
        self.assertFalse([l for l in raw if "\033[48;" in l])
        self.assertEqual(len({len(plain(l)) for l in raw}), 1)

    def test_truecolor_and_256_colour_agree_on_width(self):
        for truecolor in (True, False):
            console, stream = make_console(100)
            console.theme.truecolor = truecolor
            console.banner("0.12.0", model="m", agent="a")
            widths = {len(plain(l)) for l in stream.getvalue().split("\n") if l}
            self.assertEqual(len(widths), 1, f"widths differ: {sorted(widths)}")

    def test_ascii_fallback_has_no_box_art(self):
        console, stream = make_console(100, unicode=False)
        console.banner("0.12.0", model="m", agent="a")
        out = plain(stream.getvalue())
        self.assertNotIn("█", out)
        self.assertIn("smerkil 0.12.0", out)


if __name__ == "__main__":
    unittest.main()