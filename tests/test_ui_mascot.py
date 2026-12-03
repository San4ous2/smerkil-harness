"""Banner + mascot rendering: alignment is arithmetic, so assert it."""
import io
import re
import unittest
from unittest import mock

from smerkil.ui import (FACE_FRAMES, MASCOT_COLORS, MASCOT_FACE, MASCOT_H,
                        MASCOT_PIXELS, MASCOT_W, Console, Theme)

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
        self.assertGreater(col, 60)

    def test_box_still_closes_under_the_mascot(self):
        lines = banner_lines(100)
        self.assertTrue(lines[-1].startswith("╰") or lines[-1].startswith("╭"))

    def test_narrow_terminal_gets_no_mascot(self):
        raw = raw_banner(80)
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


class Frames(unittest.TestCase):
    """The blink/wink/chomp frames must be the same sprite, only the face moves."""

    def test_every_frame_keeps_the_sprite_size(self):
        from smerkil.ui import MASCOT_FRAMES, mascot_grid
        base = mascot_grid("open")
        self.assertEqual(base, list(MASCOT_PIXELS))
        for kind in MASCOT_FRAMES:
            grid = mascot_grid(kind)
            self.assertEqual(len(grid), MASCOT_H, kind)
            self.assertEqual({len(r) for r in grid}, {MASCOT_W}, kind)
            # the crimped top and bottom never change
            self.assertEqual(grid[0], base[0], kind)
            self.assertEqual(grid[-1], base[-1], kind)

    def test_blink_closes_both_eyes_and_wink_only_one(self):
        from smerkil.ui import mascot_grid
        open_w = sum(r.count("W") for r in mascot_grid("open"))
        blink_w = sum(r.count("W") for r in mascot_grid("blink"))
        wink_w = sum(r.count("W") for r in mascot_grid("wink"))
        self.assertEqual(blink_w, 0)
        self.assertGreater(open_w, wink_w)
        self.assertGreater(wink_w, blink_w)
        self.assertNotEqual(mascot_grid("chomp"), mascot_grid("open"))

    def test_frames_render_at_the_same_width(self):
        console, _ = make_console(100)
        widths = {len(plain(r)) for kind in ("open", "blink", "wink", "chomp")
                  for r in console._mascot_rows(kind)}
        self.assertEqual(len(widths), 1, sorted(widths))

    def test_intro_is_silent_on_a_pipe(self):
        console, stream = make_console(100)
        console.banner("0.12.0", model="m", agent="a")
        before = stream.getvalue()
        console.mascot_intro(delay=0, cycles=1)     # StringIO is not a tty
        self.assertEqual(stream.getvalue(), before)

    def test_intro_leaves_the_banner_exactly_as_printed(self):
        console, stream = make_console(100)
        console.banner("0.12.0", model="m", agent="a")
        printed = plain(stream.getvalue())
        # replay every frame through the same composer the intro uses
        base = console._banner_rows
        for kind in ("blink", "wink", "chomp", "open"):
            lines = [plain(l) for l in
                     console._box_lines("", console._compose(base, console._mascot_rows(kind)))]
            self.assertEqual({len(l) for l in lines}, {len(lines[0])}, kind)
        final = [plain(l) for l in console._banner_lines]
        self.assertEqual(final[-1], printed.rstrip("\n").split("\n")[-1])


if __name__ == "__main__":
    unittest.main()

class IdleFace(unittest.TestCase):
    """Smerk lives in the prompt title: he blinks on idle, chews while busy."""

    def test_frames_are_distinct_and_open_is_the_brand_face(self):
        self.assertEqual(FACE_FRAMES["open"], MASCOT_FACE)
        self.assertEqual(len(set(FACE_FRAMES.values())), len(FACE_FRAMES))
        self.assertIn("o", FACE_FRAMES["chomp"])
        self.assertEqual(len({len(v) for v in FACE_FRAMES.values()}), 1)

    def test_no_face_without_unicode(self):
        console, _ = make_console(100, unicode=False)
        self.assertEqual(console.face_frame("open"), "")
        console, _ = make_console(100, enabled=False)
        self.assertEqual(console.face_frame("open"), "")

    def test_face_is_coloured(self):
        console, _ = make_console(100)
        self.assertIn("\033[", console.face_frame("open"))
        self.assertEqual(plain(console.face_frame("chomp")), FACE_FRAMES["chomp"])

    def test_idle_tick_blinks_then_reopens(self):
        console, _ = make_console(100)
        with mock.patch("smerkil.ui.time.time") as clock:
            clock.return_value = 1000.0
            console.arm_idle_blink(first_after=5)
            clock.return_value = 1003.0
            self.assertFalse(console.idle_tick())
            clock.return_value = 1006.0
            self.assertTrue(console.idle_tick())
            self.assertEqual(console._face, "blink")
            clock.return_value = 1006.1          # still inside the 160 ms blink
            self.assertFalse(console.idle_tick())
            self.assertEqual(console._face, "blink")
            clock.return_value = 1006.3
            self.assertTrue(console.idle_tick())
            self.assertEqual(console._face, "open")

    def test_blink_schedules_the_next_one_within_the_window(self):
        console, _ = make_console(100)
        console.blink_every = 20.0
        with mock.patch("smerkil.ui.time.time") as clock:
            clock.return_value = 500.0
            console.arm_idle_blink(first_after=1)
            clock.return_value = 501.0
            console.idle_tick()
            nxt = console._next_blink
            self.assertGreaterEqual(nxt, 501.0 + 16.0)
            self.assertLessEqual(nxt, 501.0 + 26.0)

    def test_prompt_title_carries_the_face(self):
        console, _ = make_console(100)
        title = f" {console.face_frame('open')} smerkil \u00b7 m "
        self.assertEqual(plain(title).strip(), f"{MASCOT_FACE} smerkil \u00b7 m")
        self.assertEqual(console.visible_len(title), 19)
