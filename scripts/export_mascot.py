"""Export the terminal mascot grid to SVG + PNG for the website.

One grid, two outputs: <rect> per pixel for SVG (crisp at any size) and a
nearest-neighbour PNG so we never depend on a browser to rasterise.

    python3 scripts/export_mascot.py OUTDIR [--scale 12] [--face open]
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from smerkil.ui import MASCOT_COLORS, MASCOT_H, MASCOT_W, mascot_grid  # noqa: E402


def bbox(grid):
    xs = [x for y in range(len(grid)) for x in range(len(grid[y])) if grid[y][x] != "."]
    ys = [y for y in range(len(grid)) for x in range(len(grid[y])) if grid[y][x] != "."]
    return min(xs), min(ys), max(xs), max(ys)


def svg(grid, shadow=True):
    x0, y0, x1, y1 = bbox(grid)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" shape-rendering="crispEdges" role="img" '
        'aria-label="Smerk, the smerkil chip bag">',
        "<title>Smerk</title>",
    ]
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            ch = grid[y][x]
            colour = MASCOT_COLORS.get(ch)
            if not colour:
                continue
            out.append(
                f'<rect x="{x - x0}" y="{y - y0}" width="1" height="1" fill="{colour}"/>'
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def png(grid, path, scale=12):
    from PIL import Image

    x0, y0, x1, y1 = bbox(grid)
    w, h = x1 - x0 + 1, y1 - y0 + 1
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = im.load()
    for y in range(y0, y1 + 1):
        for x in range(x0, x1 + 1):
            colour = MASCOT_COLORS.get(grid[y][x])
            if not colour:
                continue
            px[x - x0, y - y0] = (
                int(colour[1:3], 16), int(colour[3:5], 16), int(colour[5:7], 16), 255
            )
    big = im.resize((w * scale, h * scale), Image.NEAREST)
    big.save(path)
    return big.size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("outdir")
    ap.add_argument("--scale", type=int, default=12)
    ap.add_argument("--face", default="open")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    grid = mascot_grid(args.face)
    assert len(grid) == MASCOT_H and all(len(r) == MASCOT_W for r in grid)

    svg_path = os.path.join(args.outdir, "smerk.svg")
    with open(svg_path, "w", encoding="utf-8") as fh:
        fh.write(svg(grid))
    png_path = os.path.join(args.outdir, "smerk.png")
    size = png(grid, png_path, args.scale)

    for row in grid:
        print(row)
    print("grid %dx%d" % (MASCOT_W, MASCOT_H))
    print("svg  %s (%d bytes)" % (svg_path, os.path.getsize(svg_path)))
    print("png  %s (%dx%d)" % (png_path, size[0], size[1]))


if __name__ == "__main__":
    main()
