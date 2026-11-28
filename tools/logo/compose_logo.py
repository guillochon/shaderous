"""Compose the Shaderous logo: the wordmark drawn over a frame of its own simulation.

The background is a picture of the shaderous-logo preset's box at the grid's own resolution
(one pixel per finest cell, the whole box: the MCP screenshot tool with native, or the
runner's --native). It is cropped to a band around the wordmark, its colors inverted (unless
--no-invert), and the letters are drawn
over it as vectors, filled with the spectral color ramp running from left to right.

The letters are the obstacle's own outline (make_logo.py, its bowls slit open as the preset
has them), placed as the preset places it: its bounding box FIT of the box wide, centered.
They are grown by GROW pixels on every side, so the obstacle's staircase of cells does not
show at their edges.

Usage:
    python tools/logo/compose_logo.py FRAME.png [-o tools/logo/shaderous-logo-full]
        writes FRAME's crop with the letters as OUT.svg (the picture embedded) and OUT.png
"""

import argparse
import base64
import io
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from shapely import affinity
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_logo as m  # noqa: E402

FIT = 0.85  # the preset's fit: the wordmark's width as a fraction of the box
CUTS = "adeo"  # the preset's slits
MARGIN = 0.042  # the crop's margin around the wordmark, as a fraction of the box
# Pixels the letters are grown by on every side: half a pixel hides the obstacle's staircase of
# cells at their edges, and one more gives them a little weight over the gas.
GROW = 1.5

# The spectral ramp (src/render/transfer.ts COLORMAPS.spectral), left to right.
SPECTRAL = [
    (94, 79, 162), (66, 115, 179), (63, 151, 183), (96, 187, 168), (137, 208, 164), (179, 224, 162),
    (216, 239, 155), (240, 249, 167), (255, 254, 190), (254, 235, 157), (254, 210, 127), (253, 179, 101),
    (248, 140, 81), (239, 102, 69), (220, 72, 76), (190, 37, 74), (158, 1, 66),
]


def letters_in_box(cuts=CUTS):
    """The wordmark in fractions of the box (y up), placed as the preset places it."""
    g = unary_union([m.blockify(s, lvl) for s, lvl in m.layout(cuts=cuts)])
    x0, y0, x1, y1 = g.bounds
    k = FIT / (x1 - x0)
    g = affinity.translate(g, -(x0 + x1) / 2, -(y0 + y1) / 2)
    g = affinity.scale(g, k, k, origin=(0, 0))
    return affinity.translate(g, 0.5, 0.5)


def ramp(t):
    """The spectral ramp at t in [0, 1]."""
    a = np.asarray(SPECTRAL, float)
    x = np.clip(t, 0, 1) * (len(a) - 1)
    i = np.minimum(np.floor(x).astype(int), len(a) - 2)
    f = (x - i)[..., None]
    return a[i] * (1 - f) + a[i + 1] * f


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("frame", help="the whole box at one pixel per finest cell (PNG)")
    ap.add_argument("-o", "--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "shaderous-logo-full"),
                    help="output path without extension (.svg and .png are written)")
    ap.add_argument("--margin", type=float, default=MARGIN, help="crop margin, fraction of the box")
    ap.add_argument("--grow", type=float, default=GROW, help="pixels the letters are grown by on every side")
    ap.add_argument("--invert", action=argparse.BooleanOptionalAction, default=True,
                    help="invert the gas picture's colors (default: on; strong gradients come out dark)")
    args = ap.parse_args()

    frame = Image.open(args.frame).convert("RGB")
    N = frame.width
    if frame.height != N:
        sys.exit("the frame must be the whole (square) box")

    letters = letters_in_box()
    bx0, by0, bx1, by1 = letters.bounds
    # Crop in pixels (y down), snapped to whole pixels.
    cx0 = int(round((bx0 - args.margin) * N))
    cx1 = int(round((bx1 + args.margin) * N))
    cy0 = int(round((1 - by1 - args.margin) * N))
    cy1 = int(round((1 - by0 + args.margin) * N))
    crop = frame.crop((cx0, cy0, cx1, cy1))
    if args.invert:
        crop = ImageOps.invert(crop)
    W, H = crop.size

    # The letters in crop pixels, grown over the obstacle's cells.
    px = affinity.scale(letters, N, -N, origin=(0, 0))
    px = affinity.translate(px, -cx0, N - cy0)
    px = px.buffer(args.grow, join_style="mitre")
    lx0, _, lx1, _ = px.bounds

    # PNG: the gradient through a mask of the letters, drawn at 4x and brought down.
    S = 4
    mask = Image.new("L", (W * S, H * S), 0)
    d = ImageDraw.Draw(mask)
    for p in getattr(px, "geoms", [px]):
        d.polygon([(x * S, y * S) for x, y in p.exterior.coords], fill=255)
        for h in p.interiors:
            d.polygon([(x * S, y * S) for x, y in h.coords], fill=0)
    mask = mask.resize((W, H), Image.LANCZOS)
    t = (np.arange(W) + 0.5 - lx0) / (lx1 - lx0)
    grad = np.broadcast_to(ramp(t)[None, :, :], (H, W, 3)).astype(np.uint8)
    out = Image.composite(Image.fromarray(np.ascontiguousarray(grad)), crop, mask)
    out.save(args.out + ".png")

    # SVG: the crop embedded, the letters as one path over it.
    buf = io.BytesIO()
    crop.save(buf, "PNG", optimize=True)
    href = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    d = ""
    for p in getattr(px, "geoms", [px]):
        p = orient(p)
        for ring in [p.exterior, *p.interiors]:
            pts = list(ring.coords)[:-1]
            d += "M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in pts) + "Z"
    stops = "".join(
        f'<stop offset="{i / (len(SPECTRAL) - 1):.4f}" stop-color="rgb{c}"/>' for i, c in enumerate(SPECTRAL))
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
           f'<title>Shaderous</title>\n'
           f'<defs><linearGradient id="spectral" gradientUnits="userSpaceOnUse" x1="{lx0:.2f}" y1="0" '
           f'x2="{lx1:.2f}" y2="0">{stops}</linearGradient></defs>\n'
           f'<image width="{W}" height="{H}" href="{href}"/>\n'
           f'<path fill="url(#spectral)" fill-rule="evenodd" d="{d}"/>\n'
           f'</svg>\n')
    with open(args.out + ".svg", "w", newline="\n") as f:
        f.write(svg)
    print(f"wrote {args.out}.png and {args.out}.svg ({W}x{H})")


if __name__ == "__main__":
    main()
