"""Generate the Shaderous wordmark as an SVG.

Each letter is drawn as a smooth geometric glyph (strokes one unit wide on a
unit grid), then sampled onto a grid of square cells.  The cell size depends on
the letter's "refinement level", like a block-structured adaptive mesh: the
outer letters are the coarsest and each letter further in is refined by a
factor of two, so the middle "e" is the smoothest.

    S  h  a  d  e  r  o  u  s
    0  1  2  3  4  3  2  1  0     (cell size = 2**-level units)

The leading S spans the whole frame: its top stroke runs right over the word
as a roof.  The trailing s drops from the x-height to the S's bottom, and its
bottom stroke runs left under the word as a floor, stopping where the h starts.

The letter shapes come in several styles (see STYLES).

Usage:
    python tools/logo/make_logo.py [--style squircle] [-o out.svg] [--color #111]
    python tools/logo/make_logo.py --all      # one SVG per style
"""

import argparse
import math
import os

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

W = 1.0  # stroke width (one level-0 cell)
H = W / 2
XH = 5  # x-height
ASC = 7  # ascender height
GAP = 1  # clearance between the roof/floor bars and the letters
TRACK = 1  # space between letters


# ---------------------------------------------------------------- styles
# Every curve in the glyphs is a quarter "corner" (or part of one); a style
# says how corners are drawn and how big the bowls and arches are.
#   corner: "arc" (circle/ellipse), "chamfer" (a 45-degree cut),
#           "squircle" (a superellipse, squarer than a circle)
#   bowl:   vertical corner radius of the o/a/d/e/S bowls (centreline units),
#           or "full" to make them full ovals
#   arch:   (rx, ry) of the h shoulder, u cup and r arm
#   r_arm:  (rx, ry, end angle, glyph width[, tip y]) of the r's arm; the
#           arm's corner sits against the right edge; with a tip y the arm
#           runs on straight down to it; a squircle needs a lower end
#           angle than a circle to turn over as far
#   slant:  italic angle in degrees
STYLES = {
    "geometric": dict(corner="arc", bowl=1.5, arch=(1, 1), r_arm=(1, 1, 30, 3), slant=0),
    "oval": dict(corner="arc", bowl="full", arch=(1.5, 2), r_arm=(1, 1.5, 30, 3), slant=0),
    "chamfer": dict(corner="chamfer", bowl=1.5, arch=(1.5, 1.5), r_arm=(1, 1.5, 30, 3), slant=0),
    "squircle": dict(corner="squircle", bowl="full", arch=(1.5, 2), r_arm=(1, 1, 0, 4, 2.5), slant=0),
    "italic": dict(corner="arc", bowl=1.5, arch=(1, 1), r_arm=(1, 1, 30, 3), slant=12),
}
STYLE = STYLES["squircle"]
CHAMFER = 0.6  # fraction of a corner's sides the chamfer cuts away


def set_style(name):
    global STYLE
    STYLE = STYLES[name]


def bowl_ry(half_height):
    """Vertical corner radius for a bowl whose centreline is 2*half_height tall."""
    b = STYLE["bowl"]
    return half_height if b == "full" else min(b, half_height)


# ---------------------------------------------------------------- strokes
class Path:
    """A stroke centreline made of straight segments and corners."""

    def __init__(self, x, y):
        self.pts = [(x, y)]

    def to(self, x, y):
        # Repeated (or nearly repeated, which can point backwards) points give
        # the mitred buffer spikes, so drop them.
        px, py = self.pts[-1]
        if abs(x - px) > 1e-6 or abs(y - py) > 1e-6:
            self.pts.append((x, y))
        return self

    def corner(self, cx, cy, rx, ry, a0, a1, n=48):
        """Curve about (cx, cy) from angle a0 to a1 (degrees, either way), drawn
        in the current style, one quarter-turn at a time."""
        step = 90 if a1 > a0 else -90
        cuts = [a0] + [a for a in range(int(a0 // 90) * 90, int(a1), step)
                       if (a - a0) * step > 0 and (a1 - a) * step > 0] + [a1]
        kind = STYLE["corner"]
        for b0, b1 in zip(cuts, cuts[1:]):
            if kind == "chamfer":
                # Cut the corner of the box the quarter-turn sits in, CHAMFER of
                # the way along each side (a full cut would make diamonds).
                u0 = np.array([math.cos(math.radians(b0)), math.sin(math.radians(b0))])
                u1 = np.array([math.cos(math.radians(b1)), math.sin(math.radians(b1))])
                r = np.array([rx, ry])
                p0, p1 = r * u0, r * u1
                q = p0 + p1  # the box corner
                for p in (p0, q + (p0 - q) * CHAMFER, q + (p1 - q) * CHAMFER, p1):
                    self.to(cx + p[0], cy + p[1])
                continue
            for t in np.radians(np.linspace(b0, b1, n)):
                c, s = math.cos(t), math.sin(t)
                if kind == "squircle":  # |x|^4 + |y|^4 = 1
                    c, s = math.copysign(abs(c) ** 0.5, c), math.copysign(abs(s) ** 0.5, s)
                self.to(cx + rx * c, cy + ry * s)
        return self

    def shape(self, closed=False):
        if closed:
            return Polygon(self.pts).buffer(H, join_style="mitre").difference(
                Polygon(self.pts).buffer(-H, join_style="mitre"))
        return LineString(self.pts).buffer(H, cap_style="flat", join_style="mitre")


def ring(x0, y0, x1, y1):
    """A bowl filling the box, stroke W: a rounded box in the current style."""
    l, r, b, t = x0 + H, x1 - H, y0 + H, y1 - H
    rx = (r - l) / 2
    ry = bowl_ry((t - b) / 2)
    cx = (l + r) / 2
    p = (Path(cx, b).corner(cx, b + ry, rx, ry, -90, 0).to(r, t - ry)
         .corner(cx, t - ry, rx, ry, 0, 180).to(l, b + ry)
         .corner(cx, b + ry, rx, ry, 180, 270))
    return p.shape(closed=True)


# ---------------------------------------------------------------- glyphs
# Each returns (shape, width) with the glyph's left edge at x = 0, baseline y = 0.

FLOOR = -(W + GAP)  # bottom of the floor bar, below the baseline
ROOF = ASC + GAP + W  # top of the roof bar, above the ascenders


def ess(width, y0, y1):
    """An S from y0 to y1 whose bowls are rounded boxes like the "o"."""
    top, bot = y1 - H, y0 + H
    mid = (top + bot) / 2
    R = 1.5  # horizontal corner radius
    ry = bowl_ry((top - mid) / 2)
    xl, xr = H + R, width - H - R  # corner centres
    p = (Path(width, top).to(xl, top)
         .corner(xl, top - ry, R, ry, 90, 180).to(H, mid + ry)
         .corner(xl, mid + ry, R, ry, 180, 270).to(xr, mid)
         .corner(xr, mid - ry, R, ry, 90, 0).to(width - H, bot + ry)
         .corner(xr, bot + ry, R, ry, 0, -90).to(0, bot))
    return p.shape(), width


def glyph_S():
    # Spans the whole frame: its top stroke is the roof's start.
    return ess(5, FLOOR, ROOF)


def glyph_s():
    # Drops to the floor; its top lines up with the x-height.
    return ess(4, FLOOR, XH)


def glyph_h():
    rx, ry = STYLE["arch"]
    stem = box(0, 0, W, ASC)
    x = 3.5 - rx
    arch = Path(0.5, 4.5).to(x, 4.5).corner(x, 4.5 - ry, rx, ry, 90, 0).to(3.5, 0)
    return stem.union(arch.shape()), 4


def glyph_u():
    rx, ry = STYLE["arch"]
    stem = box(3, 0, 4, XH)
    x = 0.5 + rx
    cup = Path(0.5, XH).to(0.5, 0.5 + ry).corner(x, 0.5 + ry, rx, ry, 180, 270).to(3.5, 0.5)
    return stem.union(cup.shape()), 4


def glyph_o():
    return ring(0, 0, 4, XH), 4


def glyph_a():
    return ring(0, 0, 4, XH).union(box(3, 0, 4, XH)), 4


def glyph_d():
    return ring(0, 0, 4, XH).union(box(3, 0, 4, ASC)), 4


def glyph_e():
    # Open the lower right of the bowl, then run the bottom stroke straight
    # out to a flat end rather than leaving a stub of the curve.
    bowl = ring(0, 0, 4, XH).difference(box(2, -1, 5, 2))
    return unary_union([bowl, box(0, 2, 4, 3), box(2, 0, 3.5, W)]), 4


def glyph_r():
    # The arm reaches the glyph's right edge, so the gap to the next letter is
    # the same as everywhere else (an arm overhanging its width crowds the o).
    rx, ry, end, width, *tip = STYLE["r_arm"]
    cx = width - H - rx  # corner centre
    stem = box(0, 0, W, XH)
    arm = Path(0.5, 4.5).to(cx, 4.5).corner(cx, 4.5 - ry, rx, ry, 90, end)
    if tip:
        arm.to(cx + rx, tip[0])
    return stem.union(arm.shape()), width


GLYPHS = {"S": glyph_S, "s": glyph_s, "h": glyph_h, "u": glyph_u, "o": glyph_o,
          "a": glyph_a, "d": glyph_d, "e": glyph_e, "r": glyph_r}


# ---------------------------------------------------------------- layout
# Slits that open a letter's hole: a vertical cut through the stroke below the
# hole, as (where across, y from, y to). "center" centres it on the letter;
# "right" puts it against the hole's right side (the inner face of the right
# stroke, x = width - W). The e's hole is its eye, so its slit cuts the
# crossbar into the opening below.
SLITS = {
    "o": ("center", -0.5, 1.5),
    "a": ("right", -0.5, 2),
    "d": ("right", -0.5, 2),
    "e": ("right", 1.5, 3.5),
}


def slit(ch, width, level):
    """The slit for letter ch: two cells wide at its refinement level, so it
    falls on the letter's cell grid."""
    where, y0, y1 = SLITS[ch]
    cells2 = 2 * 2.0 ** -level
    x1 = width / 2 + cells2 / 2 if where == "center" else width - W
    return box(x1 - cells2, y0, x1, y1)


def layout(word="Shaderous", cuts=""):
    """Place the glyphs; returns [(shape, level)] in word units.

    Each letter in `cuts` (of those in SLITS) gets a slit opening its hole."""
    n = len(word)
    levels = [min(i, n - 1 - i) for i in range(n)]
    pieces, x, xs = [], 0, []
    for ch, level in zip(word, levels):
        shape, w = GLYPHS[ch]()
        if ch in cuts and ch in SLITS:
            shape = shape.difference(slit(ch, w, level))
        xs.append((x, w))
        pieces.append(shapely.affinity.translate(shape, x, 0))
        x += w + TRACK

    s0, w0 = xs[0]
    s1, w1 = xs[-1]
    roof = box(s0 + w0 / 2, ROOF - W, s1 + w1, ROOF)
    # The roof overlaps the S's top stroke, squaring off its top-right corner.
    # The floor runs from the s's bottom stroke to the start of the second
    # letter, leaving a gap before the S's bottom stroke.
    floor = box(xs[1][0], FLOOR, s1 + w1 / 2, FLOOR + W)
    pieces[0] = pieces[0].union(roof)
    pieces[-1] = pieces[-1].union(floor)
    if STYLE["slant"]:
        pieces = [shapely.affinity.skew(g, xs=STYLE["slant"], origin=(0, 0))
                  for g in pieces]
    return list(zip(pieces, levels))


# ---------------------------------------------------------------- sampling
def blockify(shape, level, samples=4, threshold=0.5):
    """Fill the cells of size 2**-level whose area is mostly inside shape.

    The grid is anchored at the integer lattice, so every level nests inside
    the level-0 cells, as in a refined mesh."""
    c = 2.0 ** -level
    x0, y0, x1, y1 = shape.bounds
    x0, y0 = math.floor(x0), math.floor(y0)
    nx, ny = math.ceil((x1 - x0) / c), math.ceil((y1 - y0) / c)
    off = (np.arange(samples) + 0.5) / samples
    sx = x0 + (np.arange(nx)[:, None] + off[None, :]).ravel() * c
    sy = y0 + (np.arange(ny)[:, None] + off[None, :]).ravel() * c
    X, Y = np.meshgrid(sx, sy)
    inside = shapely.contains_xy(shape, X, Y)
    cover = inside.reshape(ny, samples, nx, samples).mean(axis=(1, 3))
    filled = cover >= threshold

    boxes = []
    for j in range(ny):
        row = np.concatenate([[False], filled[j], [False]])
        edges = np.flatnonzero(row[1:] != row[:-1])
        for a, b in zip(edges[::2], edges[1::2]):
            boxes.append(box(x0 + a * c, y0 + j * c, x0 + b * c, y0 + (j + 1) * c))
    return unary_union(boxes).simplify(0)


# ---------------------------------------------------------------- svg
def ring_d(coords, scale, ymax, ox, oy):
    pts = list(coords)[:-1]
    out = []
    for i, (x, y) in enumerate(pts):
        X, Y = (x - ox) * scale, (ymax - y + oy) * scale
        out.append(f"{'M' if i == 0 else 'L'}{X:g} {Y:g}")
    return "".join(out) + "Z"


def to_svg(geoms, scale, pad, color, single=False):
    """single: every outline in one <path>, unioned, holes wound against their
    outlines. Shaderous reads the first path of an SVG as a 2D body, deciding
    inside by winding number."""
    allg = unary_union(geoms)
    x0, y0, x1, y1 = allg.bounds
    w, h = (x1 - x0 + 2 * pad) * scale, (y1 - y0 + 2 * pad) * scale
    ox, oy = x0 - pad, pad
    if single:
        geoms = [shapely.MultiPolygon([orient(p) for p in getattr(allg, "geoms", [allg])])]
    parts = []
    for g in geoms:
        polys = g.geoms if hasattr(g, "geoms") else [g]
        d = ""
        for p in polys:
            d += ring_d(p.exterior.coords, scale, y1, ox, oy)
            for hole in p.interiors:
                d += ring_d(hole.coords, scale, y1, ox, oy)
        parts.append(f'  <path d="{d}"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" '
            f'width="{w:g}" height="{h:g}">\n'
            f'<title>Shaderous</title>\n'
            f'<g fill="{color}" fill-rule="evenodd">\n'
            + "\n".join(parts) + "\n</g>\n</svg>\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("-o", "--out", default=None,
                    help="output file (default tools/logo/shaderous-logo[-STYLE].svg)")
    ap.add_argument("--style", choices=STYLES, default="squircle")
    ap.add_argument("--all", action="store_true",
                    help="write one shaderous-logo-STYLE.svg per style")
    ap.add_argument("--color", default="#111111")
    ap.add_argument("--scale", type=float, default=16,
                    help="pixels per level-0 cell (16 makes level-4 cells 1 px)")
    ap.add_argument("--pad", type=float, default=1, help="margin, in level-0 cells")
    ap.add_argument("--cuts", default="",
                    help="letters to slit open, e.g. aeo (exposes their holes)")
    ap.add_argument("--single", action="store_true",
                    help="one <path> with holes wound against their outlines: the form "
                         "a Shaderous 2D obstacle reads")
    ap.add_argument("--ts", metavar="FILE",
                    help="also write the single path's outline as a TypeScript module "
                         "(src/geometry/logo_outline.ts: the built-in body "
                         "builtin:shaderous-logo.svg)")
    ap.add_argument("--smooth", action="store_true",
                    help="draw the unsampled glyphs (for checking the shapes)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    for style in (STYLES if args.all else [args.style]):
        set_style(style)
        out = args.out
        if out is None or args.all:
            suffix = "" if not args.all and style == "squircle" else f"-{style}"
            out = os.path.join(here, f"shaderous-logo{suffix}.svg")
        geoms = [shape if args.smooth else blockify(shape, lvl)
                 for shape, lvl in layout(cuts=args.cuts)]
        svg = to_svg(geoms, args.scale, args.pad, args.color, args.single)
        with open(out, "w", newline="\n") as f:
            f.write(svg)
        print(f"wrote {out}")
        if args.ts:
            d = to_svg(geoms, args.scale, 0, args.color, single=True).split('d="')[1].split('"')[0]
            cmd = "python tools/logo/make_logo.py --style {} --cuts {} --single --pad 0 --ts {}".format(
                style, args.cuts or '""', args.ts.replace("\\", "/"))
            with open(args.ts, "w", newline="\n") as f:
                f.write(
                    "// The Shaderous wordmark as an SVG path: the outline of the built-in body\n"
                    "// builtin:shaderous-logo.svg (geometry/builtin.ts), which the shaderous-logo\n"
                    "// preset puts in the box. Generated; do not edit. Made by\n"
                    f"//   {cmd}\n"
                    f"export const SHADEROUS_LOGO_PATH =\n  '{d}';\n")
            print(f"wrote {args.ts}")


if __name__ == "__main__":
    main()
