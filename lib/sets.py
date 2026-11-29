"""Set library.  Drawing functions (world units, frame = 1920 tall) + cached sprite
Parts + living elements as reusable sprites (flags at 24 flutter phases, leaves,
smoke puffs).  A *set* is a class with the SetBase interface (see bottom):
new stories add a new set class and register it in SETS."""
import functools
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kit import ink, blob, shape, seed_for, at_scale, Mat, ticks, dots, dash_rows, cracks
from kit.ink import ctx
from kit.palette import *                    # noqa
from kit.anatomy import _circle
from lib.cast import split_shade, g, A, qs, _P
from kit.config import CFG
from kit.sprite import P as PI, S as SI, place, fade

def ext():
    """Artwork extent of every full-cover layer for the current format (world units)."""
    half = CFG.WW / 2 + 430
    return (540 - half, -360, 540 + half, 2300)


def rect(x0, y0, x1, y1):
    return A([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


# ------------------------------------------------------------------ SKY
def sky(seed=1, horizon=1100):
    S = seed_for("sky%d" % seed)
    rng = np.random.RandomState(S)
    x0, y0, x1, y1 = ext()
    o = [blob(rect(x0 - 50, y0 - 50, x1 + 50, y1 + 50), SKY, S, 0, smooth=False)]
    # big soft diagonal band of sky shadow (cobalt-ish, flat)
    o.append(blob(A([(x0 - 50, y0 - 50), (x1 + 50, y0 - 50), (x1 + 50, y0 + 260), (x0 - 50, y0 + 620)]),
                  mix(SKY, COBALT, 0.22), S + 1, 1.5, smooth=False))
    for k in range(6):
        cx, cy = rng.uniform(x0, x1), rng.uniform(y0 + 100, horizon - 250)
        r = rng.uniform(70, 140)
        pts = []
        for j in range(5):
            pts.append(_circle((cx + (j - 2) * r * 0.7, cy + rng.uniform(-r * 0.3, r * 0.2)),
                               r * rng.uniform(0.5, 0.8), 12, 1.2, 0.75))
        cl = np.vstack(pts)
        ang = np.arctan2(cl[:, 1] - cy, cl[:, 0] - cx)
        rad = np.hypot(cl[:, 0] - cx, (cl[:, 1] - cy) * 1.6)
        # outer hull by angular binning
        bins = np.linspace(-np.pi, np.pi, 28)
        hull = []
        for b0, b1 in zip(bins[:-1], bins[1:]):
            m = (ang >= b0) & (ang < b1)
            if m.any():
                i = np.argmax(np.where(m, rad, -1))
                hull.append(cl[i])
        hull = np.array(hull)
        hull[:, 1] = np.minimum(hull[:, 1], cy + r * 0.35)
        o.append(blob(hull, CREAM, S + 10 + k, 1.5))
        o.append(split_shade(hull, mix(CREAM, SKY, 0.55), (cx - r * 3, cy + r * 0.05), (cx + r * 3, cy - r * 0.2)))
        o.append(ink(hull[: len(hull) // 2 + 2], 2.0, S + 20 + k, fine=True, op=0.6))
    return "".join(o)


# ------------------------------------------------------------------ STATION
def station(ground=1060, top=330, scale=1.0):
    """Station building facade with elevated deck, columns and windows."""
    S = seed_for("station")
    x0, _, x1, _ = ext()
    o = []
    with at_scale(scale * ctx["scale"]):
        body = rect(x0 - 40, top, x1 + 40, ground)
        o.append(blob(body, OCHRE, S, 1.0, smooth=False))
        o.append(blob(rect(x0 - 40, top - 40, x1 + 40, top + 26), CREAM, S + 1, 0.8, smooth=False))
        o.append(ink(A([(x0 - 40, top + 26), (x1 + 40, top + 26)]), 4.0, S + 2))
        # window grid
        rng = np.random.RandomState(S)
        for row, y in enumerate(range(top + 70, ground - 300, 110)):
            for col, x in enumerate(range(int(x0), int(x1), 120)):
                w = rect(x + 14, y, x + 104, y + 74)
                o.append(blob(w, mix(SKY, SHADOW, 0.35), S + 100 + row * 40 + col, 0.6, smooth=False))
                o.append(blob(A([(x + 14, y), (x + 60, y), (x + 14, y + 50)]), mix(SKY, CREAM, 0.4),
                              S + 300 + row * 40 + col, 0.4, smooth=False, op=0.8))
                o.append(ink(w[[0, 1, 2]], 2.6, S + 500 + row * 40 + col, taper=(0.1, 0.2)))
                o.append(ink(w[[2, 3, 0]], 1.6, S + 700 + row * 40 + col, fine=True))
        # elevated pedestrian deck
        dy = ground - 260
        o.append(blob(rect(x0 - 40, dy, x1 + 40, dy + 60), CREAM, S + 3, 0.8, smooth=False))
        o.append(blob(rect(x0 - 40, dy + 60, x1 + 40, dy + 84), mix(CREAM, SHADOW, 0.45), S + 4, 0.6,
                      smooth=False))
        o.append(ink(A([(x0 - 40, dy), (x1 + 40, dy)]), 3.6, S + 5))
        o.append(ink(A([(x0 - 40, dy + 84), (x1 + 40, dy + 84)]), 3.4, S + 6))
        for k, x in enumerate(range(int(x0), int(x1), 34)):
            o.append(ink(A([(x, dy - 46), (x + 1, dy)]), 2.0, S + 900 + k, taper=(0.1, 0.1)))
        o.append(ink(A([(x0 - 40, dy - 48), (x1 + 40, dy - 46)]), 3.0, S + 7))
        # columns
        for k, x in enumerate(range(int(x0) + 60, int(x1), 300)):
            c = rect(x, dy + 84, x + 48, ground)
            o.append(shape(c, CREAM, S + 40 + k, w=3.4, smooth=False))
            o.append(blob(rect(x + 30, dy + 84, x + 48, ground), mix(CREAM, SHADOW, 0.45), S + 60 + k,
                          0.4, smooth=False))
        # dark entrance under deck
        o.append(blob(rect(x0 - 40, dy + 84, x1 + 40, ground), mix(SHADOW, OCHRE, 0.25), S + 8, 0.6,
                      smooth=False, extra=' fill-opacity="0.55"'))
        # signboard (abstract, no text)
        o.append(shape(rect(380, top + 34, 720, top + 64), COBALT, S + 9, w=3.0, smooth=False))
        o.append(blob(rect(400, top + 42, 520, top + 56), CREAM, S + 10, 0.3, smooth=False))
        o.append(blob(rect(540, top + 42, 700, top + 56), CREAM, S + 11, 0.3, smooth=False, op=0.6))
        # hard diagonal shadow band over the facade
        o.append(blob(A([(560, top - 40), (x1 + 60, top - 40), (x1 + 60, ground), (980, ground)]),
                      SHADOW, S + 12, 1.0, smooth=False, op=0.62))
        # concrete course lines + cracks
        for k, y in enumerate(range(top + 50, ground - 300, 55)):
            for j in range(6):
                xs = rng.uniform(x0, x1)
                o.append(ink(A([(xs, y), (xs + rng.uniform(30, 80), y + 1)]), 1.5, S + 1200 + k * 10 + j,
                             fine=True, op=0.7))
        for k in range(5):
            o.append(cracks((rng.uniform(x0, x1), rng.uniform(top + 60, dy - 60)), rng.uniform(60, 120),
                            50, S + 1400 + k, 1))
    return "".join(o)


def tree(cx, base_y, r, seed):
    """Lumpy two-tone canopy + trunk."""
    rng = np.random.RandomState(seed)
    o = []
    trunk = A([(cx - r * 0.09, base_y), (cx - r * 0.06, base_y - r * 1.2), (cx + r * 0.06, base_y - r * 1.2),
               (cx + r * 0.11, base_y)])
    o.append(shape(trunk, WOOD_D, seed, w=3.4))
    th = np.linspace(0, 2 * np.pi, 22, endpoint=False)
    rr = r * (1 + 0.14 * np.sin(th * 5 + rng.uniform(0, 6)) + 0.06 * np.sin(th * 9))
    cy = base_y - r * 1.75
    can = np.stack([cx + np.cos(th) * rr, cy + np.sin(th) * rr * 0.85], 1)
    o.append(blob(can, LEAF, seed + 1, 1.5))
    o.append(split_shade(can, LEAF_D, (cx - r * 0.2, cy - r * 2), (cx + r * 0.6, cy + r * 2)))
    o.append(ink(can, 3.4, seed + 2, closed=True, taper=(0.05, 0.05)))
    pts = np.stack([cx + rng.uniform(-r, r, 26) * 0.8, cy + rng.uniform(-r, r, 26) * 0.65], 1)
    o.append(ticks(pts, 9, 120, 1.8, seed + 3, fine=False, color=mix(LEAF_D, INK, 0.3), spread=40,
                   bend=0.6))
    return "".join(o)


def back_layer(ground=1060):
    o = [station(ground)]
    x0, _, x1, _ = ext()
    offs = [-660, -410, 440, 710, -1060, 1130, -1460, 1520, -1900, 1950, -2350, 2400]
    rads = [210, 170, 200, 230, 190, 215, 175, 205, 220, 185, 200, 210]
    for k, (dx, r) in enumerate(zip(offs, rads)):
        if x0 - 200 < 540 + dx < x1 + 200:
            o.append(tree(540 + dx, ground + 20, r, seed_for("tree%d" % k)))
    return "".join(o)


# ------------------------------------------------------------------ ROAD / MID
def road(ground=1060):
    S = seed_for("road")
    rng = np.random.RandomState(S)
    x0, y0, x1, y1 = ext()
    o = []
    # far sidewalk (concrete slabs)
    o.append(blob(rect(x0 - 40, ground, x1 + 40, ground + 70), OCHRE, S, 0.6, smooth=False))
    for k, x in enumerate(range(int(x0), int(x1), 90)):
        o.append(ink(A([(x, ground + 4), (x - 14, ground + 66)]), 1.6, S + 10 + k, fine=True))
    o.append(ink(A([(x0 - 40, ground + 70), (x1 + 40, ground + 70)]), 3.4, S + 1))
    # asphalt
    o.append(blob(rect(x0 - 40, ground + 70, x1 + 40, y1 + 40), ASPHALT, S + 2, 0.8, smooth=False))
    o.append(blob(A([(x0 - 40, ground + 70), (420, ground + 70), (1400, y1 + 40), (x0 - 40, y1 + 40)]),
                  ASPHALT_D, S + 3, 1.0, smooth=False, op=0.55))
    # lane markings (cream dashes, perspective)
    for k in range(7):
        yy = ground + 150 + k * k * 22 + k * 40
        w = 60 + k * 26
        o.append(blob(A([(600 - w * 0.3, yy), (600 + w * 0.3, yy), (620 + w * 0.36, yy + 14 + k * 5),
                         (580 - w * 0.36, yy + 14 + k * 5)]), CREAM, S + 20 + k, 0.4, smooth=False, op=0.9))
    # broken course lines, cracks, aggregate dots
    for k in range(40):
        y = rng.uniform(ground + 90, y1)
        x = rng.uniform(x0, x1)
        L = rng.uniform(20, 60) * (y - ground) / 600
        o.append(ink(A([(x, y), (x + L, y + rng.uniform(-2, 2))]), 1.5, S + 100 + k, fine=True, op=0.6))
    for k in range(9):
        o.append(cracks((rng.uniform(x0, x1), rng.uniform(ground + 200, y1)), rng.uniform(-30, 30),
                        rng.uniform(60, 140), S + 300 + k, 2))
    pts = np.stack([rng.uniform(x0, x1, 120), rng.uniform(ground + 90, y1, 120)], 1)
    o.append(dots(pts, 1.4, S + 400))
    return "".join(o)


def railing(x0, x1, y_top, y_bot, seed, posts=7, depth_shade=True):
    """Street guardrail: cream rails with posts, hard shadow underside."""
    o = []
    for k, x in enumerate(np.linspace(x0, x1, posts)):
        p = rect(x - 7, y_top - 6, x + 7, y_bot)
        o.append(shape(p, CREAM, seed + k, w=3.0, smooth=False))
        o.append(blob(rect(x + 2, y_top, x + 7, y_bot), mix(CREAM, SHADOW, 0.5), seed + 50 + k, 0.2,
                      smooth=False))
    for j, y in enumerate((y_top, y_top + (y_bot - y_top) * 0.45)):
        r = rect(x0 - 10, y - 9, x1 + 10, y + 9)
        o.append(shape(r, CREAM, seed + 100 + j, w=3.2, smooth=False))
        o.append(blob(rect(x0 - 10, y + 2, x1 + 10, y + 9), mix(CREAM, SHADOW, 0.5), seed + 110 + j, 0.2,
                      smooth=False))
    return "".join(o)


def van(x, y, s=1.0):
    """Parked campaign van (generic, no party marks)."""
    S = seed_for("van")
    o = []
    with at_scale(s * ctx["scale"]):
        body = A([(0, 40), (40, -40), (300, -46), (360, 0), (372, 120), (0, 120)]) * s + [x, y]
        o.append(shape(body, CREAM, S, w=3.8, smooth=False))
        o.append(split_shade(body, mix(CREAM, SHADOW, 0.45), (x + 180 * s, y - 200), (x + 320 * s, y + 300),
                             smooth=False))
        o.append(blob(A([(4, 62), (368, 58), (370, 80), (4, 84)]) * s + [x, y], CRIMSON, S + 1, 0.4,
                      smooth=False))
        o.append(blob(A([(4, 84), (370, 80), (371, 88), (4, 92)]) * s + [x, y], GOLD, S + 2, 0.3,
                      smooth=False))
        for k, wx in enumerate((50, 150, 250)):
            w = A([(wx, -26), (wx + 80, -28), (wx + 80, 22), (wx, 22)]) * s + [x, y]
            o.append(shape(w, mix(SKY, SHADOW, 0.4), S + 3 + k, w=2.8, smooth=False))
        for k, wx in enumerate((70, 300)):
            o.append(shape(_circle((x + wx * s, y + 122 * s), 30 * s, 16), mix(INK, SHADOW, 0.25),
                           S + 10 + k, w=3.0))
            o.append(blob(_circle((x + wx * s, y + 122 * s), 12 * s, 10), mix(CREAM, SHADOW, 0.4),
                          S + 12 + k, 0.2))
        # roof platform rail + loudspeakers
        o.append(ink(A([(60, -46), (290, -50)]) * s + [x, y - 30 * s], 3.0, S + 20))
        for k, wx in enumerate((80, 270)):
            o.append(shape(A([(wx - 14, -80), (wx + 20, -92), (wx + 20, -64), (wx - 14, -70)]) * s + [x, y],
                           CREAM, S + 21 + k, w=2.6, smooth=False))
    return "".join(o)


# ------------------------------------------------------------------ PODIUM / PROPS
def podium(cx, top_y, w=360, h=190, seed=0, top_face=40):
    """Wooden/metal campaign podium box with a crimson banner skirt."""
    S = seed_for("podium%d" % seed)
    o = []
    top = A([(cx - w / 2, top_y), (cx + w / 2, top_y), (cx + w / 2 - 18, top_y - top_face),
             (cx - w / 2 + 18, top_y - top_face)])
    o.append(shape(top, WOOD, S, w=3.4, smooth=False))
    o.append(dash_rows(top, 8, 22, 10, 0, 1.4, S + 1, WOOD_D, 0.8, False))
    front = rect(cx - w / 2, top_y, cx + w / 2, top_y + h)
    o.append(shape(front, mix(CREAM, SHADOW, 0.25), S + 2, w=3.8, smooth=False))
    skirt = rect(cx - w / 2 + 12, top_y + 22, cx + w / 2 - 12, top_y + h - 18)
    o.append(shape(skirt, CRIMSON, S + 3, w=3.0, smooth=False))
    o.append(blob(rect(cx - w / 2 + 12, top_y + h * 0.55, cx + w / 2 - 12, top_y + h * 0.65), GOLD, S + 4,
                  0.3, smooth=False))
    o.append(shape(_circle((cx, top_y + h * 0.38), h * 0.16, 16), CREAM, S + 5, w=2.6))
    o.append(blob(A([(cx + w * 0.1, top_y), (cx + w / 2, top_y), (cx + w / 2, top_y + h),
                     (cx + w * 0.32, top_y + h)]), SHADOW, S + 6, 0.5, smooth=False, op=0.5))
    for k in range(4):     # metal corner brackets with rivets
        bx = cx - w / 2 + 6 if k % 2 == 0 else cx + w / 2 - 22
        by = top_y + 6 if k < 2 else top_y + h - 22
        o.append(shape(rect(bx, by, bx + 16, by + 16), mix(CREAM, SHADOW, 0.5), S + 10 + k, w=2.0,
                       smooth=False))
    return "".join(o)


# ------------------------------------------------------------------ LIVING ELEMENTS
def nobori(px, py, h, w, t, seed, scale=1.0, wind=1.0, color=CRIMSON):
    """Vertical campaign banner on a pole, fluttering (rebuilt each frame,
    same seed so only the cloth moves)."""
    S = seed_for("nobori%d" % seed)
    rng = np.random.RandomState(S)
    ph = rng.uniform(0, 6)
    o = []
    with at_scale(scale * ctx["scale"]):
        o.append(shape(rect(px - 5, py - 20, px + 5, py + h + 260), mix(CREAM, SHADOW, 0.35), S, w=2.6,
                       smooth=False))
        ys = np.linspace(0, h, 9)

        def wave(y, x_rel):
            amp = wind * (6 + 14 * x_rel) * (0.6 + 0.4 * y / h)
            return amp * np.sin(2 * np.pi * (y / h * 1.2 + x_rel * 0.6) - t * 7.5 + ph)

        left = [(px + 6 + wave(y, 0) * 0.15, py + y) for y in ys]
        right = [(px + 6 + w + wave(y, 1), py + y + wave(y, 1) * 0.25) for y in ys[::-1]]
        cloth = A(left + right)
        o.append(blob(cloth, color, S + 1, 0.5))
        o.append(split_shade(cloth, mix(color, SHADOW, 0.45), (px + w * 0.55, py - 100),
                             (px + w * 0.8, py + h + 100)))
        stripe = A([(px + 6 + w * 0.12 + wave(y, 0.12), py + y) for y in ys[1:-1]] +
                   [(px + 6 + w * 0.26 + wave(y, 0.26), py + y) for y in ys[1:-1][::-1]])
        o.append(blob(stripe, CREAM, S + 2, 0.2))
        dc = (px + 6 + w * 0.62 + wave(h * 0.3, 0.62), py + h * 0.3)
        o.append(blob(_circle(dc, w * 0.2, 14, 1.0, 1.1), GOLD, S + 3, 0.3))
        o.append(ink(cloth[:len(ys)], 2.6, S + 4))
        o.append(ink(cloth[len(ys) - 1:], 3.0, S + 5))
        for k in range(3):
            y = h * (0.3 + 0.25 * k)
            o.append(ink(A([(px + 6 + w * 0.4 + wave(y, .4), py + y - 18), (px + 6 + w * 0.48 + wave(y + 20, .48),
                                                                              py + y + 18)]),
                         1.5, S + 10 + k, fine=True))
    return "".join(o)


# =====================================================================================
#  Cached sprite parts (rasterised once into assets/sprites, reused everywhere)
# =====================================================================================
def _vs():
    return qs(CFG.VIEW)


def static_part(name, fn, *args, cat="set"):
    """Wrap a world-unit drawing function as a cached Part for the current format."""
    v = _vs()

    def build():
        with at_scale(v):
            return fn(*args)
    return _P(cat, "%s|%s|%s|%s" % (name, CFG.name, args, v), build, v)


def spread():
    """Horizontal layout factor: 1.0 in 9:16, ~2 in 16:9 (more set visible)."""
    return 1.0 if CFG.W < CFG.H else 2.0


def X(dx):
    return 540 + dx * spread()


FLAG_PHASES = 24
FLAG_PERIOD = 2 * np.pi / 7.5


def flag_part(h, w, seed, phase_i, color=CRIMSON, wind=1.0):
    v = _vs()

    def build():
        with at_scale(v):
            return nobori(0, 0, h, w, phase_i / FLAG_PHASES * FLAG_PERIOD, seed, 1.0, wind, color)
    return _P("flag", "%d|%d|%d|%d|%s|%s|%s" % (h, w, seed, phase_i, color, wind, v), build, v)


def flag(px, py, h, w, t, seed, color=CRIMSON):
    """Fluttering campaign banner on a pole: one of 24 cached flutter phases."""
    i = int(round((t % FLAG_PERIOD) / FLAG_PERIOD * FLAG_PHASES)) % FLAG_PHASES
    return PI(flag_part(int(h), int(w), seed, i, color), Mat.T(px, py))


def leaf_part(kind, size):
    v = _vs()

    def build():
        with at_scale(v):
            L = size
            leaf = A([(-L, 0), (-L * 0.2, -L * 0.45), (L, 0), (-L * 0.2, L * 0.45)])
            return (shape(leaf, LEAF if kind else GOLD, seed_for("leaf%d%d" % (kind, size)), w=2.2) +
                    ink(A([(-L, 0), (L * 0.8, 0)]), 1.3, seed_for("vein%d" % size), fine=True))
    return _P("leaf", "%d|%d|%s" % (kind, size, v), build, v)


def leaves(t, n, box, seed, scale=1.0, size=16):
    """Leaves drifting down and sideways (cached leaf sprites, animated matrices)."""
    rng = np.random.RandomState(seed)
    x0, y0, x1, y1 = box
    out = []
    for k in range(n):
        sx, sy = rng.uniform(x0, x1), rng.uniform(y0, y1)
        vx, vy = rng.uniform(-90, -30), rng.uniform(40, 110)
        ph = rng.uniform(0, 6)
        L = int(size * rng.uniform(0.7, 1.3))
        x = x0 + (sx - x0 + vx * t + 40 * np.sin(t * 2.1 + ph)) % (x1 - x0)
        y = y0 + (sy - y0 + vy * t) % (y1 - y0)
        M = Mat.T(x, y) @ Mat.R(t * 160 + ph * 57) @ Mat.S(1, 0.6 + 0.4 * np.sin(t * 5 + ph))
        out += PI(leaf_part(k % 3 != 0, L), M)
    return out


def puff_part(k, seed):
    v = _vs()

    def build():
        rng = np.random.RandomState(seed + k)
        th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        rr = 100 * (1 + 0.12 * np.sin(th * 4 + k * 1.7) + 0.05 * rng.uniform(-1, 1, 16))
        p = np.stack([np.cos(th) * rr, np.sin(th) * rr * 0.9], 1)
        with at_scale(v):
            return (blob(p, CREAM, seed + k, 1.0, op=0.92) +
                    split_shade(p, mix(CREAM, SHADOW, 0.32), (-200, 140), (200, -60), op=0.85) +
                    ink(p[9:16], 2.0, seed + 50 + k, fine=True, op=0.8))
    return _P("puff", "%d|%d|%s" % (k, seed, v), build, v)


def smoke(t, cx, cy, seed, scale=1.0, size=1.0, rise=60.0, spread_=1.0, op=1.0):
    """White smoke cloud that erupts and rises (t = seconds since the puff)."""
    if t < 0:
        return []
    rng = np.random.RandomState(seed)
    grow = 1 - np.exp(-t * 6.0)
    a = float(np.clip(1.3 - t * 0.28, 0, 1) * op)
    out = []
    for k in range(11):
        ang = rng.uniform(0, 2 * np.pi)
        dist = rng.uniform(0.2, 1.0) * 120 * size * spread_ * grow
        r = rng.uniform(45, 85) * size * (0.35 + 0.75 * grow + 0.12 * t)
        sgn = rng.uniform(-1, 1)
        px = cx + np.cos(ang) * dist + 25 * t * sgn
        py = cy + np.sin(ang) * dist * 0.7 - rise * t * rng.uniform(0.6, 1.3)
        M = Mat.T(px, py) @ Mat.R(k * 33 + t * 12 * sgn) @ Mat.S(r / 100.0)
        out += PI(puff_part(k % 6, seed % 7), M, a)
    return out


def podium_part(w=400, h=200, top_face=40, seed=0):
    return static_part("podium", podium, 0, 0, w, h, seed, top_face, cat="prop")


def railing_part(x0, x1, yt, yb, seed, posts):
    return static_part("railing", railing, x0, x1, yt, yb, seed, posts)


def glint_part():
    v = _vs()

    def build():
        with at_scale(v):
            return (blob(_circle((0, 0), 12, 10), "#ffffff", 5, 0.2, op=0.8) +
                    ink(A([(-24, 8), (24, -8)]), 2.2, 6, color="#ffffff", op=0.8))
    return _P("prop", "glint|%s" % v, build, v)


# ------------------------------------------------------------------ live (per-frame SVG, rare)
def shockwave(t, cx, cy, seed, scale=1.0, rmax=900):
    if t < 0 or t > 0.5:
        return ""
    r = rmax * (1 - np.exp(-t * 7))
    f = 1 - t / 0.5
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    ring = np.stack([cx + np.cos(th) * r, cy + np.sin(th) * r * 0.85], 1)
    with at_scale(scale * CFG.VIEW):
        return (ink(ring, 6 * f + 1, seed, color=CREAM, op=0.8 * f, closed=True) +
                ink(ring * 0.97 + A([cx, cy]) * 0.03, 2.0, seed + 1, fine=True, op=0.6 * f, closed=True))


def flash_wedge(t, seed, color=CREAM):
    """Diagonal flash across the whole frame for a few frames (screen coords)."""
    if t < 0 or t > 0.16:
        return ""
    W, H = CFG.W, CFG.H
    f = 1 - t / 0.16
    w = (260 + 900 * t) * W / 1080
    p = A([(W + 120, -100), (W + 120 + w, -100), (-120 + w * 0.3, H + 180), (-120 - w, H + 180)])
    return blob(p, color, seed, 2.0, op=0.75 * f, smooth=False)


def banner_across(t, seed, x_start=1500):
    """Campaign banner blown across the frame by the wind (world coords)."""
    if t < 0:
        return ""
    S = seed_for("banner%d" % seed)
    x = x_start - 1050 * t * spread()
    y = 700 + 260 * t + 40 * np.sin(t * 3)
    n = 12
    ss = np.linspace(0, 1, n)
    Lb, Wb = 760, 120
    top_, bot_ = [], []
    for s_ in ss:
        wv = 60 * np.sin(2 * np.pi * (s_ * 1.4 - t * 1.8)) * (0.3 + s_)
        px = x + s_ * Lb * np.cos(0.35) - wv * 0.2
        py = y + s_ * Lb * np.sin(0.35) + wv
        top_.append((px, py))
        bot_.append((px - Wb * np.sin(0.35) * 0.4, py + Wb * (0.8 + 0.2 * np.sin(s_ * 6 + t * 4))))
    cloth = A(top_ + bot_[::-1])
    with at_scale(CFG.VIEW):
        o = [blob(cloth, CRIMSON, S, 0.6)]
        o.append(split_shade(cloth, mix(CRIMSON, SHADOW, 0.45), (x - 200, y + 400), (x + 900, y - 50)))
        stripe = A([(p[0] * 0.75 + q[0] * 0.25, p[1] * 0.75 + q[1] * 0.25) for p, q in zip(top_, bot_)] +
                   [(p[0] * 0.6 + q[0] * 0.4, p[1] * 0.6 + q[1] * 0.4) for p, q in zip(top_, bot_)][::-1])
        o.append(blob(stripe, GOLD, S + 1, 0.3))
        o.append(ink(A(top_), 3.6, S + 2))
        o.append(ink(A(bot_), 3.2, S + 3))
        o.append(ink(A([top_[0], bot_[0]]), 3.0, S + 4))
        o.append(ink(A([top_[-1], bot_[-1]]), 3.0, S + 5))
    return "".join(o)


def ground_top():
    """Top-down asphalt + paving + hard diagonal shadows (no props)."""
    S = seed_for("ground4")
    rng = np.random.RandomState(S)
    x0, y0, x1, y1 = ext()
    o = [blob(rect(x0 - 40, y0 - 40, x1 + 40, y1 + 40), ASPHALT, S, 0, smooth=False)]
    side = A([(x0 - 40, y0 - 40), (900, y0 - 40), (420, 420), (x0 - 40, 760)])
    o.append(blob(side, OCHRE, S + 1, 0.8, smooth=False))
    for k in range(int((x1 - x0) / 110) + 6):
        o.append(ink(A([(x0 + k * 110 - 200, y0), (x0 + k * 110 - 520, 900)]), 1.8, S + 10 + k, fine=True))
    for k in range(10):
        y = y0 + k * 100
        o.append(ink(A([(x0 - 40, y + 120), (900 - k * 80, y - 40)]), 1.6, S + 30 + k, fine=True, op=0.8))
    o.append(ink(A([(900, y0 - 40), (420, 420), (x0 - 40, 760)]), 4.0, S + 2))
    o.append(blob(A([(910, y0 - 40), (960, y0 - 40), (450, 450), (x0 - 40, 820), (x0 - 40, 770), (425, 425)]),
                  CREAM, S + 3, 0.5, smooth=False))
    for k in range(-3, 8):
        p = A([(1150 - k * 260, 1500 + k * 40), (1020 - k * 260, 1535 + k * 40),
               (1030 - k * 260, 1565 + k * 40), (1160 - k * 260, 1530 + k * 40)])
        o.append(blob(p, CREAM, S + 40 + k, 0.5, smooth=False, op=0.85))
    area = (x1 - x0) * (y1 - y0) / (1840 * 2660)
    pts = np.stack([rng.uniform(x0, x1, int(260 * area)), rng.uniform(y0, y1, int(260 * area))], 1)
    o.append(dots(pts, 1.5, S + 50))
    for k in range(int(60 * area)):
        x, y = rng.uniform(x0, x1), rng.uniform(300, y1)
        o.append(ink(A([(x, y), (x + rng.uniform(15, 45), y + rng.uniform(-3, 3))]), 1.5, S + 100 + k,
                     fine=True, op=0.6))
    for k in range(int(12 * area)):
        o.append(cracks((rng.uniform(x0, x1), rng.uniform(400, y1)), rng.uniform(0, 360),
                        rng.uniform(70, 160), S + 300 + k, 2))
    o.append(blob(A([(x1 + 40, 300), (x1 + 40, y1 + 40), (200, y1 + 40)]), SHADOW, S + 4, 1.0,
                  smooth=False, op=0.55))
    for k in range(-4, 10):
        xx = 120 + k * 150
        o.append(blob(A([(xx, 820), (xx + 30, 820), (xx - 260, 1900), (xx - 290, 1900)]), SHADOW,
                      S + 60 + k, 0.5, smooth=False, op=0.35))
    o.append(blob(A([(x0 - 40, 900), (x1 + 40, 760), (x1 + 40, 790), (x0 - 40, 930)]), SHADOW,
                  S + 70, 0.5, smooth=False, op=0.35))
    for k in range(int(9 * area) + 2):
        x, y = rng.uniform(x0, x1), rng.uniform(500, 1900)
        Lf = rng.uniform(12, 20)
        leaf = A([(-Lf, 0), (-Lf * 0.2, -Lf * 0.45), (Lf, 0), (-Lf * 0.2, Lf * 0.45)])
        o.append(g(shape(leaf, LEAF if k % 2 else GOLD, S + 400 + k, w=2.2),
                   Mat.T(x, y) @ Mat.R(rng.uniform(0, 360))))
    return "".join(o)


# =====================================================================================
#  Sets.  Interface used by lib/shots.py templates:
#    ext()                         world extent of full-cover layers
#    wide_bg(cam, t)               sky + back + mid environment (medium-wide)
#    wide_stage(cam)               set pieces drawn just behind the lead (depth 1)
#    wide_fore(cam, t)             foreground (crowd backs, leaves)
#    closeup_bg(cam, t)            environment behind a close-up (template blurs it)
#    lowangle_bg(cam, t)           environment for a low-angle reaction
#    topdown(cam, t)               ground plane for a high-angle drift
# =====================================================================================
class StationSquare:
    """Nara Yamato-Saidaiji station square, July 2022 (daylight)."""
    name = "station_square"
    ground = 1060

    def ext(self):
        return ext()

    def _parts(self):
        return dict(sky=static_part("sky", sky, 1, 1100), sky_low=static_part("sky", sky, 3, 1600),
                    back=static_part("back", back_layer, self.ground), road=static_part("road", road, self.ground),
                    van=static_part("van", van, X(-580), 940, 0.95))

    def _flags(self, t, y=790, h=230, seed0=0):
        out = []
        n = int(CFG.WW / 260) + 2
        for k in range(n):
            dx = (k - (n - 1) / 2) * 260 + 130
            out += flag(540 + dx, y, h - 10 * (k % 3), 74, t + 0.4 * k, seed0 + k)
        return out

    def wide_bg(self, cam, t):
        E = ext()
        p = self._parts()
        out = PI(p["sky"], cam.layer(0.15, E)) + PI(p["back"], cam.layer(0.4, E))
        Mm = cam.layer(0.7, E)
        mid = PI(p["road"]) + PI(p["van"])
        n = int(CFG.WW / 250) + 1
        from lib.cast import extra_part
        for k in range(n):
            x = 540 + (k - (n - 1) / 2) * 250 + 20
            if abs(x - X(-580) - 180) < 230:
                continue
            bob = 4 * np.sin(t * 2.3 + k * 1.7)
            mid += PI(extra_part(100 + k % 6, 0.36 * CFG.VIEW, "front", 0, round(0.3 * np.sin(t + k), 1)),
                      Mat.T(x + 6 * np.sin(t * 0.7 + k), 1080 + bob) @ Mat.S(0.36))
        mid += self._flags(t)
        mid += PI(railing_part(E[0] + 120, E[2] - 120, 1150, 1210, seed_for("farrail"), int((E[2] - E[0]) / 100)))
        return out + place(mid, Mm)

    def wide_stage(self, cam, x0=220, x1=980):
        return place(PI(railing_part(x0, x1, 1290, 1420, seed_for("rail1"), 6)), cam.layer(1.0, ext()))

    def wide_fore(self, cam, t):
        from lib.cast import extra_part
        out = []
        n = int(CFG.WW / 290) + 1
        for k in range(n):
            x = 540 + (k - (n - 1) / 2) * 290
            bob = 7 * np.sin(t * 2.0 + k * 1.3)
            sway = 10 * np.sin(t * 0.9 + k)
            out += PI(extra_part(200 + k % 6, 0.95 * CFG.VIEW, "back"),
                      Mat.T(x + sway, 1840 + bob + (k % 2) * 40) @ Mat.S(0.95))
        out += leaves(t + 3, int(7 * spread()), (ext()[0], -100, ext()[2], 2100), seed_for("leaves1"))
        return place(out, cam.layer(1.4, ext()))

    def closeup_bg(self, cam, t):
        E = ext()
        p = self._parts()
        M = cam.layer(0.25, E) @ Mat.T(540, 700) @ Mat.S(1.5) @ Mat.T(-540, -700)
        out = PI(p["sky"], cam.layer(0.1, E)) + place(PI(p["back"]), M)
        for k, dx in enumerate((-280, 280, -820, 820)):
            out += place(flag(X(dx), 790, 230, 74, t + 0.4 * k, 10 + k), M)
        return out

    def lowangle_bg(self, cam, t, smoke_t=None):
        E = ext()
        p = self._parts()
        M = cam.layer(0.35, E) @ Mat.T(540, 1060) @ Mat.S(1.15) @ Mat.T(-540, -1060) @ Mat.T(0, 600)
        out = PI(p["sky_low"], cam.layer(0.1, E)) + place(PI(p["back"]), M)
        if smoke_t is not None:
            out += place(smoke(smoke_t, X(280), 520, seed_for("smoke3"), 1.0, 1.8, 140, op=0.9), cam.layer(0.3, E))
        return out

    def topdown(self, cam, t):
        return PI(static_part("ground", ground_top), cam.layer(1.0, ext()))


SETS = {"station_square": StationSquare()}


def register_set(obj):
    SETS[obj.name] = obj
    return obj
