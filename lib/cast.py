"""Caricature cast library (heads, bodies, rigs).  Register new characters with
register_character(); every piece is a cached sprite Part (kit.sprite).

Original cast for the Nara 2022 short.

Every character = a head spec + a body spec, drawn as jointed cut-out parts.
Parts are drawn in their own local units with a fixed seed per part, cached,
and placed with SVG group matrices (pose x camera)."""
import functools
import sys
import os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kit import (ink, blob, shape, seed_for, at_scale, catmull_rom, ctx, poly_path, Mat,
                 ticks, dots, dash_rows, hand, mouth, eyes_with_lid, jaw_drop_warp, brow)
from kit.palette import *                    # noqa
from kit.anatomy import uid, _circle
from kit.marks import scatter
from kit.sprite import Part, P as PI, place
from kit.config import CFG

def A(x):
    return np.array(x, float)


# ------------------------------------------------------------------ helpers
def g(svg, M):
    return '<g transform="%s">%s</g>' % (M.svg(), svg)


def split_shade(outline, color, a, b, op=1.0, smooth=True):
    """Flat shadow tone on the right of the directed line a->b, clipped to outline
    (two flat tones split by a hard diagonal edge)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])           # right-hand side in y-down coords
    L = 4000
    quad = np.array([a - d * L, b + d * L, b + d * L - n * L, a - d * L - n * L])
    cid = uid("s")
    c = catmull_rom(outline, closed=True) if smooth else np.asarray(outline)
    return ('<clipPath id="%s"><path d="%s"/></clipPath><g clip-path="url(#%s)">%s</g>'
            % (cid, poly_path(c), cid, blob(quad, color, seed_for(cid), 0.6, op=op, smooth=False,
                                            extra=' data-nb="1"')))


def mirror(pts):
    p = np.array(pts, float)
    p[:, 0] *= -1
    return p


def ik2(shoulder, target, L1, L2, bend=1.0):
    """Two-bone IK.  Returns (upper_angle, fore_angle) as screen-rotation degrees
    of a limb that points +y at 0 deg."""
    s = np.asarray(shoulder, float)
    t = np.asarray(target, float)
    v = t - s
    d = np.clip(np.linalg.norm(v), abs(L1 - L2) + 1e-3, L1 + L2 - 1e-3)
    base = np.degrees(np.arctan2(v[1], v[0]))
    a1 = np.degrees(np.arccos((L1 ** 2 + d ** 2 - L2 ** 2) / (2 * L1 * d)))
    a2 = np.degrees(np.arccos((L1 ** 2 + L2 ** 2 - d ** 2) / (2 * L1 * L2)))
    up_dir = base - bend * a1              # direction of upper arm (atan2 deg)
    fore_dir = up_dir + bend * (180 - a2)
    return up_dir - 90, fore_dir - 90      # convert: 0 deg = pointing +y


def rkey(d):
    """Expression dict -> hashable key, quantised to 0.1 so sprites are reused."""
    return tuple(sorted((k, tuple(float(round(x, 1)) for x in v) if isinstance(v, (tuple, list, np.ndarray))
                         else (float(round(v, 1)) if isinstance(v, (float, int)) and not isinstance(v, bool) else v))
                        for k, v in d.items()))


def qs(scale):
    """Quantise a draw scale (3 significant digits)."""
    return float("%.3g" % scale)


def _P(cat, key, fn, scale):
    return Part("%s|%s" % (cat, key), fn, scale, cat=cat)


def register_character(name, head_spec, body_spec, expr=None):
    """Add a character (head spec dict like _abe_spec(), body dict like BODIES['abe'])."""
    head_spec = dict(head_spec)
    head_spec["name"] = name
    SPECS[name] = head_spec
    BODIES[name] = body_spec
    if expr:
        EXPR.update(expr)


# ================================================================== HEAD SPECS
def _abe_spec():
    outline = A([(0, -152), (50, -148), (90, -128), (113, -92), (121, -45), (121, -2), (125, 36),
                 (121, 72), (106, 101), (80, 121), (42, 133), (0, 137), (-42, 133), (-80, 121),
                 (-106, 101), (-121, 72), (-125, 36), (-121, -2), (-121, -45), (-113, -92),
                 (-90, -128), (-50, -148)])
    hair = A([(-127, -36), (-134, -100), (-116, -150), (-66, -184), (-4, -192), (56, -182), (102, -156),
              (125, -108), (126, -52), (115, -46), (110, -88), (88, -116), (58, -124), (30, -110),
              (-10, -96), (-52, -86), (-84, -84), (-104, -92), (-108, -70), (-116, -34)])
    return dict(
        name="abe", detail=2, outline=outline, mouth_y=64.0, chin_y=137.0,
        ears=[A([(-117, -24), (-134, -34), (-145, -8), (-142, 24), (-128, 46), (-115, 40)]),
              mirror([(-117, -24), (-134, -34), (-145, -8), (-142, 24), (-128, 46), (-115, 40)])],
        eyes=[(-40, -6), (40, -6)], eye_w=40, lash_w=5.2,
        brow=A([(-15, -34), (-38, -50), (-68, -40)]), brow_w=11,
        nose=dict(kind="broad", c=(0, 30), s=1.0), mouth=(0, 64, 52),
        hair=[(hair, HAIR, -168)], part=A([(58, -124), (62, -152), (58, -182)]),
        sheen=A([(48, -150), (0, -150), (-60, -134), (-104, -112), (-100, -100), (-58, -118),
                 (0, -132), (46, -138)]),
        temples=True, shade_line=((30, -230), (98, 230)),
        folds=dict(naso=True, jowl=True, chin=True, forehead=3, bags=2),
        pores=26, lights=[A([(-66, -92), (-36, -100), (-30, -86), (-60, -80)]),
                          A([(-86, 12), (-72, 8), (-70, 20), (-84, 24)])],
        neck_w=62,
    )


def _guard_spec():
    outline = A([(0, -128), (62, -126), (100, -108), (112, -60), (114, 0), (118, 50), (112, 92),
                 (88, 122), (40, 136), (0, 139), (-40, 136), (-88, 122), (-112, 92), (-118, 50),
                 (-114, 0), (-112, -60), (-100, -108), (-62, -126)])
    hair = A([(-113, -58), (-108, -118), (-70, -142), (0, -146), (70, -142), (108, -118), (113, -58),
              (104, -62), (96, -98), (40, -106), (-40, -106), (-96, -98), (-104, -62)])
    return dict(
        name="guard", detail=1, outline=outline, mouth_y=70.0, chin_y=139.0,
        ears=[A([(-110, -14), (-130, -22), (-138, 4), (-132, 34), (-116, 40)]),
              mirror([(-110, -14), (-130, -22), (-138, 4), (-132, 34), (-116, 40)])],
        eyes=[(-38, -4), (38, -4)], eye_w=34, lash_w=4.6,
        brow=A([(-14, -26), (-40, -32), (-66, -26)]), brow_w=13,
        nose=dict(kind="long", c=(0, 32), s=1.05), mouth=(0, 70, 54),
        hair=[(hair, HAIR, 0)], flat_top=True, shade_line=((-20, -230), (60, 230)),
        folds=dict(naso=True, jowl=False, chin=True, forehead=1, bags=1),
        pores=12, lights=[A([(-80, -80), (-40, -92), (-30, -70), (-70, -62)])],
        earpiece=True, neck_w=88, stubble=True,
    )


def _elder_spec():
    outline = A([(0, -160), (44, -154), (74, -128), (88, -80), (90, -20), (88, 40), (80, 96),
                 (62, 136), (30, 160), (0, 166), (-30, 160), (-62, 136), (-80, 96), (-88, 40),
                 (-90, -20), (-88, -80), (-74, -128), (-44, -154)])
    hair = A([(-92, -40), (-96, -100), (-80, -134), (-70, -120), (-78, -82), (-84, -42)])
    hair2 = mirror(hair)
    return dict(
        name="elder", detail=1, outline=outline, mouth_y=92.0, chin_y=166.0,
        ears=[A([(-86, -18), (-106, -30), (-114, 2), (-108, 40), (-90, 48)]),
              mirror([(-86, -18), (-106, -30), (-114, 2), (-108, 40), (-90, 48)])],
        eyes=[(-32, -2), (32, -2)], eye_w=30, lash_w=4.2,
        brow=A([(-12, -26), (-32, -36), (-54, -28)]), brow_w=7, brow_col=HAIR_GREY,
        nose=dict(kind="long", c=(0, 44), s=1.15), mouth=(0, 92, 40),
        hair=[(hair, HAIR_GREY, -100), (hair2, HAIR_GREY, -80)], bald=True,
        shade_line=((20, -230), (80, 230)),
        folds=dict(naso=True, jowl=True, chin=True, forehead=4, bags=3),
        pores=18, lights=[A([(-50, -120), (-10, -134), (0, -112), (-40, -100)])],
        glasses=True, neck_w=44,
    )


def _short_spec():
    outline = A([(0, -118), (58, -112), (96, -84), (112, -36), (116, 16), (110, 62), (90, 98),
                 (52, 118), (0, 124), (-52, 118), (-90, 98), (-110, 62), (-116, 16), (-112, -36),
                 (-96, -84), (-58, -112)])
    hair = A([(-114, -6), (-118, -70), (-90, -118), (-30, -138), (36, -136), (94, -114), (118, -66),
              (114, -6), (102, -8), (98, -46), (60, -56), (10, -52), (-50, -56), (-98, -46),
              (-102, -8)])
    return dict(
        name="short", detail=1, outline=outline, mouth_y=60.0, chin_y=124.0,
        ears=[A([(-110, 0), (-128, -6), (-132, 20), (-124, 42), (-110, 40)]),
              mirror([(-110, 0), (-128, -6), (-132, 20), (-124, 42), (-110, 40)])],
        eyes=[(-36, 6), (36, 6)], eye_w=30, lash_w=4.4,
        brow=A([(-14, -18), (-34, -26), (-56, -20)]), brow_w=9,
        nose=dict(kind="button", c=(0, 34), s=1.0), mouth=(0, 62, 44),
        hair=[(hair, HAIR, -90)], shade_line=((10, -230), (70, 230)),
        folds=dict(naso=False, jowl=False, chin=False, forehead=0, bags=1),
        pores=10, lights=[A([(-80, 10), (-56, 4), (-54, 26), (-78, 32)])],
        cheeks=True, neck_w=60,
    )


SPECS = {"abe": _abe_spec(), "guard": _guard_spec(), "elder": _elder_spec(),
         "short": _short_spec()}

EXPR = {
    "neutral": dict(),
    "blink": dict(eo=0.0),
    "speak": dict(mo=0.35),
    "passion": dict(eo=0.55, bk=1.0, mo=0.72, wide=0.45, frown=0.15, hood=0.75),
    "shock": dict(shock=1.0, bu=1.0, mo=1.0, wide=-0.25),
    "solemn": dict(eo=0.32, look=(0.0, 0.8), bw=0.7, frown=0.55, hood=0.85),
    "alarm": dict(eo=1.0, bu=0.7, bw=0.6, mo=0.6, wide=0.3, look=(-0.6, -0.2)),
    "grimace": dict(eo=0.45, bk=0.9, mo=0.45, wide=0.9, frown=0.4),
}


def expr(name, **kw):
    d = dict(eo=0.85, look=(0.0, 0.0), shock=0.0, bu=0.0, bk=0.0, bw=0.0, mo=0.0, wide=0.0,
             smile=0.0, frown=0.0, hood=0.5)
    d.update(EXPR.get(name, {}))
    d.update(kw)
    return d


# ================================================================== HEAD DRAW
def _nose(kind, c, s, seed, detail):
    cx, cy = c
    out = []
    if kind == "broad":      # Abe: broad bulb, flared wings
        out.append(blob(A([(-17, 8), (17, 8), (12, 16), (-12, 16)]) * s + [cx, cy], SKIN_D, seed, 0.3))
        out.append(ink(A([(8, -46), (12, -22), (16, -2), (22, 6)]) * s + [cx, cy], 3.2, seed + 1,
                       taper=(0.5, 0.2)))
        out.append(ink(A([(-26, -2), (-30, 6), (-24, 12), (-12, 10)]) * s + [cx, cy], 3.6, seed + 2))
        out.append(ink(A([(26, -2), (30, 6), (24, 12), (12, 10)]) * s + [cx, cy], 3.8, seed + 3))
        out.append(ink(A([(-12, 10), (-5, 15), (5, 15), (12, 10)]) * s + [cx, cy], 3.0, seed + 4))
        out.append(blob(A([(-12, 6), (-6, 8), (-9, 11)]) * s + [cx, cy], INK, seed + 5, 0.1))
        out.append(blob(A([(12, 6), (6, 8), (9, 11)]) * s + [cx, cy], INK, seed + 6, 0.1))
        out.append(blob(_circle((cx - 5 * s, cy - 4 * s), 5 * s, 10), SKIN_L, seed + 7, 0.3))
        out.append(ink(A([(-10, -40), (-12, -30)]) * s + [cx, cy], 1.6, seed + 8, fine=True))
    elif kind == "long":
        out.append(blob(A([(-12, 8), (14, 8), (8, 15), (-8, 15)]) * s + [cx, cy], SKIN_D, seed, 0.3))
        out.append(ink(A([(4, -50), (10, -26), (16, -4), (14, 8)]) * s + [cx, cy], 3.2, seed + 1,
                       taper=(0.5, 0.2)))
        out.append(ink(A([(-18, 0), (-20, 8), (-12, 12), (0, 14), (12, 12), (20, 6)]) * s + [cx, cy],
                       3.4, seed + 2))
        out.append(blob(A([(-9, 6), (-4, 9), (-8, 11)]) * s + [cx, cy], INK, seed + 3, 0.1))
        out.append(blob(A([(9, 6), (4, 9), (8, 11)]) * s + [cx, cy], INK, seed + 4, 0.1))
        out.append(blob(_circle((cx - 3 * s, cy - 8 * s), 4 * s, 10), SKIN_L, seed + 5, 0.3))
    else:                    # button
        out.append(blob(_circle((cx + 2, cy + 6), 13 * s, 14, 1.2, 0.6), SKIN_D, seed, 0.3))
        out.append(ink(A([(-14, -2), (-18, 6), (-8, 12), (8, 12), (18, 6), (14, -4)]) * s + [cx, cy],
                       3.4, seed + 1))
        out.append(blob(_circle((cx - 4, cy - 2), 5 * s, 10), SKIN_L, seed + 2, 0.3))
    return "".join(out)


def _head_cached(name, ekey, scale, earside):
    spec = SPECS[name]
    E = dict(ekey)
    with at_scale(scale):
        return _head(spec, E, earside)


def head_svg(name, E, scale, earside=-1):
    return _head_cached(name, rkey(E), round(scale, 2), earside)


def _head(spec, E, earside):
    S = seed_for(spec["name"] + "_head")
    det = spec["detail"]
    out = []
    my, cy = spec["mouth_y"], spec["chin_y"]
    mx, _, mw = spec["mouth"]
    # mouth first (to know the jaw drop)
    m_svg, gap = mouth(mx, my, mw, E["mo"], E["wide"], E["smile"], S + 400, E["frown"])
    drop = gap * 0.78

    def W(p):
        return jaw_drop_warp(p, my - 4, cy, drop)

    outline = W(spec["outline"])
    # ears (behind)
    for i, ear in enumerate(spec["ears"]):
        out.append(shape(ear, SKIN_D if ear[:, 0].mean() > 0 else SKIN, S + 10 + i, w=3.4))
        e = ear
        cx_, cy_ = e.mean(0)
        sgn = np.sign(cx_)
        out.append(ink(A([(cx_ + sgn * 4, cy_ - 14), (cx_ + sgn * 10, cy_), (cx_ + sgn * 3, cy_ + 16)]),
                       2.2, S + 20 + i, fine=True))
        out.append(ticks(A([(cx_ - sgn * 2, cy_ + 4)]), 6, 80, 1.6, S + 25 + i))
    # skull fill + flat shadow + highlights
    out.append(blob(outline, SKIN, S + 1, 0.7))
    out.append(split_shade(outline, SKIN_D, *spec["shade_line"]))
    for i, l in enumerate(spec.get("lights", [])):
        out.append(blob(l, SKIN_L, S + 30 + i, 0.5))
    if spec.get("cheeks"):
        for sx in (-1, 1):
            out.append(blob(_circle((sx * 70, 50), 20, 14, 1.1, 0.8), mix(SKIN, CRIMSON, 0.25),
                            S + 35 + sx, 0.4, op=0.55))
    # under-chin shade line on jaw
    out.append(ink(outline[list(range(len(outline) // 4, 3 * len(outline) // 4 + 1))], 4.2, S + 2,
                   taper=(0.08, 0.08)))
    top_half = np.vstack([outline[3 * len(outline) // 4:], outline[:len(outline) // 4 + 1]])
    out.append(ink(top_half, 3.6, S + 3, taper=(0.1, 0.1)))
    # stubble dots for the guard
    if spec.get("stubble"):
        zone = W(A([(-90, 70), (-60, 120), (0, 136), (60, 120), (90, 70), (50, 100), (0, 110),
                    (-50, 100)]))
        out.append(dots(scatter(zone, 34, S + 40), 1.1, S + 41))
    # pores / skin ticks
    if spec["pores"]:
        cheeks = A([(-104, 0), (-60, 10), (-56, 50), (-100, 60)])
        pts = np.vstack([scatter(cheeks, spec["pores"] // 2, S + 50),
                         scatter(mirror(cheeks), spec["pores"] // 2, S + 51)])
        out.append(dots(pts, 1.25, S + 52))
        out.append(ticks(scatter(A([(-60, -90), (60, -90), (50, -60), (-50, -60)]), 5, S + 53),
                         4, 0, 1.3, S + 54))
    f = spec["folds"]
    ex = spec["eyes"]
    ew = spec["eye_w"]
    # forehead wrinkles that follow the skull curvature
    for k in range(f.get("forehead", 0)):
        y = -58 - k * 13 - E["bu"] * 6 + E["bk"] * 4
        wv = 30 + 10 * k
        for side in (-1, 1):
            pts = A([(side * 6, y + 2), (side * wv * 0.55, y - 3), (side * wv, y + 4 + k)])
            out.append(ink(pts, 1.8, S + 60 + k * 3 + side, fine=True, taper=(0.4, 0.4)))
    if E["bk"] > 0.3:    # frown ticks between brows
        out.append(ticks(A([(-6, -28), (6, -28)]), 10, 95, 1.7, S + 70, spread=5))
    # nose
    out.append(_nose(spec["nose"]["kind"], spec["nose"]["c"], spec["nose"]["s"], S + 80, det))
    # nose-to-jowl folds
    nx, ny = spec["nose"]["c"]
    if f.get("naso"):
        for side in (-1, 1):
            pts = W(A([(side * 30, ny + 2), (side * (mw * 0.62 + 8), my - 6), (side * (mw * 0.72 + 6),
                                                                              my + 18),
                       (side * (mw * 0.7 + 2), my + 34)]))
            out.append(ink(pts, 3.0 if side < 0 else 3.4, S + 90 + side, taper=(0.2, 0.7)))
    else:
        for side in (-1, 1):
            out.append(ink(W(A([(side * 24, ny + 4), (side * (mw * 0.6 + 6), my - 2)])), 2.0,
                           S + 92 + side, fine=True))
    if f.get("jowl"):
        for side in (-1, 1):
            pts = W(A([(side * 74, my + 26), (side * 66, my + 48), (side * 52, my + 62)]))
            out.append(ink(pts, 2.4, S + 95 + side, fine=False, taper=(0.4, 0.6)))
    if f.get("chin"):
        out.append(ink(W(A([(-18, cy - 26), (0, cy - 21), (18, cy - 26)])), 2.2, S + 98, fine=True))
    # eyes (small, hooded, crowded in the middle)
    for i, (x, y) in enumerate(ex):
        out.append(eyes_with_lid(x, y, ew, E["eo"], E["look"], E["shock"], 1 if x > 0 else -1,
                                 S + 120 + i * 40, lid=SKIN_D if x > 0 else SKIN, hood=E["hood"],
                                 bags=f.get("bags", 1), lash_w=spec["lash_w"]))
    # brows
    bp = spec["brow"]
    for i, sgn in enumerate((-1, 1)):
        b = bp.copy()
        b[:, 0] *= -sgn if sgn > 0 else 1
        b[:, 0] = np.abs(bp[:, 0]) * sgn
        lift = A([E["bu"] * 16 + E["bw"] * 12 - E["bk"] * 9, E["bu"] * 24 + E["bw"] * 4,
                  E["bu"] * 14 - E["bw"] * 4 + E["bk"] * 3])
        if E["shock"] > 0.5:
            lift = lift + A([12, 22, 12])
        b[:, 1] -= lift
        b[0, 0] -= sgn * E["bk"] * 4
        out.append(brow(b, spec["brow_w"], S + 160 + i, spec.get("brow_col", HAIR)))
    # glasses (with glint)
    if spec.get("glasses"):
        for i, (x, y) in enumerate(ex):
            rim = _circle((x, y - 2), ew * 0.78, 20, 1.12, 0.86)
            out.append(blob(rim, CREAM, S + 170 + i, 0.2, op=0.16))
            out.append(ink(rim, 2.8, S + 172 + i, closed=True, taper=(0.05, 0.05)))
            gl = A([(x - ew * 0.5, y - ew * 0.25), (x - ew * 0.25, y - ew * 0.55),
                    (x - ew * 0.15, y - ew * 0.45), (x - ew * 0.42, y - ew * 0.15)])
            out.append(blob(gl, "#ffffff", S + 174 + i, 0.1, op=0.85))
        out.append(ink(A([(ex[0][0] + ew * 0.85, ex[0][1] - 6), (0, ex[0][1] - 10),
                          (ex[1][0] - ew * 0.85, ex[1][1] - 6)]), 2.4, S + 176))
        for sx in (-1, 1):
            out.append(ink(A([(sx * (abs(ex[0][0]) + ew * 0.85), ex[0][1] - 6),
                              (sx * 84, ex[0][1] - 14)]), 2.2, S + 177 + sx))
    out.append(m_svg)
    # hair on top
    for i, (hp, hc, ang) in enumerate(spec["hair"]):
        out.append(shape(hp, hc, S + 200 + i, w=3.6, jitter=0.9))
        out.append(dash_rows(hp, 9, 13, 6, ang, 1.5, S + 210 + i, HAIR_HI if hc == HAIR else
                             mix(HAIR_GREY, SHADOW, 0.4), 0.75, False, curve=0.12))
    if "sheen" in spec:
        out.append(blob(spec["sheen"], HAIR_HI, S + 225, 0.6, op=0.55))
    if "part" in spec:
        out.append(ink(spec["part"], 3.0, S + 220, color=CREAM, op=0.55, taper=(0.3, 0.5)))
        # swept fringe strokes flowing from the part across to the far temple
        for k in range(6):
            y0 = -128 + k * 7
            out.append(ink(A([(54 - k * 4, y0 - 10), (0 - k * 6, y0 + 2 + k * 2),
                              (-70 - k * 5, y0 + 14 + k * 3), (-98 - k * 2, y0 + 30 + k * 2)]),
                           2.2, S + 230 + k, color=HAIR_HI, op=0.9, taper=(0.15, 0.6)))
    if spec.get("temples"):
        for sx in (-1, 1):
            out.append(dash_rows(A([(sx * 128, -90), (sx * 118, -90), (sx * 114, -38), (sx * 126, -38)]),
                                 5, 7, 4, 100, 1.4, S + 240 + sx, HAIR_GREY, 0.9, False))
    if spec.get("flat_top"):
        out.append(dash_rows(spec["hair"][0][0], 6, 5, 3, 90, 1.4, S + 250, HAIR_HI, 0.8, False))
    if spec.get("earpiece"):
        ear = spec["ears"][0 if earside < 0 else 1]
        ec = ear.mean(0)
        out.append(shape(_circle(ec + [0, 2], 7, 10), CREAM, S + 260, w=2.2))
        t = np.linspace(0, 1, 60)
        x = ec[0] + 8 * np.sin(t * 2 * np.pi * 7) * (0.6 + 0.4 * t) + t * 10 * -np.sign(ec[0])
        y = ec[1] + 8 + t * 150
        out.append(ink(np.stack([x, y], 1), 1.9, S + 261, color=mix(CREAM, SHADOW, 0.35),
                       taper=(0.05, 0.1), wobble=0.1))
    return "".join(out)


# ================================================================== BODY SPECS
BODIES = {
    "abe": dict(shoulder=150, waist=128, hem=360, suit=COBALT, suit_d=COBALT_D, shirt=CREAM,
                tie=CRIMSON, pin=True, neck_w=62, ua=(150, 60, 50), fa=(138, 50, 42), hand_s=1.25,
                legs=True, leg=400),
    "guard": dict(shoulder=215, waist=170, hem=380, suit=COBALT_D, suit_d=mix(COBALT_D, INK, 0.4),
                  shirt=CREAM, tie=mix(INK, COBALT_D, 0.5), pin=False, neck_w=92,
                  ua=(170, 78, 64), fa=(150, 62, 52), hand_s=1.45, legs=True, leg=440),
    "elder": dict(shoulder=112, waist=100, hem=330, suit=GOLD, suit_d=mix(GOLD, SHADOW, 0.45),
                  shirt=CREAM, tie=None, pin=False, neck_w=44, ua=(148, 40, 34), fa=(140, 34, 30),
                  hand_s=1.15, legs=True, leg=430, cardigan=True,
                  trouser=mix(CREAM, SHADOW, 0.45), trouser_d=mix(SHADOW, INK, 0.1)),
    "short": dict(shoulder=128, waist=130, hem=250, suit=CRIMSON, suit_d=mix(CRIMSON, SHADOW, 0.5),
                  shirt=CRIMSON, tie=None, pin=False, neck_w=60, ua=(105, 48, 42), fa=(98, 42, 36),
                  hand_s=1.15, legs=True, leg=300, polo=True,
                  trouser=COBALT, trouser_d=COBALT_D),
}


@functools.lru_cache(maxsize=256)
def torso_svg(name, scale):
    B = BODIES[name]
    S = seed_for(name + "_torso")
    sw, ww, hem = B["shoulder"], B["waist"], B["hem"]
    nw = B["neck_w"]
    out = []
    with at_scale(scale):
        # neck with hard cast shadow under the chin
        neck = A([(-nw * 0.8, -95), (nw * 0.8, -95), (nw * 0.9, 10), (-nw * 0.9, 10)])
        out.append(blob(neck, SKIN, S, 0.4))
        out.append(split_shade(neck, SKIN_D, (-200, -40), (200, -70)))
        out.append(ink(A([(-nw * 0.8, -90), (-nw * 0.9, 0)]), 3.0, S + 1))
        out.append(ink(A([(nw * 0.8, -90), (nw * 0.9, 0)]), 3.2, S + 2))
        jacket = A([(-nw * 0.95, -18), (-sw * 0.85, -2), (-sw, 34), (-sw * 1.06, 130),
                    (-ww * 1.08, 250), (-ww * 1.02, hem), (0, hem + 10), (ww * 1.02, hem),
                    (ww * 1.08, 250), (sw * 1.06, 130), (sw, 34), (sw * 0.85, -2), (nw * 0.95, -18)])
        out.append(blob(jacket, B["suit"], S + 3, 0.8))
        out.append(split_shade(jacket, B["suit_d"], (sw * 0.15, -200), (sw * 0.55, hem + 200)))
        out.append(dash_rows(jacket, 13, 6, 9, 78, 1.5, S + 4, B["suit_d"], 0.8, False,
                             density=0.7))
        out.append(dash_rows(jacket, 17, 5, 12, 80, 1.3, S + 5, CREAM, 0.16, False, density=0.5))
        # shirt V + collar
        if B.get("polo"):
            out.append(shape(A([(-nw * 0.9, -20), (0, 40), (nw * 0.9, -20), (nw * 0.6, 10), (0, 70),
                                (-nw * 0.6, 10)]), mix(CRIMSON, CREAM, 0.15), S + 6, w=3.0))
            out.append(ticks(A([(0, 90), (0, 115)]), 5, 0, 2.2, S + 7, fine=False))
        else:
            vb = 205 if not B.get("cardigan") else 240
            shirt = A([(-nw * 0.95, -16), (0, vb), (nw * 0.95, -16), (0, 5)])
            out.append(blob(shirt, B["shirt"], S + 8, 0.4))
            out.append(split_shade(shirt, mix(CREAM, SHADOW, 0.3), (0, -100), (40, 300)))
            if B["tie"]:
                out.append(shape(A([(-14, 14), (14, 14), (10, 36), (-10, 36)]), B["tie"], S + 9, w=2.8))
                tie = A([(-10, 36), (-22, vb - 15), (0, vb + 12), (22, vb - 15), (10, 36)])
                out.append(shape(tie, B["tie"], S + 10, w=3.0))
                out.append(split_shade(tie, mix(B["tie"], INK, 0.35), (2, 0), (8, 300)))
                out.append(ticks(A([(-6, 80), (5, 120), (-4, 160)]), 6, 30, 1.4, S + 11))
            collar = [A([(-nw * 0.95, -22), (-nw * 0.2, 30), (-6, 18), (-nw * 0.75, -10)]),
                      A([(nw * 0.95, -22), (nw * 0.2, 30), (6, 18), (nw * 0.75, -10)])]
            for i, c in enumerate(collar):
                out.append(shape(c, CREAM, S + 12 + i, w=2.8))
            # lapels
            for i, sg in enumerate((-1, 1)):
                lap = A([(sg * nw * 0.95, -20), (0, vb), (sg * 26, vb - 30), (sg * 78, 64),
                         (sg * 98, 54), (sg * 90, 28), (sg * 74, -6)])
                out.append(shape(lap, B["suit"] if sg < 0 else B["suit_d"], S + 14 + i, w=3.4))
                out.append(ink(A([(sg * 30, vb - 40), (sg * 72, 70)]), 1.6, S + 16 + i, fine=True))
        # pockets, buttons, hem fold ticks
        out.append(ink(A([(-sw * 0.78, 92), (-sw * 0.42, 88)]), 2.8, S + 20))
        out.append(ink(A([(-ww * 0.95, hem - 60), (-ww * 0.42, hem - 64)]), 2.6, S + 21))
        out.append(ink(A([(ww * 0.95, hem - 60), (ww * 0.42, hem - 64)]), 2.6, S + 22))
        if not B.get("polo"):
            for k, y in enumerate((228 if not B.get("cardigan") else 262, 300)):
                out.append(shape(_circle((0, y), 6.5, 10), mix(B["suit_d"], INK, 0.4), S + 23 + k, w=2))
            out.append(ink(A([(0, 215), (-3, 290), (-6, hem + 6)]), 2.6, S + 25))
        out.append(ticks(A([(-sw * 0.9, 180), (-sw * 0.95, 220), (sw * 0.85, 200), (-ww * 0.6, hem - 20)]),
                         9, 100, 1.8, S + 26))
        if B["pin"]:   # small lapel pin (blue ribbon pin with gold rim)
            out.append(shape(_circle((66, 74), 7, 12), GOLD, S + 30, w=2.2))
            out.append(blob(_circle((66, 74), 3.6, 8), COBALT, S + 31, 0.1))
        # jacket contour
        out.append(ink(jacket[:7], 4.2, S + 32, taper=(0.1, 0.15)))
        out.append(ink(jacket[6:], 4.4, S + 33, taper=(0.15, 0.1)))
    return "".join(out)


@functools.lru_cache(maxsize=256)
def legs_svg(name, scale):
    B = BODIES[name]
    S = seed_for(name + "_legs")
    ww, hem = B["waist"], B["hem"]
    Lg = B.get("leg", 400)
    knee, ank = hem + Lg * 0.5, hem + Lg
    out = []
    with at_scale(scale):
        for i, sg in enumerate((-1, 1)):
            leg = A([(sg * 10, hem - 30), (sg * ww * 0.95, hem - 30), (sg * ww * 0.82, knee),
                     (sg * ww * 0.78, ank), (sg * 22, ank), (sg * 16, knee)])
            col = B.get("trouser", B["suit"]) if sg < 0 else B.get("trouser_d", B["suit_d"])
            out.append(shape(leg, col, S + i, w=4.0))
            out.append(ink(A([(sg * ww * 0.5, hem), (sg * ww * 0.48, ank - 20)]), 1.6, S + 5 + i, fine=True))
            out.append(ticks(A([(sg * ww * 0.6, hem + Lg * 0.6), (sg * ww * 0.45, hem + Lg * 0.7)]), 8, 160,
                             1.6, S + 8 + i))
            shoe = A([(sg * 18, ank - 8), (sg * ww * 0.85, ank - 10), (sg * (ww * 0.85 + 34), ank + 18),
                      (sg * (ww * 0.85 + 30), ank + 32), (sg * 14, ank + 32)])
            out.append(shape(shoe, mix(INK, SHADOW, 0.2), S + 12 + i, w=3.2))
            out.append(blob(A([(sg * 40, ank - 2), (sg * 80, ank - 3), (sg * 78, ank + 2), (sg * 42, ank + 3)]),
                            CREAM, S + 14 + i, 0.1, op=0.6))
    return "".join(out)


@functools.lru_cache(maxsize=512)
def upper_arm_svg(name, scale, side):
    B = BODIES[name]
    L, w0, w1 = B["ua"]
    S = seed_for("%s_ua_%d" % (name, side))
    col = B["suit"] if side < 0 else B["suit_d"]
    with at_scale(scale):
        p = A([(-w0 / 2, -10), (w0 / 2, -10), (w1 / 2 + 2, L * 0.6), (w1 / 2, L + 8),
               (-w1 / 2, L + 8), (-w1 / 2 - 3, L * 0.55)])
        o = shape(p, col, S, w=4.0)
        o += split_shade(p, B["suit_d"], (w0 * 0.1, -50), (w1 * 0.2, L + 60))
        o += ticks(A([(0, L * 0.85), (w1 * 0.2, L * 0.9)]), 9, 10, 1.8, S + 2)
        o += dash_rows(p, 12, 6, 8, 85, 1.4, S + 3, B["suit_d"], 0.8, False, density=0.6)
    return o


@functools.lru_cache(maxsize=512)
def forearm_svg(name, scale, side):
    B = BODIES[name]
    L, w0, w1 = B["fa"]
    S = seed_for("%s_fa_%d" % (name, side))
    col = B["suit"] if side < 0 else B["suit_d"]
    with at_scale(scale):
        p = A([(-w0 / 2, -6), (w0 / 2, -6), (w1 / 2 + 2, L * 0.85), (-w1 / 2 - 2, L * 0.85)])
        o = shape(p, col, S, w=4.0)
        o += split_shade(p, B["suit_d"], (w0 * 0.15, -50), (w1 * 0.2, L + 60))
        cuff = A([(-w1 / 2 + 2, L * 0.82), (w1 / 2 - 2, L * 0.82), (w1 / 2 - 4, L + 4),
                  (-w1 / 2 + 4, L + 4)])
        if not BODIES[name].get("polo"):
            o += shape(cuff, CREAM if side < 0 else mix(CREAM, SHADOW, 0.3), S + 1, w=2.8)
        o += ticks(A([(-w0 * 0.2, L * 0.3), (w0 * 0.1, L * 0.5)]), 8, 20, 1.6, S + 2)
    return o


@functools.lru_cache(maxsize=1024)
def hand_svg(name, scale, side, pose, mic, curl=None):
    S = seed_for("%s_hand_%d" % (name, side))
    lit = side < 0
    under = mic_svg(scale) if mic else ""
    with at_scale(scale):
        return hand(pose, lit=lit, seed=S, under=under, curl=curl)


@functools.lru_cache(maxsize=64)
def mic_svg(scale, lying=False):
    """Handheld campaign microphone, in hand-local units (handle along y at x~44)."""
    S = seed_for("mic")
    with at_scale(scale):
        handle = A([(36, -38), (52, -38), (50, 70), (40, 70)])
        o = shape(handle, MIC, S, w=3.2)
        o += split_shade(handle, mix(MIC, INK, 0.5), (46, -100), (46, 200))
        o += shape(A([(35, -40), (53, -40), (53, -30), (35, -30)]), GOLD, S + 1, w=2.4, smooth=False)
        head = _circle((44, -58), 16, 18, 1.0, 1.1)
        o += shape(head, mix(MIC, CREAM, 0.15), S + 2, w=3.4)
        o += dots(_circle((44, -58), 9, 9), 1.2, S + 3, fine=False, color=INK, op=0.7)
        o += dots(_circle((44, -58), 4, 5), 1.2, S + 4, fine=False, color=INK, op=0.7)
        # glint on the grille and handle
        o += blob(A([(34, -66), (40, -72), (42, -69), (36, -62)]), "#ffffff", S + 5, 0.05, op=0.9)
        o += blob(A([(39, -24), (41, -24), (41, 60), (39, 60)]), CREAM, S + 6, 0.05, op=0.55,
                  smooth=False)
    return o


# ================================================================== FIGURE RIG
def figure(name, P, M, scale):
    """Build a full cut-out rig as a display list of cached sprite Items.

    P (pose dict):
      torso_rot, torso_off (dx,dy), head_rot, head_off, E (expression dict),
      armL=(target_x, target_y, hand_rot, hand_pose, mic), armR=(...), legs (bool)
    M: Mat rig-root (neck base) -> screen.   scale: screen px per local unit."""
    B = BODIES[name]
    out = []
    sc = qs(scale)
    Mt = M @ Mat.T(*P.get("torso_off", (0, 0))) @ Mat.T(0, B["hem"]) @ \
        Mat.R(P.get("torso_rot", 0)) @ Mat.T(0, -B["hem"])
    if B.get("legs") and P.get("legs", True):
        out += PI(_P("legs", "%s|%s" % (name, sc), lambda: legs_svg(name, sc), sc),
                  M @ Mat.T(*P.get("torso_off", (0, 0))))
    arms_back = []
    arms_front = []
    for side, key in ((-1, "armL"), (1, "armR")):
        a = P.get(key)
        if a is None:
            continue
        tx, ty, hrot, hpose, mic = a[:5]
        front = a[5] if len(a) > 5 else True
        L1, L2 = B["ua"][0], B["fa"][0]
        sh = (side * B["shoulder"] * 0.86, 40)
        bend = -side
        elbow = a[6] if len(a) > 6 else None
        hs = B["hand_s"]
        if elbow is None:
            u, f = ik2(sh, (tx, ty), L1, L2, bend)
            Mu = Mt @ Mat.T(*sh) @ Mat.R(u)
            Mf = Mu @ Mat.T(0, L1) @ Mat.R(f - u)
            wrist = (Mat.T(*sh) @ Mat.R(u) @ Mat.T(0, L1) @ Mat.R(f - u) @ Mat.T(0, L2 - 4)).apply([[0, 0]])[0]
        else:
            # explicit elbow: limbs foreshorten / stretch along their axis
            e = np.asarray(elbow, float)
            w_ = np.array([tx, ty], float)
            v1, v2 = e - np.asarray(sh, float), w_ - e
            u = np.degrees(np.arctan2(v1[1], v1[0])) - 90
            f = np.degrees(np.arctan2(v2[1], v2[0])) - 90
            s1, s2 = np.linalg.norm(v1) / L1, np.linalg.norm(v2) / (L2 - 4)
            Mu = Mt @ Mat.T(*sh) @ Mat.R(u) @ Mat.S(1, s1)
            Mf = Mt @ Mat.T(*e) @ Mat.R(f) @ Mat.S(1, s2)
            wrist = w_
        # hrot = absolute finger direction in screen degrees (0 right, 90 down, -90 up)
        Mh = Mt @ Mat.T(*wrist) @ Mat.R(hrot) @ Mat.S(hs, hs * (1 if side < 0 else -1))
        hsc = qs(sc * hs)
        # NB: bind loop variables as defaults - sprites are built lazily, after the loop
        items = (PI(_P("arm", "u|%s|%s|%d" % (name, sc, side),
                       lambda n=name, s_=sc, sd=side: upper_arm_svg(n, s_, sd), sc), Mu) +
                 PI(_P("arm", "f|%s|%s|%d" % (name, sc, side),
                       lambda n=name, s_=sc, sd=side: forearm_svg(n, s_, sd), sc), Mf) +
                 PI(_P("hand", "%s|%s|%d|%s|%s" % (name, hsc, side, hpose, mic),
                       lambda n=name, h_=hsc, sd=side, hp=hpose, m_=mic: hand_svg(n, h_, sd, hp, m_), hsc), Mh))
        (arms_front if front else arms_back).append(items)
    for it in arms_back:
        out += it
    out += PI(_P("torso", "%s|%s" % (name, sc), lambda: torso_svg(name, sc), sc), Mt)
    hx, hy = P.get("head_off", (0, 0))
    Mhd = Mt @ Mat.T(hx, -150 + hy) @ Mat.R(P.get("head_rot", 0)) @ Mat.S(P.get("head_s", 1.0))
    out += PI(head_part(name, P["E"], sc * P.get("head_s", 1.0), P.get("earside", -1)), Mhd)
    for it in arms_front:
        out += it
    return out


def head_part(name, E, scale, earside=-1):
    sc = qs(scale)
    k = rkey(E)
    return _P("head", "%s|%s|%s|%d" % (name, k, sc, earside), lambda: _head_cached(name, k, sc, earside), sc)


def mic_part(scale):
    sc = qs(scale)
    return _P("prop", "mic|%s" % sc, lambda: mic_svg(sc), sc)





# ================================================================== EXTRAS
def extra_part(seed, scale, facing="front", shock=0, look=0.0):
    sc = qs(scale)
    look = float(round(look, 1))
    return _P("extra", "%d|%s|%s|%d|%s" % (seed, sc, facing, shock, look),
              lambda: extra_svg(seed, sc, facing, shock, look), sc)


def extra_svg(seed, scale, facing="front", shock=0, look=0.0):
    """Crowd extra: same line, fewer marks.  Local origin = neck base."""
    rng = np.random.RandomState(seed)
    S = seed_for("extra%d" % seed)
    shirts = [COBALT, CREAM, GOLD, CRIMSON, mix(CREAM, SHADOW, 0.3), mix(GOLD, CREAM, 0.4)]
    shirt = shirts[rng.randint(len(shirts))]
    hw = rng.uniform(80, 105)
    hh = hw * rng.uniform(1.05, 1.25)
    sw = hw * rng.uniform(1.1, 1.45)
    out = []
    with at_scale(scale):
        body = A([(-sw, 40), (-sw * 0.9, 0), (-sw * 0.4, -20), (sw * 0.4, -20), (sw * 0.9, 0), (sw, 40),
                  (sw * 1.05, 400), (-sw * 1.05, 400)])
        out.append(shape(body, shirt, S, w=3.6))
        out.append(split_shade(body, mix(shirt, SHADOW, 0.55), (sw * 0.2, -100), (sw * 0.5, 500)))
        th = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        lump = 1 + 0.05 * np.sin(th * 3 + rng.uniform(0, 6))
        head = np.stack([np.cos(th) * hw * lump, -hh * 0.9 + np.sin(th) * hh * lump], 1)
        out.append(blob(head, SKIN, S + 1, 0.7))
        out.append(split_shade(head, SKIN_D, (hw * 0.2, -400), (hw * 0.6, 200)))
        out.append(ink(head, 3.6, S + 2, closed=True, taper=(0.05, 0.05)))
        hair_col = [HAIR, HAIR, HAIR_GREY, mix(HAIR, GOLD, 0.2)][rng.randint(4)]
        cy = -hh * 0.9
        if facing == "back":
            hp = np.stack([np.cos(th) * hw * 1.03 * lump, cy - 4 + np.sin(th) * hh * 1.0 * lump], 1)
            hp[hp[:, 1] > cy + hh * 0.55, 1] = cy + hh * 0.55
            out.append(shape(hp, hair_col, S + 3, w=3.4))
            out.append(dash_rows(hp, 9, 10, 6, 95, 1.4, S + 4, HAIR_HI, 0.7, False))
        else:
            hp = np.stack([np.cos(th) * hw * 1.04, cy + np.sin(th) * hh * 1.02], 1)
            hp = hp[(hp[:, 1] < cy - hh * 0.2) | (np.abs(hp[:, 0]) > hw * 0.85)]
            hp = np.vstack([hp, [[hw * 0.7, cy - hh * 0.35], [-hw * 0.7, cy - hh * 0.35]]])
            ang = np.arctan2(hp[:, 1] - cy, hp[:, 0])
            hp = hp[np.argsort(ang)]
            out.append(shape(hp, hair_col, S + 3, w=3.2))
            ew = hw * 0.34
            lx = look * ew * 0.5
            for i, sx in enumerate((-1, 1)):
                out.append(eyes_with_lid(sx * hw * 0.32 + lx, cy + hh * 0.05, ew, 0.8,
                                         (look, 0), shock, sx, S + 10 + i * 20, bags=1, lash_w=4.2))
                b = A([(sx * hw * 0.12, cy - hh * 0.2), (sx * hw * 0.32, cy - hh * 0.28 - shock * 14),
                       (sx * hw * 0.52, cy - hh * 0.2 - shock * 8)])
                out.append(brow(b, 7, S + 60 + i, hairs=False))
            out.append(ink(A([(-4, cy + hh * 0.15), (6, cy + hh * 0.35), (-6, cy + hh * 0.4)]), 3.0,
                           S + 70))
            mo = 0.75 if shock else 0.0
            m, _ = mouth(0, cy + hh * 0.55, hw * 0.4, mo, -0.3, 0, S + 80)
            out.append(m)
    return "".join(out)
