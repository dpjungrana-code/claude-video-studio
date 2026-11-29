"""Anatomy helpers: fingers / hands, teeth / mouths, hooded eyes, brows, jaw warp."""
import itertools
import numpy as np

from .ink import ink, blob, shape, catmull_rom, ctx, poly_path
from .marks import ticks, dots
from .palette import (INK, FINE, SKIN, SKIN_D, SKIN_L, CREAM, LILAC, LIP, MOUTH_IN, TONGUE,
                      HAIR, mix)

_uid = itertools.count()


def uid(p="c"):
    return "%s%d" % (p, next(_uid))


def _circle(c, r, n=24, sx=1.0, sy=1.0):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + np.cos(th) * r * sx, c[1] + np.sin(th) * r * sy], 1)


def _rot(v, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


# ===================================================================== hands
def fingers(base, angle, length, width, curl=0.0, seed=0, fill=SKIN, dorsal=True,
            lit=True, joints=(0.46, 0.30, 0.24), bend=(1.0, 1.25, 0.8)):
    """One finger as a padded, jointed capsule.

    Padded joints, crease ticks at the knuckles, a short dark nail that stops
    at the fingertip (dorsal view), knuckle bump at the base.
    Returns (svg, tip_point)."""
    p = np.array(base, float)
    ang = angle
    J = [p.copy()]
    dirs = []
    for k, (f, b) in enumerate(zip(joints, bend)):
        if k:
            ang += curl * 55 * b
        d = _rot(np.array([1.0, 0.0]), ang)
        dirs.append(d)
        p = p + d * length * f
        J.append(p.copy())
    hw = width / 2
    left, right = [], []
    for k in range(3):
        a, b2, d = J[k], J[k + 1], dirs[k]
        n = np.array([-d[1], d[0]])
        seg = b2 - a
        taper = 1.0 - 0.07 * k
        for t, wf in ((0.0, 0.93), (0.5, 1.06), (0.92, 0.95)):   # pad bulge mid-segment
            q = a + seg * t
            left.append(q + n * hw * wf * taper)
            right.append(q - n * hw * wf * taper)
    d = dirs[-1]
    n = np.array([-d[1], d[0]])
    tip = J[-1]
    cap = [tip + _rot(n, -30 * i) * hw * 0.82 for i in range(0, 7)]   # rounded tip
    outline = np.array(left + cap + right[::-1])
    out = [shape(outline, fill, seed, w=3.0, jitter=0.35)]
    # crease ticks at the two finger joints
    for k in (1, 2):
        jj = J[k]
        dd = dirs[k]
        nn = np.array([-dd[1], dd[0]])
        for s_ in (-0.35, 0.0, 0.3):
            c = jj + nn * hw * s_ - dd * hw * 0.08
            out.append(ink([c - nn * hw * 0.22, c + dd * hw * 0.05, c + nn * hw * 0.22], 1.4,
                           seed + 10 * k + int(s_ * 10), fine=True, taper=(0.4, 0.4)))
    if dorsal:
        # short dark nail stopping just before the fingertip
        nd = dirs[-1]
        nn = np.array([-nd[1], nd[0]])
        c0 = J[2] + (J[3] - J[2]) * 0.38
        c1 = J[3] - nd * hw * 0.12
        nail = np.array([c0 + nn * hw * 0.5, c1 + nn * hw * 0.48, c1 + nn * hw * 0.05,
                         c1 - nn * hw * 0.42, c0 - nn * hw * 0.45])
        out.append(blob(nail, mix(SKIN_D, INK, 0.25), seed + 3, 0.15))
        out.append(ink(nail[[4, 0, 1, 2, 3]], 1.3, seed + 4, fine=True, taper=(0.3, 0.3)))
        # knuckle bump at base
        dd = dirs[0]
        nn = np.array([-dd[1], dd[0]])
        kb = J[0] + dd * hw * 0.25
        out.append(ink([kb + nn * hw * 0.7, kb + dd * hw * 0.45, kb - nn * hw * 0.6], 1.8,
                       seed + 5, taper=(0.3, 0.4)))
        if lit:
            out.append(blob(_circle(J[1] - nn * hw * 0.25, hw * 0.28), SKIN_L, seed + 6, 0.2))
    else:
        out.append(blob(_circle(J[3] - dirs[-1] * hw * 0.45, hw * 0.33), SKIN_L if lit else SKIN,
                        seed + 7, 0.2))
    return "".join(out), J[-1]


def hand(pose="open", lit=True, seed=0, curl=None, spread=None, dorsal=True, thumb_curl=None,
         under=""):
    """Hand in local units: wrist at (0,0), fingers pointing +x.  ~72 units long.

    pose: open | spread | grip | fist | point
    lit:  True = lit hand (salmon), False = hand in shade (darker tone)
    under: svg drawn between palm and fingers (e.g. a microphone handle)."""
    base_fill = SKIN if lit else SKIN_D
    presets = {"open": (0.12, 6, 0.1), "spread": (0.05, 13, 0.0), "grip": (1.25, 2, 0.8),
               "fist": (1.55, 1, 1.0), "point": (1.5, 2, 0.6), "relax": (0.45, 4, 0.3)}
    c, sp, tc = presets[pose]
    curl = c if curl is None else curl
    spread = sp if spread is None else spread
    thumb_curl = tc if thumb_curl is None else thumb_curl
    out = []
    palm = np.array([[-2, -12], [10, -16.5], [36, -18], [40.5, -7], [41, 5], [37, 17.5],
                     [12, 16.5], [-2, 12]])
    out.append(shape(palm, base_fill, seed, w=3.2, jitter=0.4))
    if lit:
        out.append(blob(np.array([[16, -12], [32, -14], [34, -8], [18, -6]]), SKIN_L, seed + 1, 0.3))
    # palm / back-of-hand ticks
    out.append(ticks(np.array([[18, -2], [24, 6], [28, -8], [14, 8]]), 4.5, 75, 1.3, seed + 2))
    out.append(under)
    fx = [(-13, 27, 9.6), (-4.4, 30, 10.2), (4.6, 28, 9.8), (13, 22, 8.6)]
    curls = [curl * 0.95, curl, curl * 1.02, curl * 1.05]
    if pose == "point":
        curls[0] = 0.05
    for i, (y, L, W) in enumerate(fx):
        ang = (i - 1.5) * spread * 0.9
        svg, _ = fingers((37.5, y), ang, L, W, curls[i], seed + 20 + i * 11, base_fill,
                         dorsal, lit)
        out.append(svg)
    # thumb
    tang = -38 + thumb_curl * 40
    svg, _ = fingers((14, -13), tang, 21, 12.0, 0.25 + thumb_curl * 0.6, seed + 90, base_fill,
                     dorsal, lit, joints=(0.5, 0.5, 0.001), bend=(1.0, 0.9, 0.0))
    out.append(svg)
    # knuckle creases on palm edge (fist / grip shows knuckle row)
    if curl > 0.8:
        for i, (y, _, _) in enumerate(fx):
            out.append(ink([[38, y - 3], [42, y], [38, y + 3]], 2.0, seed + 140 + i,
                           taper=(0.3, 0.3)))
    return "".join(out)


# ===================================================================== mouth
def teeth(top_edge, bot_edge, mw, mh, seed=0, n_top=6, n_bot=6):
    """Both rows of teeth drawn one by one.  top_edge/bot_edge: f(x)->y."""
    out = []
    rng = np.random.RandomState(seed)
    sc = ctx["scale"]
    span = mw * 0.80
    for row, (edge, n, hfac, sign) in enumerate(((top_edge, n_top, 0.34, 1),
                                                  (bot_edge, n_bot, 0.22, -1))):
        if mh < 4 / sc and row == 1:
            continue
        tw = span / n
        th = min(mh * hfac, mw * 0.17) * (1.0 if row == 0 else 0.85)
        for i in range(n):
            x0 = -span / 2 + i * tw
            mid = abs((x0 + tw / 2) / (span / 2))
            hh = th * (1.08 - 0.35 * mid ** 2) * rng.uniform(0.9, 1.05)
            ww = tw * rng.uniform(0.9, 1.0)
            xa, xb = x0 + (tw - ww) / 2, x0 + (tw + ww) / 2
            ya, yb = edge(xa), edge(xb)
            r = ww * 0.25
            if sign > 0:
                pts = np.array([[xa, ya - 2], [xb, yb - 2], [xb, yb + hh - r],
                                [(xa + xb) / 2, (ya + yb) / 2 + hh], [xa, ya + hh - r]])
            else:
                pts = np.array([[xa, ya + 2], [xb, yb + 2], [xb, yb - hh + r],
                                [(xa + xb) / 2, (ya + yb) / 2 - hh], [xa, ya - hh + r]])
            out.append(blob(pts, CREAM, seed + 7 * i + row * 50, 0.15, smooth=False))
            out.append(ink(pts[[1, 2, 3, 4, 0]], 1.3, seed + 7 * i + row * 50 + 1, fine=True,
                           taper=(0.2, 0.2), wobble=0.1))
    return "".join(out)


def mouth(cx, cy, w, open_=0.0, wide=0.0, smile=0.0, seed=0, frown=0.0, lip_w=3.2):
    """Mouth centred at (cx,cy), width w (local units).  Returns (svg, gap)
    where gap is how far the lower lip moved down (feed it to jaw_drop_warp)."""
    out = []
    mw = w * (1 + 0.28 * wide - 0.18 * max(0, open_ - 0.7) * (1 - wide))
    corner_up = (smile - frown) * w * 0.12
    if open_ < 0.06:
        pts = np.array([[-mw / 2, -corner_up], [-mw * 0.2, w * 0.02 + frown * w * 0.04],
                        [0, w * 0.03], [mw * 0.22, w * 0.02 + frown * w * 0.04],
                        [mw / 2, -corner_up]]) + [cx, cy]
        out.append(ink(pts, 4.0, seed, taper=(0.25, 0.25), pressure=0.5))
        # lower lip mass + corner ticks
        lower = np.array([[-mw * 0.32, w * 0.09], [0, w * 0.2], [mw * 0.32, w * 0.09],
                          [0, w * 0.13]]) + [cx, cy]
        out.append(blob(lower, SKIN_D, seed + 1, 0.3))
        out.append(ink(np.array([[-mw * 0.25, w * 0.2], [0, w * 0.26], [mw * 0.25, w * 0.2]]) +
                       [cx, cy], 1.6, seed + 2, fine=True))
        out.append(ticks(np.array([[cx - mw / 2 - 2, cy - corner_up], [cx + mw / 2 + 2, cy - corner_up]]),
                         5, 75, 1.4, seed + 3))
        return "".join(out), 0.0
    mh = open_ * w * 0.92
    xs = np.linspace(-mw / 2, mw / 2, 9)

    def top(x):
        u = x / (mw / 2)
        return cy - corner_up * u ** 2 - mh * 0.14 * (1 - u ** 2)

    def bot(x):
        u = x / (mw / 2)
        return cy - corner_up * u ** 2 + mh * (1 - u ** 2) ** 0.75

    inner = np.array([[x, top(x)] for x in xs] + [[x, bot(x)] for x in xs[::-1][1:-1]])
    inner[:, 0] += cx
    upper_t, lower_t = w * 0.11, w * 0.15
    outer = np.array([[x * 1.06, top(x) - upper_t * (1 - (x / (mw / 2)) ** 2) ** 0.6 - 1]
                      for x in xs] +
                     [[x * 1.04, bot(x) + lower_t * (1 - (x / (mw / 2)) ** 2) ** 0.6 + 1]
                      for x in xs[::-1][1:-1]])
    outer[:, 0] += cx
    # cupid's bow dip
    outer[4, 1] += upper_t * 0.35
    out.append(blob(outer, LIP, seed, 0.3))
    out.append(blob(np.array([[cx - mw * 0.2, top(-mw * 0.2) - upper_t * 0.7],
                              [cx + mw * 0.2, top(mw * 0.2) - upper_t * 0.7],
                              [cx, top(0) - upper_t * 0.25]]), mix(LIP, SKIN_L, 0.45), seed + 9,
                    0.2))
    cid = uid("m")
    out.append('<clipPath id="%s"><path d="%s"/></clipPath>' % (cid, poly_path(inner)))
    out.append(blob(inner, MOUTH_IN, seed + 1, 0.2))
    g = ['<g clip-path="url(#%s)">' % cid]
    tg = np.array([[-mw * 0.32, bot(0) - mh * 0.12], [0, bot(0) - mh * 0.42],
                   [mw * 0.32, bot(0) - mh * 0.12], [mw * 0.2, bot(0) + 4], [-mw * 0.2, bot(0) + 4]])
    tg[:, 0] += cx
    g.append(blob(tg, TONGUE, seed + 2, 0.3))
    g.append(ink(np.array([[cx, bot(0) - mh * 0.35], [cx + 1, bot(0) - mh * 0.08]]), 1.6,
                 seed + 3, fine=True))
    g.append(_teeth_shift(cx, top, bot, mw, mh, seed + 4))
    g.append("</g>")
    out.extend(g)
    out.append(ink(outer[:9], lip_w, seed + 5, taper=(0.2, 0.2)))
    out.append(ink(np.vstack([outer[8:], outer[:1]]), lip_w * 0.9, seed + 6, taper=(0.25, 0.25)))
    out.append(ink(inner[:9], 2.2, seed + 7, taper=(0.15, 0.15)))
    return "".join(out), mh


def _teeth_shift(cx, top, bot, mw, mh, seed):
    return '<g transform="translate(%.2f 0)">%s</g>' % (
        cx, teeth(lambda x: top(x), lambda x: bot(x), mw, mh, seed))


def jaw_drop_warp(pts, mouth_y, chin_y, drop, cx=0.0, narrow=0.05):
    """Warp lower-face points: everything below the mouth line slides down by
    `drop` (full drop at/below the chin) and the jaw narrows a little."""
    p = np.array(pts, float)
    if drop == 0:
        return p
    t = np.clip((p[:, 1] - mouth_y) / max(chin_y - mouth_y, 1e-6), 0, 1)
    f = t * t * (3 - 2 * t)
    f = np.where(p[:, 1] > mouth_y, np.maximum(f, 0.35 * (p[:, 1] > mouth_y)), 0)
    p[:, 1] += drop * f
    p[:, 0] = cx + (p[:, 0] - cx) * (1 - narrow * f * min(1.0, drop / 30.0))
    return p


# ===================================================================== eyes
def eyes_with_lid(cx, cy, w, open_=1.0, look=(0.0, 0.0), shock=0.0, side=1, seed=0,
                  lid=SKIN, iris=None, hood=0.5, bags=2, lash_w=5.0, droop=0.0):
    """Small eye with a hooded lid, lilac white and a thick lash line.

    shock=1 -> big lilac disc with a pinprick pupil, lid retracted.
    side=+1 for the eye on the viewer's right (outer corner on the right)."""
    out = []
    iris = iris or mix(INK, HAIR, 0.5)
    s = side
    if shock > 0.5:
        R = w * 0.60
        disc = _circle((cx, cy - w * 0.05), R, 28, 1.0, 1.08)
        out.append(blob(disc, LILAC, seed, 0.3))
        out.append(ink(np.vstack([disc[14:], disc[:3]]), 3.6, seed + 1, taper=(0.1, 0.3)))
        out.append(ink(disc[2:15], 2.4, seed + 2, taper=(0.3, 0.1)))
        pc = np.array([cx + look[0] * R * 0.3, cy - w * 0.05 + look[1] * R * 0.3])
        out.append(blob(_circle(pc, 2.6 / ctx["scale"], 10), INK, seed + 3, 0.05))
        out.append(blob(_circle(pc + [R * 0.35, -R * 0.4], 1.6 / ctx["scale"], 8), "#ffffff",
                        seed + 4, 0.05, op=0.9))
        # retracted lid fold arcs high above
        arc = np.array([[cx - s * R * 0.9, cy - R * 0.55], [cx - s * R * 0.3, cy - R * 1.32],
                        [cx + s * R * 0.5, cy - R * 1.28], [cx + s * R * 1.05, cy - R * 0.7]])
        out.append(ink(arc, 1.8, seed + 5, fine=True, taper=(0.3, 0.4)))
        for b in range(bags):
            yb = cy + R * (1.18 + 0.28 * b)
            out.append(ink(np.array([[cx - s * R * 0.6, yb - 3], [cx, yb + 2],
                                     [cx + s * R * 0.75, yb - 4]]), 1.6, seed + 6 + b, fine=True))
        return "".join(out)
    hu = w * 0.40 * open_
    hl = w * 0.20 * max(open_, 0.15)
    inner_c = np.array([cx - s * w / 2, cy + w * 0.03])
    outer_c = np.array([cx + s * w / 2, cy - w * 0.02 + droop * w * 0.18])
    if open_ < 0.1:   # blink / closed: thick downward arc
        arc = np.array([inner_c, [cx - s * w * 0.15, cy + w * 0.14], [cx + s * w * 0.2, cy + w * 0.13],
                        outer_c + [s * w * 0.06, w * 0.04]])
        out.append(blob(np.vstack([arc, [[cx, cy - w * 0.35]]]), lid, seed + 9, 0.2))
        out.append(ink(arc, lash_w, seed, taper=(0.15, 0.35)))
        lash_pts = catmull_rom(arc)[::max(1, len(catmull_rom(arc)) // 5)][1:-1]
        out.append(ticks(lash_pts + [0, w * 0.06], 4.0, 90 + s * 15, 1.6, seed + 1, fine=False,
                         spread=8))
        fold = np.array([inner_c + [s * w * 0.05, -w * 0.18], [cx, cy - w * 0.22],
                         outer_c + [s * w * 0.12, -w * 0.02]])
        out.append(ink(fold, 1.7, seed + 2, fine=True))
    else:
        upper = np.array([inner_c, [cx - s * w * 0.22, cy - hu * 0.92], [cx + s * w * 0.08, cy - hu],
                          [cx + s * w * 0.34, cy - hu * 0.72], outer_c])
        lower = np.array([outer_c, [cx + s * w * 0.2, cy + hl], [cx - s * w * 0.18, cy + hl * 0.95],
                          inner_c])
        whites = np.vstack([catmull_rom(upper), catmull_rom(lower)[1:-1]])
        out.append(blob(whites, LILAC, seed, 0.15))
        cid = uid("e")
        out.append('<clipPath id="%s"><path d="%s"/></clipPath>' % (cid, poly_path(whites)))
        ic = np.array([cx + look[0] * w * 0.22, cy - hu * 0.12 + look[1] * w * 0.12])
        ir = w * 0.25
        out.append('<g clip-path="url(#%s)">' % cid)
        out.append(blob(_circle(ic, ir, 16), iris, seed + 1, 0.1))
        out.append(blob(_circle(ic, ir * 0.5, 12), INK, seed + 2, 0.05))
        out.append(blob(_circle(ic + [ir * 0.35, -ir * 0.4], ir * 0.22, 8), "#ffffff", seed + 3,
                        0.03, op=0.85))
        # the hood: lid skin drooping over the top of the eye
        hood_pts = np.array([inner_c + [0, -hu * 1.4], upper[1] + [0, -hu * 0.6],
                             upper[2] + [0, -hu * 0.2 + hood * hu * 0.25],
                             upper[3] + [0, hood * hu * 0.35], outer_c + [s * 2, hood * hu * 0.15],
                             outer_c + [s * 4, -hu * 1.5]])
        out.append(blob(hood_pts, lid, seed + 4, 0.2))
        out.append("</g>")
        hooded = upper.copy()
        hooded[2:4, 1] += hood * hu * np.array([0.2, 0.32])
        hooded[4] = outer_c + [s * w * 0.07, w * 0.05 + hood * hu * 0.1]
        out.append(ink(hooded, lash_w, seed + 5, taper=(0.18, 0.35), pressure=0.25))
        out.append(ink(lower[:3], 1.7, seed + 6, fine=True, taper=(0.3, 0.3)))
        fold = np.array([inner_c + [s * w * 0.06, -hu * 0.9 - w * 0.12],
                         [cx + s * w * 0.05, cy - hu - w * 0.16],
                         outer_c + [s * w * 0.12, -w * 0.06 + hood * w * 0.08]])
        out.append(ink(fold, 1.8, seed + 7, fine=True, taper=(0.3, 0.2)))
    for b in range(bags):
        yb = cy + w * (0.26 + 0.17 * b) + hl * 0.4
        pts = np.array([[cx - s * w * 0.28, yb - w * 0.02], [cx + s * w * 0.05, yb + w * 0.05],
                        [cx + s * w * 0.42, yb - w * 0.04]])
        out.append(ink(pts, 1.7 - 0.3 * b, seed + 20 + b, fine=True, taper=(0.35, 0.35)))
    return "".join(out)


def brow(pts, w=10.0, seed=0, color=HAIR, hairs=True):
    """Thick brow mass: heavy at the inner end, pointed at the outer end."""
    pts = np.asarray(pts, float)
    out = [ink(pts, w, seed, color, taper=(0.12, 0.7), pressure=0.25, wobble=0.4)]
    if hairs:
        c = catmull_rom(pts)
        idx = np.linspace(2, len(c) - 3, 6).astype(int)
        out.append(ticks(c[idx], w * 0.8, -60 if pts[-1, 0] > pts[0, 0] else -120, 1.4, seed + 1,
                         fine=False, color=INK, spread=10))
    return "".join(out)
