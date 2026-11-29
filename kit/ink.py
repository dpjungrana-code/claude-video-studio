"""Core ink engine: point list -> filled variable-width polygon.

Catmull-Rom smoothing, pressure modulation, tapered pointed ends and a slight
wobble.  All widths are given in *screen pixels at 1080 wide*; the active
`at_scale()` context converts them into the local units of whatever part is
being drawn, so a 4 px line is 4 px on screen no matter how big the part is.
"""
import zlib
from contextlib import contextmanager
import numpy as np

from .palette import INK, FINE, FINE_OP

ctx = {"scale": 1.0}


@contextmanager
def at_scale(s):
    old = ctx["scale"]
    ctx["scale"] = float(s)
    try:
        yield
    finally:
        ctx["scale"] = old


def seed_for(name):
    """Stable seed for a body part / prop name (same every frame)."""
    return zlib.crc32(str(name).encode()) & 0x7FFFFFFF


# ----------------------------------------------------------------- matrices
class Mat:
    """2-D affine matrix (3x3)."""

    def __init__(self, m=None):
        self.m = np.eye(3) if m is None else np.asarray(m, float)

    @staticmethod
    def T(x, y):
        return Mat([[1, 0, x], [0, 1, y], [0, 0, 1]])

    @staticmethod
    def R(deg):
        a = np.radians(deg)
        c, s = np.cos(a), np.sin(a)
        return Mat([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    @staticmethod
    def S(sx, sy=None):
        sy = sx if sy is None else sy
        return Mat([[sx, 0, 0], [0, sy, 0], [0, 0, 1]])

    def __matmul__(self, o):
        return Mat(self.m @ o.m)

    def apply(self, pts):
        p = np.asarray(pts, float)
        return p @ self.m[:2, :2].T + self.m[:2, 2]

    def svg(self):
        m = self.m
        return "matrix(%.5f %.5f %.5f %.5f %.2f %.2f)" % (
            m[0, 0], m[1, 0], m[0, 1], m[1, 1], m[0, 2], m[1, 2])

    def scale_factor(self):
        return float(np.sqrt(abs(np.linalg.det(self.m[:2, :2]))))


# ----------------------------------------------------------------- geometry
def catmull_rom(pts, closed=False, step=None):
    """Centripetal-ish Catmull-Rom through pts, sampled ~every `step` units."""
    P = np.asarray(pts, float)
    if len(P) < 2:
        return P
    if step is None:
        step = 2.2 / ctx["scale"]
    if closed:
        P = np.vstack([P[-1], P, P[0], P[1]])
    else:
        P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        L = np.linalg.norm(p2 - p1)
        n = int(max(2, min(80, L / step)))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        t2, t3 = t * t, t * t * t
        seg = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                     + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)
        out.append(seg)
    if not closed:
        out.append(P[-2][None])
    return np.vstack(out)


def _arclen(c):
    d = np.linalg.norm(np.diff(c, axis=0), axis=1)
    return np.concatenate([[0], np.cumsum(d)])


def _normals(c, closed=False):
    if closed:
        g = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    else:
        g = np.gradient(c, axis=0)
    n = np.stack([-g[:, 1], g[:, 0]], 1)
    l = np.linalg.norm(n, axis=1, keepdims=True)
    l[l == 0] = 1
    return n / l


def _noise(s, rng, amp=1.0, wl=(60.0, 23.0, 9.0), w=(0.6, 0.3, 0.1)):
    """Smooth 1-D noise along arclength s (screen px)."""
    out = np.zeros_like(s)
    for L, k in zip(wl, w):
        ph = rng.uniform(0, 2 * np.pi)
        f = 2 * np.pi / (L * rng.uniform(0.8, 1.25))
        out += k * np.sin(s * f + ph)
    return amp * out


def fmt_pts(a):
    return " ".join("%.1f %.1f" % (x, y) for x, y in a)


def poly_path(a, closed=True):
    a = np.asarray(a)
    if len(a) == 0:
        return ""
    return "M" + fmt_pts(a[:1]) + " L" + fmt_pts(a[1:]) + (" Z" if closed else "")


# ----------------------------------------------------------------- strokes
def ink(pts, w=4.0, seed=0, color=INK, op=1.0, taper=(0.2, 0.25), wobble=0.55,
        pressure=0.35, closed=False, min_w=0.10, fine=False, profile=None):
    """Dip-pen stroke: returns an SVG <path> (filled polygon, never a stroke).

    w        peak width in screen px (3-5 for contour lines)
    taper    fraction of length used to swell in / thin out to a point
    pressure amount of along-stroke width modulation
    wobble   lateral hand wobble in screen px
    fine     True -> dark red, slightly transparent hairline colour
    """
    if fine:
        color, op = FINE, op * FINE_OP
    rng = np.random.RandomState(seed & 0x7FFFFFFF)
    sc = ctx["scale"]
    pts = np.asarray(pts, float)
    if closed:
        pts = np.vstack([pts, pts[:1] * 0.75 + pts[1:2] * 0.25])  # pen overlaps start
    c = catmull_rom(pts, closed=False)
    if len(c) < 3:
        return ""
    s = _arclen(c)
    total = s[-1]
    if total <= 0:
        return ""
    spx = s * sc                                     # arclength in screen px
    nrm = _normals(c)
    c = c + nrm * (_noise(spx, rng, wobble) / sc)[:, None]
    u = s / total
    t0, t1 = taper
    a = np.clip(u / max(t0, 1e-3), 0, 1)
    b = np.clip((1 - u) / max(t1, 1e-3), 0, 1)
    env = np.sin(a * np.pi / 2) ** 0.8 * np.sin(b * np.pi / 2) ** 0.8
    env = min_w + (1 - min_w) * env
    if profile is not None:
        env = env * profile(u)
    press = 1 + pressure * _noise(spx, rng, 1.0, wl=(140.0, 45.0, 17.0), w=(0.55, 0.3, 0.15))
    hw = 0.5 * w * env * np.clip(press, 0.35, 1.8) / sc
    nrm = _normals(c)
    left = c + nrm * hw[:, None]
    right = c - nrm * hw[:, None]
    poly = np.vstack([left, right[::-1]])
    op_s = "" if op >= 0.999 else ' fill-opacity="%.2f"' % op
    return '<path d="%s" fill="%s"%s/>' % (poly_path(poly), color, op_s)


def blob(pts, fill, seed=0, jitter=0.8, op=1.0, smooth=True, extra=""):
    """Flat hand-cut fill: closed smooth polygon with jittered edges."""
    rng = np.random.RandomState((seed + 7) & 0x7FFFFFFF)
    sc = ctx["scale"]
    pts = np.asarray(pts, float)
    c = catmull_rom(pts, closed=True) if smooth else _densify(pts)
    if len(c) < 3:
        return ""
    s = _arclen(np.vstack([c, c[:1]]))[:-1] * sc
    nrm = _normals(c, closed=True)
    c = c + nrm * (_noise(s, rng, jitter, wl=(80.0, 31.0, 11.0)) / sc)[:, None]
    op_s = "" if op >= 0.999 else ' fill-opacity="%.2f"' % op
    return '<path d="%s" fill="%s"%s%s/>' % (poly_path(c), fill, op_s, extra)


def _densify(pts):
    out = []
    step = 3.0 / ctx["scale"]
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        k = int(max(1, np.linalg.norm(b - a) / step))
        t = np.linspace(0, 1, k, endpoint=False)[:, None]
        out.append(a + (b - a) * t)
    return np.vstack(out)


def shape(pts, fill, seed=0, w=3.6, jitter=0.7, line=True, smooth=True, op=1.0,
          line_color=INK, gap=True):
    """Fill + inked contour.  The contour is broken into 1-2 pen strokes so it
    reads as drawn by hand, not as a sticker outline."""
    out = [blob(pts, fill, seed, jitter, op=op, smooth=smooth)]
    if line and w > 0:
        P = np.asarray(pts, float)
        if not smooth:
            P = _densify(P)[::3] if len(P) < 12 else P
        n = len(P)
        if gap and n >= 6:
            rng = np.random.RandomState(seed + 99)
            k = rng.randint(0, n)
            P = np.roll(P, -k, 0)
            h = n // 2 + rng.randint(-1, 2)
            out.append(ink(P[:h + 2], w, seed + 1, line_color, taper=(0.08, 0.12)))
            out.append(ink(np.vstack([P[h:], P[:2]]), w * 0.95, seed + 2, line_color,
                           taper=(0.12, 0.08)))
        else:
            out.append(ink(P, w, seed + 1, line_color, closed=True, taper=(0.06, 0.06)))
    return "".join(out)
