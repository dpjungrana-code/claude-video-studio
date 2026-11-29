"""Texture marks: short ticks, dots, rows of dashes, cracks.  Never long hatching."""
import numpy as np

from .ink import ink, blob, ctx
from .palette import INK, FINE, FINE_OP


def inside(poly, pts):
    """Vectorised point-in-polygon (ray casting)."""
    poly = np.asarray(poly, float)
    pts = np.atleast_2d(np.asarray(pts, float))
    x, y = pts[:, 0], pts[:, 1]
    res = np.zeros(len(pts), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cond = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
        res ^= cond
        j = i
    return res


def ticks(centers, length=7.0, angle=0.0, w=1.7, seed=0, fine=True, color=INK, op=1.0,
          spread=18.0, bend=0.25):
    """Short tapered tick marks (pores, creases, fabric nap).  length/w in px."""
    rng = np.random.RandomState(seed)
    sc = ctx["scale"]
    out = []
    centers = np.atleast_2d(np.asarray(centers, float))
    angs = np.broadcast_to(np.asarray(angle, float), (len(centers),))
    for i, (c, a) in enumerate(zip(centers, angs)):
        aa = np.radians(a + rng.uniform(-spread, spread))
        L = length * rng.uniform(0.7, 1.2) / sc
        d = np.array([np.cos(aa), np.sin(aa)])
        n = np.array([-d[1], d[0]])
        p0 = c - d * L / 2
        p2 = c + d * L / 2
        p1 = c + n * L * bend * rng.uniform(-1, 1)
        out.append(ink([p0, p1, p2], w * rng.uniform(0.8, 1.15), seed * 31 + i,
                       color, op, taper=(0.35, 0.5), wobble=0.15, pressure=0.1, fine=fine))
    return "".join(out)


def dots(centers, r=1.3, seed=0, fine=True, color=INK, op=1.0):
    rng = np.random.RandomState(seed)
    sc = ctx["scale"]
    col, o = (FINE, FINE_OP * op) if fine else (color, op)
    out = []
    for c in np.atleast_2d(np.asarray(centers, float)):
        rr = r * rng.uniform(0.7, 1.3) / sc
        th = np.linspace(0, 2 * np.pi, 7, endpoint=False)
        p = c + np.stack([np.cos(th) * rr, np.sin(th) * rr * rng.uniform(0.7, 1.0)], 1)
        out.append(blob(p, col, rng.randint(1 << 30), 0.2, op=o))
    return "".join(out)


def scatter(poly, n, seed=0, margin=0.0):
    """n random points inside polygon (deterministic)."""
    poly = np.asarray(poly, float)
    rng = np.random.RandomState(seed)
    lo, hi = poly.min(0), poly.max(0)
    pts = []
    tries = 0
    while len(pts) < n and tries < 40:
        cand = rng.uniform(lo, hi, size=(n * 3, 2))
        ok = cand[inside(poly, cand)]
        pts.extend(list(ok))
        tries += 1
    return np.array(pts[:n]) if pts else np.zeros((0, 2))


def dash_rows(poly, spacing=10.0, dash=7.0, gap=6.0, angle=0.0, w=1.5, seed=0,
              color=INK, op=1.0, fine=True, curve=0.0, density=1.0):
    """Rows of short dashes clipped to a polygon: wool nap, hair texture."""
    rng = np.random.RandomState(seed)
    sc = ctx["scale"]
    poly = np.asarray(poly, float)
    a = np.radians(angle)
    d = np.array([np.cos(a), np.sin(a)])
    n = np.array([-d[1], d[0]])
    rel = poly - poly.mean(0)
    us, vs = rel @ d, rel @ n
    sp, ds, gp = spacing / sc, dash / sc, gap / sc
    out = []
    k = 0
    v = vs.min() + sp * 0.5
    while v < vs.max():
        u = us.min() + rng.uniform(0, ds + gp)
        while u < us.max():
            L = ds * rng.uniform(0.6, 1.15)
            mid = poly.mean(0) + d * (u + L / 2) + n * (v + rng.uniform(-0.15, 0.15) * sp)
            if rng.rand() < density and inside(poly, mid[None])[0]:
                bend = n * curve * L
                p0 = mid - d * L / 2
                p2 = mid + d * L / 2
                out.append(ink([p0, mid + bend, p2], w * rng.uniform(0.75, 1.2), seed * 97 + k,
                               color, op, taper=(0.35, 0.45), wobble=0.1, pressure=0.1,
                               fine=fine))
                k += 1
            u += L + gp * rng.uniform(0.7, 1.4)
        v += sp
    return "".join(out)


def cracks(start, direction=0.0, length=80.0, seed=0, branches=2, w=1.6, fine=True,
           color=INK, op=1.0):
    """Jagged hairline crack with short branches (paving, concrete)."""
    rng = np.random.RandomState(seed)
    sc = ctx["scale"]
    out = []

    def walk(p, ang, L, depth, k):
        pts = [np.array(p, float)]
        n = max(3, int(L / 9))
        for i in range(n):
            ang += rng.uniform(-35, 35)
            stp = L / n / sc
            pts.append(pts[-1] + stp * np.array([np.cos(np.radians(ang)), np.sin(np.radians(ang))]))
            if depth > 0 and rng.rand() < 0.22:
                walk(pts[-1], ang + rng.choice([-1, 1]) * rng.uniform(30, 60), L * 0.4, depth - 1,
                     k * 7 + i)
        out.append(ink(pts, w * (1.0 if depth else 0.7), seed * 13 + k, color, op,
                       taper=(0.15, 0.6), wobble=0.2, pressure=0.45, fine=fine))

    walk(start, direction, length, branches, 1)
    return "".join(out)
