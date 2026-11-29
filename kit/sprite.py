"""Asset cache + 2.5D compositor.

A Part is any drawing (rig piece, expression head, set layer, prop) with a
semantic key.  The first time a key is needed its SVG is built, rasterised once
by rsvg-convert to a transparent PNG in assets/sprites/, and every later frame,
scene or project just warps that PNG (cv2.warpAffine) by the part's matrix.

Frames are display lists of Items:
    Part item  -> cached sprite, placed by an affine Mat (+ alpha)
    SVG item   -> live drawing (rare: shockwaves, flashes), rasterised per frame
"""
import hashlib
import json
import os
import re
import subprocess
from collections import OrderedDict

import cv2
import numpy as np

from .config import CFG, KIT_VERSION
from .ink import Mat
from .raster import RSVG, svg_doc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "assets", "sprites")
SS = 1.3                     # sprite supersample vs nominal screen density (room for push-ins)
_NUM = re.compile(r"-?\d+\.?\d*")
_D = re.compile(r'<path d="([^"]+)"(?![^>]*data-nb)')   # data-nb = clipped helper, not extent


class Part:
    __slots__ = ("key", "build", "density", "cat")

    def __init__(self, key, build, density, cat="misc"):
        """key: semantic, unique (include every parameter that changes the look)
        build(): returns SVG body in local units
        density: nominal output px per local unit (the scale the lines were inked at)"""
        self.key, self.build, self.density, self.cat = key, build, density, cat


class Item:
    __slots__ = ("part", "svg", "M", "alpha")

    def __init__(self, part=None, svg=None, M=None, alpha=1.0):
        self.part, self.svg, self.M, self.alpha = part, svg, M if M is not None else Mat(), alpha


def P(part, M=None, alpha=1.0):
    return [Item(part=part, M=M, alpha=alpha)]


def S(svg, M=None):
    return [Item(svg=svg, M=M)] if svg else []


def place(items, M):
    return [Item(i.part, i.svg, M @ i.M, i.alpha) for i in items]


def fade(items, a):
    return [Item(i.part, i.svg, i.M, i.alpha * a) for i in items]


# ------------------------------------------------------------------ cache
def _bbox(svg):
    xs, ys = [], []
    for d in _D.findall(svg):
        v = np.array(_NUM.findall(d), float)
        if len(v) >= 2:
            xs.append(v[0::2])
            ys.append(v[1::2][: len(v[0::2])])
    if not xs:
        return None
    x, y = np.concatenate(xs), np.concatenate(ys)
    return x.min(), y.min(), x.max(), y.max()


class SpriteCache:
    """Per-process LRU of decoded sprites, bounded by bytes (CV_SPRITE_MB, default 300)."""

    def __init__(self, max_mb=None):
        self.mem = OrderedDict()
        self.max_bytes = int(max_mb or os.environ.get("CV_SPRITE_MB", 300)) * 2 ** 20
        self.bytes = 0

    def path(self, part):
        h = hashlib.sha1(("%s|%s|%s" % (KIT_VERSION, part.key, round(part.density * SS, 3))).encode()).hexdigest()[:20]
        return os.path.join(ASSETS, part.cat, h)

    def get(self, part):
        k = (part.key, round(part.density, 3))
        if k in self.mem:
            self.mem.move_to_end(k)
            return self.mem[k]
        base = self.path(part)
        if os.path.exists(base + ".json") and os.path.exists(base + ".png"):
            meta = json.load(open(base + ".json"))
            img = cv2.imread(base + ".png", cv2.IMREAD_UNCHANGED)
        else:
            img, meta = self._make(part, base)
        if img is not None and img.ndim == 3 and img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
            a = img[..., 3:4].astype(np.uint16)
            img[..., :3] = (img[..., :3].astype(np.uint16) * a // 255).astype(np.uint8)   # premultiply
        v = (img, meta)
        self.mem[k] = v
        self.bytes += img.nbytes if img is not None else 0
        while self.bytes > self.max_bytes and len(self.mem) > 1:
            _, (old, _) = self.mem.popitem(last=False)
            self.bytes -= old.nbytes if old is not None else 0
        return v

    def _make(self, part, base):
        svg = part.build()
        bb = _bbox(svg)
        meta = {"key": part.key, "empty": bb is None}
        if bb is None:
            return None, meta
        d = part.density * SS
        pad = 6.0 / part.density
        x0, y0, x1, y1 = bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad
        w, h = max(1, int(np.ceil((x1 - x0) * d))), max(1, int(np.ceil((y1 - y0) * d)))
        doc = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="%.3f %.3f %.3f %.3f">%s</svg>'
               % (w, h, x0, y0, w / d, h / d, svg))
        png = subprocess.run([RSVG, "-f", "png", "-b", "none"], input=doc.encode(), stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, check=True).stdout
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
        meta.update(ox=x0, oy=y0, d=d, w=w, h=h)
        os.makedirs(os.path.dirname(base), exist_ok=True)
        tmp = base + ".%d.tmp" % os.getpid()
        cv2.imwrite(tmp + ".png", img)
        os.replace(tmp + ".png", base + ".png")
        json.dump(meta, open(tmp, "w"))
        os.replace(tmp, base + ".json")
        return img, meta


CACHE = SpriteCache()


# ------------------------------------------------------------------ compositor
# Speed notes (measured on the 2-core i5, 1080x1920):
#  * blends use cv2 in-place multiply/add on the canvas view (3.3x faster than numpy broadcasting);
#  * un-blurred layers are drawn straight onto the accumulator: 'over' is associative, so this is
#    exactly equal to compositing a separate full-frame layer, minus one 33 MB canvas + one blend;
#  * live SVG is rasterised only inside its screen bbox (the banner went 0.58 s -> ~0.05 s).
_LIVE_OTHER = re.compile(r"<(circle|ellipse|rect|polygon|polyline|line|text|image|use|filter)\b")


def over(dst, src):
    """Premultiplied src 'over' dst, in place on dst (float32 (h, w, 4), may be a view)."""
    ia = 1.0 - src[..., 3]
    cv2.multiply(dst, cv2.merge((ia, ia, ia, ia)), dst=dst)
    cv2.add(dst, src, dst=dst)
    return dst


def _draw_sprite(canvas, img, meta, M, alpha, state):
    H, W = canvas.shape[:2]
    m = M.m
    d = meta["d"]
    A = m[:2, :2] / d
    b = m[:2, :2] @ np.array([meta["ox"], meta["oy"]]) + m[:2, 2]
    b = b + A @ np.array([0.5, 0.5]) - 0.5            # pixel-centre convention
    h, w = img.shape[:2]
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) @ A.T + b
    x0, y0 = np.floor(corners.min(0)).astype(int) - 1
    x1, y1 = np.ceil(corners.max(0)).astype(int) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return
    T = np.hstack([A, (b - [x0, y0])[:, None]]).astype(np.float64)
    reg = cv2.warpAffine(img, T, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    src = cv2.multiply(reg, (alpha / 255.0,) * 4, dtype=cv2.CV_32F)
    if state["empty"]:                       # first sprite on a blank canvas: plain copy
        canvas[y0:y1, x0:x1] = src
        state["empty"] = False
        return
    over(canvas[y0:y1, x0:x1], src)


def _live_box(svgs, W, H, pad=14):
    """Screen-space bbox of live SVG items, or the full frame if it can't be bounded."""
    lo, hi = np.array([np.inf, np.inf]), np.array([-np.inf, -np.inf])
    for s, M in svgs:
        bb = _bbox(s)
        if bb is None or _LIVE_OTHER.search(s) or "stroke-width" in s:
            return 0, 0, W, H
        c = np.array([[bb[0], bb[1]], [bb[2], bb[1]], [bb[0], bb[3]], [bb[2], bb[3]]]) @ M.m[:2, :2].T + M.m[:2, 2]
        lo, hi = np.minimum(lo, c.min(0)), np.maximum(hi, c.max(0))
    x0, y0 = max(0, int(np.floor(lo[0])) - pad), max(0, int(np.floor(lo[1])) - pad)
    x1, y1 = min(W, int(np.ceil(hi[0])) + pad), min(H, int(np.ceil(hi[1])) + pad)
    return x0, y0, x1, y1


def _rasterize_live(svgs, W, H, zoom=1):
    """Live SVG -> (premultiplied float32 RGBA region, x0, y0), rendered only inside its bbox."""
    x0, y0, x1, y1 = _live_box(svgs, W, H)
    if x1 <= x0 or y1 <= y0:
        return None, 0, 0
    w, h = x1 - x0, y1 - y0
    body = "".join('<g transform="%s">%s</g>' % (M.svg(), s) for s, M in svgs)
    doc = ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="%d %d %d %d">%s</svg>'
           % (w, h, x0, y0, w, h, body))
    png = subprocess.run([RSVG, "-z", str(zoom), "-f", "png", "-b", "none"], input=doc.encode(),
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True).stdout
    img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
    if zoom > 1:
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    img[..., :3] *= img[..., 3:4]
    return img, x0, y0


def _draw_items(canvas, items, pre, state):
    """Draw a display list onto canvas (premultiplied float32 RGBA) in order."""
    H, W = canvas.shape[:2]
    pending = []

    def flush():
        img, x0, y0 = _rasterize_live(pending, W, H)
        if img is not None:
            over(canvas[y0:y0 + img.shape[0], x0:x0 + img.shape[1]], img)
            state["empty"] = False
        pending.clear()

    for it in items:
        M = pre @ it.M if pre is not None else it.M
        if it.svg is not None:
            pending.append((it.svg, M))
            continue
        if pending:
            flush()
        img, meta = CACHE.get(it.part)
        if img is None or it.alpha <= 0.003:
            continue
        _draw_sprite(canvas, img, meta, M, it.alpha, state)
    if pending:
        flush()


def _layer_sigma(blur):
    return blur * CFG.VIEW ** 0.5


def render_layer(items, W=None, H=None, blur=0.0, scale=1.0):
    """Items -> premultiplied float32 RGBA (H, W, 4).  Blurred layers are composited
    at reduced resolution (they are soft anyway), blurred there, then upscaled.
    scale < 1: W, H are already the reduced canvas size and matrices are pre-scaled (draft)."""
    W = W or CFG.W
    H = H or CFG.H
    sig = _layer_sigma(blur) * scale
    f = 4 if sig >= 6 else (2 if sig >= 2.5 else 1)
    w, h = W // f, H // f
    k = scale / f
    pre = Mat.S(k) if k != 1 else None
    canvas = np.zeros((h, w, 4), np.float32)
    _draw_items(canvas, items, pre, {"empty": True})
    if sig > 0:
        canvas = cv2.GaussianBlur(canvas, (0, 0), sig / f)
    if f > 1:
        canvas = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_LINEAR)
    return canvas


def compose(layers, W=None, H=None, bg=(0.09, 0.05, 0.04), scale=1.0):
    """layers: [(items, blur)] back to front -> RGB float32.
    scale < 1 renders the same sprites at reduced size (draft mode: 0.5 -> ~4x fewer pixels)."""
    W = int(round((W or CFG.W) * scale))
    H = int(round((H or CFG.H) * scale))
    pre = Mat.S(scale) if scale != 1 else None
    acc, state = None, {"empty": True}
    for items, blur in layers:
        if not items:
            continue
        if _layer_sigma(blur) > 0:
            lay = render_layer(items, W, H, blur, scale)
            if acc is None:
                acc = lay
            else:
                over(acc, lay)
            state["empty"] = False
        else:                                # sharp layer: draw straight onto the accumulator
            if acc is None:
                acc = np.zeros((H, W, 4), np.float32)
            _draw_items(acc, items, pre, state)
    if acc is None:
        return np.zeros((H, W, 3), np.float32) + np.float32(bg)
    # rgb + bg * (1 - a) as one 3x5 colour matrix pass (one full-frame op instead of four)
    r, g, b = bg
    T = np.float32([[1, 0, 0, -r, r], [0, 1, 0, -g, g], [0, 0, 1, -b, b]])
    return cv2.transform(acc, T)
