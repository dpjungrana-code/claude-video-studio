"""Documentary + 2.5D motion-card kit: real photos/clips, document callouts and fresh
frame-by-frame animations, 1920x1080 @ 24 fps, numpy / OpenCV / Pillow only.

Everything is drawn in the channel palette (kit/palette.py).  Static pieces (text, icons,
cards, backgrounds) are built once per process and cached; per frame they are only
warped (affine or perspective = the 2.5D tilt) and composited, so a frame costs ~40-120 ms.

  render(scene, t, f, media)  -> float32 RGB (H, W, 3) frame for local time t of a scene
  RENDERERS                   scene types (see below); SFX_CUES: their default sound cues
  burn_caption(img, text, a)  Nepali/English/Japanese caption, lower third (font runs)
  doc_finish(img, f)          light documentary finish (warm tone, vignette, luma grain)
  sfx(kind, seed), music_bed(dur)   procedural sounds (48 kHz stereo float)

Scene types (scene = {"type", "dur", "p": {...}, "i", "cues": {name: local_s}}):
  photo  clip  title  statement  numbered  news_highlight  keyword_spotlight
  omr_animation  exam_checklist  calendar_countdown
Content stays above SAFE (78 % of H); captions live below it.
"""
import functools
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from . import palette as PAL
from .caption import font_path, caption_metrics, res_scale

# Layout is written in DESIGN units (1920 x 1080, as below).  Output can be 1080p or native 4K:
# every sprite is drawn at density K = output width / 1920 (fonts, strokes, radii, padding,
# blur) and the compositor maps design units -> output pixels, so nothing is upscaled.
W, H, FPS = 1920, 1080, 24
RES = {"1080p": (1920, 1080), "4k": (3840, 2160)}
OW, OH = RES.get(os.environ.get("DOC_RES", "1080p"), RES["1080p"])     # output pixels
K = res_scale(OW)
SAFE = 0.78 * H
CAP_Y = 0.875
SR = 48000
cv2.setNumThreads(1)                      # one process per core does the parallelism


# ====================================================================== colours
def hx(s):
    s = s.lstrip("#")
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def fl(s):
    return np.array(hx(s), np.float32) / 255.0


mix = PAL.mix
INK, CREAM, CRIMSON, GOLD, COBALT = PAL.INK, PAL.CREAM, PAL.CRIMSON, PAL.GOLD, PAL.COBALT
SHADOW, SKY, LILAC, SKIN = PAL.SHADOW, PAL.SKY, PAL.LILAC, PAL.SKIN
YELLOW = "#ffe21a"                         # caption / highlighter yellow (locked caption colour)
NIGHT = mix(INK, SHADOW, 0.30)
PAPER = CREAM
PAPER_D = mix(CREAM, SHADOW, 0.16)
RULE = mix(CREAM, SHADOW, 0.32)
TEXT = mix(INK, SHADOW, 0.15)
GREEN = mix(COBALT, GOLD, 0.55)            # "ok" tick colour, a mix of the locked tones
WOOD, WOOD_D = PAL.WOOD, PAL.WOOD_D


# ====================================================================== fonts + text
JP_FONTS = [
    ("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", 0),
    ("/System/Library/Fonts/ヒラギノ角ゴシック W7.ttc", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),       # apt: fonts-noto-cjk (JP = 0)
    ("/usr/share/fonts/opentype/noto/NotoSansCJKjp-Bold.otf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansJP-Bold.ttf", 0),
    ("/Library/Fonts/Arial Unicode.ttf", 0),
]
LAT_FONTS = [
    ("/System/Library/Fonts/Kohinoor.ttc", 3),                         # has Latin
    ("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf", 0),           # apt: fonts-noto-core
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
]


def _first(cands):
    for p, i in cands:
        if os.path.exists(p):
            return p, i
    return None


def _regular(path, idx):
    if path.endswith("Kohinoor.ttc"):
        return path, 1                                                 # Medium reads well small
    for a, b in (("-Bold", "-Regular"), ("Bold", "Regular")):
        q = path.replace(a, b)
        if q != path and os.path.exists(q):
            return q, 0
    return path, idx


@functools.lru_cache(maxsize=256)
def font(kind, size):
    """kind: dev (bold) | devr (regular) | lat | latr | jp"""
    if not features.check("raqm"):
        raise RuntimeError("Pillow has no Raqm: Devanagari would render broken "
                           "(Linux: apt-get install libraqm0 libfribidi0; Mac: use .tools python)")
    dev = font_path()
    if kind == "dev":
        p, i = dev
    elif kind == "devr":
        p, i = _regular(*dev)
    elif kind in ("lat", "latr"):
        p, i = _first(LAT_FONTS) or dev
        if kind == "latr":
            p, i = _regular(p, i)
    else:
        p, i = _first(JP_FONTS) or dev
    return ImageFont.truetype(p, size, index=i, layout_engine=ImageFont.Layout.RAQM)


def _kind(ch):
    o = ord(ch)
    if 0x3000 <= o <= 0x30FF or 0x3400 <= o <= 0x9FFF or 0xFF00 <= o <= 0xFFEF or 0x31F0 <= o <= 0x31FF:
        return "jp"
    if 0x0900 <= o <= 0x097F or 0xA8E0 <= o <= 0xA8FF or o in (0x200C, 0x200D, 0x0964, 0x0965):
        return "dev"
    if ch == " ":
        return None
    return "lat"


def runs(text):
    """Split text into (segment, kind) runs so each script gets a font that has its glyphs."""
    out = []
    for ch in text:
        k = _kind(ch)
        if k is None:
            k = out[-1][1] if out else "dev"
        if out and out[-1][1] == k:
            out[-1][0] += ch
        else:
            out.append([ch, k])
    return [(s, k) for s, k in out]


_DINGBAT = __import__("re").compile("[\u2700-\u27bf\u2610-\u2612]")


def premult(rgba_u8):
    a = rgba_u8.astype(np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]
    return a


def dw(spr):
    """Sprite width in design units."""
    return spr.shape[1] / K


def dh(spr):
    return spr.shape[0] / K


@functools.lru_cache(maxsize=1024)
def _text(spans, size, bold, stroke, stroke_col, shadow):
    """size / stroke / shadow in design px; rendered at density K (native 4K glyphs)."""
    if K != 1:
        size, stroke, shadow = size * K, int(round(stroke * K)), int(round(shadow * K))
    segs = []
    for txt, col in spans:
        for r, k in runs(txt):
            segs.append((r, k, col))
    fk = {"dev": "dev" if bold else "devr", "lat": "lat" if bold else "latr", "jp": "jp"}
    fonts = {k: font(fk[k], int(size * (0.9 if k == "jp" else 1.0))) for k in fk}
    asc = max(f.getmetrics()[0] for f in fonts.values())
    desc = max(f.getmetrics()[1] for f in fonts.values())
    wid = [fonts[k].getlength(r, **({"language": "ne"} if k == "dev" else {})) for r, k, _ in segs]
    pad = stroke + int(6 * K) + shadow * 2
    w, h = int(sum(wid) + 2 * pad + 2), int(asc + desc + 2 * pad)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    base = pad + asc

    def draw(dx, dy, fill_fn, st):
        x = pad
        for (r, k, col), wd in zip(segs, wid):
            kw = dict(font=fonts[k], anchor="ls")
            if k == "dev":
                kw["language"] = "ne"
            if st:
                kw.update(stroke_width=st, stroke_fill=fill_fn(col))
            d.text((x + dx, base + dy), r, fill=fill_fn(col), **kw)
            x += wd

    if shadow:
        draw(shadow, shadow * 1.3, lambda c: hx(INK) + (150,), stroke)
    if stroke:
        draw(0, 0, lambda c: hx(stroke_col) + (255,), stroke)
    draw(0, 0, lambda c: hx(c) + (255,), 0)
    return premult(np.asarray(im))


def text(s, size=60, color=CREAM, bold=True, stroke=0, stroke_col=INK, shadow=0):
    """Text sprite (premultiplied float RGBA).  `s` = str or [(str, colour), ...]."""
    spans = ((s, color),) if isinstance(s, str) else tuple((a, b) for a, b in s)
    spans = tuple((_DINGBAT.sub("", a), b) for a, b in spans)
    return _text(spans, int(size), bool(bold), int(stroke), stroke_col, int(shadow))


def text_fit(s, size, max_w, **kw):
    while True:
        spr = text(s, size, **kw)
        if dw(spr) <= max_w or size <= 18:
            return spr
        size = int(size * 0.92)


def wrap(s, size, max_w, bold=True):
    """Greedy word wrap -> list of lines that fit max_w at this size."""
    lines, cur = [], ""
    for wd in s.split():
        trial = (cur + " " + wd).strip()
        if cur and dw(text(trial, size, bold=bold)) > max_w:
            lines.append(cur)
            cur = wd
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


# ====================================================================== sprites / surfaces
def surf(w, h):
    """uint8 premultiplied RGBA drawing surface, w x h DESIGN units at density K
    (cv2 LINE_AA works on 8-bit only).  rrect/poly/line/circle/paste take design units."""
    return np.zeros((int(h * K), int(w * K), 4), np.uint8)


def _th(th):
    return th if th < 0 else max(1, int(round(th * K)))


def c4(col, a=255):
    r, g, b = hx(col)
    return (r * a // 255, g * a // 255, b * a // 255, a)


def to_f(s):
    return s.astype(np.float32) / 255.0


def paste(dst, src, x, y):
    """Premultiplied over at design position (x, y) (both float RGBA, same density)."""
    x, y = x * K, y * K
    h, w = src.shape[:2]
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(dst.shape[1], int(x) + w), min(dst.shape[0], int(y) + h)
    if x1 <= x0 or y1 <= y0:
        return dst
    s = src[y0 - int(y):y1 - int(y), x0 - int(x):x1 - int(x)]
    d = dst[y0:y1, x0:x1]
    d *= (1 - s[..., 3:4])
    d += s
    return dst


def rrect(s, x0, y0, x1, y1, r, col, a=255, th=-1):
    x0, y0, x1, y1, r = int(x0 * K), int(y0 * K), int(x1 * K), int(y1 * K), int(max(1, r * K))
    th = _th(th)
    cc = c4(col, a)
    if th < 0:
        cv2.rectangle(s, (x0 + r, y0), (x1 - r, y1), cc, -1, cv2.LINE_AA)
        cv2.rectangle(s, (x0, y0 + r), (x1, y1 - r), cc, -1, cv2.LINE_AA)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(s, (cx, cy), r, cc, -1, cv2.LINE_AA)
    else:
        for p, q in (((x0 + r, y0), (x1 - r, y0)), ((x0 + r, y1), (x1 - r, y1)),
                     ((x0, y0 + r), (x0, y1 - r)), ((x1, y0 + r), (x1, y1 - r))):
            cv2.line(s, p, q, cc, th, cv2.LINE_AA)
        for (cx, cy), ang in (((x0 + r, y0 + r), 180), ((x1 - r, y0 + r), 270),
                              ((x0 + r, y1 - r), 90), ((x1 - r, y1 - r), 0)):
            cv2.ellipse(s, (cx, cy), (r, r), ang, 0, 90, cc, th, cv2.LINE_AA)
    return s


def poly(s, pts, col, a=255, th=-1):
    p = np.round(np.asarray(pts, np.float64) * (16 * K)).astype(np.int32).reshape(-1, 1, 2)
    th = _th(th)
    if th < 0:
        cv2.fillPoly(s, [p], c4(col, a), cv2.LINE_AA, shift=4)
    else:
        cv2.polylines(s, [p], False, c4(col, a), th, cv2.LINE_AA, shift=4)
    return s


def line(s, p, q, col, th, a=255):
    f = 16 * K
    cv2.line(s, (int(p[0] * f), int(p[1] * f)), (int(q[0] * f), int(q[1] * f)), c4(col, a), _th(int(th)),
             cv2.LINE_AA, shift=4)
    return s


def circle(s, c, r, col, a=255, th=-1):
    f = 16 * K
    cv2.circle(s, (int(c[0] * f), int(c[1] * f)), int(r * f), c4(col, a), _th(int(th)), cv2.LINE_AA, shift=4)


def ell(s, c, axes, rot, start, end, col, th, a=255):
    """Elliptic arc (design units) on a surf."""
    cv2.ellipse(s, (int(c[0] * K), int(c[1] * K)), (int(axes[0] * K), int(axes[1] * K)), rot, start, end,
                c4(col, a), _th(int(th)), cv2.LINE_AA)
    return s


def arc(s, c, r, start, end, col, th, rot=0.0, a=255):
    return ell(s, c, (r, r), rot, start, end, col, th, a)
    return s


def with_shadow(spr, blur=16, op=0.45, dx=10, dy=16):
    """Sprite + soft drop shadow baked in (bigger canvas).  Returns (sprite, ox, oy) offset of
    the original's top-left inside the new sprite."""
    blur, dx, dy = blur * K, int(round(dx * K)), int(round(dy * K))
    pad = int(blur * 2.2) + max(abs(dx), abs(dy))
    h, w = spr.shape[:2]
    out = np.zeros((h + 2 * pad, w + 2 * pad, 4), np.float32)
    a = np.zeros(out.shape[:2], np.float32)
    a[pad + dy:pad + dy + h, pad + dx:pad + dx + w] = spr[..., 3]
    a = cv2.GaussianBlur(a, (0, 0), blur) * op
    out[..., :3] = fl(mix(INK, SHADOW, 0.3))[None, None, :] * a[..., None]
    out[..., 3] = a
    paste(out, spr, pad / K, pad / K)
    return out, pad / K, pad / K


# ====================================================================== compositing
def T(x, y):
    return np.array([[1, 0, x], [0, 1, y], [0, 0, 1]], np.float64)


def R(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float64)


def Sc(sx, sy=None):
    return np.array([[sx, 0, 0], [0, sx if sy is None else sy, 0], [0, 0, 1]], np.float64)


def _region(canvas, corners):
    x0 = max(0, int(math.floor(corners[:, 0].min())) - 1)
    y0 = max(0, int(math.floor(corners[:, 1].min())) - 1)
    x1 = min(canvas.shape[1], int(math.ceil(corners[:, 0].max())) + 2)
    y1 = min(canvas.shape[0], int(math.ceil(corners[:, 1].max())) + 2)
    return x0, y0, x1, y1


def _over(canvas, x0, y0, x1, y1, warped, alpha, mode):
    if warped.dtype == np.uint8:
        warped = warped.astype(np.float32) * (1 / 255.0)
    if alpha < 1:
        warped = warped * alpha
    d = canvas[y0:y1, x0:x1]
    a = warped[..., 3:4]
    if mode == "mul":                       # highlighter: multiply by the marker colour
        d *= (1 - a) + warped[..., :3]
    elif mode == "add":
        d += warped[..., :3]
    else:
        d *= (1 - a)
        d += warped[..., :3]


def blit_M(canvas, spr, M, alpha=1.0, mode="over", fast=False):
    """Composite sprite with a 3x3 affine (sprite px -> screen px)."""
    if alpha <= 0.003:
        return canvas
    h, w = spr.shape[:2]
    cs = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ M.T
    x0, y0, x1, y1 = _region(canvas, cs)
    if x1 <= x0 or y1 <= y0:
        return canvas
    M2 = (T(-x0, -y0) @ M)[:2]
    warped = cv2.warpAffine(spr, M2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    _over(canvas, x0, y0, x1, y1, warped, alpha, mode)
    return canvas


def blit(canvas, spr, x, y, s=1.0, rot=0.0, alpha=1.0, anchor=(0.5, 0.5), cam=None, depth=1.0, mode="over"):
    """Place a sprite at design (x, y); output pixels = design * K."""
    h, w = spr.shape[0] / K, spr.shape[1] / K
    M = T(x, y) @ R(rot) @ Sc(s) @ T(-anchor[0] * w, -anchor[1] * h)
    if cam is not None:
        M = cam.M(depth) @ M
    if K != 1:
        M = Sc(K) @ M @ Sc(1 / K)
    return blit_M(canvas, spr, M, alpha, mode)


def TK(x, y):
    """Translate by design units inside a density-K sprite (for Hm @ TK(...))."""
    return T(x * K, y * K)


def to_design(Hm, x, y):
    """Design-space screen point of design point (x, y) of a sprite mapped by homography Hm."""
    q = Hm @ np.array([x * K, y * K, 1.0])
    return q[0] / q[2] / K, q[1] / q[2] / K


def blit_H(canvas, spr, Hm, alpha=1.0, mode="over"):
    """Composite sprite with a 3x3 homography (sprite px -> screen px)."""
    if alpha <= 0.003:
        return canvas
    h, w = spr.shape[:2]
    cs = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float64) @ Hm.T
    cs = cs[:, :2] / cs[:, 2:3]
    x0, y0, x1, y1 = _region(canvas, cs)
    if x1 <= x0 or y1 <= y0:
        return canvas
    H2 = T(-x0, -y0) @ Hm
    warped = cv2.warpPerspective(spr, H2, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    _over(canvas, x0, y0, x1, y1, warped, alpha, mode)
    return canvas


def plane(w, h, cx, cy, width, rx=0.0, ry=0.0, rz=0.0, f=2200.0, cam=None, depth=1.0):
    """Homography for a flat w x h sprite shown `width` px wide at (cx, cy), tilted rx/ry/rz
    degrees in 3D (perspective focal f) = the 2.5D card look."""
    s = width / w
    hw, hh = w * s / 2, h * s / 2
    pts = np.array([[-hw, -hh, 0], [hw, -hh, 0], [hw, hh, 0], [-hw, hh, 0]], np.float64)
    a, b, c = map(math.radians, (rx, ry, rz))
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Ry = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Rz = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    P = pts @ (Rz @ Ry @ Rx).T
    z = f + P[:, 2]
    dst = np.stack([cx + P[:, 0] * f / z, cy + P[:, 1] * f / z], 1)
    if cam is not None:
        dst = (np.c_[dst, np.ones(4)] @ cam.M(depth).T)[:, :2]
    dst = dst * K                                     # design -> output pixels
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    return cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32)).astype(np.float64)


# ====================================================================== motion
def clamp01(x):
    return 0.0 if x <= 0 else 1.0 if x >= 1 else float(x)


def sm(x):
    x = clamp01(x)
    return x * x * (3 - 2 * x)


def glide(x):
    x = clamp01(x)
    return x * x * x * (x * (6 * x - 15) + 10)


def back(x, k=1.70158):
    """Ease-out with overshoot (pops)."""
    x = clamp01(x) - 1
    return 1 + (k + 1) * x ** 3 + k * x ** 2


def lerp(a, b, t):
    return a + (b - a) * t


def kick(dt, amp=16.0, frames=8):
    """Impact shake (sign flips every frame, gone in `frames`)."""
    k = int(dt * FPS)
    if dt < 0 or k >= frames:
        return 0.0, 0.0
    e = amp * (1 - k / frames) ** 2
    return e * (1 if k % 2 else -1), e * 0.6 * (1 if k % 3 else -1)


class Cam:
    """2.5D camera: slow zoom about a focus point + pan; depth scales the parallax
    (0 = far background, 1 = card plane, >1 = foreground)."""

    def __init__(self, z=1.0, fx=W / 2, fy=H * 0.42, px=0.0, py=0.0, shake=(0.0, 0.0)):
        self.z, self.fx, self.fy, self.px, self.py, self.shake = z, fx, fy, px, py, shake

    def M(self, depth=1.0):
        z = 1 + (self.z - 1) * depth
        px = self.px * depth + self.shake[0]
        py = self.py * depth + self.shake[1]
        return np.array([[z, 0, (1 - z) * self.fx + px], [0, z, (1 - z) * self.fy + py], [0, 0, 1]], np.float64)


def drift_cam(c, z0=1.0, z1=1.05, pan=(14, -8), fx=W / 2, fy=H * 0.42):
    g = glide(c.t / max(c.T, 0.1))
    return Cam(lerp(z0, z1, g), fx, fy, pan[0] * (g - 0.5) * 2, pan[1] * (g - 0.5) * 2)


# ====================================================================== backgrounds + light
@functools.lru_cache(maxsize=4)
def background(kind="night", seed=3):
    """Full-frame (OH, OW, 3) float backdrop, cached.  night | cobalt | paper | desk"""
    yy, xx = np.mgrid[0:OH, 0:OW].astype(np.float32)
    if K != 1:
        yy /= K
        xx /= K
    rng = np.random.RandomState(seed)
    r = np.sqrt(((xx - W * 0.5) / (W * 0.62)) ** 2 + ((yy - H * 0.40) / (H * 0.75)) ** 2)
    if kind in ("night", "cobalt"):
        c0 = fl(mix(SHADOW, INK, 0.35) if kind == "night" else mix(COBALT, SHADOW, 0.35))
        c1 = fl(mix(INK, SHADOW, 0.10) if kind == "night" else mix(COBALT, INK, 0.62))
        k = np.clip(r, 0, 1)[..., None] ** 1.3
        img = c0 * (1 - k) + c1 * k
    elif kind == "paper":
        img = np.ones((OH, OW, 3), np.float32) * fl(PAPER)
        img *= (1 - 0.10 * np.clip(r, 0, 1.2)[..., None] ** 2)
    else:                                                   # desk: top-down warm planks
        img = np.ones((OH, OW, 3), np.float32) * fl(WOOD)
        for k, y in enumerate(range(-40, H + 200, 190)):
            y0, y3, y190 = int(y * K), int((y + 3) * K), int((y + 190) * K)
            img[max(0, y0):max(0, y3)] = fl(WOOD_D)
            img[max(0, y3):max(0, y190)] *= 1 + 0.04 * ((k % 3) - 1)
        grain = cv2.GaussianBlur(rng.normal(0, 1, (H // 4, W)).astype(np.float32), (0, 0), sigmaX=18, sigmaY=1.0)
        img *= 1 + 0.05 * cv2.resize(grain, (OW, OH))[..., None]
        img *= (1 - 0.16 * np.clip(r, 0, 1.3)[..., None] ** 2)
    n = cv2.GaussianBlur(rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32), (0, 0), 1.2)
    img *= 1 + 0.018 * cv2.resize(n, (OW, OH))[..., None]
    return np.ascontiguousarray(img, np.float32)


@functools.lru_cache(maxsize=4)
def _dot(r=5):
    k = 4 * r + 1
    yy, xx = np.mgrid[0:k, 0:k].astype(np.float32) - 2 * r
    return np.exp(-(xx * xx + yy * yy) / (2 * r * r * 0.35))[..., None]


def dust(canvas, t, n=36, seed=1, op=0.10, col=CREAM):
    """Slow floating specks in the projector light (cheap: integer splats)."""
    rng = np.random.RandomState(seed)
    x0, y0 = rng.uniform(0, W, n), rng.uniform(0, SAFE, n)
    vx, vy = rng.uniform(-14, 14, n), rng.uniform(-10, -3, n)
    rs = rng.randint(2, 6, n)
    c = fl(col)
    for i in range(n):
        x = int(((x0[i] + vx[i] * t) % W) * K)
        y = int(((y0[i] + vy[i] * t) % H) * K)
        d = _dot(max(1, int(rs[i] * K)))
        k = d.shape[0]
        ya, xa = y - k // 2, x - k // 2
        if 0 <= ya and ya + k <= OH and 0 <= xa and xa + k <= OW:
            fl_ = op * (0.6 + 0.4 * math.sin(t * 1.3 + i))
            canvas[ya:ya + k, xa:xa + k] += d * c * fl_
    return canvas


@functools.lru_cache(maxsize=8)
def _spot_mask(cx, cy, rx, ry):
    yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4
    m = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    return cv2.resize(m, (OW, OH))[..., None]


def spotlight(canvas, cx, cy, rx=520, ry=420, dark=0.55, warm=0.10):
    m = _spot_mask(int(cx) // 8 * 8, int(cy) // 8 * 8, int(rx), int(ry))
    canvas *= (1 - dark) + dark * m
    canvas += fl(GOLD) * (warm * m)
    return canvas


TINT = np.array([1.025, 1.0, 0.965], np.float32)
LIFT = np.array([0.020, 0.012, 0.006], np.float32)


@functools.lru_cache(maxsize=2)
def _vignette(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
    return (1 - 0.30 * np.clip(r - 0.35, 0, None) ** 1.6).astype(np.float32)


@functools.lru_cache(maxsize=2)
def _finish_static(h, w):
    vig = _vignette(h, w)
    mul = vig[..., None] * TINT
    add = np.array([0.020, 0.012, 0.006], np.float32)[None, None, :] * np.ones((h, w, 1), np.float32)
    return mul.astype(np.float32), add.astype(np.float32)


@functools.lru_cache(maxsize=2)
def _grain(h, w, k=6):
    rng = np.random.RandomState(77)
    return [cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 0.7) for _ in range(k)]


def doc_finish(img, f, grain=0.022, strength=1.0):
    """Warm tone, lifted blacks, vignette, luma grain (in place, float RGB)."""
    hh, ww = img.shape[:2]
    if ww <= 1920:                                 # 1080p: precomputed full planes (fastest)
        mul, add = _finish_static(hh, ww)
        if strength >= 1:
            cv2.multiply(img, mul, dst=img)
            cv2.add(img, add, dst=img)
        else:
            img[:] = img * (1 + (mul - 1) * strength) + add * strength
        g = _grain(hh, ww)[f % 6] * grain
    else:                                          # 4K: one (H, W) plane + vectors, no 200 MB planes
        vig = _vignette(hh, ww)[..., None]
        if strength >= 1:
            img *= vig
            img *= TINT
            img += LIFT
        else:
            img[:] = img * (1 + (vig * TINT - 1) * strength) + LIFT * strength
        # grain lives at design res: same grain size relative to the frame as at 1080p
        g = cv2.resize(_grain(H, W)[f % 6], (ww, hh), interpolation=cv2.INTER_LINEAR) * grain
    img += g[..., None]
    return img


def to_u8(img):
    return cv2.convertScaleAbs(cv2.max(img, 0.0), alpha=255.0, beta=0.5)


# ====================================================================== captions
def _cap_spans(s, emph):
    if not emph:
        return [(s, YELLOW)]
    out = []
    for wd in s.split(" "):
        latin = any(("A" <= ch <= "Z" or "a" <= ch <= "z" or "0" <= ch <= "9" or _kind(ch) == "jp") for ch in wd)
        col = CREAM if latin else YELLOW
        if out and out[-1][1] == col:
            out[-1][0] += " " + wd
        else:
            if out:
                out[-1][0] += " "
            out.append([wd, col])
    return [tuple(x) for x in out]


@functools.lru_cache(maxsize=96)
def caption_sprite(s, size=70, emph=True, max_w=int(W * 0.70)):
    """size/max_w in design px; stroke + shadow from the shared kit.caption rule."""
    spans = tuple(_cap_spans(s, emph))
    while True:
        stroke, shadow = caption_metrics(size)
        spr = _text(spans, size, True, stroke, INK, shadow)
        if dw(spr) <= max_w or size <= 40:
            return spr
        size -= 4


def burn_caption(img, s, alpha=1.0, y=CAP_Y, size=70):
    """Caption centred at y (fraction of H).  Mixed Nepali/English/Japanese safe."""
    if not s:
        return img
    spr = caption_sprite(s, size)
    return blit(img, spr, W / 2, y * H, alpha=alpha)


def caption_box(s, y=CAP_Y, size=70, px=False):
    """Caption bbox in design units (px=True: output pixels)."""
    spr = caption_sprite(s, size)
    h, w = dh(spr), dw(spr)
    b = (W / 2 - w / 2, y * H - h / 2, W / 2 + w / 2, y * H + h / 2)
    return tuple(v * K for v in b) if px else b


def burn_caption_u8(u8, s, alpha=1.0, y=CAP_Y, size=70):
    """Caption onto a uint8 RGB frame, converting only the caption band to float (cheap at 4K)."""
    if not s:
        return u8
    x0, y0, x1, y1 = caption_box(s, y, size, px=True)
    a, b = max(0, int(y0) - 4), min(u8.shape[0], int(y1) + 12)
    band = u8[a:b].astype(np.float32) * (1 / 255.0)
    spr = caption_sprite(s, size)
    M = T(u8.shape[1] / 2, y * H * K - a) @ T(-spr.shape[1] / 2, -spr.shape[0] / 2)
    blit_M(band, spr, M, alpha)
    u8[a:b] = to_u8(band)
    return u8


# ====================================================================== icons (drawn once)
@functools.lru_cache(maxsize=128)
def icon(name, size=220, col=CREAM, accent=CRIMSON):
    """Flat palette icons, drawn at 2x and box-filtered.  Returns premultiplied float RGBA."""
    S2 = size * 2                                  # design units; surf()/primitives add density K
    s = surf(S2, S2)
    u = S2 / 100.0
    th = max(2, int(5 * u))
    P = lambda x, y: (x * u, y * u)                                     # noqa: E731
    if name == "stopwatch":
        circle(s, P(50, 56), 38 * u, col)
        circle(s, P(50, 56), 31 * u, INK)
        rrect(s, 43 * u, 6 * u, 57 * u, 14 * u, 2 * u, col)
        rrect(s, 47 * u, 12 * u, 53 * u, 20 * u, 1 * u, col)
        for k in range(12):
            a = math.radians(k * 30)
            line(s, P(50 + 26 * math.sin(a), 56 - 26 * math.cos(a)),
                 P(50 + 30 * math.sin(a), 56 - 30 * math.cos(a)), col, th // 2)
    elif name == "headphones":
        ell(s, (50 * u, 55 * u), (34 * u, 36 * u), 0, 180, 360, col, int(8 * u))
        rrect(s, 10 * u, 52 * u, 28 * u, 86 * u, 7 * u, accent)
        rrect(s, 72 * u, 52 * u, 90 * u, 86 * u, 7 * u, accent)
    elif name == "note":
        rrect(s, 20 * u, 10 * u, 80 * u, 90 * u, 5 * u, col)
        for k in range(5):
            line(s, P(30, 30 + k * 12), P(70 - (k == 4) * 18, 30 + k * 12), RULE, th)
        line(s, P(28, 18), P(28, 82), accent, th // 2 + 1)
    elif name == "book":
        poly(s, [P(10, 22), P(48, 28), P(48, 88), P(10, 80)], col)
        poly(s, [P(90, 22), P(52, 28), P(52, 88), P(90, 80)], mix(col, SHADOW, 0.2))
        for k in range(4):
            line(s, P(18, 38 + k * 10), P(42, 42 + k * 10), RULE, th // 2 + 1)
            line(s, P(58, 42 + k * 10), P(82, 38 + k * 10), RULE, th // 2 + 1)
    elif name == "train":
        rrect(s, 18 * u, 12 * u, 82 * u, 78 * u, 12 * u, col)
        rrect(s, 26 * u, 22 * u, 74 * u, 46 * u, 5 * u, SKY)
        circle(s, P(34, 62), 6 * u, accent)
        circle(s, P(66, 62), 6 * u, accent)
        line(s, P(30, 80), P(20, 94), col, th)
        line(s, P(70, 80), P(80, 94), col, th)
        rrect(s, 18 * u, 50 * u, 82 * u, 53 * u, 1, accent)
    elif name == "pin":
        circle(s, P(50, 36), 26 * u, accent)
        poly(s, [P(27, 46), P(73, 46), P(50, 92)], accent)
        circle(s, P(50, 36), 10 * u, col)
    elif name in ("phone", "phone_off"):
        rrect(s, 28 * u, 6 * u, 72 * u, 94 * u, 9 * u, mix(INK, SHADOW, 0.4))
        rrect(s, 32 * u, 14 * u, 68 * u, 84 * u, 4 * u, INK if name == "phone_off" else SKY)
        rrect(s, 44 * u, 88 * u, 56 * u, 90 * u, 1, RULE)
        if name == "phone_off":
            ell(s, (50 * u, 52 * u), (12 * u, 12 * u), -90, 40, 320, accent, th)
            line(s, P(50, 36), P(50, 50), accent, th)
    elif name == "watch":
        rrect(s, 38 * u, 2 * u, 62 * u, 98 * u, 6 * u, mix(INK, WOOD_D, 0.5))
        circle(s, P(50, 50), 30 * u, GOLD)
        circle(s, P(50, 50), 25 * u, CREAM)
        for k in range(12):
            a = math.radians(k * 30)
            circle(s, P(50 + 20 * math.sin(a), 50 - 20 * math.cos(a)), 1.6 * u, INK)
    elif name == "smartwatch":
        rrect(s, 38 * u, 2 * u, 62 * u, 98 * u, 6 * u, mix(INK, SHADOW, 0.5))
        rrect(s, 22 * u, 22 * u, 78 * u, 78 * u, 14 * u, mix(INK, SHADOW, 0.6))
        rrect(s, 28 * u, 28 * u, 72 * u, 72 * u, 10 * u, COBALT)
        for k, (x, y) in enumerate(((40, 42), (60, 42), (40, 58), (60, 58))):
            circle(s, P(x, y), 6 * u, [GOLD, CRIMSON, SKY, CREAM][k])
    elif name in ("pencil", "pen"):
        if name == "pencil":
            poly(s, [P(8, 46), P(78, 46), P(78, 58), P(8, 58)], GOLD)
            poly(s, [P(78, 46), P(94, 52), P(78, 58)], mix(SKIN, CREAM, 0.4))
            poly(s, [P(90, 50.5), P(94, 52), P(90, 53.5)], INK)
            rrect(s, 2 * u, 45 * u, 12 * u, 59 * u, 2 * u, mix(CRIMSON, CREAM, 0.35))
            line(s, P(10, 52), P(78, 52), mix(GOLD, WOOD_D, 0.4), th // 2)
        else:
            rrect(s, 6 * u, 45 * u, 78 * u, 59 * u, 6 * u, COBALT)
            poly(s, [P(78, 47), P(95, 52), P(78, 57)], mix(INK, SHADOW, 0.4))
            rrect(s, 14 * u, 40 * u, 44 * u, 45 * u, 2 * u, mix(COBALT, CREAM, 0.4))
    elif name == "eraser":
        rrect(s, 14 * u, 36 * u, 86 * u, 66 * u, 6 * u, CREAM)
        rrect(s, 14 * u, 36 * u, 44 * u, 66 * u, 6 * u, COBALT)
    elif name == "check":
        poly(s, [P(12, 52), P(26, 40), P(42, 58), P(78, 16), P(92, 28), P(42, 84)], col)
    elif name == "cross":
        poly(s, [P(16, 6), P(50, 38), P(84, 6), P(94, 16), P(62, 50), P(94, 84), P(84, 94), P(50, 62),
                 P(16, 94), P(6, 84), P(38, 50), P(6, 16)], col)
    elif name == "walk":
        circle(s, P(54, 14), 9 * u, col)
        line(s, P(52, 26), P(46, 58), col, int(9 * u))
        line(s, P(46, 58), P(34, 92), col, int(8 * u))
        line(s, P(46, 58), P(62, 90), col, int(8 * u))
        line(s, P(50, 32), P(30, 50), col, int(7 * u))
        line(s, P(50, 32), P(70, 46), col, int(7 * u))
    elif name == "moon":
        circle(s, P(50, 50), 36 * u, GOLD)
        m = surf(S2, S2)
        circle(m, P(68, 36), 30 * u, CREAM)
        s[m[..., 3] > 0] = 0
    elif name == "bag":
        rrect(s, 16 * u, 30 * u, 84 * u, 92 * u, 10 * u, COBALT)
        ell(s, (50 * u, 32 * u), (18 * u, 16 * u), 0, 180, 360, COBALT, int(6 * u))
        rrect(s, 28 * u, 52 * u, 72 * u, 76 * u, 5 * u, mix(COBALT, CREAM, 0.3))
    elif name == "brain":
        for (x, y, r) in ((36, 40, 20), (60, 36, 22), (70, 58, 18), (42, 62, 20), (55, 70, 14)):
            circle(s, P(x, y), r * u, mix(SKIN, CREAM, 0.3))
        ell(s, (50 * u, 50 * u), (6 * u, 28 * u), 0, 0, 360, SKIN, th)
    elif name == "bulb":
        circle(s, P(50, 40), 28 * u, YELLOW)
        rrect(s, 38 * u, 64 * u, 62 * u, 84 * u, 4 * u, RULE)
        line(s, P(40, 72), P(60, 72), INK, th // 2)
    elif name == "warning":
        poly(s, [P(50, 6), P(96, 90), P(4, 90)], YELLOW)
        rrect(s, 46 * u, 32 * u, 54 * u, 66 * u, 3 * u, INK)
        circle(s, P(50, 77), 5 * u, INK)
    elif name == "heart":
        circle(s, P(32, 38), 22 * u, accent)
        circle(s, P(68, 38), 22 * u, accent)
        poly(s, [P(12, 46), P(88, 46), P(50, 90)], accent)
        circle(s, P(28, 32), 6 * u, mix(accent, CREAM, 0.45))
    elif name == "thumb":
        rrect(s, 30 * u, 44 * u, 82 * u, 90 * u, 10 * u, col)
        poly(s, [P(34, 48), P(44, 14), P(56, 16), P(56, 48)], col)
        rrect(s, 10 * u, 46 * u, 26 * u, 90 * u, 5 * u, accent)
        for k in range(3):
            line(s, P(60, 58 + k * 10), P(80, 58 + k * 10), RULE, th // 2 + 1)
    elif name == "bubble":
        rrect(s, 8 * u, 12 * u, 92 * u, 70 * u, 16 * u, col)
        poly(s, [P(24, 66), P(44, 66), P(20, 92)], col)
        for k in range(3):
            circle(s, P(32 + k * 18, 41), 6 * u, accent)
    elif name == "share":
        poly(s, [P(10, 86), P(18, 52), P(40, 34), P(62, 30), P(62, 12), P(94, 44), P(62, 76), P(62, 56),
                 P(42, 58), P(24, 68)], col)
    px = int(round(size * K))
    small = cv2.resize(s, (px, px), interpolation=cv2.INTER_AREA)
    return to_f(small)


# ====================================================================== cards (drawn once)
@functools.lru_cache(maxsize=32)
def paper_card(w, h, seed=5, col=PAPER, rule=False):
    s = surf(w, h)
    rrect(s, 0, 0, w - 1, h - 1, 18, col)
    out = to_f(s)
    rng = np.random.RandomState(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (h // 3 + 1, w // 3 + 1)).astype(np.float32), (0, 0), 1.0)
    n = cv2.resize(n, (out.shape[1], out.shape[0]))[..., None]
    out[..., :3] *= (1 + 0.025 * n)
    if rule:
        for y in range(160, h - 40, 64):
            ya, yb, xa, xb = int(y * K), int((y + 2) * K), int(60 * K), int((w - 60) * K)
            out[ya:yb, xa:xb, :3] = fl(RULE) * out[ya:yb, xa:xb, 3:4]
    return out


def chip(s, size=40, fg=INK, bg=GOLD, padx=26, pady=12, r=None):
    """Pill label sprite."""
    tx = text(s, size, fg)
    h, w = dh(tx), dw(tx)
    cw_, ch_ = int(w + 2 * padx), int(h + 2 * pady)
    S_ = surf(cw_, ch_)
    rrect(S_, 0, 0, cw_ - 1, ch_ - 1, r or (h + 2 * pady) // 2, bg)
    out = to_f(S_)
    return paste(out, tx, padx, pady)


@functools.lru_cache(maxsize=32)
def stamp(s, size=110, col=CRIMSON, sub=None):
    """Rubber stamp: double outline + text, slightly worn."""
    tx = text(s, size, col)
    st = text(sub, int(size * 0.42), col) if sub else None
    h = int(dh(tx) + (dh(st) if st is not None else 0) + 40)
    w = int(max(dw(tx), dw(st) if st is not None else 0) + 70)
    S_ = surf(w, h)
    rrect(S_, 4, 4, w - 5, h - 5, 22, col, th=9)
    rrect(S_, 18, 18, w - 19, h - 19, 14, col, th=3)
    out = to_f(S_)
    paste(out, tx, (w - dw(tx)) // 2, 18)
    if st is not None:
        paste(out, st, (w - dw(st)) // 2, 18 + dh(tx) - 18)
    rng = np.random.RandomState(len(s))
    worn = cv2.resize((rng.uniform(0, 1, (h // 6 + 1, w // 6 + 1)) > 0.18).astype(np.float32),
                      (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
    worn = cv2.GaussianBlur(worn, (0, 0), 1.2 * K)[..., None]
    return out * (0.25 + 0.75 * worn)


# ====================================================================== media
_PHOTO = {}


def load_photo(path, max_side=None):
    """Graded photo as uint8 RGB (cached; 3 at 4K, 7 at 1080p).  max_side follows the output
    size (2600 px at 1080p, up to the full 3840-px thumbnails at 4K)."""
    max_side = max_side or int(2600 * K)
    if path not in _PHOTO:
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise IOError("cannot read " + path)
        h, w = im.shape[:2]
        k = max_side / max(h, w)
        if k < 1:
            im = cv2.resize(im, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        # unify: slight desaturation + warm, gentle contrast
        g = im @ np.array([0.299, 0.587, 0.114], np.float32)
        im = im * 0.88 + g[..., None] * 0.12
        im = np.clip((im - 0.5) * 1.05 + 0.5, 0, 1) * np.array([1.02, 1.0, 0.95], np.float32)
        while len(_PHOTO) > (2 if K > 1 else 6):
            _PHOTO.pop(next(iter(_PHOTO)))
        _PHOTO[path] = to_u8(im) if K > 1 else np.ascontiguousarray(im)   # uint8 at 4K: 4x less RAM
    return _PHOTO[path]


def ken_burns(img, t, T, move="in", focus=(0.5, 0.5), amount=0.12):
    """Cover-fit photo (uint8 or float RGB) with slow zoom/pan -> float (OH, OW, 3)."""
    W, H = OW, OH                                   # noqa: N806 - output pixels here
    ih, iw = img.shape[:2]
    s0 = max(W / iw, H / ih)
    g = glide(t / max(T, 0.1))
    z = {"in": lerp(1.0, 1 + amount, g), "out": lerp(1 + amount, 1.0, g)}.get(move, 1 + amount * 0.6)
    s = s0 * z
    fx, fy = focus[0] * iw, focus[1] * ih
    span_x, span_y = max(0, iw * s - W), max(0, ih * s - H)
    ox = {"left": lerp(0.65, 0.35, g), "right": lerp(0.35, 0.65, g)}.get(move, 0.5)
    oy = {"up": lerp(0.65, 0.35, g), "down": lerp(0.35, 0.65, g)}.get(move, 0.5)
    # translation: keep focus near centre for in/out, sweep for pans; clamp inside the photo
    if move in ("in", "out"):
        tx, ty = W / 2 - fx * s, H / 2 - fy * s
    else:
        tx, ty = -span_x * ox, -span_y * oy
    tx = min(0, max(W - iw * s, tx))
    ty = min(0, max(H - ih * s, ty))
    M = np.float64([[s, 0, tx], [0, s, ty]])
    out = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return out.astype(np.float32) * (1 / 255.0) if out.dtype == np.uint8 else out


class ClipReader:
    """Sequential frame reader for a B-roll clip (one per scene per worker)."""
    _open = {}

    @classmethod
    def frame(cls, path, key, t):
        r = cls._open.get(key)
        if r is None:
            for k in list(cls._open):
                cls._open.pop(k).cap.release()
            r = cls._open[key] = cls(path)
        return r.at(t)

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.i, self.last = -1, None

    def at(self, t):
        want = int(t * self.fps)
        if self.n:
            want = want % max(1, self.n - 1)
        if want < self.i:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, want)
            self.i = want - 1
        while self.i < want:
            ok, fr = self.cap.read()
            if not ok:
                break
            self.i += 1
            self.last = fr
        if self.last is None:
            return None
        rgb = cv2.cvtColor(self.last, cv2.COLOR_BGR2RGB)
        return rgb if K > 1 else rgb.astype(np.float32) / 255.0   # 4K: uint8, ken_burns converts


# ====================================================================== scene context
class Ctx:
    def __init__(self, scene, t, f, media):
        self.s, self.p = scene, scene.get("p", {})
        self.t, self.T, self.f, self.i = t, scene["dur"], f, scene.get("i", 0)
        self.media = media or {}
        self.cues = scene.get("cues", {})

    def cue(self, name, frac):
        """Local time of a word cue (resolved by the builder) or a fraction of the scene."""
        v = self.cues.get(name)
        return float(v) if v is not None else frac * self.T

    def get(self, key):
        """Media files for a manifest key (list of absolute paths, maybe empty)."""
        return self.media.get(key, []) if key else []

    def credit(self, path):
        return self.media.get("_credits", {}).get(os.path.basename(path or ""), "")


def _intro(c, dur=0.35):
    """Scene-start push (0.92 -> 1 alpha, slight zoom) so cuts feel motivated."""
    return sm(c.t / dur)


def _label(img, s, x=70, y=64, col=GOLD):
    if not s:
        return img
    sp = chip(s, 36, INK, col)
    return blit(img, sp, x, y, anchor=(0, 0))


def _credit(img, s):
    if s:
        sp = text(s, 20, mix(CREAM, SHADOW, 0.25), bold=False, stroke=3, stroke_col=INK)
        blit(img, sp, W - 24, H - 14, anchor=(1, 1), alpha=0.85)
    return img


# ====================================================================== renderers
def R_photo(c):
    p = c.p
    paths = [x for x in c.get(p.get("key")) if not x.lower().endswith((".mp4", ".mov", ".webm"))]
    if not paths:
        img = background("night").copy()
        dust(img, c.t, seed=c.i)
        if p.get("label"):
            blit(img, text_fit(p["label"], 84, W * 0.8, color=CREAM, shadow=4), W / 2, SAFE * 0.5)
        return img
    path = paths[p.get("n", c.i) % len(paths)]
    moves = ["in", "left", "out", "right"]
    img = ken_burns(load_photo(path), c.t, c.T, p.get("move", moves[c.i % 4]), tuple(p.get("focus", (0.5, 0.45))),
                    p.get("amount", 0.12))
    img = np.ascontiguousarray(img)
    if p.get("dim"):
        img *= 1 - p["dim"]
    _label(img, p.get("label"))
    _credit(img, c.credit(path))
    return img


def R_clip(c):
    p = c.p
    vids = [x for x in c.get(p.get("key")) if x.lower().endswith((".mp4", ".mov", ".webm"))]
    if not vids:
        return R_photo(c)
    fr = ClipReader.frame(vids[0], (vids[0], c.i), c.t + p.get("offset", 0.0))
    if fr is None:
        return R_photo(c)
    img = ken_burns(fr, c.t, c.T, "in", amount=0.05)
    _label(img, p.get("label"))
    _credit(img, c.credit(vids[0]))
    return np.ascontiguousarray(img)


def R_title(c):
    """Section header: big faint numeral (far layer), kicker, title, sub pill."""
    p = c.p
    cam = drift_cam(c, 1.0, 1.06, (30, -10))
    img = background("cobalt" if p.get("bg") == "cobalt" else "night").copy()
    if p.get("num"):
        num = text(p["num"], 720, mix(NIGHT, CREAM, 0.10), bold=True)
        blit(img, num, W * 0.78, H * 0.44, cam=cam, depth=0.35, alpha=sm(c.t / 0.8))
    dust(img, c.t, seed=c.i)
    x0 = 170
    a = sm((c.t - 0.05) / 0.4)
    if p.get("kicker"):
        k = chip(p["kicker"], 44, INK, GOLD)
        blit(img, k, x0 - 60 * (1 - a), H * 0.25, anchor=(0, 0.5), alpha=a, cam=cam)
    rule_w = int(900 * sm((c.t - 0.25) / 0.6))
    if rule_w > 4:
        r = surf(rule_w, 8)
        rrect(r, 0, 0, rule_w - 1, 7, 3, CRIMSON)
        blit(img, to_f(r), x0, H * 0.33, anchor=(0, 0.5), cam=cam)
    lines = wrap(p.get("title", ""), 96, W * 0.62)
    for k, ln in enumerate(lines):
        a2 = sm((c.t - 0.35 - 0.18 * k) / 0.45)
        sp = text(ln, 96, CREAM, shadow=4)
        blit(img, sp, x0, H * 0.43 + k * 118 + 30 * (1 - a2), anchor=(0, 0.5), alpha=a2, cam=cam)
    if p.get("sub"):
        a3 = sm((c.t - 0.9) / 0.4)
        sp = chip(p["sub"], 40, CREAM, CRIMSON)
        blit(img, sp, x0, H * 0.43 + len(lines) * 118 + 40, anchor=(0, 0.5), alpha=a3, cam=cam)
    return img


def _word_layout(lines, size, max_w):
    """-> [(sprite, x_center, y_center, word_index, line_word)] centred block."""
    rows, k = [], 0
    for ln in lines:
        ws = ln.split()
        sps = [text(w, size, CREAM, shadow=4) for w in ws]
        rows.append((ws, sps))
    gap = size * 0.28
    lh = size * 1.32
    y0 = SAFE * 0.50 - (len(rows) - 1) * lh / 2
    out = []
    for r, (ws, sps) in enumerate(rows):
        tw = sum(dw(s) for s in sps) + gap * (len(sps) - 1)
        x = W / 2 - tw / 2
        for w, s in zip(ws, sps):
            out.append((w, s, x + dw(s) / 2, y0 + r * lh, k))
            x += dw(s) + gap
            k += 1
    return out


def R_statement(c):
    """Kinetic statement: words pop in, accents coloured, optional strike-through + stamp,
    optional heartbeat pulse line."""
    p = c.p
    cam = drift_cam(c, 1.0, 1.05, (0, -12))
    img = background(p.get("bg", "night")).copy()
    if p.get("bg", "night") != "paper":
        spotlight(img, W / 2, SAFE * 0.45, 900, 520, 0.35, 0.06)
        dust(img, c.t, seed=c.i)
    size = p.get("size", 92)
    lines = p.get("lines") or wrap(p.get("text", ""), size, W * 0.8)
    acc = set(p.get("accent", []))
    acc_col = {"crimson": CRIMSON, "gold": GOLD, "yellow": YELLOW}.get(p.get("accent_col", "gold"), GOLD)
    ink = INK if p.get("bg") == "paper" else CREAM
    lay = _word_layout(lines, size, W * 0.85)
    pulse = 1.0
    if p.get("pulse"):
        ph = (c.t * 1.25) % 1.0
        pulse = 1 + 0.035 * (math.exp(-ph * 9) + 0.6 * math.exp(-max(0, ph - 0.18) * 9) * (ph > 0.18))
    stagger = min(0.09, 1.0 / max(1, len(lay)))
    boxes = {}
    for w, sp, x, y, k in lay:
        a = back((c.t - 0.1 - k * stagger) / 0.32)
        if a <= 0:
            continue
        col = acc_col if any(x_ in w for x_ in acc) else ink
        spr = text(w, size, col, shadow=4) if col != CREAM else sp
        s_ = (0.8 + 0.2 * a) * pulse
        blit(img, spr, W / 2 + (x - W / 2) * pulse, SAFE * 0.5 + (y - SAFE * 0.5) * pulse, s=s_,
             alpha=clamp01(a), cam=cam)
        boxes[k] = (x, y, dw(spr), dh(spr))
    if p.get("strike"):
        t0 = c.cue("strike", p.get("strike_at", 0.45))
        g = sm((c.t - t0) / 0.35)
        for w, sp, x, y, k in lay:
            if p["strike"] in w and k in boxes and g > 0:
                bw = max(2, int(dw(sp) * g))
                s_ = surf(bw, 16)
                rrect(s_, 0, 0, bw - 1, 15, 6, CRIMSON)
                blit(img, to_f(s_), x - dw(sp) / 2 + 8, y + size * 0.05, anchor=(0, 0.5), rot=-2, cam=cam)
    if p.get("pulse"):
        _ecg(img, c.t)
    if p.get("stamp"):
        t0 = c.cue("stamp", p.get("stamp_at", 0.55))
        _stamp_in(img, c, t0, p["stamp"], p.get("stamp_sub"), W * 0.78, SAFE * 0.78)
    if p.get("chip"):
        blit(img, chip(p["chip"], 40, INK, GOLD), W / 2, SAFE * 0.12, alpha=sm(c.t / 0.4))
    return img


def _ecg(img, t):
    n = 400
    xs = np.linspace(100, W - 100, n)
    ph = (xs / 300 - t * 1.25) % 1.0
    ys = SAFE * 0.9 - 70 * (np.exp(-((ph - 0.1) / 0.012) ** 2) - 0.35 * np.exp(-((ph - 0.14) / 0.01) ** 2)
                            + 0.5 * np.exp(-((ph - 0.3) / 0.012) ** 2))
    s_ = surf(W, H)
    head = (t * 1.25 * 300) % (W - 200) + 100
    for i in range(n - 1):
        if xs[i] < head:
            line(s_, (xs[i], ys[i]), (xs[i + 1], ys[i + 1]), CRIMSON, 4, a=int(255 * clamp01(1 - (head - xs[i]) / 900)))
    _over(img, 0, 0, OW, OH, s_, 1.0, "over")


def _stamp_in(img, c, t0, s, sub, x, y, rot=-12, size=110):
    dt = c.t - t0
    if dt < 0:
        return img
    st = stamp(s, size, CRIMSON, sub)
    g = clamp01(dt / 0.16)
    sc = lerp(2.2, 1.0, g * g)
    sx, sy = kick(dt - 0.16, 18) if dt > 0.16 else (0, 0)
    blit(img, st, x + sx, y + sy, s=sc, rot=rot, alpha=clamp01(g * 1.4))
    return img


def R_numbered(c):
    """"पहिलो: Mock Test" point card: gold numeral disc, title, sub, floating icon."""
    p = c.p
    cam = drift_cam(c, 1.0, 1.05, (24, -6))
    img = background("night").copy()
    spotlight(img, W * 0.3, SAFE * 0.45, 700, 520, 0.3, 0.07)
    dust(img, c.t, seed=c.i)
    a = back(c.t / 0.45)
    d = surf(300, 300)
    circle(d, (150, 150), 138, GOLD)
    circle(d, (150, 150), 138, INK, th=8)
    circle(d, (150, 150), 116, mix(GOLD, CREAM, 0.25), th=3)
    disc = to_f(d)
    num = text(p.get("num", "१"), 170, INK)
    paste(disc, num, 150 - dw(num) // 2, 150 - dh(num) // 2 + 6)
    disc, ox, oy = with_shadow(disc, 14, 0.5, 8, 14)
    blit(img, disc, 390, SAFE * 0.48, s=0.6 + 0.4 * a, rot=-8 * (1 - clamp01(a)), alpha=clamp01(a * 1.5), cam=cam)
    x0 = 620
    if p.get("kicker"):
        k = text(p["kicker"], 48, GOLD)
        blit(img, k, x0, SAFE * 0.27, anchor=(0, 0.5), alpha=sm((c.t - 0.2) / 0.3), cam=cam)
    lines = wrap(p.get("title", ""), 84, W * 0.52)
    for k, ln in enumerate(lines):
        a2 = sm((c.t - 0.3 - 0.15 * k) / 0.4)
        blit(img, text(ln, 84, CREAM, shadow=4), x0 + 40 * (1 - a2), SAFE * 0.42 + k * 104, anchor=(0, 0.5),
             alpha=a2, cam=cam)
    if p.get("sub"):
        sl = wrap(p["sub"], 44, W * 0.5, bold=False)
        for k, ln in enumerate(sl):
            blit(img, text(ln, 44, mix(CREAM, SKY, 0.4), bold=False), x0, SAFE * 0.42 + len(lines) * 104 + 20 + k * 58,
                 anchor=(0, 0.5), alpha=sm((c.t - 0.8) / 0.4), cam=cam)
    if p.get("icon"):
        ic = icon(p["icon"], 300)
        bob = 10 * math.sin(c.t * 2.0)
        blit(img, ic, W * 0.86, SAFE * 0.5 + bob, s=back((c.t - 0.5) / 0.4), alpha=sm((c.t - 0.5) / 0.3),
             cam=cam, depth=1.35, rot=6)
    return img


# ---------------------------------------------------------------------- news_highlight
@functools.lru_cache(maxsize=8)
def _doc_sprite(title, lines, kicker, size=46, width=1280):
    """Drawn rule-sheet card (when no web capture is available).  Returns (sprite, boxes)."""
    body = []
    for ln in lines:
        for wl in wrap(ln, size, width - 200, bold=False) or [""]:
            body.append((wl, len(body)))
    lh = int(size * 1.62)
    hgt = 300 + lh * len(body) + 120
    card = paper_card(width, hgt, 9).copy()
    s_ = surf(width, hgt)
    rrect(s_, 70, 96, width - 70, 104, 3, CRIMSON)
    card = paste(card, to_f(s_), 0, 0)
    if kicker:
        paste(card, text(kicker, 32, CRIMSON), 70, 40)
    paste(card, text_fit(title, 64, width - 140, color=TEXT), 70, 122)
    boxes, li = [], {}
    y = 270
    src_line = 0
    for k, ln in enumerate(lines):
        for wl in wrap(ln, size, width - 200, bold=False) or [""]:
            sp = text(wl, size, TEXT, bold=False)
            paste(card, sp, 110, y)
            boxes.append((k, 104, y + 4, dw(sp) + 12, lh - 10))
            y += lh
        y += 10
        src_line += 1
    for k in range(len(lines)):
        cb = surf(30, 30)
        circle(cb, (15, 15), 9, CRIMSON)
        yk = [b for b in boxes if b[0] == k][0][2]
        paste(card, to_f(cb), 66, yk + lh * 0.25)
    return card, tuple(boxes)


def _hl_sprite(w, h, p, col):
    """Marker swipe revealed to fraction p (soft leading edge, slightly ragged)."""
    w, h = max(4, int(w)), max(4, int(h))
    s_ = surf(w, h)
    rrect(s_, 0, 4, w - 1, h - 4, 10, col)
    m = to_f(s_)
    wp = m.shape[1]
    edge = int(wp * p)
    ramp = np.clip((edge - np.arange(wp)) / (18.0 * K), 0, 1).astype(np.float32)
    m *= ramp[None, :, None]
    # multiply-mode sprite: rgb = 1 - a*(1-col) expressed as premult (col*a) and a
    a = m[..., 3:4] * 0.62
    colv = fl(col)
    out = np.zeros_like(m)
    out[..., :3] = a * colv
    out[..., 3:4] = a
    return out


def R_news_highlight(c):
    """Document / web-page card on a dark desk, tilted in 2.5D; camera pushes in while a
    yellow (or red) marker swipes across the key lines."""
    p = c.p
    img = background("night").copy()
    dust(img, c.t, seed=c.i, op=0.06)
    cap = [x for x in c.get(p.get("key")) if x.lower().endswith(".png")]
    hl_col = CRIMSON if p.get("color") == "red" else YELLOW
    meta = None
    if cap and os.path.exists(cap[0] + ".json"):
        import json
        meta = json.load(open(cap[0] + ".json"))
        if not meta.get("boxes"):
            meta = None                       # capture found none of the phrases: use the drawn card
    if meta:
        im = cv2.cvtColor(cv2.imread(cap[0], cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        k = 1500 / im.shape[1]                                   # design units per capture px
        im = cv2.resize(im, (int(1500 * K), int(im.shape[0] * k * K)), interpolation=cv2.INTER_AREA)
        card = premult(im)
        boxes = [(i, b["x"] * k - 6, b["y"] * k - 4, b["w"] * k + 12, b["h"] * k + 8)
                 for i, b in enumerate(meta.get("boxes", [])[:3])]
        src = "Source: " + meta.get("url", "")
    else:
        card, boxes = _doc_sprite(p.get("title", ""), tuple(p.get("lines", [])), p.get("kicker", ""))
        want = set(p.get("hl", [0]))
        boxes = [b for b in boxes if b[0] in want]
        src = p.get("source", "")
    ch, cw = card.shape[:2]                                      # sprite px (density K)
    chd, cwd = ch / K, cw / K                                    # design units
    disp_w = p.get("width", 1100)
    # camera: overview -> push to the first highlight
    g = glide((c.t - 0.15 * c.T) / (0.5 * c.T))
    if boxes:
        bx = np.mean([b[1] + b[3] / 2 for b in boxes]) / cwd
        by = np.mean([b[2] + b[4] / 2 for b in boxes]) / chd
    else:
        bx, by = 0.5, 0.4
    sc = disp_w / cwd
    cx0, cy0 = W * 0.5, SAFE * 0.52
    z = lerp(1.0, p.get("zoom", 1.55), g)
    fx, fy = cx0 + (bx - 0.5) * cwd * sc, cy0 + (by - 0.5) * chd * sc
    cam = Cam(z, fx, fy, (W / 2 - fx) * g, (SAFE * 0.5 - fy) * g)
    rx, ry = lerp(14, 6, g), lerp(-10, -4, g)
    Hm = plane(cw, ch, cx0, cy0 + 20 * (1 - sm(c.t / 0.5)), disp_w, rx, ry, -2, cam=cam)
    # soft shadow: same plane, offset, blurred alpha sprite (cached small)
    sh = _card_shadow(cw, ch)
    Hs = plane(sh.shape[1], sh.shape[0], cx0 + 22, cy0 + 34, disp_w * sh.shape[1] / cw, rx, ry, -2, cam=cam)
    blit_H(img, sh, Hs, 0.75)
    blit_H(img, card, Hm)
    t_hl = c.cue("hl", p.get("hl_at", 0.33))
    for k, (_, x, y, w, h) in enumerate(boxes):
        pr = sm((c.t - t_hl - 0.45 * k) / 0.55)
        if pr > 0:
            hs = _hl_sprite(w, h, pr, hl_col)
            blit_H(img, hs, Hm @ TK(x, y), mode="mul" if hl_col == YELLOW else "over",
                   alpha=1.0 if hl_col == YELLOW else 0.45)
    if p.get("badge"):
        _stamp_in(img, c, c.cue("badge", p.get("badge_at", 0.7)), p["badge"], p.get("badge_sub"), W * 0.8,
                  SAFE * 0.8, rot=-8, size=74)
    if src:
        _credit(img, src)
    return img


@functools.lru_cache(maxsize=8)
def _card_shadow(cw, ch, k=8):
    """Soft card shadow for a cw x ch px sprite (grid scaled with K: same softness at 4K)."""
    k = max(1, int(round(k * K)))
    w, h = cw // k, ch // k
    a = np.zeros((h + 20, w + 20), np.float32)
    a[10:10 + h, 10:10 + w] = 1
    a = cv2.GaussianBlur(a, (0, 0), 5) * 0.55
    out = np.zeros(a.shape + (4,), np.float32)
    out[..., :3] = fl(mix(INK, SHADOW, 0.2)) * a[..., None]
    out[..., 3] = a
    return cv2.resize(out, ((w + 20) * k, (h + 20) * k))


# ---------------------------------------------------------------------- keyword_spotlight
DOKKAI = [["しかし", "तर"], ["でも", "तर पनि"], ["ところが", "तर (अचानक)"], ["つまり", "अर्थात्"], ["だから", "त्यसैले"]]


def R_keyword_spotlight(c):
    """Dark stage, top spotlight; each Dokkai keyword lands centre-stage with a glowing red
    underline and its Nepali gloss, then retires to a chip row; finally the 80 % badge."""
    p = c.p
    kws = p.get("words", DOKKAI)
    n = len(kws)
    img = background("night").copy()
    cam = drift_cam(c, 1.0, 1.04, (0, -10))
    end_seq = p.get("seq_end", 0.78) * c.T
    slot = end_seq / n
    cur = int(min(n - 1, c.t // slot)) if c.t < end_seq else n
    lt = c.t - cur * slot
    spotlight(img, W / 2, SAFE * 0.48, 560, 400, 0.62, 0.12)
    dust(img, c.t, seed=c.i, op=0.12, col=GOLD)
    # beam
    beam = cv2.resize(_beam(), (OW, OH))
    _over(img, 0, 0, OW, OH, beam, 0.6 + 0.1 * math.sin(c.t * 3), "add")
    # chip row of retired words
    done = list(range(min(cur, n)))
    if done:
        sps = [chip(kws[k][0], 40, CREAM, mix(CRIMSON, INK, 0.25)) for k in done]
        tot = sum(dw(s) for s in sps) + 20 * (len(sps) - 1)
        x = W / 2 - tot / 2
        for k, s in zip(done, sps):
            a = sm((c.t - (k + 1) * slot) / 0.3)
            blit(img, s, x + dw(s) / 2, 90 + 30 * (1 - a), alpha=a, cam=cam, depth=0.8)
            x += dw(s) + 20
    if cur < n:
        jp, gl = kws[cur]
        a = back(lt / 0.35)
        big = text(jp, 210, CREAM, shadow=6)
        y = SAFE * 0.43
        blit(img, big, W / 2, y, s=0.75 + 0.25 * a, alpha=clamp01(a * 1.4), cam=cam)
        u = sm((lt - 0.25) / 0.45)
        if u > 0:
            uw = int(dw(big) * 0.92 * u)
            us = surf(max(4, uw) + 60, 80)
            rrect(us, 30, 30, 30 + max(4, uw), 46, 8, CRIMSON)
            uf = to_f(us)
            glow = cv2.GaussianBlur(uf, (0, 0), 14 * K) * 1.6
            blit(img, glow, W / 2 - dw(big) * 0.46 - 30, y + dh(big) * 0.42, anchor=(0, 0.5), mode="add",
                 cam=cam)
            blit(img, uf, W / 2 - dw(big) * 0.46 - 30, y + dh(big) * 0.42, anchor=(0, 0.5), cam=cam)
        ga = sm((lt - 0.45) / 0.35)
        blit(img, text("= " + gl, 70, GOLD, shadow=4), W / 2, y + dh(big) * 0.78, alpha=ga, cam=cam)
    else:
        lt2 = c.t - end_seq
        sps = [text(k[0], 92, CREAM, shadow=4) for k in kws]
        tot = sum(dw(s) for s in sps) + 60 * (n - 1)
        x = W / 2 - tot / 2
        for k, s in enumerate(sps):
            a = back((lt2 - 0.05 * k) / 0.3)
            blit(img, s, x + dw(s) / 2, SAFE * 0.38, s=0.8 + 0.2 * a, alpha=clamp01(a), cam=cam)
            x += dw(s) + 60
        _stamp_in(img, c, end_seq + 0.35, p.get("badge", "80% उत्तर यहीं!"), None, W / 2, SAFE * 0.72, rot=-4,
                  size=96)
    return img


@functools.lru_cache(maxsize=1)
def _beam():
    """Light beam at quarter design res (resized to the output per frame: tiny cache at 4K)."""
    yy, xx = np.mgrid[0:H // 4, 0:W // 4].astype(np.float32) * 4
    half = 120 + (yy / SAFE) * 420
    m = np.clip(1 - np.abs(xx - W / 2) / half, 0, 1) ** 1.5 * np.clip(1 - yy / (SAFE * 1.05), 0, 1) * 0.09
    m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 6), (W // 2, H // 2))
    out = np.zeros((H // 2, W // 2, 4), np.float32)
    out[..., :3] = fl(mix(GOLD, CREAM, 0.6)) * m[..., None]
    out[..., 3] = m
    return out


# ---------------------------------------------------------------------- omr_animation
@functools.lru_cache(maxsize=4)
def _omr_sheet(rows=10, cols=4, seed=0):
    w, h = 820, 1060
    card = paper_card(w, h, 21, mix(CREAM, SKY, 0.10)).copy()
    s_ = surf(w, h)
    rrect(s_, 0, 0, w - 1, 120, 18, mix(CRIMSON, CREAM, 0.15))
    rrect(s_, 0, 60, w - 1, 120, 1, mix(CRIMSON, CREAM, 0.15))
    for r in range(rows):
        y = 200 + r * 84
        for k in range(cols):
            circle(s_, (250 + k * 130, y), 26, mix(CRIMSON, CREAM, 0.35), th=3)
        if r % 2 == 0:
            rrect(s_, 40, y - 40, w - 40, y + 40, 6, mix(CREAM, SKY, 0.22))
    card = paste(card, to_f(s_), 0, 0)
    paste(card, text("解答用紙  ANSWER SHEET", 46, CREAM), 40, 28)
    for r in range(rows):
        y = 200 + r * 84
        paste(card, text(str(r + 1), 40, TEXT), 80, y - 34)
        for k in range(cols):
            lab = text(str(k + 1), 26, mix(CRIMSON, CREAM, 0.35), bold=False)
            paste(card, lab, 250 + k * 130 - dw(lab) // 2, y - dh(lab) // 2)
    return card


OMR_ANS = [2, 0, 3, 1, 1, 2, 0, 3, 2, 1]


def _bubble(r=26, fill=1.0):
    s_ = surf(2 * r + 8, 2 * r + 8)
    circle(s_, (r + 4, r + 4), r * clamp01(fill), mix(INK, SHADOW, 0.25))
    return to_f(s_)


def _stopwatch(img, x, y, left, total=30, size=360, cam=None):
    base = icon("stopwatch", size, CREAM, CRIMSON)
    blit(img, base, x, y, cam=cam)
    frac = left / total
    # red remaining arc
    s_ = surf(size, size)
    cy = size * 0.56
    arc(s_, (size // 2, int(cy)), int(size * 0.27), 0, -360 * frac, CRIMSON, int(size * 0.05), rot=-90)
    blit(img, to_f(s_), x, y, cam=cam)
    hh_ = int(size * 0.26)
    hand = surf(12, hh_)
    rrect(hand, 0, 0, 11, hh_ - 1, 5, YELLOW)
    blit(img, to_f(hand), x, y + (0.56 - 0.5) * size, rot=-360 * frac, anchor=(0.5, 1.0), cam=cam)
    num = text("%d" % math.ceil(left), int(size * 0.2), CREAM)
    blit(img, num, x, y + size * 0.16, cam=cam)


def R_omr_animation(c):
    """OMR answer sheet (2.5D), bubbles filled one by one as you go; right panel phases:
    timer (30-second rule) -> nonegative (0 %) -> cutoff (sectional bars)."""
    p = c.p
    show = p.get("show", ["timer"])
    img = background("desk").copy()
    cam = drift_cam(c, 1.0, 1.05, (-18, -8))
    sheet = _omr_sheet()
    sh_, sw_ = sheet.shape[:2]
    Hm = plane(sw_, sh_, W * 0.27, SAFE * 0.52, 560, 18, 12, -4, cam=cam, depth=0.9)
    shad = _card_shadow(sw_, sh_)
    blit_H(img, shad, plane(shad.shape[1], shad.shape[0], W * 0.27 + 20, SAFE * 0.52 + 30, 560 * shad.shape[1] / sw_,
                            18, 12, -4, cam=cam, depth=0.9), 0.8)
    blit_H(img, sheet, Hm)
    # fill bubbles progressively
    per = p.get("fill_every", 0.55)
    nfill = c.t / per
    pen_xy = None
    for r in range(10):
        f = clamp01(nfill - r)
        if f <= 0:
            break
        k = OMR_ANS[r]
        bx, by = 250 + k * 130, 200 + r * 84
        blit_H(img, _bubble(26, sm(f)), Hm @ TK(bx - 30, by - 30))
        if f < 1:
            pen_xy = (bx, by)
    if pen_xy:
        q = to_design(Hm, *pen_xy)
        wig = 6 * math.sin(c.t * 40)
        blit(img, icon("pencil", 300), q[0] + 120 + wig, q[1] - 70, rot=-35, anchor=(0.92, 0.52))
    # right panel phases
    nph = len(show)
    k = min(nph - 1, int(c.t / (c.T / nph)))
    lt = c.t - k * c.T / nph
    PT = c.T / nph
    x0 = W * 0.70
    what = show[k]
    a = sm(lt / 0.35)
    if what == "timer":
        left = max(0.0, 30 * (1 - lt / max(PT, 0.1)))
        _stopwatch(img, x0, SAFE * 0.42, left, cam=cam)
        blit(img, chip(p.get("timer_label", "३० सेकेन्ड नियम"), 46, INK, GOLD), x0, SAFE * 0.86, alpha=a, cam=cam)
    elif what == "nonegative":
        st = stamp("0%", 150, CRIMSON, "No Negative Marking")
        g = back(lt / 0.3)
        blit(img, st, x0, SAFE * 0.45, s=0.7 + 0.3 * g, rot=-6, alpha=clamp01(g * 1.4), cam=cam)
        blit(img, chip(p.get("nn_label", "गलत उत्तर = −0 मार्क्स"), 44, INK, GOLD), x0, SAFE * 0.84,
             alpha=sm((lt - 0.4) / 0.3), cam=cam)
    elif what == "cutoff":
        _cutoff(img, lt, PT, x0, cam, p)
    elif what == "fill":
        g = back(lt / 0.35)
        blit(img, icon("pencil", 380), x0, SAFE * 0.40 + 10 * math.sin(c.t * 3), rot=-30, s=0.8 + 0.2 * g,
             alpha=clamp01(g), cam=cam, depth=1.2)
        blit(img, chip(p.get("fill_label", "सँगसँगै OMR मा गोलो भर्नुस्"), 46, INK, GOLD), x0, SAFE * 0.78,
             alpha=sm((lt - 0.3) / 0.3), cam=cam)
    return img


def _cutoff(img, lt, PT, x0, cam, p):
    secs = p.get("sections", [["言語知識", 0.62], ["読解", 0.30], ["聴解", 0.55]])
    cut = p.get("cut", 0.40)
    base_y, top_y = SAFE * 0.82, SAFE * 0.18
    bw = 130
    xs = [x0 - 200 + k * 200 for k in range(len(secs))]
    ph_ = int(base_y - top_y) + 150
    panel = surf(760, ph_)
    rrect(panel, 0, 0, 759, ph_ - 1, 24, mix(INK, SHADOW, 0.4), 225)
    blit(img, to_f(panel), x0, (base_y + top_y) / 2 + 10, cam=cam)
    for k, (name, v) in enumerate(secs):
        g = sm((lt - 0.15 * k) / 0.8)
        hgt = (base_y - top_y) * v * g
        low = v < cut
        col = CRIMSON if (low and lt > 1.1 and int(lt * 4) % 2 == 0) else (CRIMSON if low else GOLD)
        if hgt > 2:
            b = surf(bw, int(hgt))
            rrect(b, 0, 0, bw - 1, int(hgt) - 1, 10, col)
            blit(img, to_f(b), xs[k], base_y, anchor=(0.5, 1.0), cam=cam)
        blit(img, text(name, 36, CREAM), xs[k], base_y + 40, cam=cam)
    cy = base_y - (base_y - top_y) * cut
    dl = surf(680, 10)
    for x in range(0, 680, 34):
        rrect(dl, x, 0, x + 20, 9, 3, YELLOW)
    blit(img, to_f(dl), x0, cy, alpha=sm((lt - 0.6) / 0.3), cam=cam)
    blit(img, chip(p.get("cut_label", "Sectional Cut-off"), 38, INK, YELLOW), x0, top_y - 30,
         alpha=sm((lt - 0.7) / 0.3), cam=cam)


# ---------------------------------------------------------------------- exam_checklist
CHECK_ITEMS = [
    ("docs", "Zairyu Card (在留カード) + 受験票"),
    ("pencil", "HB / 2B पेन्सिल + इरेजर"),
    ("watch", "Analog घडी मात्र"),
    ("phone", "मोबाइल पूरै Power OFF"),
    ("route", "४५–६० मिनेट अगाडि पुग्ने"),
]


@functools.lru_cache(maxsize=16)
def _checklist_sprite(active, done):
    w, h = 760, 760
    card = paper_card(w, h, 31).copy()
    s_ = surf(w, h)
    rrect(s_, 250, -30, 510, 40, 16, mix(INK, SHADOW, 0.4))            # clipboard clip
    card = paste(card, to_f(s_), 0, 0)
    paste(card, text("डिसेम्बर ६ — ब्याग चेकलिस्ट", 46, CRIMSON), 50, 60)
    for k, (key, lab) in enumerate(CHECK_ITEMS):
        y = 170 + k * 112
        box = surf(64, 64)
        rrect(box, 2, 2, 61, 61, 10, TEXT, th=4)
        if key == active:
            hl = surf(w - 60, 96)
            rrect(hl, 0, 0, w - 61, 95, 14, mix(GOLD, CREAM, 0.55))
            paste(card, to_f(hl), 30, y - 16)
        paste(card, to_f(box), 50, y)
        paste(card, text_fit(lab, 40, w - 190, color=TEXT), 140, y + 2)
        if key in done:
            paste(card, icon("check", 74, mix(CRIMSON, INK, 0.1)), 46, y - 14)
    return card


def _cross(img, x, y, size, t0, t, cam=None):
    g = back((t - t0) / 0.25)
    if g > 0:
        blit(img, icon("cross", size, CRIMSON), x, y, s=0.6 + 0.4 * g, alpha=clamp01(g * 1.5), cam=cam)


def _ok(img, x, y, size, t0, t, cam=None):
    g = back((t - t0) / 0.25)
    if g > 0:
        blit(img, icon("check", size, GREEN), x, y, s=0.6 + 0.4 * g, alpha=clamp01(g * 1.5), cam=cam)


@functools.lru_cache(maxsize=4)
def _id_card(kind):
    """Generic stand-in cards (NOT replicas of real documents)."""
    w, h = 600, 380
    s_ = surf(w, h)
    if kind == "zairyu":
        rrect(s_, 0, 0, w - 1, h - 1, 26, mix(SKY, CREAM, 0.45))
        rrect(s_, 0, 0, w - 1, 70, 26, mix(COBALT, SKY, 0.3))
        rrect(s_, 0, 40, w - 1, 70, 1, mix(COBALT, SKY, 0.3))
        rrect(s_, 40, 100, 200, 300, 12, mix(CREAM, SHADOW, 0.25))
        circle(s_, (120, 170), 40, mix(SHADOW, CREAM, 0.45))
        rrect(s_, 70, 220, 170, 300, 40, mix(SHADOW, CREAM, 0.45))
        for k in range(5):
            rrect(s_, 240, 110 + k * 42, 540 - (k % 2) * 90, 126 + k * 42, 6, mix(CREAM, SHADOW, 0.30))
        out = to_f(s_)
        paste(out, text("在留カード  RESIDENCE CARD", 34, CREAM), 30, 14)
    else:
        rrect(s_, 0, 0, w - 1, h - 1, 14, CREAM)
        rrect(s_, 20, 20, w - 21, h - 21, 10, mix(CRIMSON, CREAM, 0.4), th=4)
        for k in range(4):
            rrect(s_, 60, 150 + k * 44, 540 - (k % 2) * 120, 164 + k * 44, 6, mix(CREAM, SHADOW, 0.3))
        rrect(s_, 430, 60, 540, 130, 8, mix(CREAM, SHADOW, 0.25))
        out = to_f(s_)
        paste(out, text("受験票  TEST VOUCHER", 40, CRIMSON), 50, 64)
    return out


def _detail(img, c, focus, lt, x0, y0, cam):
    if focus == "docs":
        zc, ok1 = _id_card("zairyu"), _id_card("voucher")
        a = back(lt / 0.35)
        blit(img, with_shadow(zc)[0], x0 - 130, y0 - 110, s=0.72 * (0.8 + 0.2 * a), rot=-6, alpha=clamp01(a), cam=cam,
             depth=1.2)
        a2 = back((lt - 0.3) / 0.35)
        blit(img, with_shadow(ok1)[0], x0 + 150, y0 + 40, s=0.62 * (0.8 + 0.2 * a2), rot=5, alpha=clamp01(a2),
             cam=cam, depth=1.3)
        _ok(img, x0 + 330, y0 - 200, 120, 0.9, lt, cam)
        ph_t = c.cue("photo", 0.55)
        if c.t > ph_t:
            ll = c.t - ph_t
            ph = icon("phone", 360)
            blit(img, ph, x0 + 300, y0 + 60, alpha=sm(ll / 0.3), rot=8, cam=cam, depth=1.5)
            blit(img, chip("मोबाइलको फोटो", 36, CREAM, CRIMSON), x0 + 300, y0 + 230, alpha=sm(ll / 0.3), cam=cam, depth=1.5)
            _cross(img, x0 + 300, y0 + 50, 230, ph_t + 0.35, c.t, cam)
    elif focus == "pencil":
        for k, lab in enumerate(("HB", "2B")):
            a = back((lt - 0.2 * k) / 0.35)
            yk = y0 - 170 + k * 120
            blit(img, icon("pencil", 420), x0 - 40, yk, rot=-8, alpha=clamp01(a), s=0.8 + 0.2 * a, cam=cam, depth=1.2)
            blit(img, chip(lab, 36, INK, GOLD), x0 - 260, yk - 4, alpha=clamp01(a), cam=cam, depth=1.2)
        blit(img, icon("eraser", 200), x0 + 280, y0 - 120, alpha=sm((lt - 0.5) / 0.3), cam=cam, depth=1.25)
        _ok(img, x0 + 300, y0 - 260, 110, 0.8, lt, cam)
        pt = c.cue("pen", 0.5)
        if c.t > pt:
            blit(img, icon("pen", 380), x0, y0 + 150, rot=6, alpha=sm((c.t - pt) / 0.3), cam=cam, depth=1.3)
            blit(img, chip("Pen", 36, CREAM, CRIMSON), x0 - 250, y0 + 150, alpha=sm((c.t - pt) / 0.3), cam=cam)
            _cross(img, x0, y0 + 150, 190, pt + 0.3, c.t, cam)
    elif focus == "watch":
        a = back(lt / 0.35)
        blit(img, icon("watch", 380), x0 - 170, y0 - 30, alpha=clamp01(a), s=0.8 + 0.2 * a, cam=cam, depth=1.2)
        hand = surf(10, 70)
        rrect(hand, 0, 0, 9, 69, 4, INK)
        blit(img, to_f(hand), x0 - 170, y0 - 30, rot=(c.t * 360 / 6) % 360, anchor=(0.5, 1.0), alpha=clamp01(a),
             cam=cam, depth=1.2)
        blit(img, chip("Analog", 38, INK, GOLD), x0 - 170, y0 + 190, alpha=clamp01(a), cam=cam)
        _ok(img, x0 - 30, y0 - 200, 100, 0.7, lt, cam)
        st = c.cue("smart", 0.5)
        if c.t > st:
            blit(img, icon("smartwatch", 360), x0 + 200, y0 - 30, alpha=sm((c.t - st) / 0.3), cam=cam, depth=1.3)
            blit(img, chip("Smartwatch", 38, CREAM, CRIMSON), x0 + 200, y0 + 190, alpha=sm((c.t - st) / 0.3),
                 cam=cam)
            _cross(img, x0 + 200, y0 - 30, 220, st + 0.3, c.t, cam)
    elif focus in ("phone", "redcard"):
        off_t = c.cue("off", 0.35 if focus == "phone" else 0.0)
        name = "phone_off" if c.t > off_t else "phone"
        blit(img, icon(name, 460), x0 - 120, y0, alpha=sm(lt / 0.3), cam=cam, depth=1.2)
        blit(img, chip("Power OFF", 40, CREAM, INK), x0 - 120, y0 + 250, alpha=sm((c.t - off_t) / 0.3), cam=cam)
        rc = c.cue("redcard", 0.62 if focus == "phone" else 0.25)
        if focus == "redcard" or c.p.get("redcard"):
            _red_card(img, c, rc, x0 + 170, y0 - 20)
    elif focus == "route":
        _route_map(img, c, lt, x0, y0, cam)


def _red_card(img, c, t0, x, y):
    dt = c.t - t0
    if dt < 0:
        return
    w, h = 360, 500
    s_ = surf(w, h)
    rrect(s_, 0, 0, w - 1, h - 1, 26, CRIMSON)
    rrect(s_, 14, 14, w - 15, h - 15, 18, mix(CRIMSON, CREAM, 0.3), th=4)
    card = to_f(s_)
    lab = text("RED", 110, CREAM)
    paste(card, lab, (w - dw(lab)) // 2, 110)
    lab = text("CARD", 110, CREAM)
    paste(card, lab, (w - dw(lab)) // 2, 240)
    card, _, _ = with_shadow(card, 18, 0.6, 12, 20)
    g = clamp01(dt / 0.18)
    sc = lerp(2.4, 1.0, g * g)
    sx, sy = kick(dt - 0.18, 26) if dt > 0.18 else (0, 0)
    flash = math.exp(-max(0, dt - 0.18) * 6) * 0.35 if dt > 0.18 else 0
    if flash > 0.01:
        img *= 1 - flash * 0.5
        img += fl(CRIMSON) * flash * 0.5
    blit(img, card, x + sx, y + sy, s=sc, rot=lerp(-30, 8, g), alpha=clamp01(g * 1.5))
    if dt > 0.5:
        blit(img, chip("एक्जाम रद्द!", 44, CREAM, INK), x + sx, y + 300 + sy, alpha=sm((dt - 0.5) / 0.3))


@functools.lru_cache(maxsize=2)
def _map_sprite(w=900, h=620):
    """Generic stylised city map (not any real map product): blocks, river, rail line."""
    s_ = surf(w, h)
    rrect(s_, 0, 0, w - 1, h - 1, 26, mix(CREAM, SKY, 0.25))
    rng = np.random.RandomState(8)
    for gx in range(0, w, 110):
        for gy in range(0, h, 95):
            if rng.rand() < 0.8:
                rrect(s_, gx + 14, gy + 14, gx + 96, gy + 80, 8, mix(CREAM, SHADOW, 0.12 + 0.1 * rng.rand()))
    poly(s_, [(0, h * 0.72), (w * 0.3, h * 0.62), (w * 0.55, h * 0.78), (w, h * 0.66), (w, h * 0.74),
              (w * 0.55, h * 0.86), (w * 0.3, h * 0.70), (0, h * 0.80)], mix(SKY, COBALT, 0.25))
    rrect(s_, w * 0.62, h * 0.12, w * 0.92, h * 0.42, 14, mix(GOLD, CREAM, 0.55))   # campus
    return to_f(s_)


ROUTE = [(0.10, 0.88), (0.18, 0.55), (0.40, 0.50), (0.58, 0.40), (0.66, 0.34), (0.76, 0.28)]
RAIL_END = 3


def _route_map(img, c, lt, x0, y0, cam):
    m = _map_sprite()
    mh, mw = m.shape[:2]
    Hm = plane(mw, mh, x0, y0, 860, 22, -6, 0, cam=cam, depth=1.1)
    blit_H(img, _card_shadow(mw, mh), plane(_card_shadow(mw, mh).shape[1], _card_shadow(mw, mh).shape[0],
                                            x0 + 20, y0 + 30, 860 * _card_shadow(mw, mh).shape[1] / mw, 22, -6, 0,
                                            cam=cam, depth=1.1), 0.7)
    blit_H(img, m, Hm)
    mwd, mhd = mw / K, mh / K                                   # design units
    pts = [(px * mwd, py * mhd) for px, py in ROUTE]
    g = sm((lt - 0.3) / (c.T * 0.55))
    total = len(pts) - 1
    upto = g * total
    s_ = surf(mwd, mhd)
    for k in range(total):
        if upto <= k:
            break
        a, b = pts[k], pts[k + 1]
        f = clamp01(upto - k)
        q = (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
        if k < RAIL_END:
            line(s_, a, q, COBALT, 14)
            line(s_, a, q, CREAM, 4)
        else:
            n = int(12 * f) + 1
            for j in range(n):
                u = j / 12
                circle(s_, (a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u), 6, CRIMSON)
    blit_H(img, to_f(s_), Hm)
    for k, ic in ((0, "train"), (RAIL_END, "walk"), (len(pts) - 1, "pin")):
        q = to_design(Hm, *pts[k])
        a = back((lt - 0.2 - 0.6 * k / total * c.T * 0.5) / 0.3)
        blit(img, icon(ic, 110), q[0], q[1] - 50, alpha=clamp01(a), s=0.7 + 0.3 * clamp01(a))
    bt = c.cue("early", 0.62)
    if c.t > bt:
        st = stamp("45–60 min", 70, CRIMSON, "early")
        a = back((c.t - bt) / 0.3)
        blit(img, st, x0 + 110, y0 + 250, s=0.7 + 0.3 * a, rot=-7, alpha=clamp01(a * 1.4), cam=cam, depth=1.3)


def R_exam_checklist(c):
    """Dec 6 bag checklist on a desk (left, 2.5D) + detail panel for the focused item."""
    p = c.p
    focus = p.get("focus", "docs")
    keys = [k for k, _ in CHECK_ITEMS]
    fi = keys.index(focus) if focus in keys else (3 if focus == "redcard" else 0 if focus == "intro" else len(keys))
    done_t = c.cue("done", p.get("done_at", 0.72))
    done = tuple(keys[:fi + (1 if c.t > done_t and focus in keys else 0)])
    img = background("desk").copy()
    cam = drift_cam(c, 1.0, 1.05, (20, -8))
    full = focus in ("all", "intro")
    cl = _checklist_sprite(focus if not full else "", tuple(keys) if focus == "all" else done)
    ch_, cw_ = cl.shape[:2]
    cx = W * (0.5 if full else 0.255)
    width = 820 if full else 600
    Hm = plane(cw_, ch_, cx, SAFE * 0.52, width, 16, 10 if not full else 0, -3, cam=cam, depth=0.9)
    sh = _card_shadow(cw_, ch_)
    blit_H(img, sh, plane(sh.shape[1], sh.shape[0], cx + 20, SAFE * 0.52 + 30, width * sh.shape[1] / cw_, 16,
                          10 if not full else 0, -3, cam=cam, depth=0.9), 0.8)
    blit_H(img, cl, Hm)
    if not full:
        _detail(img, c, focus, c.t, W * 0.69, SAFE * 0.50, cam)
    elif focus == "all":
        _stamp_in(img, c, c.cue("stamp", 0.5), p.get("stamp", "READY!"), None, W * 0.8, SAFE * 0.78, rot=-10,
                  size=90)
    else:
        blit(img, icon("bag", 300), W * 0.82, SAFE * 0.55 + 8 * math.sin(c.t * 2), alpha=sm((c.t - 0.4) / 0.3),
             cam=cam, depth=1.3, rot=-6)
    return img


# ---------------------------------------------------------------------- calendar_countdown
DAYS = [("२९", "Nov", "आज"), ("३०", "Nov", ""), ("१", "Dec", ""), ("२", "Dec", ""), ("३", "Dec", ""),
        ("४", "Dec", ""), ("५", "Dec", ""), ("६", "Dec", "JLPT")]
WEEK = ["आइत", "सोम", "मंगल", "बुध", "बिही", "शुक्र", "शनि", "आइत"]


@functools.lru_cache(maxsize=16)
def _day_tile(i, state):
    w, h = 190, 230
    s_ = surf(w, h)
    exam = i == len(DAYS) - 1
    rrect(s_, 0, 0, w - 1, h - 1, 18, CRIMSON if exam else CREAM)
    rrect(s_, 0, 0, w - 1, 56, 18, mix(INK, SHADOW, 0.35) if not exam else mix(CRIMSON, INK, 0.3))
    rrect(s_, 0, 30, w - 1, 56, 1, mix(INK, SHADOW, 0.35) if not exam else mix(CRIMSON, INK, 0.3))
    out = to_f(s_)
    d, m, tag = DAYS[i]
    lab = text(WEEK[i] + " · " + m, 28, CREAM)
    paste(out, lab, (w - dw(lab)) // 2, 6)
    num = text(d, 100, CREAM if exam else TEXT)
    paste(out, num, (w - dw(num)) // 2, 60)
    if tag:
        tg = text(tag, 32, YELLOW if exam else CRIMSON)
        paste(out, tg, (w - dw(tg)) // 2, 176)
    if state == "x":
        xs = surf(w, h)
        line(xs, (30, 70), (w - 30, h - 30), CRIMSON, 12, a=220)
        line(xs, (w - 30, 70), (30, h - 30), CRIMSON, 12, a=220)
        paste(out, to_f(xs), 0, 0)
    return out


def R_calendar_countdown(c):
    """mode week: Nov 29 -> Dec 6 tiles + countdown;  nonew: 500 Kanji / 20 Grammar red-X;
    listen: 30 min/day listening wave + day dots."""
    p = c.p
    mode = p.get("mode", "week")
    img = background("night").copy()
    cam = drift_cam(c, 1.0, 1.05, (0, -10))
    dust(img, c.t, seed=c.i)
    if mode == "week":
        n = len(DAYS)
        gap = 22
        tw = 190 * n + gap * (n - 1)
        x0 = W / 2 - tw / 2 + 95
        crossed = int(clamp01((c.t - c.cue("cross", 0.55)) / (0.3 * c.T)) * (n - 1)) if p.get("cross") else 0
        for i in range(n):
            a = back((c.t - 0.1 - 0.09 * i) / 0.35)
            if a <= 0:
                continue
            tile = _day_tile(i, "x" if i < crossed else "")
            y = SAFE * 0.45 - (30 if i == n - 1 else 0) + 40 * (1 - clamp01(a))
            blit(img, tile, x0 + i * (190 + gap), y, s=(1.12 if i == n - 1 else 1.0) * (0.85 + 0.15 * a),
                 alpha=clamp01(a), cam=cam, rot=(-3 if i == n - 1 else 0))
        left = max(0, 7 - crossed)
        blit(img, chip(p.get("label", "%s दिन बाँकी" % "०१२३४५६७"[left]), 54, INK, GOLD), W / 2, SAFE * 0.84,
             alpha=sm((c.t - 0.8) / 0.3), cam=cam)
        blit(img, text(p.get("title", "JLPT · डिसेम्बर ६, आइतबार"), 62, CREAM, shadow=4), W / 2, SAFE * 0.12,
             alpha=sm(c.t / 0.4), cam=cam)
    elif mode == "nonew":
        items = p.get("items", [["500", "New Kanji", "漢字"], ["20", "New Grammar", "文法"]])
        for k, (num, lab, jp) in enumerate(items):
            x = W * (0.32 + 0.36 * k)
            a = back((c.t - 0.15 - 0.25 * k) / 0.4)
            card = paper_card(520, 440, 40 + k).copy()
            paste(card, text(jp, 70, mix(TEXT, CREAM, 0.45)), 30, 20)
            nm = text(num, 190, CRIMSON)
            paste(card, nm, (520 - dw(nm)) // 2, 90)
            lb = text(lab, 60, TEXT)
            paste(card, lb, (520 - dw(lb)) // 2, 320)
            card, _, _ = with_shadow(card, 16, 0.6, 10, 16)
            blit(img, card, x, SAFE * 0.48, s=0.85 * (0.8 + 0.2 * a), rot=(-4 if k == 0 else 4), alpha=clamp01(a),
                 cam=cam)
            _cross(img, x, SAFE * 0.48, 380, c.cue("x", 0.42) + 0.25 * k, c.t, cam)
        blit(img, chip(p.get("label", "अन्तिम हप्तामा नयाँ कुरा बन्द!"), 50, CREAM, CRIMSON), W / 2, SAFE * 0.9,
             alpha=sm((c.t - c.cue("x", 0.42) - 0.4) / 0.3), cam=cam)
    elif mode == "listen":
        blit(img, icon("headphones", 300), W * 0.2, SAFE * 0.42 + 8 * math.sin(c.t * 2), cam=cam, depth=1.2,
             s=back(c.t / 0.4))
        # waveform bars
        n = 46
        x0, x1 = W * 0.34, W * 0.92
        s_ = surf(W, H)
        rng = np.random.RandomState(5)
        ph = rng.uniform(0, 6.28, n)
        fr = rng.uniform(2, 5, n)
        head = clamp01(c.t / (0.7 * c.T))
        for k in range(n):
            x = x0 + (x1 - x0) * k / (n - 1)
            amp = (0.25 + 0.75 * abs(math.sin(c.t * fr[k] + ph[k]))) * (0.5 + 0.5 * math.sin(k * 0.37) ** 2)
            hgt = 20 + 200 * amp
            col = GOLD if k / n <= head else mix(SHADOW, CREAM, 0.25)
            rrect(s_, x - 9, SAFE * 0.42 - hgt / 2, x + 9, SAFE * 0.42 + hgt / 2, 8, col)
        _over(img, 0, 0, OW, OH, s_, sm(c.t / 0.4), "over")
        mins = int(30 * head)
        blit(img, text("%d / 30 मिनेट" % mins, 64, CREAM, shadow=4), W * 0.63, SAFE * 0.12, cam=cam)
        # six day dots
        for k in range(6):
            on = c.t > (0.25 + 0.6 * k / 6) * c.T
            d = surf(70, 70)
            circle(d, (35, 35), 28, GOLD if on else mix(SHADOW, CREAM, 0.2))
            x = W * 0.42 + k * 110
            blit(img, to_f(d), x, SAFE * 0.80, cam=cam)
            blit(img, text(["३०", "१", "२", "३", "४", "५"][k], 26, INK if on else CREAM), x, SAFE * 0.80, cam=cam)
        blit(img, chip(p.get("label", "हरेक दिन ३० मिनेट Listening"), 42, INK, GOLD), W * 0.2, SAFE * 0.84,
             alpha=sm((c.t - 0.5) / 0.3), cam=cam)
    return img


RENDERERS = {
    "photo": R_photo, "clip": R_clip, "title": R_title, "statement": R_statement, "numbered": R_numbered,
    "news_highlight": R_news_highlight, "keyword_spotlight": R_keyword_spotlight,
    "omr_animation": R_omr_animation, "exam_checklist": R_exam_checklist,
    "calendar_countdown": R_calendar_countdown,
}


def render(scene, t, f, media):
    """One frame (float RGB) of `scene` at local time t (global frame f), before finish."""
    c = Ctx(scene, t, f, media)
    img = RENDERERS[scene["type"]](c)
    a = _intro(c, 0.25)
    if a < 1 and scene.get("fade_in", True):
        img *= 0.82 + 0.18 * a
    return img


# ====================================================================== sound (48 kHz)
def _cue_list(scene):
    p, T, cu = scene.get("p", {}), scene["dur"], scene.get("cues", {})
    at = lambda k, fr: cu.get(k, fr * T)                                      # noqa: E731
    ty = scene["type"]
    out = []
    if ty == "statement":
        if p.get("strike"):
            out.append((at("strike", p.get("strike_at", 0.45)), "paper"))
        if p.get("stamp"):
            out.append((at("stamp", p.get("stamp_at", 0.55)) + 0.14, "thud"))
    elif ty == "title":
        out.append((0.3, "chime"))
    elif ty == "numbered":
        out.append((0.15, "pop"))
    elif ty == "news_highlight":
        out.append((at("hl", p.get("hl_at", 0.33)), "paper"))
        if p.get("badge"):
            out.append((at("badge", p.get("badge_at", 0.7)) + 0.14, "thud"))
    elif ty == "keyword_spotlight":
        n = len(p.get("words", DOKKAI))
        slot = p.get("seq_end", 0.78) * T / n
        out += [(k * slot + 0.05, "chime_s") for k in range(n)]
        out.append((p.get("seq_end", 0.78) * T + 0.5, "thud"))
    elif ty == "omr_animation":
        show = p.get("show", ["timer"])
        PT = T / len(show)
        for k, s in enumerate(show):
            t0 = k * PT
            if s == "timer":
                out += [(t0 + 0.2 + j * 0.5, "tick") for j in range(int((PT - 0.4) / 0.5))]
            elif s == "nonegative":
                out.append((t0 + 0.2, "thud"))
            elif s == "cutoff":
                out.append((t0 + 0.7, "chime_s"))
            elif s == "fill":
                out.append((t0 + 0.2, "pop"))
        out += [(j * p.get("fill_every", 0.55), "scratch") for j in range(min(10, int(T / p.get("fill_every", 0.55))))]
    elif ty == "exam_checklist":
        f = p.get("focus", "docs")
        out.append((at("done", p.get("done_at", 0.72)), "tap"))
        if f == "docs":
            out.append((at("photo", 0.55) + 0.35, "thud"))
        elif f == "pencil":
            out.append((at("pen", 0.5) + 0.3, "thud"))
        elif f == "watch":
            out.append((at("smart", 0.5) + 0.3, "thud"))
        elif f in ("phone", "redcard"):
            out.append((at("off", 0.35 if f == "phone" else 0.0), "tap"))
            if f == "redcard" or p.get("redcard"):
                out.append((at("redcard", 0.62 if f == "phone" else 0.25) + 0.18, "boom"))
        elif f == "route":
            out.append((at("early", 0.62), "chime_s"))
        elif f == "all":
            out.append((at("stamp", 0.5) + 0.14, "thud"))
        if f == "intro":
            out = [(0.4, "pop")]
    elif ty == "calendar_countdown":
        m = p.get("mode", "week")
        if m == "week":
            out += [(0.1 + 0.09 * i, "tap") for i in range(len(DAYS))]
        elif m == "nonew":
            out += [(at("x", 0.42) + 0.25 * k, "thud") for k in range(2)]
        else:
            out.append((0.2, "pop"))
    return [(t, k) for t, k in out if 0 <= t < T]


SFX_CUES = _cue_list


def _env(t, a, d):
    return np.minimum(1, t / max(a, 1e-4)) * np.exp(-t / d)


def sfx(kind, seed=0):
    """Procedural documentary SFX, stereo float, peak 1.0."""
    from . import audio as AU
    rng = np.random.RandomState(seed + 11)
    if kind == "whoosh":
        return AU.whoosh(0.45, seed=seed, up=True, lo=350, hi=5500)
    if kind == "boom":
        return AU.boom(seed=seed + 3)
    if kind in ("chime", "chime_s"):
        y = AU.chime(f0=659.0 if kind == "chime" else 880.0, dur=2.0 if kind == "chime" else 1.2, seed=seed)
        return y / (np.abs(y).max() + 1e-9)
    if kind == "whoosh_s":                                           # short, airy (callouts / fast cuts)
        y = AU.whoosh(0.28, seed=seed, up=True, lo=700, hi=7500)
        return y / (np.abs(y).max() + 1e-9)
    if kind == "riser":                                              # 1.7 s noise + tone sweep up, ends dead
        n = int(1.7 * SR)
        t = np.arange(n) / SR
        u = t / t[-1]
        x = AU.highpass(rng.normal(0, 1, n), 1500) * u ** 2.2
        f = 180 * (10 ** (u * 1.0))
        x = x * 0.6 + np.sin(2 * np.pi * np.cumsum(f) / SR) * u ** 1.6 * (0.7 + 0.3 * np.sin(2 * np.pi * (4 + 14 * u) * t))
        x[-int(0.01 * SR):] *= np.linspace(1, 0, int(0.01 * SR))
        y = x / (np.abs(x).max() + 1e-9)
        return np.stack([y, y], 1)
    if kind == "subdrop":                                            # sub-bass drop into starting.MOV
        n = int(1.4 * SR)
        t = np.arange(n) / SR
        f = 32 + 46 * np.exp(-t / 0.25)
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t, 0.004, 0.55)
        y += AU.lowpass(rng.normal(0, 1, n), 300) * _env(t, 0.001, 0.05) * 0.5
        y = y / (np.abs(y).max() + 1e-9)
        return np.stack([y, y], 1)
    if kind == "shutter":                                            # camera shutter: two dry clicks
        n = int(0.16 * SR)
        t = np.arange(n) / SR
        y = np.zeros(n)
        for t0, f0, g in ((0.0, 2600, 1.0), (0.045, 1900, 0.7)):
            tt = np.clip(t - t0, 0, None)
            on = t >= t0
            y += on * g * (AU.highpass(rng.normal(0, 1, n), 2500) * _env(tt, 0.0002, 0.004) +
                           0.6 * np.sin(2 * np.pi * f0 * tt) * _env(tt, 0.0005, 0.010))
        y = y / (np.abs(y).max() + 1e-9)
        return np.stack([y, y], 1)
    if kind == "heartbeat":                                          # lub-dub, felt more than heard
        n = int(0.6 * SR)
        t = np.arange(n) / SR
        y = np.zeros(n)
        for t0, g in ((0.0, 1.0), (0.18, 0.7)):
            tt = np.clip(t - t0, 0, None)
            y += (t >= t0) * g * np.sin(2 * np.pi * (48 + 30 * np.exp(-tt / 0.03)) * tt) * _env(tt, 0.003, 0.07)
        y = y / (np.abs(y).max() + 1e-9)
        return np.stack([y, y], 1)
    n = int(0.7 * SR)
    t = np.arange(n) / SR
    if kind == "paper":
        x = AU.bandpass(rng.normal(0, 1, n), 1800, 7500)
        env = np.sin(np.pi * np.clip(t / 0.38, 0, 1)) ** 2 * (1 + 0.5 * np.sin(2 * np.pi * 23 * t))
        y = x * env
    elif kind == "scratch":
        x = AU.bandpass(rng.normal(0, 1, n), 2500, 9000)
        env = (np.sin(2 * np.pi * 18 * t) > 0.2) * np.exp(-t / 0.12)
        y = x * env * 0.6
    elif kind == "tick":
        y = (np.sin(2 * np.pi * 3200 * t) + 0.5 * np.sin(2 * np.pi * 5100 * t)) * _env(t, 0.0005, 0.008)
        y += AU.highpass(rng.normal(0, 1, n), 3000) * _env(t, 0.0002, 0.003) * 0.6
    elif kind == "pop":
        f = 950 * np.exp(-t / 0.05) + 260
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t, 0.002, 0.06)
    elif kind == "tap":
        y = rng.normal(0, 1, n) * _env(t, 0.0003, 0.004) * 0.6 + np.sin(2 * np.pi * 1400 * t) * _env(t, 0.001, 0.02)
        y += 0.5 * np.sin(2 * np.pi * 190 * t) * _env(t, 0.001, 0.03)
    else:                                                            # thud (stamp)
        f = 110 * np.exp(-t / 0.1) + 48
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * _env(t, 0.001, 0.18)
        y += AU.lowpass(rng.normal(0, 1, n), 1200) * _env(t, 0.0005, 0.025) * 0.7
    y = y / (np.abs(y).max() + 1e-9)
    return np.stack([y, y], 1)


def music_bed(dur, seed=4, bpm=72):
    """Gentle ambient bed: slow minor-ish pad (Am-F-C-G) + soft plucked arpeggio + air.
    Stereo float32, RMS normalised to 1/4 (caller sets the level)."""
    from scipy import signal
    n = int(dur * SR)
    out = np.zeros((n, 2), np.float32)
    rng = np.random.RandomState(seed)
    chords = [[220.0, 261.63, 329.63], [174.61, 220.0, 261.63], [196.0, 261.63, 329.63], [196.0, 246.94, 293.66]]
    bar = 4 * 60.0 / bpm * 2                                          # two bars per chord
    blk = int(bar * SR)
    tt = np.arange(blk) / SR
    env_pad = np.minimum(1, tt / 2.0) * np.minimum(1, (bar - tt) / 2.0) + 0.0
    for b0 in range(0, n, blk):
        ch = chords[(b0 // blk) % 4]
        m = min(blk, n - b0)
        y = np.zeros((m, 2), np.float32)
        for k, f0 in enumerate(ch + [ch[0] / 2]):
            for det, side in ((-0.18, 0), (0.18, 1)):
                f = f0 * (1 + det / 100)
                y[:, side] += (np.sin(2 * np.pi * f * tt[:m] + rng.rand() * 6) * (0.32 if k < 3 else 0.45)).astype(
                    np.float32)
        y *= env_pad[:m, None].astype(np.float32)
        # arpeggio plucks on eighths
        step = 60.0 / bpm / 2
        for j in range(int(bar / step)):
            if rng.rand() < 0.55:
                f = ch[j % 3] * 2
                t0 = int(j * step * SR)
                L = min(int(1.2 * SR), m - t0)
                if L <= 0:
                    continue
                ts = np.arange(L) / SR
                pl = np.sin(2 * np.pi * f * ts) * np.exp(-ts / 0.35) * np.minimum(1, ts / 0.004) * 0.22
                pan = rng.uniform(0.3, 0.7)
                y[t0:t0 + L, 0] += (pl * (1 - pan)).astype(np.float32)
                y[t0:t0 + L, 1] += (pl * pan).astype(np.float32)
        out[b0:b0 + m] += y
    sos = signal.butter(2, 3200, "low", fs=SR, output="sos")
    out = signal.sosfilt(sos, out, axis=0).astype(np.float32)
    air = signal.sosfilt(signal.butter(2, [400, 2400], "band", fs=SR, output="sos"),
                         rng.normal(0, 1, (n, 2)), axis=0).astype(np.float32) * 0.02
    out += air
    rms = np.sqrt((out ** 2).mean()) + 1e-9
    return out / rms * 0.25


# ====================================================================== cold open (highlights)
# A 10-14 s teaser before starting.MOV: the best animated beats of the documentary cut every
# 0.4-0.8 s with zoom punches, a "HIGHLIGHTS" badge and a progress line.  The plan (shots with
# frame ranges, built by build_doc.plan_cold) is plain data so workers can render any frame.
def _punch(img, z, sx=0.0, sy=0.0):
    """Zoom about the frame centre + shake (design px), reflect-padded (no black edges)."""
    if abs(z - 1) < 1e-3 and not sx and not sy:
        return img
    h, w = img.shape[:2]
    M = np.float64([[z, 0, (1 - z) * w / 2 + sx * K], [0, z, (1 - z) * h / 2 + sy * K]])
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


@functools.lru_cache(maxsize=4)
def _badge_sprite(s):
    tx = text(s, 40, CREAM)
    w, h = int(dw(tx) + 92), 66
    S_ = surf(w, h)
    rrect(S_, 0, 0, w - 1, h - 1, 16, CRIMSON)
    rrect(S_, 3, 3, w - 4, h - 4, 13, mix(CRIMSON, CREAM, 0.35), th=2)
    out = to_f(S_)
    return paste(out, tx, 66, (h - dh(tx)) / 2)


@functools.lru_cache(maxsize=2)
def _rec_dot():
    s_ = surf(30, 30)
    circle(s_, (15, 15), 11, CREAM)
    return to_f(s_)


def _badge(img, t, total, top="HIGHLIGHTS", sub="यो भिडियोमा..."):
    a = sm(t / 0.25) * (1 - sm((t - (total - 0.32)) / 0.25))
    if a <= 0.003:
        return img
    e = back(t / 0.45)
    x = 52 - 320 * (1 - clamp01(e))
    b = _badge_sprite(top)
    blit(img, b, x, 50, anchor=(0, 0), alpha=a)
    if int(t * 2.2) % 2 == 0:                                   # blinking REC dot
        blit(img, _rec_dot(), x + 33, 50 + 33, alpha=a)
    if sub:
        e2 = back((t - 0.18) / 0.4)
        blit(img, chip(sub, 34, INK, GOLD), 52 - 320 * (1 - clamp01(e2)), 128, anchor=(0, 0),
             alpha=a * clamp01(e2 * 1.5))
    # progress line along the top edge
    pw = int(W * clamp01(t / max(total, 0.1)))
    if pw > 4:
        r = surf(pw, 8)
        rrect(r, 0, 0, pw - 1, 7, 3, GOLD)
        blit(img, to_f(r), 0, 0, anchor=(0, 0), alpha=0.9 * a)
    return img


def render_cold(plan, f, media):
    """One frame (float RGB, before finish) of the cold open at cold-local frame f."""
    shots = plan["shots"]
    s = next((x for x in shots if x["f0"] <= f < x["f1"]), shots[-1])
    dt = (f - s["f0"]) / FPS
    scene = dict(type=s["type"], p=s["p"], dur=s["dur"], i=s["i"], cues=s.get("cues", {}), fade_in=False)
    img = render(scene, s["lt0"] + dt, f, media)
    burst = s.get("burst")
    z = 1 + (0.15 if burst else 0.085) * math.exp(-dt * 13)
    sx, sy = kick(dt, 15 if burst else 7, 6)
    img = _punch(img, z, sx, sy)
    if burst and dt < 0.09:                                     # camera-flash frame on burst cuts
        a = 0.42 * (1 - dt / 0.09)
        img *= 1 - a
        img += a * fl(CREAM)
    b = plan.get("badge") or ["HIGHLIGHTS", "यो भिडियोमा..."]
    _badge(img, f / FPS, plan["dur"], b[0], b[1] if len(b) > 1 else None)
    return img


def cold_cues(plan):
    """(t, kind) sound cues of the cold open (cold-local seconds)."""
    out = [(0.0, "whoosh")]
    for k, s in enumerate(plan["shots"]):
        t0 = s["f0"] / FPS
        if k:
            if s.get("burst"):
                out.append((t0 - 0.02, "shutter"))
            elif k % 2:
                out.append((t0 - 0.12, "whoosh_s"))
        scene = dict(type=s["type"], p=s["p"], dur=s["dur"], cues=s.get("cues", {}))
        L = (s["f1"] - s["f0"]) / FPS
        for lt, kind in _cue_list(scene):
            if s["lt0"] <= lt < s["lt0"] + L and kind in ("thud", "boom", "chime_s", "pop"):
                out.append((t0 + lt - s["lt0"], kind))
    out.append((max(0.0, plan["dur"] - 1.75), "riser"))
    return sorted(out)


# ====================================================================== A-roll: backdrop + callouts
# Behind the talking head (background removed by RVM): dark documentary backdrop with a
# slowly scrolling perspective grid, a drifting warm glow, dust, and the current topic as a
# huge faint glyph.  It is drawn at design res (1920x1080) and resized: it sits behind the
# person, soft is right.  Callouts live in the left/right thirds, above 64 % of the height.
@functools.lru_cache(maxsize=1)
def _bd_base():
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    c0, c1 = fl(mix(COBALT, INK, 0.70)), fl(mix(INK, SHADOW, 0.12))
    r = np.sqrt(((xx - W * 0.5) / (W * 0.72)) ** 2 + ((yy - H * 0.36) / (H * 0.82)) ** 2)
    k = np.clip(r, 0, 1)[..., None] ** 1.2
    img = c0 * (1 - k) + c1 * k
    n = cv2.GaussianBlur(np.random.RandomState(9).normal(0, 1, (H // 2, W // 2)).astype(np.float32), (0, 0), 1.4)
    img *= 1 + 0.02 * cv2.resize(n, (W, H))[..., None]
    return np.ascontiguousarray(img, np.float32)


@functools.lru_cache(maxsize=64)
def _glow(cx, cy, rx=620, ry=420):
    yy, xx = np.mgrid[0:H // 8, 0:W // 8].astype(np.float32) * 8
    m = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    return cv2.resize(m, (W, H))[..., None]


@functools.lru_cache(maxsize=24)
def _glyph(s, size=230):
    """Text sprite at design density (for the design-res backdrop)."""
    spr = text(s, size, CREAM)
    if K != 1:
        spr = cv2.resize(spr, (max(1, int(spr.shape[1] / K)), max(1, int(spr.shape[0] / K))),
                         interpolation=cv2.INTER_AREA)
    return spr


def _grid(t):
    g = np.zeros((H, W), np.uint8)
    hz = int(H * 0.58)
    vx = W * 0.5 + 50 * math.sin(t * 0.11)
    for i in range(-16, 17):                                    # floor rays to the vanishing point
        cv2.line(g, (int(vx + i * 30), hz), (int(vx + i * 300), H + 40), 150, 1, cv2.LINE_AA)
    ph = (t * 0.32) % 1.0
    for j in range(14):                                         # floor rows scrolling towards us
        d = (j + ph) / 14
        y = int(hz + (H - hz) * d ** 2.2)
        cv2.line(g, (0, y), (W, y), int(40 + 170 * d), 1, cv2.LINE_AA)
    off = (t * 7) % 120
    for x in np.arange(-120, W + 120, 120) + off:               # faint back-wall grid
        cv2.line(g, (int(x), 0), (int(x), hz), 55, 1, cv2.LINE_AA)
    for y in range(40, hz, 120):
        cv2.line(g, (0, y), (W, y), 45, 1, cv2.LINE_AA)
    return g


def aroll_backdrop(t, topic=None, prev=None, mixf=1.0, seed=0):
    """Full-frame float RGB (OH, OW, 3) backdrop for frame time t."""
    img = _bd_base().copy()
    gx, gy = W * (0.5 + 0.2 * math.sin(t * 0.13 + seed)), H * (0.40 + 0.07 * math.sin(t * 0.09 + 1))
    img += fl(GOLD) * (0.085 * _glow(int(gx) // 16 * 16, int(gy) // 16 * 16))
    img += fl(mix(COBALT, SKY, 0.4)) * (0.06 * _glow(int(W - gx) // 16 * 16, int(H * 0.75) // 16 * 16, 800, 300))
    g = _grid(t).astype(np.float32) * (0.11 / 255.0)
    img += g[..., None] * fl(mix(SKY, COBALT, 0.35))
    for s, a in ((prev, 1 - mixf), (topic, mixf)):
        if s and a > 0.01:
            spr = _glyph(s)
            h, w = spr.shape[:2]
            x = W * 0.5 + 70 * math.sin(t * 0.07 + len(s)) - w / 2
            y = H * 0.27 - h / 2 + 10 * math.sin(t * 0.3)
            blit_M(img, spr, T(x, y), alpha=0.075 * a)
    if K != 1:
        img = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_LINEAR)
    dust(img, t, n=30, seed=seed + 3, op=0.07)
    return img


@functools.lru_cache(maxsize=32)
def _focus_mask(cx, cy, rx, ry):
    """Soft ellipse (1 inside) at 1/8 res, resized to output px; args in output px // 8."""
    h, w = OH // 8, OW // 8
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.sqrt(((xx - cx) / max(rx, 1)) ** 2 + ((yy - cy) / max(ry, 1)) ** 2)
    m = np.clip((1.25 - r) / 0.5, 0, 1)
    m = m * m * (3 - 2 * m)
    return cv2.resize(m.astype(np.float32), (OW, OH), interpolation=cv2.INTER_LINEAR)[..., None]


def soft_background(fg, face=None):
    """Fallback without a matte: keep the person sharp in a soft ellipse around the face +
    torso; outside it the original background is blurred, a little darker and desaturated.
    fg: float RGB (OH, OW, 3); face: (cx, cy, fw, fh) output px or None."""
    small = cv2.resize(fg, (OW // 8, OH // 8), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 2.2)
    g = small @ np.array([0.299, 0.587, 0.114], np.float32)
    small = (small * 0.78 + g[..., None] * 0.22) * 0.80 + fl(SHADOW) * 0.035
    bl = cv2.resize(small, (OW, OH), interpolation=cv2.INTER_LINEAR)
    if face is None:
        face = (OW * 0.5, OH * 0.38, OW * 0.2, OH * 0.34)
    cx, cy, fw, fh = face
    m = _focus_mask(int(cx / 8) // 4 * 4, int((cy + 0.85 * fh) / 8) // 4 * 4, int(1.9 * fw / 8) // 4 * 4 + 4,
                    int(2.5 * fh / 8) // 4 * 4 + 4)
    bl += (fg - bl) * m
    return bl


def matte_composite(fg, alpha, bd, prev=None, shadow=(18, 16), shadow_op=0.5):
    """Person over the backdrop.  alpha: uint8 matte (any size); edges softened ~1 px, noise
    crushed, temporally steadied (small changes only, so motion never ghosts), soft drop
    shadow on the backdrop.  Returns (frame, alpha_for_next_frame)."""
    a = alpha.astype(np.float32) * (1 / 255.0)
    mh, mw = a.shape
    sk = mw / W                                                    # matte px per design unit
    a = cv2.GaussianBlur(a, (0, 0), max(0.6, 0.9 * sk))
    a = np.clip((a - 0.04) / 0.92, 0, 1)
    if prev is not None and prev.shape == a.shape:
        d = np.abs(a - prev)
        a = np.where(d < 0.10, 0.55 * a + 0.45 * prev, a)
    sh = np.zeros_like(a)
    dx, dy = int(shadow[0] * sk), int(shadow[1] * sk)
    sh[dy:, dx:] = a[:mh - dy, :mw - dx]
    sh = cv2.GaussianBlur(sh, (0, 0), 16 * sk) * shadow_op
    both = cv2.resize(np.dstack([a, sh]), (OW, OH), interpolation=cv2.INTER_LINEAR)
    A, S = both[..., 0:1], both[..., 1:2]
    bd *= 1 - S
    bd += (fg - bd) * A
    return bd, a


# ---------------------------------------------------------------------- callouts
CALLOUT_TOPIC = {"dates": "12月6日", "heartbeat": "緊張", "tags": "読解 · 聴解", "marks": "+15–20", "cards": "在留カード",
                 "sleep": "睡眠", "pass": "合格", "levels": "N5 – N1", "share": "シェア", "outro": "頑張って"}
CO_X = {"left": 0.185, "right": 0.815}
CO_Y = 0.35


class _Put:
    """Callout-local placement: (x, y) relative to the callout centre, scaled by its entry."""

    def __init__(self, img, cx, cy, s, a):
        self.img, self.cx, self.cy, self.s, self.a = img, cx, cy, s, a

    def __call__(self, spr, x=0.0, y=0.0, s=1.0, rot=0.0, alpha=1.0, anchor=(0.5, 0.5), mode="over"):
        if alpha * self.a > 0.003:
            blit(self.img, spr, self.cx + x * self.s, self.cy + y * self.s, s=s * self.s, rot=rot,
                 alpha=clamp01(alpha * self.a), anchor=anchor, mode=mode)


@functools.lru_cache(maxsize=16)
def _panel(w, h):
    s_ = surf(w, h)
    rrect(s_, 0, 0, w - 1, h - 1, 26, mix(INK, SHADOW, 0.45), 212)
    rrect(s_, 3, 3, w - 4, h - 4, 23, GOLD, 170, th=3)
    return with_shadow(to_f(s_), 18, 0.55, 10, 16)[0]


@functools.lru_cache(maxsize=4)
def _mini_red(w=150, h=210):
    s_ = surf(w, h)
    rrect(s_, 0, 0, w - 1, h - 1, 16, CRIMSON)
    rrect(s_, 8, 8, w - 9, h - 9, 11, mix(CRIMSON, CREAM, 0.3), th=3)
    out = to_f(s_)
    for k, s in enumerate(("RED", "CARD")):
        tx = text(s, 40, CREAM)
        paste(out, tx, (w - dw(tx)) / 2, 50 + k * 56)
    return with_shadow(out, 12, 0.6, 8, 12)[0]


def _ecg_local(put, lt, x0, x1, y, amp=46, col=CRIMSON):
    n = 90
    xs = np.linspace(x0, x1, n)
    ph = (xs / 170 - lt * 1.3) % 1.0
    ys = y - amp * (np.exp(-((ph - 0.1) / 0.02) ** 2) - 0.35 * np.exp(-((ph - 0.15) / 0.015) ** 2)
                    + 0.4 * np.exp(-((ph - 0.32) / 0.03) ** 2))
    w_, h_ = int(x1 - x0 + 20), int(2 * amp + 30)
    s_ = surf(w_, h_)
    for i in range(n - 1):
        line(s_, (xs[i] - x0 + 10, ys[i] - y + amp + 15), (xs[i + 1] - x0 + 10, ys[i + 1] - y + amp + 15), col, 5)
    put(to_f(s_), (x0 + x1) / 2, y)


def draw_callout(img, co, t):
    """Draw one callout (dict kind/t0/t1/side/p) at A-roll part time t (design units)."""
    lt = t - co["t0"]
    if lt < 0 or t > co["t1"]:
        return img
    p = co.get("p", {})
    side = co.get("side", "right")
    e = back(lt / 0.42)
    ex = sm((co["t1"] - t) / 0.32)
    dirn = -1 if side == "left" else 1
    cx = W * CO_X[side] + dirn * (90 * (1 - sm(lt / 0.38)) + 70 * (1 - ex))
    cy = H * p.get("y", CO_Y) + 6 * math.sin(t * 1.7)
    put = _Put(img, cx, cy, (0.86 + 0.14 * clamp01(e)) * p.get("scale", 1.0), clamp01(e * 1.6) * ex)
    k = co["kind"]
    if k == "dates":
        put(_panel(520, 370))
        put(text(p.get("title", "Nov 29 – Dec 6"), 44, CREAM), 0, -142)
        a1, a2 = back((lt - 0.10) / 0.35), back((lt - 0.95) / 0.35)
        put(_day_tile(0, ""), -150, -6, s=0.62 * (0.7 + 0.3 * clamp01(a1)), alpha=clamp01(a1))
        put(_day_tile(len(DAYS) - 1, ""), 150, -12, s=0.68 * (0.7 + 0.3 * clamp01(a2)), rot=-4, alpha=clamp01(a2))
        g = sm((lt - 0.35) / 0.6)
        if g > 0:
            aw = int(150 * g)
            s_ = surf(aw + 40, 40)
            rrect(s_, 0, 14, aw, 25, 5, GOLD)
            if g > 0.95:
                poly(s_, [(aw - 6, 2), (aw + 32, 20), (aw - 6, 38)], GOLD)
            put(to_f(s_), -75, -6, anchor=(0, 0.5))
        put(chip(p.get("chip", "७ दिन बाँकी"), 38, INK, GOLD), 0, 136, alpha=sm((lt - 1.2) / 0.3))
    elif k == "heartbeat":
        put(_panel(500, 300))
        ph = (lt * 1.35) % 1.0
        beat = math.exp(-ph * 10) + 0.6 * math.exp(-max(0, ph - 0.2) * 10) * (ph > 0.2)
        put(icon("heart", 150, CREAM, CRIMSON), -150, -10, s=1 + 0.14 * beat)
        _ecg_local(put, lt, -60, 210, -30)
        put(text(p.get("label", "डर + तनाव"), 54, CRIMSON), 70, 62)
        put(text(p.get("sub", "Stress?"), 34, mix(CREAM, SKY, 0.4), bold=False), 70, 112)
    elif k == "tags":
        tags = p.get("tags", [["読解  Dokkai", "Reading"], ["聴解  Choukai", "Listening"]])
        for j, (lab, sub) in enumerate(tags):
            a = back((lt - 0.08 - 0.32 * j) / 0.36)
            y = -80 + j * 165
            bg, fg = (GOLD, INK) if j % 2 == 0 else (CRIMSON, CREAM)
            put(chip(lab, 56, fg, bg, padx=34, pady=16), 0, y, s=0.8 + 0.2 * clamp01(a), alpha=clamp01(a * 1.5))
            put(text(sub, 34, CREAM, shadow=3), 0, y + 66, alpha=sm((lt - 0.3 - 0.32 * j) / 0.3))
    elif k == "marks":
        put(_panel(480, 320))
        g = sm((lt - 0.15) / 0.7)
        lab = "+%d" % int(round(15 * g)) if g < 1 else p.get("value", "+15–20")
        put(text(lab, 122, GOLD, shadow=4), 0, -36)
        put(text(p.get("label", "Marks"), 52, CREAM), 0, 72)
        _stamp_local(put, lt - 1.05, p.get("stamp", "SAVE"), 150, 110)
    elif k == "cards":
        a = back((lt - 0.05) / 0.4)
        put(with_shadow(_id_card("zairyu"))[0], -60, -30, s=0.52 * (0.8 + 0.2 * clamp01(a)), rot=-7, alpha=clamp01(a))
        dt = lt - 0.7
        if dt > 0:
            g = clamp01(dt / 0.18)
            sx, sy = kick(dt - 0.18, 16) if dt > 0.18 else (0, 0)
            put(_mini_red(), 150 + sx, 10 + sy, s=lerp(2.0, 1.0, g * g), rot=lerp(-25, 10, g), alpha=clamp01(g * 1.5))
        put(icon("warning", 90), -210, -150, alpha=sm((lt - 0.9) / 0.3), s=1 + 0.08 * math.sin(lt * 6))
        put(chip(p.get("chip", "Zairyu Card · Red Card"), 36, CREAM, mix(CRIMSON, INK, 0.2)), 0, 150,
            alpha=sm((lt - 1.0) / 0.3))
    elif k == "sleep":
        put(_panel(480, 320))
        put(icon("moon", 150), -150, -40, s=1 + 0.04 * math.sin(lt * 2), rot=-8)
        put(text(p.get("value", "7–8 Hours"), 70, GOLD, shadow=3), 70, -50)
        put(text(p.get("label", "Sleep"), 50, CREAM), 70, 22)
        put(chip(p.get("chip", "कम्तीमा ७–८ घण्टा निद्रा"), 32, INK, GOLD), 0, 112, alpha=sm((lt - 0.6) / 0.3))
        for j in range(3):                                         # rising z z z
            ph = (lt * 0.6 + j / 3) % 1.0
            put(text("z", 34 + 12 * j, mix(CREAM, SKY, 0.5)), -90 + 24 * j + 20 * ph, -110 - 70 * ph,
                alpha=math.sin(math.pi * ph))
    elif k == "pass":
        dt = lt - 0.12
        if dt > 0:
            st = stamp(p.get("text", "合格"), 150, CRIMSON, p.get("sub", "PASS"))
            g = clamp01(dt / 0.16)
            sx, sy = kick(dt - 0.16, 16) if dt > 0.16 else (0, 0)
            glow = _glow_of(p.get("text", "合格"), p.get("sub", "PASS"))
            put(glow, sx, sy, s=lerp(2.1, 1.0, g * g) * 1.02, rot=-9, alpha=(0.55 + 0.25 * math.sin(lt * 4)) * g,
                mode="add")
            put(st, sx, sy, s=lerp(2.1, 1.0, g * g), rot=-9, alpha=clamp01(g * 1.4))
    elif k == "levels":
        levels = p.get("levels", ["N5", "N4", "N3", "N2", "N1"])
        cols = [COBALT, mix(COBALT, GOLD, 0.5), GOLD, mix(GOLD, CRIMSON, 0.5), CRIMSON]
        n = len(levels)
        put(_panel(540, 290))
        put(text(p.get("title", "JLPT Level"), 40, CREAM), 0, -100)
        for j, lv in enumerate(levels):
            a = back((lt - 0.08 - 0.16 * j) / 0.32)
            put(_level_disc(lv, cols[j % len(cols)]), (j - (n - 1) / 2) * 98, -8 + 6 * math.sin(lt * 2 + j),
                s=(0.6 + 0.4 * clamp01(a)) * 0.98, alpha=clamp01(a * 1.5))
        put(chip(p.get("chip", "तपाईं कुन लेभल?"), 40, INK, GOLD), 0, 96, alpha=sm((lt - 0.9) / 0.3))
    elif k == "share":
        put(_panel(520, 330))
        put(text(p.get("title", "कमेन्ट + सेयर"), 52, CREAM), 0, -110)
        for j, (ic, lab) in enumerate((("thumb", "Like"), ("bubble", "Comment"), ("share", "Share"))):
            a = back((lt - 0.2 - 0.18 * j) / 0.32)
            x = (j - 1) * 160
            put(icon(ic, 110, CREAM, GOLD if j != 2 else CRIMSON), x, 0, s=0.6 + 0.4 * clamp01(a), alpha=clamp01(a))
            put(text(lab, 30, mix(CREAM, SKY, 0.4)), x, 82, alpha=clamp01(a))
        tap = lt - 1.3
        if 0 < tap < 0.8:
            r = int(30 + 90 * tap)
            s_ = surf(2 * r + 10, 2 * r + 10)
            circle(s_, (r + 5, r + 5), r, GOLD, th=5)
            put(to_f(s_), 160, 0, alpha=1 - tap / 0.8)
    elif k == "outro":
        a = back((lt - 0.05) / 0.4)
        put(chip(p.get("text", "頑張ってください!"), 60, INK, GOLD, padx=36, pady=18), 0, -20,
            s=0.7 + 0.3 * clamp01(a), rot=-3, alpha=clamp01(a * 1.5))
        put(text(p.get("sub", "धेरै-धेरै शुभकामना!"), 40, CREAM, shadow=3), 0, 70, alpha=sm((lt - 0.5) / 0.3))
        for j in range(5):
            ph = (lt * 0.8 + j * 0.21) % 1.0
            ang = j * 72 + lt * 40
            rr = 190 + 30 * ph
            put(_spark(), rr * math.cos(math.radians(ang)), -20 + 0.45 * rr * math.sin(math.radians(ang)),
                s=0.6 + 0.6 * math.sin(math.pi * ph), alpha=math.sin(math.pi * ph), rot=lt * 90)
    return img


def _stamp_local(put, dt, s, x, y, size=70):
    if dt < 0:
        return
    st = stamp(s, size, CRIMSON)
    g = clamp01(dt / 0.16)
    sx, sy = kick(dt - 0.16, 12) if dt > 0.16 else (0, 0)
    put(st, x + sx, y + sy, s=lerp(2.0, 1.0, g * g), rot=-10, alpha=clamp01(g * 1.4))


@functools.lru_cache(maxsize=8)
def _glow_of(s, sub):
    st = stamp(s, 150, CRIMSON, sub)
    g = cv2.GaussianBlur(st, (0, 0), 16 * K)
    g[..., :3] = g[..., 3:4] * fl(mix(GOLD, CRIMSON, 0.35)) * 1.6
    return g


@functools.lru_cache(maxsize=8)
def _level_disc(lv, col):
    s_ = surf(96, 96)
    circle(s_, (48, 48), 44, col)
    circle(s_, (48, 48), 44, INK, th=4)
    out = to_f(s_)
    tx = text(lv, 40, CREAM if col != GOLD else INK)
    return with_shadow(paste(out, tx, 48 - dw(tx) / 2, 48 - dh(tx) / 2 + 2), 8, 0.5, 4, 6)[0]


@functools.lru_cache(maxsize=1)
def _spark():
    s_ = surf(40, 40)
    poly(s_, [(20, 0), (24, 16), (40, 20), (24, 24), (20, 40), (16, 24), (0, 20), (16, 16)], YELLOW)
    return to_f(s_)


def callout_cues(co):
    """(part-local t, kind) sounds for one callout: a soft whoosh in, then its own accents."""
    t0, k = co["t0"], co["kind"]
    out = [(t0 - 0.08, "whoosh_s")]
    acc = {"dates": [(0.10, "pop"), (0.95, "pop"), (1.3, "chime_s")], "heartbeat": [(0.0, "heartbeat"), (0.74, "heartbeat")],
           "tags": [(0.08, "pop"), (0.40, "pop")], "marks": [(0.15 + 0.1 * j, "tick") for j in range(7)] + [(1.21, "thud")],
           "cards": [(0.05, "pop"), (0.88, "thud")], "sleep": [(0.2, "chime_s")], "pass": [(0.28, "thud"), (0.35, "chime")],
           "levels": [(0.08 + 0.16 * j, "pop") for j in range(5)], "share": [(0.2 + 0.18 * j, "pop") for j in range(3)] + [(1.3, "tap")],
           "outro": [(0.05, "chime")]}.get(k, [(0.05, "pop")])
    out += [(t0 + a, b) for a, b in acc]
    return [(t, kk) for t, kk in out if t < co["t1"]]


# ====================================================================== loudness (BS.1770, 48 kHz)
def lufs_np(x, sr=SR):
    """Integrated loudness (LUFS) of a float (n,) or (n, ch) signal: K-weighting, 400 ms blocks
    (75 % overlap), -70 LUFS absolute and -10 LU relative gates.  -inf if silent."""
    from scipy import signal
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if len(x) < sr * 0.4:
        return -np.inf
    b1, a1 = [1.53512485958697, -2.69169618940638, 1.19839281085285], [1.0, -1.69065929318241, 0.73248077421585]
    b2, a2 = [1.0, -2.0, 1.0], [1.0, -1.99004745483398, 0.99007225036621]
    y = signal.lfilter(b2, a2, signal.lfilter(b1, a1, x, axis=0), axis=0)
    c = np.concatenate([np.zeros((1, y.shape[1])), np.cumsum(y * y, axis=0)])
    blk, hop = int(0.4 * sr), int(0.1 * sr)
    st = np.arange(0, len(y) - blk + 1, hop)
    ms = ((c[st + blk] - c[st]) / blk).sum(1)
    lk = -0.691 + 10 * np.log10(ms + 1e-20)
    g = ms[lk > -70]
    if not len(g):
        return -np.inf
    rel = -0.691 + 10 * np.log10(g.mean()) - 10
    g = ms[(lk > -70) & (lk > rel)]
    return float(-0.691 + 10 * np.log10(g.mean())) if len(g) else -np.inf


def hype_bed(dur, voice_end, seed=7, bpm=100):
    """Energetic/suspense bed for the cold open: pulsing A-minor bass on eighths, offbeat hats,
    a tense minor-second pad; after `voice_end` (the music-only burst) four-on-the-floor kick,
    sixteenth hats and an opening filter.  Ends dead on `dur` (the sub drop lands after it).
    Returns (stereo float32, RMS 1/4, index of the burst start)."""
    from scipy import signal
    n = int(dur * SR)
    t = np.arange(n) / SR
    rng = np.random.RandomState(seed)
    out = np.zeros((n, 2), np.float32)
    beat = 60.0 / bpm
    nb = int(voice_end * SR)
    roots = [55.0, 55.0, 43.65, 49.0]
    e8 = beat / 2
    for j in range(int(dur / e8) + 1):                            # bass pulse
        a = int(j * e8 * SR)
        L = min(int(e8 * SR), n - a)
        if L <= 0:
            break
        f = roots[(j // 8) % 4]
        tt = np.arange(L) / SR
        y = sum(np.sin(2 * np.pi * f * h * tt) / h for h in range(1, 6)) * np.exp(-tt / 0.16) * np.minimum(1, tt / 0.004)
        out[a:a + L] += (y * 0.5)[:, None].astype(np.float32)
    pad = (np.sin(2 * np.pi * 220.0 * t) + 0.8 * np.sin(2 * np.pi * 233.08 * t + 1) +
           0.5 * np.sin(2 * np.pi * 329.63 * t + 2)) * 0.12
    swell = np.minimum(1, t / 1.5) * (0.6 + 0.4 * np.clip(t / max(dur, 1), 0, 1))
    out[:, 0] += (pad * swell).astype(np.float32)
    out[:, 1] += (np.roll(pad, 160) * swell).astype(np.float32)
    hat_n = rng.normal(0, 1, int(0.06 * SR))
    hat = signal.sosfilt(signal.butter(2, 7000, "high", fs=SR, output="sos"), hat_n) * np.exp(-np.arange(len(hat_n)) / SR / 0.018)
    step = beat / 4
    for j in range(int(dur / step) + 1):
        tj = j * step
        burst = tj >= voice_end
        if not burst and j % 2 == 0:                               # voice part: offbeat 8ths only
            continue
        a = int(tj * SR)
        L = min(len(hat), n - a)
        if L > 0:
            g = 0.22 if burst else 0.14
            pan = 0.35 + 0.3 * (j % 2)
            out[a:a + L, 0] += (hat[:L] * g * (1 - pan)).astype(np.float32)
            out[a:a + L, 1] += (hat[:L] * g * pan).astype(np.float32)
    kt = np.arange(int(0.3 * SR)) / SR
    kick_ = np.sin(2 * np.pi * np.cumsum(110 * np.exp(-kt / 0.05) + 45) / SR) * np.exp(-kt / 0.22)
    for j in range(int(dur / beat) + 1):
        tj = j * beat
        if tj < voice_end:
            continue
        a = int(tj * SR)
        L = min(len(kick_), n - a)
        if L > 0:
            out[a:a + L] += (kick_[:L] * 0.9)[:, None].astype(np.float32)
    # filter: closed under the voice, opening through the burst
    lo = signal.sosfilt(signal.butter(2, 1400, "low", fs=SR, output="sos"), out, axis=0).astype(np.float32)
    if nb < n:
        m = np.zeros(n, np.float32)
        m[nb:] = np.clip((t[nb:] - voice_end) / 0.6, 0, 1)
        out = lo * (1 - m[:, None]) + out * m[:, None]
    else:
        out = lo
    f = int(0.03 * SR)
    out[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None]
    rms = np.sqrt((out ** 2).mean()) + 1e-9
    return out / rms * 0.25, nb


def set_res(res="1080p"):
    """Switch output resolution ("1080p" | "4k") in this process and drop every cached sprite
    (worker processes read DOC_RES from the environment at import)."""
    global OW, OH, K
    if res not in RES:
        raise ValueError("res must be one of %s" % list(RES))
    os.environ["DOC_RES"] = res
    OW, OH = RES[res]
    K = res_scale(OW)
    for v in list(globals().values()):
        if hasattr(v, "cache_clear"):
            v.cache_clear()
    _PHOTO.clear()
    return OW, OH
