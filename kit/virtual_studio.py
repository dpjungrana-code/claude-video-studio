"""v2 virtual studio set behind the RVM (resnet50) cut-out of starting / ending video.

Presets (project.json "studio": {"preset": ...}):
  library_studio    warm dark-wood bookshelves, amber desk lamp, blurred monitor, fairy-light bokeh
  tech_desk_studio  acoustic wall panels, teal/blue LED rim strip, dual blurred monitors
  noir_case_studio  dark shelves, warm spotlight cone + haze, blurred evidence board far behind
Custom: put `studio_bg.jpg` (or .png) in the Drive project folder, or set studio.photo to a
media key / path -- it gets the same lens treatment.

Realism (why it does not look pasted):
  * lens bokeh: the set is drawn with HDR practicals (lamps, LEDs, screens > 1.0) and blurred with
    a true disc kernel, so highlights bloom into round bokeh balls like a fast lens at 4K
  * colour-temperature match: the person is nudged (<= +-5 %) towards the set's white balance
  * light wrap: the blurred set bleeds ~1 matte-edge width onto the person's silhouette
  * rim light in the set's accent colour on the side its practical light comes from
  * soft drop + contact shadow and ambient occlusion on the wall behind the person
  * practical life: monitor glow pulse, lamp breathing, slow floating bokeh dust
  * frosted 3D-glass callouts (kit.motion_gfx.callout_frames): the frame under the panel is
    blurred, then the RGBA panel is laid on top; face-safe left/right third (engine picks side)
"""
import functools
import math
import os

import numpy as np

from . import plates as PL

PRESETS = ("library_studio", "tech_desk_studio", "noir_case_studio")
DW, DH = 1920, 1080                                    # design units
LIGHT = {"library_studio": dict(rim=(1.0, 0.72, 0.42), side=1, temp=(1.03, 1.0, 0.95)),
         "tech_desk_studio": dict(rim=(0.25, 0.92, 0.90), side=-1, temp=(0.97, 1.0, 1.04)),
         "noir_case_studio": dict(rim=(1.0, 0.78, 0.5), side=0, temp=(1.04, 0.99, 0.93))}


def _c(h, k=1.0):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255.0 * k for i in (0, 2, 4)], np.float32)


def _grad(h, w, top, bot):
    y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    return np.broadcast_to(top * (1 - y) + bot * y, (h, w, 3)).copy()


def _glow(img, cx, cy, r, col, k=1.0, sy=None):
    yy, xx = np.ogrid[0:img.shape[0], 0:img.shape[1]]
    m = np.exp(-(((xx - cx) / r) ** 2 + ((yy - cy) / (sy or r)) ** 2)).astype(np.float32)
    img += m[..., None] * col * k
    return m


def _books(img, x0, x1, y0, y1, rng, pal, dark=1.0):
    import cv2
    x = x0
    while x < x1 - 14:
        bw = int(rng.uniform(16, 44))
        bh = int(rng.uniform(0.72, 0.97) * (y1 - y0))
        col = _c(pal[rng.randint(len(pal))], dark * rng.uniform(0.75, 1.1))
        if rng.rand() < 0.07 and x + bw + 30 < x1:                 # leaning book
            pts = np.array([[x, y1], [x + bw, y1], [x + bw + 22, y1 - bh], [x + 22, y1 - bh]], np.int32)
            cv2.fillPoly(img, [pts], tuple(map(float, col)))
            x += bw + 26
            continue
        cv2.rectangle(img, (x, y1 - bh), (x + bw - 2, y1), tuple(map(float, col)), -1)
        for b in (0.18, 0.82):                                      # spine bands
            yb = int(y1 - bh * b)
            cv2.rectangle(img, (x, yb), (x + bw - 2, yb + 4), tuple(map(float, col * 0.55)), -1)
        if rng.rand() < 0.3:
            yb = int(y1 - bh * 0.5)
            cv2.rectangle(img, (x + 3, yb), (x + bw - 5, yb + 10), tuple(map(float, _c("#d9b878", 0.7 * dark))), -1)
        x += bw
        if rng.rand() < 0.08:
            x += int(rng.uniform(20, 60))                          # gap / small object
            cv2.circle(img, (x - 18, y1 - 26), 18, tuple(map(float, _c("#6b5a44", dark))), -1)


def _shelf_unit(img, x0, x1, y0, y1, rng, pal, wood, dark=1.0, rows=5):
    import cv2
    cv2.rectangle(img, (x0, y0), (x1, y1), tuple(map(float, wood * 0.55)), -1)
    step = (y1 - y0) / rows
    for r in range(rows):
        a, b = int(y0 + r * step + 14), int(y0 + (r + 1) * step - 10)
        cv2.rectangle(img, (x0 + 14, a), (x1 - 14, b), tuple(map(float, wood * 0.30)), -1)
        _books(img, x0 + 20, x1 - 20, a + 6, b, rng, pal, dark)
        cv2.rectangle(img, (x0, b), (x1, b + 14), tuple(map(float, wood)), -1)
    cv2.rectangle(img, (x0, y0), (x0 + 16, y1), tuple(map(float, wood * 0.9)), -1)
    cv2.rectangle(img, (x1 - 16, y0), (x1, y1), tuple(map(float, wood * 0.9)), -1)


def _monitor(img, x, y, w, h, screen_top, screen_bot, rng, lines=True, k=1.0):
    import cv2
    cv2.rectangle(img, (x - 8, y - 8), (x + w + 8, y + h + 8), (0.03, 0.03, 0.035), -1)
    scr = _grad(h, w, screen_top * k, screen_bot * k)
    if lines:
        for j in range(int(h / 26)):
            if rng.rand() < 0.8:
                L = int(rng.uniform(0.15, 0.75) * w)
                x0 = int(rng.uniform(0.04, 0.2) * w)
                cv2.rectangle(scr, (x0, 14 + j * 26), (x0 + L, 22 + j * 26), tuple(map(float, screen_top * k * 1.6)), -1)
    img[y:y + h, x:x + w] = scr
    cv2.rectangle(img, (x + w // 2 - 20, y + h + 8), (x + w // 2 + 20, y + h + 70), (0.05, 0.05, 0.06), -1)
    m = np.zeros(img.shape[:2], np.float32)
    m[y:y + h, x:x + w] = 1
    return m


def draw_preset(name, seed=5):
    """Design-res HDR set (float RGB, values > 1 = light sources) + {"screen", "lamp"} masks."""
    import cv2
    rng = np.random.RandomState(seed)
    H, W = DH, DW
    masks = {}
    if name == "tech_desk_studio":
        img = _grad(H, W, _c("#1d2734"), _c("#0b1016"))
        for r in range(4):                                          # acoustic panels
            for c in range(9):
                x, y = 40 + c * 212, 40 + r * 150
                if 700 < x < 1100 and y > 200:
                    continue
                col = _c("#2a3544") if (r + c) % 3 else _c("#1f5f66", 0.75)
                cv2.rectangle(img, (x, y), (x + 196, y + 134), tuple(map(float, col * 0.55)), -1)
                cv2.rectangle(img, (x + 6, y + 6), (x + 190, y + 128), tuple(map(float, col)), -1)
        led = np.zeros((H, W), np.float32)
        cv2.line(led, (0, 652), (W, 652), 1.0, 6)                    # LED strip on the wall
        cv2.line(led, (0, 1010), (W, 1010), 0.7, 4)                  # under-desk strip
        img += led[..., None] * _c("#2de0d0", 2.6)
        img += cv2.GaussianBlur(led, (0, 0), 40)[..., None] * _c("#2de0d0", 0.9)
        cv2.rectangle(img, (0, 720), (W, H), (0.05, 0.06, 0.07), -1)  # desk
        m1 = _monitor(img, 90, 430, 520, 300, _c("#5db7ff"), _c("#1f3d6b"), rng)
        m2 = _monitor(img, 1320, 430, 520, 300, _c("#8f7dff"), _c("#262051"), rng)
        masks["screen"] = np.maximum(m1, m2)
        for k in range(10):                                         # small shelf lights
            _glow(img, 1500 + k * 38, 120, 5, _c("#fff2d6"), 3.0)
        cv2.ellipse(img, (1650, 600), (70, 120), 0, 0, 360, tuple(map(float, _c("#1d3b2a"))), -1)   # plant
        masks["lamp"] = led
    elif name == "noir_case_studio":
        img = _grad(H, W, _c("#15110e"), _c("#080706"))
        pal = ["#3b1f19", "#2a2e24", "#232a36", "#4a3a22", "#3a2a1c", "#5a4a3a"]
        _shelf_unit(img, 0, 520, 60, 1000, rng, pal, _c("#2a1b12"), dark=0.6, rows=5)
        _shelf_unit(img, 1460, W, 60, 1000, rng, pal, _c("#2a1b12"), dark=0.6, rows=5)
        cv2.rectangle(img, (640, 110), (1300, 520), tuple(map(float, _c("#4f3422"))), -1)   # evidence board
        cv2.rectangle(img, (640, 110), (1300, 520), tuple(map(float, _c("#20140c"))), 10)
        pts = []
        for k in range(9):
            x, y = int(680 + rng.uniform(0, 520)), int(150 + rng.uniform(0, 300))
            cv2.rectangle(img, (x, y), (x + int(rng.uniform(60, 110)), y + int(rng.uniform(50, 90))),
                          tuple(map(float, _c("#d8cfbf", rng.uniform(0.6, 0.9)))), -1)
            pts.append((x + 20, y + 6))
        for a, b in zip(pts, pts[1:]):
            cv2.line(img, a, b, tuple(map(float, _c("#c8272d", 1.2))), 3, cv2.LINE_AA)
        cone = np.zeros((H, W), np.float32)                         # spotlight cone + pool
        cv2.fillPoly(cone, [np.array([[880, 0], [1060, 0], [1500, H], [440, H]], np.int32)], 1.0)
        cone = cv2.GaussianBlur(cone, (0, 0), 60) * np.linspace(1.0, 0.25, H, dtype=np.float32)[:, None]
        img += cone[..., None] * _c("#ffcf8a", 0.22)
        _glow(img, 970, 330, 360, _c("#ffcf8a"), 0.28, 260)
        _glow(img, 970, 0, 40, _c("#fff0d0"), 2.5)
        cv2.rectangle(img, (0, 760), (W, H), (0.035, 0.028, 0.024), -1)
        lamp = _glow(img, 300, 700, 28, _c("#9cffb0"), 2.2, 14)    # green banker's lamp
        _glow(img, 300, 720, 160, _c("#7fd18f"), 0.25, 90)
        masks["lamp"] = lamp
        img += 0.02                                                 # haze
    else:                                                           # library_studio
        img = _grad(H, W, _c("#2c1e15"), _c("#120c08"))
        for x in range(0, W, 160):
            cv2.line(img, (x, 0), (x, H), tuple(map(float, _c("#1a120c"))), 3)
        pal = ["#6e2a22", "#2f4a3a", "#2a3550", "#8a6a2a", "#c8b89a", "#5a3a24", "#7a4a2a", "#3d2b48"]
        _shelf_unit(img, 0, 560, 40, 980, rng, pal, _c("#4a2f1c"), rows=5)
        _shelf_unit(img, 1380, W, 40, 980, rng, pal, _c("#4a2f1c"), rows=5)
        for k in range(16):                                         # fairy lights along the top shelf
            x = 30 + k * 34 + 8 * math.sin(k)
            _glow(img, x, 210 + 10 * math.sin(k * 0.8), 4, _c("#ffd59a"), 3.4)
            _glow(img, 1400 + k * 32, 400 + 8 * math.cos(k), 4, _c("#ffd59a"), 3.0)
        cv2.rectangle(img, (0, 820), (W, H), tuple(map(float, _c("#2a1a10"))), -1)   # desk
        masks["screen"] = _monitor(img, 140, 560, 440, 250, _c("#a7c3e8"), _c("#3a5276"), rng, k=1.1)
        shade = np.array([[1520, 560], [1640, 560], [1690, 650], [1470, 650]], np.int32)
        cv2.fillPoly(img, [shade], tuple(map(float, _c("#c89a52", 1.3))))
        cv2.line(img, (1580, 650), (1560, 820), (0.08, 0.06, 0.04), 8)
        lamp = _glow(img, 1580, 668, 30, _c("#fff1cf"), 3.2, 16)
        _glow(img, 1580, 760, 300, _c("#ffb45a"), 0.35, 180)
        _glow(img, 1580, 560, 220, _c("#ffb45a"), 0.20, 260)
        masks["lamp"] = lamp
    return np.ascontiguousarray(img, np.float32), masks


@functools.lru_cache(maxsize=8)
def _disc(r):
    k = 2 * r + 1
    yy, xx = np.mgrid[0:k, 0:k].astype(np.float32) - r
    d = np.clip(r + 0.5 - np.sqrt(xx * xx + yy * yy), 0, 1)
    return (d / d.sum()).astype(np.float32)


def lens_blur(img, r):
    """True disc (bokeh) blur at the image's size; HDR highlights become round balls."""
    import cv2
    if r < 1:
        return img
    return cv2.filter2D(img, -1, _disc(int(r)), borderType=cv2.BORDER_REFLECT)


class Studio:
    """Backdrop + compositor for one A-roll chunk (built once per worker, cached)."""

    def __init__(self, preset="library_studio", ow=1920, oh=1080, photo=None, bokeh=1.0, theme=None, seed=5):
        import cv2
        self.ow, self.oh = ow, oh
        self.preset = preset if preset in PRESETS else "library_studio"
        self.light = LIGHT[self.preset]
        hw, hh = DW // 2, DH // 2
        if photo and os.path.exists(photo):
            im = cv2.imread(photo, cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            h, w = rgb.shape[:2]
            s = max(hw / w, hh / h)
            rgb = cv2.resize(rgb, (int(w * s) + 1, int(h * s) + 1), interpolation=cv2.INTER_AREA)
            y0, x0 = (rgb.shape[0] - hh) // 2, (rgb.shape[1] - hw) // 2
            base = rgb[y0:y0 + hh, x0:x0 + hw]
            lum = base @ np.array([0.299, 0.587, 0.114], np.float32)
            base = base + np.clip(lum - 0.78, 0, None)[..., None] * 4.0 * base     # lift highlights for bokeh
            masks = {"screen": cv2.GaussianBlur((lum > np.percentile(lum, 97)).astype(np.float32), (0, 0), 6)}
            r = int(round(9 * bokeh))
            self.source = "photo"
        else:
            hdr, m = draw_preset(self.preset, seed)
            base = cv2.resize(hdr, (hw, hh), interpolation=cv2.INTER_AREA)
            masks = {k: cv2.resize(v, (hw, hh), interpolation=cv2.INTER_AREA) for k, v in m.items()}
            r = int(round(13 * bokeh))
            self.source = "procedural"
        bl = lens_blur(base, r)
        bl = bl / (1 + 0.22 * np.maximum(bl - 0.8, 0))               # soft shoulder for the HDR balls
        self.base = cv2.resize(np.ascontiguousarray(bl), (ow, oh), interpolation=cv2.INTER_LINEAR)
        self.wrap_src = cv2.resize(cv2.GaussianBlur(bl, (0, 0), 10), (ow, oh), interpolation=cv2.INTER_LINEAR)
        self.masks = {k: cv2.GaussianBlur(v, (0, 0), 14) for k, v in masks.items()}
        fl = np.clip(bl, 0, 1).reshape(-1, 3)
        self.wb = fl.mean(0) / (fl.mean() + 1e-6)
        sc = self.light["rim"]
        self.rim = np.array(sc, np.float32)
        rng = np.random.RandomState(seed + 9)
        self.motes = [(rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(-0.006, 0.006), rng.uniform(-0.012, -0.003),
                       rng.uniform(10, 26), rng.uniform(0, 6.28)) for _ in range(26)]
        # colour-temperature match: deterministic (set white balance + preset temperature), so
        # every render chunk of the same part gets exactly the same gain -> no jumps at chunk joins
        g = 1 + (self.wb - 1) * 0.18
        self._fgain = np.clip(g * np.array(self.light["temp"], np.float32), 0.95, 1.05).astype(np.float32)

    def background(self, t):
        """Animated backdrop at frame time t (float RGB at the output size)."""
        import cv2
        hh, hw = DH // 4, DW // 4
        life = np.zeros((hh, hw, 3), np.float32)
        if "screen" in self.masks:
            m = cv2.resize(self.masks["screen"], (hw, hh))
            life += m[..., None] * np.array([0.45, 0.6, 1.0], np.float32) * (0.05 * math.sin(2 * math.pi * t / 3.7) +
                                                                              0.025 * math.sin(2 * math.pi * t / 1.3))
        if "lamp" in self.masks:
            m = cv2.resize(self.masks["lamp"], (hw, hh))
            life += m[..., None] * self.rim * 0.04 * math.sin(2 * math.pi * t / 5.3)
        for x0, y0, vx, vy, r, ph in self.motes:                     # floating bokeh dust
            x = ((x0 + vx * t) % 1.0) * hw
            y = ((y0 + vy * t) % 1.0) * hh
            a = 0.05 * (0.5 + 0.5 * math.sin(t * 0.6 + ph))
            cv2.circle(life, (int(x), int(y)), max(1, int(r / 4)), (a * 1.0, a * 0.85, a * 0.65), -1, cv2.LINE_AA)
        life = cv2.GaussianBlur(life, (0, 0), 1.2)
        return self.base + cv2.resize(life, (self.ow, self.oh), interpolation=cv2.INTER_LINEAR)

    def composite(self, fg, alpha, t, prev=None):
        """fg float RGB (oh, ow, 3), alpha uint8 matte (any size) -> (frame, steadied alpha)."""
        import cv2
        a = alpha.astype(np.float32) * (1 / 255.0)
        mh, mw = a.shape
        sk = mw / DW
        a = cv2.GaussianBlur(a, (0, 0), max(0.6, 0.9 * sk))
        a = np.clip((a - 0.04) / 0.92, 0, 1)
        if prev is not None and prev.shape == a.shape:
            d = np.abs(a - prev)
            a = np.where(d < 0.10, 0.55 * a + 0.45 * prev, a)
        steady = a
        inv = cv2.GaussianBlur(1 - a, (0, 0), 7 * sk)
        wrap = np.clip(inv * a * 2.2, 0, 1) * 0.55                    # light wrap band inside the edge
        side = self.light["side"]
        if side:
            sh = int(10 * sk) * side
            shifted = np.roll(a, sh, axis=1)
        else:
            shifted = np.roll(a, int(10 * sk), axis=0)                 # light from above
        rim = np.clip(a - shifted, 0, 1)
        rim = cv2.GaussianBlur(rim, (0, 0), 2.5 * sk) * 0.55
        drop = np.zeros_like(a)
        dx, dy = int(16 * sk) * (-side if side else 1), int(22 * sk)
        if dx >= 0:
            drop[dy:, dx:] = a[:mh - dy, :mw - dx]
        else:
            drop[dy:, :mw + dx] = a[:mh - dy, -dx:]
        drop = cv2.GaussianBlur(drop, (0, 0), 22 * sk) * 0.45
        ao = cv2.GaussianBlur(a, (0, 0), 60 * sk) * 0.22
        st = cv2.resize(np.dstack([a, wrap, rim, np.maximum(drop, ao)]), (self.ow, self.oh), interpolation=cv2.INTER_LINEAR)
        A, Wr, Rm, Sh = st[..., 0:1], st[..., 1:2], st[..., 2:3], st[..., 3:4]
        f = fg * self._fgain
        f += (self.wrap_src - f) * Wr
        f += Rm * self.rim * 0.5
        bg = self.background(t)
        bg *= 1 - Sh
        bg += (f - bg) * A
        return bg, steady


_STUDIOS = {}


def studio_for(preset, ow, oh, photo=None, bokeh=1.0, seed=5):
    k = (preset, ow, oh, photo, round(bokeh, 2), seed)
    if k not in _STUDIOS:
        while len(_STUDIOS) >= 2:
            _STUDIOS.pop(next(iter(_STUDIOS)))
        _STUDIOS[k] = Studio(preset, ow, oh, photo, bokeh, seed=seed)
    return _STUDIOS[k]


# ====================================================================== glass callouts
CO_X = {"left": 0.185, "right": 0.815}
CO_Y = 0.35
_PNG = {}


def _png(path):
    if path not in _PNG:
        import cv2
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        while len(_PNG) > 64:
            _PNG.pop(next(iter(_PNG)))
        _PNG[path] = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0 if im is not None else None
    return _PNG[path]


def _frost(img, x0, y0, rgba, extra_y=0):
    """Frosted glass: blur what is under the panel's glass area, then lay the panel on top."""
    import cv2
    h, w = rgba.shape[:2]
    H, W = img.shape[:2]
    y0 += extra_y
    xa, ya, xb, yb = max(0, x0), max(0, y0), min(W, x0 + w), min(H, y0 + h)
    if xb <= xa or yb <= ya:
        return img
    sub = rgba[ya - y0:yb - y0, xa - x0:xb - x0]
    reg = img[ya:yb, xa:xb]
    a = sub[..., 3:4]
    lum = sub[..., :3] @ np.array([0.299, 0.587, 0.114], np.float32)
    glass = np.clip((a[..., 0] - 0.015) * 12, 0, 1) * np.clip((lum - 0.35) * 3, 0, 1)
    glass = cv2.GaussianBlur(glass, (0, 0), 1.5)[..., None]
    k = max(6.0, 0.012 * W)
    fro = cv2.GaussianBlur(reg, (0, 0), k) * 0.92 + 0.02
    reg = reg + (fro - reg) * glass
    reg = sub[..., :3] * a + reg * (1 - a)
    img[ya:yb, xa:xb] = reg
    return img


def draw_glass_callout(img, co, t, frames, K):
    """One glass callout at A-roll part time t.  frames = (dir, meta) from
    motion_gfx.callout_frames, or None -> Python-drawn fallback panel."""
    lt = t - co["t0"]
    if lt < 0 or t > co["t1"]:
        return img
    side = co.get("side", "right")
    cx, cy = DW * CO_X[side], DH * co.get("p", {}).get("y", CO_Y)
    if frames is None:
        return _fallback_panel(img, co, lt, cx, cy, K)
    d, m = frames
    fps = PL.FPS
    if lt < m["in"] / fps:
        idx = int(lt * fps)
    elif lt < m["hold_t"]:
        idx = m["hold"]
    else:
        idx = min(m["hold"] + 1 + int((lt - m["hold_t"]) * fps), m["hold"] + m["out"])
    rgba = _png(os.path.join(d, "%03d.png" % idx))
    if rgba is None:
        return img
    float_y = int(round(5 * K * math.sin(t * 1.4))) if idx == m["hold"] else 0
    x0 = int(round((cx - m["w"] / 2) * K))
    y0 = int(round((cy - m["h"] / 2) * K))
    return _frost(img, x0, y0, rgba, float_y)


def _fallback_panel(img, co, lt, cx, cy, K):
    from . import doc_kit as D
    p = co.get("p", {})
    a = D.sm(lt / 0.5) * D.sm((co["t1"] - co["t0"] - lt) / 0.35)
    if a <= 0.003:
        return img
    rows = [s for s in (p.get("kicker"), str(p["value"]) if p.get("value") is not None else None, p.get("title"),
                        p.get("sub")) if s]
    sprs = [D.text(s, [24, 84, 48, 30][min(k, 3)] if p.get("value") is not None else [24, 48, 30, 30][min(k, 3)],
                   D.CREAM, shadow=2) for k, s in enumerate(rows)]
    w = max([D.dw(s) for s in sprs] + [380]) + 90
    h = sum(D.dh(s) + 10 for s in sprs) + 70
    pan = D.surf(int(w), int(h))
    D.rrect(pan, 0, 0, int(w) - 1, int(h) - 1, 28, D.CREAM, a=46)
    D.rrect(pan, 0, 0, int(w) - 1, int(h) - 1, 28, D.CREAM, a=110, th=2)
    D.rrect(pan, 0, 28, 7, int(h) - 28, 3, D.GOLD)
    spr = D.to_f(pan)
    y = 35
    for s in sprs:
        D.paste(spr, s, 44, y)
        y += D.dh(s) + 10
    rgba = np.dstack([np.clip(spr[..., :3] / np.maximum(spr[..., 3:4], 1e-4), 0, 1), spr[..., 3]]).astype(np.float32)
    rgba[..., 3] *= a
    dx = (1 - D.sm(lt / 0.45)) * 80 * (1 if co.get("side") == "right" else -1)
    return _frost(img, int((cx - w / 2 + dx) * K), int((cy - h / 2) * K), rgba)
