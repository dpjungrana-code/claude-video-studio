"""panda_remit: project-local characters, props and raster parts (kit/ and lib/ untouched).

Everything inked here goes through kit.ink (dip-pen polygons, locked palette).  Devanagari
labels are Pillow+Raqm images stored as cached sprites (same cache as the ink parts), so
they composite in the same display lists.  Drawings are in screen px (1080x1920 world,
VIEW = 1 for shorts), density 1.0.
"""
import json
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw

from kit import ink, blob, shape, seed_for, at_scale, Mat, ticks, dots, dash_rows
from kit.palette import (INK, FINE, COBALT, COBALT_D, SKIN, SKIN_D, CREAM, CRIMSON, GOLD, LILAC, SKY,
                         SHADOW, mix, OCHRE, HAIR)
from kit.sprite import Part, Item, CACHE
from kit.caption import load_font
from lib.cast import register_character, _short_spec, _guard_spec, BODIES, hand_svg

HERE = os.path.dirname(os.path.abspath(__file__))
GOLD_L = mix(GOLD, CREAM, 0.45)
GOLD_D = mix(GOLD, SHADOW, 0.35)
CRIMSON_D = mix(CRIMSON, INK, 0.35)
PAPER = mix(CREAM, SKY, 0.18)
WARM = mix(CREAM, GOLD, 0.22)
NIGHT = mix(COBALT_D, INK, 0.25)

# ------------------------------------------------------------------ characters
# a generic migrant worker in Japan (not a real person): short-spec head, cobalt work jacket
_w = _short_spec()
_w.update(brow_w=10, cheeks=False)
register_character("worker", _w, dict(BODIES["short"], suit=COBALT, suit_d=COBALT_D, shirt=COBALT,
                                       trouser=mix(CREAM, SHADOW, 0.5), trouser_d=mix(SHADOW, INK, 0.1)))
# the family member in Nepal gets a different (broad, flat-top) head so he never reads as the worker
_b = _guard_spec()
_b.update(earpiece=False, stubble=False, cheeks=True, pores=6)
register_character("brother", _b, dict(BODIES["short"], shoulder=140))


# ------------------------------------------------------------------ geometry
def rect(x0, y0, x1, y1):
    return np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], float)


def rrect(x0, y0, x1, y1, r, n=5):
    out = []
    for cx, cy, a0 in ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180)):
        for a in np.linspace(a0, a0 + 90, n):
            out.append((cx + r * np.cos(np.radians(a)), cy + r * np.sin(np.radians(a))))
    return np.array(out)


def circ(cx, cy, r, n=36, sy=1.0):
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(th), cy + r * sy * np.sin(th)], 1)


def part(key, fn, cat="pr"):
    return Part("pr|" + key, fn, 1.0, cat)


def I(p, M=None, alpha=1.0):
    return [Item(part=p, M=M if M is not None else Mat(), alpha=alpha)]


# ------------------------------------------------------------------ raster sprites (text, images)
def raster_part(key, make_rgba, d=1.3, cat="pr_img"):
    """A Part whose sprite is a ready RGBA image (centered on its local origin).
    d = image px per local unit (1.3 = the kit's sprite supersample)."""
    p = Part("rimg|" + key, lambda: "", 1.0, cat)
    base = CACHE.path(p)
    if not (os.path.exists(base + ".png") and os.path.exists(base + ".json")):
        rgba = make_rgba()
        h, w = rgba.shape[:2]
        os.makedirs(os.path.dirname(base), exist_ok=True)
        tmp = base + ".%d.tmp" % os.getpid()
        cv2.imwrite(tmp + ".png", cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        os.replace(tmp + ".png", base + ".png")
        json.dump(dict(key=p.key, empty=False, ox=-w / 2 / d, oy=-h / 2 / d, d=d, w=w, h=h), open(tmp, "w"))
        os.replace(tmp, base + ".json")
    return p


def hexrgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))


def text_part(text, size, fill=CREAM, stroke=INK, sw=None, d=1.3):
    """Bold Devanagari/Latin label (Raqm shaped), inked outline, no box."""
    def make():
        s = int(size * d)
        font = load_font(s)
        k = int(round((sw if sw is not None else size * 0.11) * d))
        bb = font.getbbox(text, stroke_width=k, language="ne")
        w, h = bb[2] - bb[0] + 8, bb[3] - bb[1] + 8
        im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        dr = ImageDraw.Draw(im)
        dr.text((4 - bb[0], 4 - bb[1]), text, font=font, fill=hexrgb(fill) + (255,), stroke_width=k,
                stroke_fill=hexrgb(stroke) + (255,), language="ne")
        return np.asarray(im)
    return raster_part("t|%s|%d|%s|%s|%s" % (text, size, fill, stroke, sw), make, d)


def text_size(text, size, sw=None):
    font = load_font(int(size))
    k = int(round(sw if sw is not None else size * 0.11))
    bb = font.getbbox(text, stroke_width=k, language="ne")
    return bb[2] - bb[0], bb[3] - bb[1]


def tag(text, size=64, fill=CREAM, fg=INK, line=INK, pad=(34, 18), seed=0):
    """Inked tag box + label, centered on (0, 0).  Returns items in local px."""
    tw, th = text_size(text, size, sw=0)
    w, h = tw + 2 * pad[0], th + 2 * pad[1]
    box = part("tag|%d|%d|%s|%s|%d" % (w, h, fill, line, seed),
               lambda: shape(rrect(-w / 2, -h / 2, w / 2, h / 2, min(26, h / 3)), fill, seed, w=4.2,
                             smooth=False, line_color=line) +
               blob(rrect(-w / 2 + 8, h / 2 - 12, w / 2 - 8, h / 2 - 4, 4), mix(fill, SHADOW, 0.25), seed + 3,
                    jitter=0.4, smooth=False, op=0.55))
    return I(box) + I(text_part(text, size, fill=fg, stroke=fg, sw=0), Mat.T(0, -2))


# ------------------------------------------------------------------ backgrounds
def _bg(kind):
    W, H = 1080, 1920
    base, lit, mk = dict(sky=(SKY, mix(SKY, CREAM, 0.35), mix(SKY, COBALT, 0.25)),
                         warm=(OCHRE, WARM, mix(OCHRE, CRIMSON, 0.25)),
                         paper=(PAPER, CREAM, mix(PAPER, SHADOW, 0.3)),
                         night=(NIGHT, mix(NIGHT, COBALT, 0.45), mix(NIGHT, CREAM, 0.2)),
                         crimson=(CRIMSON_D, CRIMSON, mix(CRIMSON, GOLD, 0.3)))[kind]
    s = seed_for("bg" + kind)
    out = [blob(rect(-60, -60, W + 60, H + 60), base, s, jitter=0, smooth=False),
           blob(np.array([(-60, -60), (W * 0.82, -60), (W * 0.18, H + 60), (-60, H + 60)]), lit, s + 1,
                jitter=1.2, smooth=False)]
    out.append(dash_rows(rect(0, 0, W, H), spacing=46, dash=14, gap=40, angle=-28, w=2.0, seed=s + 2,
                         color=mk, op=0.45, fine=False, density=0.55))
    rng = np.random.RandomState(s)
    out.append(dots(rng.uniform([0, 0], [W, H], (90, 2)), r=2.2, seed=s + 3, fine=False, color=mk, op=0.5))
    return "".join(out)


def bg(kind):
    return I(part("bg|" + kind, lambda k=kind: _bg(k), cat="pr_bg"))


# ------------------------------------------------------------------ props
def _fuji(s=1.0):
    out = [shape(np.array([(-420, 0), (-90, -360), (90, -360), (420, 0)]) * s, mix(COBALT, SKY, 0.35), 11, w=4)]
    out.append(blob(np.array([(-90, -360), (90, -360), (150, -296), (95, -270), (40, -300), (-10, -262),
                              (-60, -300), (-120, -276), (-150, -296)]) * s, CREAM, 12, smooth=False))
    out.append(blob(np.array([(0, -360), (90, -360), (420, 0), (120, 0)]) * s, mix(COBALT, SHADOW, 0.5), 13,
                    smooth=False, op=0.35))
    return "".join(out)


def fuji(M):
    return I(part("fuji", _fuji, cat="pr_set"), M)


def _himal():
    out = []
    peaks = [(-520, 0, -300, -380, -60, 0), (-200, 0, 40, -520, 300, 0), (140, 0, 380, -340, 600, 0)]
    for k, (a, ay, b, by, c, cy) in enumerate(peaks):
        out.append(shape(np.array([(a, ay), (b, by), (c, cy)]), mix(SHADOW, SKY, 0.3), 30 + k, w=4,
                         smooth=False))
        out.append(blob(np.array([(b, by), (b + (c - b) * 0.55, by + (cy - by) * 0.55), (b, by + 60),
                                  (b - (b - a) * 0.4, by + (ay - by) * 0.4)]), CREAM, 40 + k, smooth=False))
        out.append(blob(np.array([(b, by), (c, cy), (b + 40, cy)]), SHADOW, 50 + k, smooth=False, op=0.35))
    return "".join(out)


def himal(M):
    return I(part("himal", _himal, cat="pr_set"), M)


def _flag_jp():
    return (shape(rect(0, 0, 220, 146), CREAM, 61, w=4, smooth=False) +
            shape(circ(110, 73, 42), CRIMSON, 62, w=0, line=False) +
            ink([(0, 0), (0, 330)], 7, 63))


def _flag_np():
    out = [ink([(0, -10), (0, 330)], 7, 71)]
    pts = np.array([(0, 0), (180, 120), (64, 120), (190, 250), (0, 250)])
    out.append(shape(pts, COBALT, 72, w=4, smooth=False))
    out.append(blob(np.array([(8, 16), (150, 112), (44, 112), (44, 124), (160, 242), (8, 242)]), CRIMSON, 73,
                    smooth=False))
    out.append(blob(circ(46, 80, 18, sy=0.6), CREAM, 74))
    out.append(blob(circ(50, 186, 22), CREAM, 75))
    return "".join(out)


def flag_jp(M):
    return I(part("flag_jp", _flag_jp, cat="pr_set"), M)


def flag_np(M):
    return I(part("flag_np", _flag_np, cat="pr_set"), M)


def coin(kind, M, r=70, alpha=1.0, flip=1.0):
    """Gold coin, symbol label on top; flip = cos of the spin (x squash)."""
    c = part("coin|%d" % r, lambda: shape(circ(0, 0, r), GOLD, 81, w=4.5) +
             ink(circ(0, 0, r * 0.74)[list(range(36)) + [0]], 2.4, 82, color=GOLD_D) +
             blob(np.array([(-r * 0.7, -r * 0.2), (-r * 0.2, -r * 0.72), (-r * 0.05, -r * 0.6),
                            (-r * 0.6, -r * 0.05)]), GOLD_L, 83, op=0.8))
    sym = "¥" if kind == "yen" else "रु"
    Mf = M @ Mat.S(max(0.08, abs(flip)), 1.0)
    out = I(c, Mf, alpha)
    if abs(flip) > 0.3:
        out += I(text_part(sym, int(r * (1.05 if kind == "yen" else 0.85)), fill=CRIMSON_D, stroke=GOLD_L,
                           sw=3), Mf @ Mat.T(0, -2), alpha)
    return out


def _phone(w=520, h=1000):
    out = [shape(rrect(-w / 2, -h / 2, w / 2, h / 2, 70), COBALT_D, 91, w=5, smooth=False),
           blob(rrect(-w / 2 + 26, -h / 2 + 30, w / 2 - 26, h / 2 - 30, 44), CREAM, 92, jitter=0.3, smooth=False),
           blob(rrect(-60, -h / 2 + 12, 60, -h / 2 + 22, 5), INK, 93, jitter=0.2, smooth=False),
           blob(np.array([(w / 2 - 6, -h / 2 + 80), (w / 2 - 6, h / 2 - 80), (w / 2 - 22, h / 2 - 90),
                          (w / 2 - 22, -h / 2 + 90)]), mix(COBALT, CREAM, 0.3), 94, smooth=False, op=0.6)]
    return "".join(out)


def phone(M, w=520, h=1000):
    return I(part("phone|%d|%d" % (w, h), lambda: _phone(w, h)), M)


def screen_box(M, x0, y0, x1, y1, fill, seed=0, line=True):
    return I(part("sbox|%d|%d|%d|%d|%s|%d|%d" % (x0, y0, x1, y1, fill, seed, line),
                  lambda: shape(rrect(x0, y0, x1, y1, min(22, (y1 - y0) / 3)), fill, seed, w=3.4 if line else 0,
                                line=line, smooth=False)), M)


def bar_fill(M, x0, y0, x1, y1, frac, fill, seed=0):
    """Progress fill: a fill blob scaled along x from x0 (no contour, so scaling is clean)."""
    p = part("bar|%d|%d|%s|%d" % (x1 - x0, y1 - y0, fill, seed),
             lambda: blob(rrect(0, 0, x1 - x0, y1 - y0, (y1 - y0) / 2.2), fill, seed, jitter=0.2, smooth=False))
    return I(p, M @ Mat.T(x0, y0) @ Mat.S(max(0.001, frac), 1))


def check(M, s=1.0, color=None):
    color = color or mix(COBALT, SKY, 0.2)
    return I(part("check|%s" % color, lambda: ink([(-60, 0), (-20, 44), (70, -60)], 22, 101, color=color,
                                                     taper=(0.1, 0.25))), M @ Mat.S(s))


def cross(M, s=1.0):
    return I(part("cross", lambda: ink([(-80, -80), (80, 80)], 26, 102, color=CRIMSON) +
                  ink([(80, -80), (-80, 80)], 26, 103, color=CRIMSON)), M @ Mat.S(s))


def arrow(M, length=300, bend=0.25, w=16, color=INK, key="a"):
    """Hand-inked arrow pointing +x, tail at origin."""
    def make():
        L = length
        pts = [(0, 0), (L * 0.35, -L * bend * 0.6), (L * 0.7, -L * bend * 0.5), (L, 0)]
        ang = np.arctan2(0 - (-L * bend * 0.5), L - L * 0.7)
        hl = 26 + w * 2.6
        a1 = (L - hl * np.cos(ang - 0.5), -hl * np.sin(ang - 0.5))
        a2 = (L - hl * np.cos(ang + 0.5), -hl * np.sin(ang + 0.5))
        return (ink(pts, w, 111, color=color, taper=(0.15, 0.05)) +
                shape(np.array([(L + 10 * np.cos(ang), 10 * np.sin(ang)), a1, (L - hl * 0.55 * np.cos(ang), -hl * 0.55 * np.sin(ang)), a2]),
                      color, 112, w=3, smooth=False, line_color=INK))
    return I(part("arrow|%d|%.2f|%d|%s|%s" % (length, bend, w, color, key), make), M)


def dash_path(M, pts, w=7, color=INK, key="d"):
    """Dashed flight path (short pen dashes along a polyline)."""
    def make():
        P = np.asarray(pts, float)
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s = np.concatenate([[0], np.cumsum(seg)])
        out = []
        for k, a in enumerate(np.arange(0, s[-1] - 20, 46)):
            q = [np.array([np.interp(a + u, s, P[:, 0]), np.interp(a + u, s, P[:, 1])]) for u in (0, 14, 26)]
            out.append(ink(q, w, 120 + k, color=color, taper=(0.3, 0.3)))
        return "".join(out)
    return I(part("dpath|%s|%d|%s" % (key, w, color), make), M)


def bezier(p0, p1, p2, n=60):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2)


def stamp_badge(M, alpha=1.0):
    """Big ¥0 seal: crimson disc, gold rim ticks, cream label."""
    p = part("badge", lambda: shape(circ(0, 0, 250, 48), CRIMSON, 131, w=6) +
             ink(circ(0, 0, 208, 48)[list(range(48)) + [0]], 5, 132, color=GOLD) +
             ticks(circ(0, 0, 229, 40), length=14, w=3, seed=133, fine=False, color=GOLD_L) +
             blob(np.array([(-170, -120), (-60, -205), (-40, -180), (-150, -96)]), mix(CRIMSON, CREAM, 0.35), 134,
                  op=0.7))
    return (I(p, M, alpha) + I(text_part("¥0", 210, fill=CREAM, stroke=INK, sw=10), M @ Mat.T(0, -46), alpha) +
            I(text_part("ट्रान्सफर फी", 64, fill=GOLD_L, stroke=INK, sw=6), M @ Mat.T(0, 112), alpha))


def gift_card(M, text="रु ८००", alpha=1.0):
    p = part("gift", lambda: shape(rrect(-330, -210, 330, 210, 34), GOLD, 141, w=5, smooth=False) +
             blob(np.array([(-330, -60), (330, -60), (330, -10), (-330, -10)]), CRIMSON, 142, smooth=False) +
             blob(np.array([(-120, -210), (-70, -210), (-70, 210), (-120, 210)]), CRIMSON, 143, smooth=False) +
             blob(np.array([(-330, -210), (60, -210), (-330, 200)]), GOLD_L, 144, smooth=False, op=0.45) +
             ink(np.array([(-95, -60), (-170, -140), (-200, -95), (-95, -60), (-30, -150), (0, -100), (-95, -60)]),
                 7, 145, color=CRIMSON_D))
    return (I(p, M, alpha) + I(text_part(text, 132, fill=CREAM, stroke=INK, sw=9), M @ Mat.T(110, 100), alpha))


def _bank():
    out = [shape(rect(-300, -40, 300, 330), CREAM, 151, w=4.5, smooth=False),
           shape(np.array([(-350, -40), (0, -240), (350, -40)]), COBALT, 152, w=5, smooth=False),
           shape(rect(-360, 330, 360, 380), mix(CREAM, SHADOW, 0.3), 153, w=4, smooth=False)]
    for k, x in enumerate((-220, -110, 0, 110, 220)):
        out.append(shape(rect(x - 28, 0, x + 28, 320), mix(CREAM, SKY, 0.3), 160 + k, w=3.2, smooth=False))
        out.append(blob(rect(x + 6, 0, x + 28, 320), mix(SHADOW, CREAM, 0.55), 170 + k, smooth=False, op=0.6))
    out.append(blob(np.array([(0, -240), (350, -40), (120, -40)]), COBALT_D, 180, smooth=False, op=0.6))
    return "".join(out)


def bank(M):
    return I(part("bank", _bank, cat="pr_set"), M) + I(text_part("बैंक", 86, fill=GOLD_L, stroke=INK, sw=7),
                                                       M @ Mat.T(0, -110))


def stopwatch(M, ang):
    face = part("watch", lambda: shape(circ(0, 0, 230, 48), CREAM, 191, w=6) +
                shape(rrect(-40, -300, 40, -240, 10), GOLD, 192, w=4, smooth=False) +
                ticks(circ(0, 0, 196, 12), length=22, w=4, seed=193, fine=False) +
                blob(circ(0, 0, 230, 48)[:20].tolist() + [(0, 0)], mix(SKY, CREAM, 0.5), 194, op=0.4))
    hand_ = part("watch_hand", lambda: ink([(0, 30), (0, -175)], 12, 195, color=CRIMSON) +
                 shape(circ(0, 0, 16), INK, 196, w=0, line=False))
    return I(face, M) + I(hand_, M @ Mat.R(ang))


def rate_board(M, k):
    """Dark board with rising gold bars; k = 0..1 growth."""
    p = part("board", lambda: shape(rrect(-380, -300, 380, 300, 30), NIGHT, 201, w=5, smooth=False) +
             dash_rows(rect(-360, -280, 360, 280), spacing=60, dash=40, gap=30, w=1.6, seed=202, color=COBALT,
                       op=0.6, fine=False))
    out = I(p, M)
    for i in range(5):
        h = (90 + 50 * i) * np.clip(k * 1.6 - i * 0.15, 0, 1)
        if h > 2:
            out += I(part("rbar%d" % i, lambda i=i: blob(rect(0, -1, 80, 0), GOLD if i < 4 else mix(GOLD, CREAM, .3),
                                                         220 + i, jitter=0, smooth=False)),
                     M @ Mat.T(-310 + i * 130, 240) @ Mat.S(1, h))
            out += I(part("rbar_ink", lambda: ink([(0, 0), (80, 0)], 5, 230)), M @ Mat.T(-310 + i * 130, 240 - h))
    return out


def ring(M, r, w=14, color=GOLD, key="r"):
    return I(part("ring|%d|%d|%s|%s" % (r, w, color, key),
                  lambda: ink(circ(0, 0, r, 60)[list(range(60)) + [0, 1]], w, 231, color=color, taper=(0.02, 0.02),
                              wobble=0.4)), M)


def play_badge(M, alpha=1.0):
    p = part("play", lambda: shape(rrect(-120, -84, 120, 84, 40), CRIMSON, 241, w=5, smooth=False) +
             blob(np.array([(-34, -46), (52, 0), (-34, 46)]), CREAM, 242, jitter=0.2, smooth=False))
    return I(p, M, alpha)


def qmark(M, alpha=1.0, size=150):
    return I(text_part("?", size, fill=GOLD, stroke=INK, sw=8), M, alpha)


def sparkle(M, k, n=8, r=90, seed=0):
    """Burst of tick marks expanding with k 0..1."""
    out = []
    p = part("spark|%d" % seed, lambda: ink([(0, 0), (34, 0)], 7, 251 + seed, color=GOLD, taper=(0.3, 0.3)))
    for i in range(n):
        a = 360.0 * i / n + seed * 13
        out += I(p, M @ Mat.R(a) @ Mat.T(r * (0.6 + 0.8 * k), 0), max(0.0, 1 - k ** 2))
    return out


def pointing_hand(M, side=1, scale=1.6):
    sc = round(scale, 2)
    return I(Part("pr|hand|%s|%d" % (sc, side), lambda: hand_svg("worker", sc, side, "point", False), sc, "pr_hand"),
             M @ Mat.S(scale))


def share_icon(M):
    p = part("share", lambda: "".join([shape(circ(x, y, 46), CREAM, 261 + i, w=5) for i, (x, y) in
                                       enumerate([(-120, 0), (120, -120), (120, 120)])]) +
             ink([(-80, -20), (80, -100)], 12, 265) + ink([(-80, 20), (80, 100)], 12, 266))
    return I(p, M)


def follow_btn(M):
    from kit.sprite import place
    return place(tag("+ फलो", 84, fill=CRIMSON, fg=CREAM, seed=271), M)


# ------------------------------------------------------------------ screenshots / logo (raw images)
_IMG = {}


def image(name):
    """Premultiplied float32 RGBA mip pyramid of a project image."""
    if name not in _IMG:
        p = {"tiktok": os.path.join(HERE, "build", "assets", "tiktok_clean.png"),
             "logo": os.path.join(HERE, "build", "assets", "logo_hd.png"),
             "youtube": os.path.join(HERE, "youtube_channel.png")}[name]
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im.shape[2] == 3:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2BGRA)
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA).astype(np.float32) / 255.0
        im[..., :3] *= im[..., 3:4]
        pyr = [im]
        while min(pyr[-1].shape[:2]) > 64:
            pyr.append(cv2.pyrDown(pyr[-1]))
        _IMG[name] = pyr
    return _IMG[name]
