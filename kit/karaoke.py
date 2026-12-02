"""v2 word-by-word karaoke captions  (project.json "caption_style": "karaoke").

Short 3-5 word lines (kit.align_text.captions chunks, words carry their aligned voice times) in a
dark frosted pill in the lower-third safe zone.  The word being spoken lights up in emerald (gold
for emphasis words: ALL-CAPS words of the script such as ONE / NOT / BEFORE, and `gold_words`) with
a short pop + glow; every other word stays crisp off-white.  English uses Montserrat / Inter, words
with kana / kanji use Noto Sans JP (kit.lang).  Drawn with Pillow into cached RGBA sprites; per
frame only the caption band is blurred (frosted glass) and composited, so 4K costs a few ms.

project.json "captions" keys used here (all optional):
  size 62 (design px at 1920 wide) · y 0.885 (pill centre, fraction of the height) · max_w 0.74
  active "#00E676" · gold "#FFD400" · text "#F1F5F9" · pill "#070B14" · pill_alpha 0.66
  gold_caps true · gold_words [] · acronyms [JLPT, OMR, ...] (ALL-CAPS words that are NOT emphasis)
"""
import functools
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import lang as LG

DEF = dict(size=62, y=0.885, max_w=0.74, active="#00E676", gold="#FFD400", text="#F1F5F9", pill="#070B14",
           pill_alpha=0.66, gold_caps=True, gold_words=[], blur=14,
           acronyms=["JLPT", "OMR", "ID", "HB", "OK", "TV", "USA", "UK", "PDF", "URL", "AM", "PM", "TOEIC", "N1", "N2",
                     "N3", "N4", "N5", "2B", "I"])
ST = dict(DEF)
_PUNCT_ONLY = re.compile(r"^[\W_]+$", re.U)


def configure(cap_cfg):
    ST.clear()
    ST.update(DEF)
    for k, v in (cap_cfg or {}).items():
        if k in DEF:
            ST[k] = v
    _word.cache_clear()
    _layout.cache_clear()


def _rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255.0


@functools.lru_cache(maxsize=16)
def _font(role, px):
    path, idx = LG.ttf(role, 800 if role == "latin" else 900)
    return ImageFont.truetype(path, px, index=idx)


def clean(tok):
    """Display form of a script token ('' = not shown: lone dashes / punctuation)."""
    t = tok.strip().strip("—–").replace("—", " ").strip()
    return "" if not t or _PUNCT_ONLY.match(t) else t


def is_gold(tok):
    core = re.sub(r"[^\w]", "", tok)
    if core.lower() in [w.lower() for w in ST["gold_words"]]:
        return True
    if not ST["gold_caps"] or len(core) < 2 or not core.isalpha() or not core.isupper():
        return False
    return core not in ST["acronyms"]


def _role(tok):
    return "jp" if LG.has_jp(tok) else "latin"


@functools.lru_cache(maxsize=768)
def _word(tok, px, state):
    """Premultiplied float RGBA sprite of one word.  state: 'idle' | 'on' | 'gold'.
    -> (rgba, margin, ascent)."""
    f = _font(_role(tok), px)
    asc, desc = f.getmetrics()
    m = int(px * 0.42) + 2
    w = int(np.ceil(f.getlength(tok))) + 2 * m
    h = asc + desc + 2 * m
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).text((m, m), tok, font=f, fill=255)
    a = np.asarray(mask, np.float32) / 255.0
    sh = np.asarray(mask.filter(ImageFilter.GaussianBlur(px * 0.07)), np.float32) / 255.0
    dy = max(1, int(px * 0.05))
    sh = np.roll(sh, dy, axis=0) * 0.62
    col = _rgb(ST["text"] if state == "idle" else ST["gold"] if state == "gold" else ST["active"])
    rgb = np.zeros((h, w, 3), np.float32)
    al = sh.copy()                                                     # shadow: black, alpha sh
    if state != "idle":
        g = np.asarray(mask.filter(ImageFilter.GaussianBlur(px * 0.20)), np.float32) / 255.0
        g = np.clip(g * 1.25, 0, 1) * 0.85
        rgb = col * g[..., None] + rgb * (1 - g[..., None])
        al = g + al * (1 - g)
    rgb = col * a[..., None] + rgb * (1 - a[..., None])
    al = a + al * (1 - a)
    return np.dstack([rgb, al]).astype(np.float32), m, asc


@functools.lru_cache(maxsize=256)
def _layout(toks, px, max_px):
    """-> (px, [(x, width)], total width, ascent+descent) with the line shrunk to fit max_px."""
    while True:
        lat = _font("latin", px)
        gap = lat.getlength(" ") * 1.1
        ws = [_font(_role(t), px).getlength(t) for t in toks]
        tw = sum(ws) + gap * max(0, len(toks) - 1)
        if tw <= max_px or px <= 26:
            break
        px = int(px * 0.92)
    xs, x = [], 0.0
    for w in ws:
        xs.append((x, w))
        x += w + gap
    asc, desc = _font("latin", px).getmetrics()
    return px, xs, tw, asc + desc, asc


@functools.lru_cache(maxsize=64)
def _pill(w, h, r, sh):
    """(pill alpha, rim alpha, shadow alpha) masks of a rounded rect in a (h+2sh, w+2sh) box."""
    H_, W_ = h + 2 * sh, w + 2 * sh
    ss = 3
    big = np.zeros((H_ * ss, W_ * ss), np.uint8)
    cv2.rectangle(big, ((sh + r) * ss, sh * ss), ((sh + w - r) * ss, (sh + h) * ss), 255, -1)
    cv2.rectangle(big, (sh * ss, (sh + r) * ss), ((sh + w) * ss, (sh + h - r) * ss), 255, -1)
    for cx, cy in ((sh + r, sh + r), (sh + w - r, sh + r), (sh + r, sh + h - r), (sh + w - r, sh + h - r)):
        cv2.circle(big, (cx * ss, cy * ss), r * ss, 255, -1, lineType=cv2.LINE_AA)
    m = cv2.resize(big, (W_, H_), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    er = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=max(1, int(round(h / 70))))
    rim = np.clip(m - er, 0, 1)
    shadow = cv2.GaussianBlur(np.roll(m, max(2, h // 12), axis=0), (0, 0), max(2.0, h / 7.0)) * 0.55
    return m, rim, shadow


def _sm(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def _blit(band, spr, cx, base_y, m, asc, alpha, scale=1.0):
    """Premultiplied sprite onto float band; (cx, base_y) = word centre x / baseline in band px."""
    if alpha <= 0.003:
        return
    if abs(scale - 1) > 1e-3:
        h, w = spr.shape[:2]
        spr = cv2.resize(spr, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        m, asc = m * scale, asc * scale
    h, w = spr.shape[:2]
    x0 = int(round(cx - w / 2))
    y0 = int(round(base_y - asc - m))
    bx0, by0 = max(0, x0), max(0, y0)
    bx1, by1 = min(band.shape[1], x0 + w), min(band.shape[0], y0 + h)
    if bx1 <= bx0 or by1 <= by0:
        return
    s = spr[by0 - y0:by1 - y0, bx0 - x0:bx1 - x0] * alpha
    dst = band[by0:by1, bx0:bx1]
    dst *= 1 - s[..., 3:4]
    dst += s[..., :3]


def cap_words(cap):
    """[(display token, t0, t1, gold)] of a caption (even split when it carries no word times)."""
    raw = cap.get("words")
    if not raw:
        toks = cap["text"].split()
        n = max(1, len(toks))
        d = (cap["t1"] - cap["t0"]) / n
        raw = [(w, cap["t0"] + k * d, cap["t0"] + (k + 1) * d) for k, w in enumerate(toks)]
    out = []
    for w, a, b in raw:
        c = clean(w)
        if c:
            out.append((c, float(a), float(b), is_gold(c)))
    return out


def box(cap, H, W, y=None):
    """Pill bbox in output px (for face-overlap checks)."""
    ws = cap_words(cap)
    if not ws:
        return (0, 0, 0, 0)
    k = W / 1920.0
    px, xs, tw, lh, _asc = _layout(tuple(w[0] for w in ws), int(ST["size"] * k), int(ST["max_w"] * W))
    pw, ph = tw + 2 * int(0.62 * px), lh + 2 * int(0.30 * px)
    cy = (ST["y"] if y is None else y) * H
    return (W / 2 - pw / 2, cy - ph / 2, W / 2 + pw / 2, cy + ph / 2)


def burn(u8, cap, t, y=None):
    """Draw caption `cap` ({t0, t1, text, words: [[w, t0, t1]]}) at time t onto uint8 RGB (in place)."""
    ws = cap_words(cap)
    if not ws:
        return u8
    H, W = u8.shape[:2]
    k = W / 1920.0
    a_in = _sm((t - cap["t0"]) / 0.14)
    a_out = _sm((cap["t1"] - t) / 0.12)
    A = min(a_in, a_out)
    if A <= 0.01:
        return u8
    px, xs, tw, lh, asc = _layout(tuple(w[0] for w in ws), int(ST["size"] * k), int(ST["max_w"] * W))
    padx, pady = int(0.62 * px), int(0.30 * px)
    pw, ph = int(tw) + 2 * padx, lh + 2 * pady
    r = min(ph // 2, int(0.5 * px))
    sh = int(0.45 * px)
    cy = (ST["y"] if y is None else y) * H + (1 - a_in) * 14 * k
    x0 = int(W / 2 - pw / 2) - sh
    y0 = int(cy - ph / 2) - sh
    bw, bh = pw + 2 * sh, ph + 2 * sh
    gx0, gy0, gx1, gy1 = max(0, x0), max(0, y0), min(W, x0 + bw), min(H, y0 + bh)
    if gx1 <= gx0 or gy1 <= gy0:
        return u8
    band = u8[gy0:gy1, gx0:gx1].astype(np.float32) * (1 / 255.0)
    m, rim, shadow = _pill(pw, ph, r, sh)
    m, rim, shadow = [q[gy0 - y0:gy1 - y0, gx0 - x0:gx1 - x0][..., None] for q in (m, rim, shadow)]
    band *= 1 - shadow * A
    frost = cv2.GaussianBlur(band, (0, 0), ST["blur"] * k)
    kp = float(ST["pill_alpha"])
    pill = frost * (1 - kp) + _rgb(ST["pill"]) * kp
    band[:] = band * (1 - m * A) + pill * (m * A)
    band += rim * (0.16 * A)
    base_y = (cy - y0 - (gy0 - y0)) - lh / 2 + asc
    left = (x0 + sh + padx) - gx0
    n = len(ws)
    for i, (tok, t0, t1, gold) in enumerate(ws):
        nxt = ws[i + 1][1] if i + 1 < n else cap["t1"]
        end = max(t1 + 0.06, min(nxt, t1 + 0.35))
        e = _sm((t - t0 + 0.02) / 0.06) * (1 - _sm((t - end + 0.01) / 0.05))
        xw, ww = xs[i]
        cx = left + xw + ww / 2
        if e < 0.999:
            spr, mm, aa = _word(tok, px, "idle")
            _blit(band, spr, cx, base_y, mm, aa, A * (1 - e))
        if e > 0.001:
            spr, mm, aa = _word(tok, px, "gold" if gold else "on")
            pop = 1 + 0.07 * e + 0.05 * e * max(0.0, 1 - (t - t0) / 0.18)
            _blit(band, spr, cx, base_y, mm, aa, A * e, pop)
    u8[gy0:gy1, gx0:gx1] = cv2.convertScaleAbs(np.maximum(band, 0), alpha=255.0, beta=0.5)
    return u8
