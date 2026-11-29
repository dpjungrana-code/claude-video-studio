"""Nepali captions burned with Pillow + Raqm (HarfBuzz shaping) so Devanagari
matras and conjuncts render correctly.  Bold yellow, thick sepia-black outline,
format-aware safe area (see kit.config.FORMATS)."""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

from .config import CFG

FONT_CANDIDATES = [
    # $DEVANAGARI_FONT (path[:index]) overrides everything
    (os.path.expanduser("~/Library/Fonts/NotoSansDevanagari-Bold.ttf"), 0),
    ("/Library/Fonts/NotoSansDevanagari-Bold.ttf", 0),
    ("/System/Library/Fonts/Kohinoor.ttc", 3),          # macOS: Kohinoor Devanagari Bold
    # Linux / Colab (apt: fonts-noto-core)
    ("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Bold.ttf", 0),
    ("/usr/share/fonts/opentype/noto/NotoSansDevanagari-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansDevanagariUI-Bold.ttf", 0),
    ("/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf", 0),
]


def font_path():
    """(path, index) of the first Devanagari bold font on this machine (macOS or Linux)."""
    env = os.environ.get("DEVANAGARI_FONT")
    if env:
        path, _, idx = env.partition(":")
        return path, int(idx or 0)
    for path, idx in FONT_CANDIDATES:
        if os.path.exists(path):
            return path, idx
    raise FileNotFoundError("No Devanagari font found (Linux: apt-get install fonts-noto-core)")
YELLOW = (255, 226, 26)
BASE_W = {"shorts": 1080, "youtube": 1920}      # width each caption format was designed at
OUTLINE = (23, 11, 8)
_FONTS = {}


def load_font(size):
    if not features.check("raqm"):
        raise RuntimeError("Pillow has no Raqm: Devanagari would render broken.")
    if size not in _FONTS:
        path, idx = font_path()
        _FONTS[size] = ImageFont.truetype(path, size, index=idx, layout_engine=ImageFont.Layout.RAQM)
    return _FONTS[size]


def res_scale(width, base=1920.0):
    """Output-resolution scale: 1.0 at 1920 wide, 2.0 at 3840 (4K)."""
    return width / float(base)


def caption_metrics(size, scale=1.0):
    """(stroke, shadow) in output px for a caption rendered at `size` output px.
    Same rule at every resolution: the floors (6 px / 3 px at 1080p) scale too."""
    return max(int(round(6 * scale)), int(size * 0.12)), max(int(round(3 * scale)), size // 18)


def render_caption(text, alpha=1.0, y_frac=None, scale=None):
    """RGBA uint8 overlay (H, W, 4) for the current format.  `scale` multiplies font size,
    stroke, shadow and the shrink floor (default: frame width / the format's design width,
    i.e. 1.0 for the stock shorts/youtube formats)."""
    W, H = CFG.W, CFG.H
    if scale is None:
        scale = res_scale(W, BASE_W.get(CFG.name, W))
    size = int(round(CFG.cap["cap_size"] * scale))
    maxw = CFG.cap["cap_maxw"] * W
    y_center = (y_frac or CFG.cap["cap_y"]) * H
    while True:
        font = load_font(size)
        stroke, sh = caption_metrics(size, scale)
        bb = font.getbbox(text, stroke_width=stroke, language="ne")
        if bb[2] - bb[0] <= maxw or size <= 40 * scale:
            break
        size -= max(1, int(round(4 * scale)))
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = (W - tw) / 2 - bb[0]
    y = y_center - th / 2 - bb[1]
    d.text((x + sh, y + sh * 1.4), text, font=font, fill=OUTLINE + (150,), stroke_width=stroke,
           stroke_fill=OUTLINE + (150,), language="ne")
    d.text((x, y), text, font=font, fill=YELLOW + (255,), stroke_width=stroke,
           stroke_fill=OUTLINE + (255,), language="ne")
    a = np.asarray(im).copy()
    if alpha < 1:
        a[..., 3] = (a[..., 3].astype(np.float32) * alpha).astype(np.uint8)
    return a


_PATCH = {}


def caption_patch(text, alpha=1.0):
    """Cached caption as a small premultiplied patch: (y0, x0, rgb*a, a)."""
    k = (text, round(alpha, 2), CFG.name)
    if k not in _PATCH:
        ov = render_caption(text, alpha)
        ys, xs = np.nonzero(ov[..., 3])
        if len(ys) == 0:
            _PATCH[k] = None
        else:
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            a = ov[y0:y1, x0:x1, 3:4].astype(np.float32) / 255.0
            _PATCH[k] = (y0, x0, ov[y0:y1, x0:x1, :3].astype(np.float32) * a, a)
        if len(_PATCH) > 64:
            _PATCH.pop(next(iter(_PATCH)))
    return _PATCH[k]


def burn_text(frame_u8, text, alpha=1.0):
    p = caption_patch(text, alpha)
    if p is None:
        return frame_u8
    y0, x0, rgb, a = p
    h, w = a.shape[:2]
    reg = frame_u8[y0:y0 + h, x0:x0 + w].astype(np.float32)
    frame_u8[y0:y0 + h, x0:x0 + w] = (reg * (1 - a) + rgb + 0.5).astype(np.uint8)
    return frame_u8


def burn(frame_u8, overlay):
    a = overlay[..., 3:4].astype(np.float32) / 255.0
    out = frame_u8.astype(np.float32) * (1 - a) + overlay[..., :3].astype(np.float32) * a
    return out.astype(np.uint8)
