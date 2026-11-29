"""SVG document helpers + rsvg-convert rasteriser (renders at 2x, box-downsamples)."""
import io
import os
import shutil
import subprocess
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOOLS = os.path.join(ROOT, ".tools", "bin")


def _tool(name):
    """Bundled .tools/bin binary on the Mac; on Linux/Colab (no .tools/) the one on PATH."""
    p = os.path.join(TOOLS, name)
    return p if os.path.exists(p) else (shutil.which(name) or name)


RSVG = _tool("rsvg-convert")
FFMPEG = _tool("ffmpeg")
FFPROBE = _tool("ffprobe")

from .config import CFG


def svg_doc(body, w=None, h=None):
    w = w or CFG.W
    h = h or CFG.H
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" '
            'viewBox="0 0 %d %d">%s</svg>' % (w, h, w, h, body))


def rasterize(body, w=None, h=None, zoom=2):
    """Render SVG body -> premultiplied float32 RGBA (h, w, 4) in 0..1."""
    w = w or CFG.W
    h = h or CFG.H
    svg = svg_doc(body, w, h).encode()
    p = subprocess.run([RSVG, "-z", str(zoom), "-f", "png", "-b", "none"], input=svg,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
    im = Image.open(io.BytesIO(p.stdout)).convert("RGBA")
    a = np.asarray(im, np.float32) / 255.0
    a[..., :3] *= a[..., 3:4]                       # premultiply
    if zoom > 1:
        hh, ww = a.shape[0] // zoom, a.shape[1] // zoom
        a = a[:hh * zoom, :ww * zoom].reshape(hh, zoom, ww, zoom, 4).mean((1, 3))
    return a


def over(dst, src):
    """Premultiplied 'over'.  dst/src (h,w,4)."""
    return src + dst * (1 - src[..., 3:4])


def to_rgb(pm, bg=(0, 0, 0)):
    return pm[..., :3] + np.asarray(bg, np.float32) * (1 - pm[..., 3:4])
