"""Camera with per-layer parallax and edge clamping (format-aware)."""
import numpy as np
from .ink import Mat
from .config import CFG


class Camera:
    def __init__(self, cx, cy, zoom=1.0, rot=0.0, ref=None):
        """cx, cy: world point at frame centre.  World units: frame = 1920 tall."""
        self.cx, self.cy, self.zoom, self.rot = cx, cy, zoom, rot
        self.ref = ref if ref is not None else (cx, cy)

    def layer(self, depth=1.0, extent=None, shake=(0.0, 0.0)):
        """Matrix world->screen for a layer at `depth` (1 = subject plane,
        <1 further away, >1 nearer).  `extent` = (x0, y0, x1, y1) of the
        layer's artwork: the camera is clamped so the frame never shows past it."""
        W, H, V = CFG.W, CFG.H, CFG.VIEW
        zd = max(0.2, 1 + (self.zoom - 1) * depth)
        cx = self.ref[0] + (self.cx - self.ref[0]) * depth + shake[0] * depth
        cy = self.ref[1] + (self.cy - self.ref[1]) * depth + shake[1] * depth
        if extent is not None:
            x0, y0, x1, y1 = extent
            hw, hh = W / 2 / (zd * V), H / 2 / (zd * V)
            r = np.radians(abs(self.rot))
            hw, hh = hw * np.cos(r) + hh * np.sin(r), hh * np.cos(r) + hw * np.sin(r)
            cx = float(np.clip(cx, x0 + hw, max(x0 + hw, x1 - hw)))
            cy = float(np.clip(cy, y0 + hh, max(y0 + hh, y1 - hh)))
        return Mat.T(W / 2, H / 2) @ Mat.R(self.rot) @ Mat.S(zd * V) @ Mat.T(-cx, -cy)


def spring(t, amp=0.28, freq=19.0, damp=7.5):
    """Snap-with-overshoot: 0 before t<0; at t=0 jumps to 1+amp then settles to 1."""
    if t < 0:
        return 0.0
    return 1.0 + amp * np.exp(-damp * t) * np.cos(freq * t)


def ease(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = float(np.clip(t, 0, 1))
    return 1 - (1 - t) ** 3


def lerp(a, b, t):
    return a + (b - a) * t


def glide(t):
    """Smootherstep 0..1: symmetric ease-in-out with zero acceleration at both ends (camera moves)."""
    t = float(np.clip(t, 0, 1))
    return t * t * t * (t * (6 * t - 15) + 10)


def kick(dt, amp=22.0, frames=8, fps=24):
    """Impact shake as measured on broadcast cartoons (ricksclips motion study): the offset
    flips sign every frame and is gone in ~8 frames.  Returns ((dx, dy) world units, roll deg)."""
    if dt < 0:
        return (0.0, 0.0), 0.0
    n = int(dt * fps)
    if n >= frames:
        return (0.0, 0.0), 0.0
    k = (1 - n / frames) ** 1.5
    s = 1.0 if n % 2 == 0 else -1.0
    r = np.random.RandomState(n + 17)
    return (s * amp * k * r.uniform(0.6, 1.0), -s * amp * k * r.uniform(0.3, 0.7)), s * 0.35 * k
