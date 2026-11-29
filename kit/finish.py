"""Old-cartoon finish pass (OpenCV-accelerated, any frame size).

1 px ink soften -> unsharp r5/60% (pale rim on strokes) -> slow mottling of fills
-> chroma blurred more than luma + 2 px off-register -> gentle bloom -> warm tone
-> blacks lifted to deep brown -> light vignette -> fine luma-only grain.
"""
import cv2
import numpy as np

_MOT, _VIG, _GRAIN = {}, {}, {}
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def _field(H, W, k, seed=11):
    key = (H, W, k)
    if key not in _MOT:
        r = np.random.RandomState(seed * 1000 + k)
        f = r.normal(0, 1, (H // 40 + 3, W // 40 + 3)).astype(np.float32)
        f = cv2.GaussianBlur(f, (0, 0), 1.2)
        f /= (np.abs(f).max() + 1e-6)
        _MOT[key] = cv2.resize(f, (W + 120, H + 120), interpolation=cv2.INTER_CUBIC)[:H, :W]
        if len(_MOT) > 8:
            _MOT.pop(next(iter(_MOT)))
    return _MOT[key]


def _mottle(t, H, W):
    k = int(t / 2.0)
    u = t / 2.0 - k
    u = u * u * (3 - 2 * u)
    return _field(H, W, k) * (1 - u) + _field(H, W, k + 1) * u


def _vignette(H, W):
    if (H, W) not in _VIG:
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 * 0.85 + ((y - H / 2) / (H / 2)) ** 2 * 0.6)
        t = np.clip((r - 0.55) / 0.75, 0, 1)
        _VIG[(H, W)] = (1 - 0.24 * t * t * (3 - 2 * t))[..., None].astype(np.float32)
    return _VIG[(H, W)]


def _grain(H, W, frame):
    """12 pre-made grain plates, cycled and offset per frame (luma only)."""
    if (H, W) not in _GRAIN:
        plates = []
        for i in range(12):
            g = np.random.RandomState(9000 + i).normal(0, 1, (H + 64, W + 64)).astype(np.float32)
            plates.append(cv2.GaussianBlur(g, (0, 0), 0.55) * 0.030)
        _GRAIN[(H, W)] = plates
    rng = np.random.RandomState(frame)
    dy, dx = rng.randint(0, 64, 2)
    return _GRAIN[(H, W)][frame % 12][dy:dy + H, dx:dx + W]


_STATIC = {}


def _static(H, W):
    """warm tone x lifted blacks x vignette folded into one multiply + one add."""
    if (H, W) not in _STATIC:
        v = _vignette(H, W)
        warm = np.array([1.03, 1.0, 0.93], np.float32)
        lift = np.array([0.065, 0.036, 0.024], np.float32)
        _STATIC[(H, W)] = (np.ascontiguousarray(v * warm * (1 - lift)), np.ascontiguousarray(v * lift))
    return _STATIC[(H, W)]


def _shift(a, dy, dx):
    return np.roll(a, (dy, dx), (0, 1))


def blur(img, s):
    return cv2.GaussianBlur(img, (0, 0), s) if s > 0 else img


def old_cartoon(img, t, frame, flash=0.0):
    """img: float32 (H, W, 3) RGB 0..1 -> finished float32 image (not clipped; use to_u8).

    Same look as the original RGB pass (_backup/pre_upgrade_*/kit/finish.py), ~2.3x faster:
    RGB->YCrCb is linear, so soften + unsharp run on luma only; the wide low-passes and the
    chroma path (blur + 2 px misregister, which yuv420p halves anyway) run at half resolution;
    mottling and the luma-only grain are applied to the single Y channel."""
    img = np.ascontiguousarray(img, np.float32)
    H, W = img.shape[:2]
    h2, w2 = max(1, H // 2), max(1, W // 2)
    Y, Cr, Cb = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2YCrCb))
    # 1+2. soften ~1 px, then unsharp r5 60 %:  1.6*G(.65) - 0.6*G(2.58)   (low-pass at half res)
    Yh = cv2.resize(Y, (w2, h2), interpolation=cv2.INTER_AREA)
    lo = cv2.resize(cv2.GaussianBlur(Yh, (0, 0), 1.25), (W, H), interpolation=cv2.INTER_LINEAR)
    Y = cv2.addWeighted(cv2.GaussianBlur(Y, (0, 0), 0.65), 1.6, lo, -0.6, 0)
    # 3+8. slow mottling of fills + fine luma-only grain (x1.05: it now sits under the vignette)
    cv2.multiply(Y, 1.0 + 0.022 * _mottle(t, H, W), dst=Y)
    cv2.scaleAdd(_grain(H, W, frame), 1.05, Y, dst=Y)
    # 4. chroma = G1.8 * unsharp(chroma), blurred more than luma, 2 px off-register (half res)
    def chroma(C, dx, dy):
        c = cv2.resize(C, (w2, h2), interpolation=cv2.INTER_AREA)
        c = cv2.addWeighted(cv2.GaussianBlur(c, (0, 0), 0.95), 1.6, cv2.GaussianBlur(c, (0, 0), 1.57), -0.6, 0)
        T = np.float64([[W / w2, 0, 0.5 * (W / w2 - 1) + dx], [0, H / h2, 0.5 * (H / h2 - 1) + dy]])
        return cv2.warpAffine(c, T, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    img = cv2.cvtColor(cv2.merge([Y, chroma(Cr, 2, 1), chroma(Cb, -2, -1)]), cv2.COLOR_YCrCb2RGB)
    # 5. gentle bloom (quarter res)
    small = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    hi = small * np.clip((small @ LUMA - 0.70) / 0.3, 0, 1)[..., None]
    hi = cv2.resize(cv2.GaussianBlur(hi, (0, 0), 4.0), (W, H), interpolation=cv2.INTER_LINEAR)
    cv2.scaleAdd(hi, 0.16 + 0.5 * flash, img, dst=img)
    # 6+7. warm tone x lifted blacks x vignette: one multiply + one add
    mul, add = _static(H, W)
    cv2.multiply(img, mul, dst=img)
    cv2.add(img, add, dst=img)
    return img


def quick(img):
    """Draft finish: only the warm tone, lifted blacks and vignette (one multiply + one add)."""
    H, W = img.shape[:2]
    mul, add = _static(H, W)
    cv2.multiply(img, mul, dst=img)
    cv2.add(img, add, dst=img)
    return img


def to_u8(img):
    """float 0..1 -> uint8 with saturation (fast)."""
    return cv2.convertScaleAbs(cv2.max(img, 0.0), alpha=255.0, beta=0.5)
