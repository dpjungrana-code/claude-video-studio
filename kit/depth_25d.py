"""v2 2.5D depth-parallax scenes: one photo -> a camera move with real depth separation.

  estimate_depth(path, cache_dir)  Depth Anything V2 (transformers, `depth-anything/Depth-Anything-V2-
                                   Small-hf` / `-Base-hf`) on CUDA -> cached 16-bit PNG in cache/depth/.
                                   No torch / no GPU -> a soft multi-layer pseudo-depth (sky/ground
                                   prior + focus + centre), used at reduced parallax ("multi-layer
                                   Ken Burns" fallback).
  frame(scene, t, media, cache)    float RGB at the output size (CPU: cv2.remap, run in the workers)
  render_plate_gpu(...)            the same maths on CUDA with torch.grid_sample -> plate
  MOVES                            dolly_in  orbit_left  orbit_right  crane_up  dread_push

How the warp avoids tearing: depth is robust-normalised, near regions are grown (grey dilation,
~1.2 % of the width) and feathered, so disocclusions open on the background side; the source is
over-scanned 12 % so no edge is ever revealed; the sample position is solved by 3 fixed-point
steps q = x / s(z(q)) - a (z(q) - z0); where the depth gradient makes the warp stretch, the
image is blended towards a pre-blurred copy (cheap edge in-painting).  Coordinate maps are
computed at half resolution and upsampled (smooth by construction), then one remap at full res.

Atmosphere (scene p): dof (far blur, 0-1), dust (bool), light_leak (bool), lower_third
{title, sub} (kinetic, above the caption band), strength (parallax scale, default 1),
focus (z0, the depth that stays still, default auto = median of the centre).
"""
import functools
import math
import os

import numpy as np

from . import plates as PL

VERSION = "d25d2"
MOVES = ("dolly_in", "orbit_left", "orbit_right", "crane_up", "dread_push")
MODEL = {"small": "depth-anything/Depth-Anything-V2-Small-hf", "base": "depth-anything/Depth-Anything-V2-Base-hf"}
OVERSCAN = 1.12
_PIPE = {}


# ====================================================================== depth
def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:                                              # noqa: BLE001
        return False


def depth_backend():
    """'depth-anything' when transformers + torch (CUDA, or STUDIO_DEPTH_CPU=1) are usable."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except Exception:                                              # noqa: BLE001
        return "pseudo"
    return "depth-anything" if (_cuda() or os.environ.get("STUDIO_DEPTH_CPU")) else "pseudo"


def _da_depth(rgb_u8, size="small"):
    from PIL import Image
    from transformers import pipeline
    name = MODEL.get(size, MODEL["small"])
    if name not in _PIPE:
        _PIPE[name] = pipeline("depth-estimation", model=name, device=0 if _cuda() else -1)
    out = _PIPE[name](Image.fromarray(rgb_u8))
    d = out.get("predicted_depth")
    if d is not None:
        d = d.squeeze().float().cpu().numpy()
    else:
        d = np.asarray(out["depth"], np.float32)
    import cv2
    return cv2.resize(d.astype(np.float32), (rgb_u8.shape[1], rgb_u8.shape[0]), interpolation=cv2.INTER_CUBIC)


def pseudo_depth(rgb):
    """Layered heuristic depth (1 = near): lower in frame, in focus and central -> nearer.
    Quantised softly into 3 planes so the fallback moves like a multi-layer Ken Burns."""
    import cv2
    h, w = rgb.shape[:2]
    s = 384.0 / max(h, w)
    sm = cv2.resize(rgb, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA).astype(np.float32)
    if sm.max() > 1.5:
        sm /= 255.0
    g = sm @ np.array([0.299, 0.587, 0.114], np.float32)
    hh, ww = g.shape
    yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
    ypri = np.clip((yy / hh - 0.25) / 0.75, 0, 1) ** 1.2
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.0), cv2.CV_32F))
    sharp = cv2.GaussianBlur(lap, (0, 0), 9)
    sharp = sharp / (np.percentile(sharp, 98) + 1e-6)
    cen = np.exp(-(((xx - ww / 2) / (ww * 0.42)) ** 2 + ((yy - hh * 0.55) / (hh * 0.5)) ** 2))
    sky = np.clip((sm[..., 2] - sm[..., 0]) * 3 + (g - 0.6) * 2, 0, 1) * (yy < hh * 0.5)
    d = 0.50 * ypri + 0.30 * np.clip(sharp, 0, 1) + 0.20 * cen - 0.35 * sky
    d = cv2.GaussianBlur(d.astype(np.float32), (0, 0), 6)
    d = (d - d.min()) / (np.ptp(d) + 1e-6)
    q = np.clip(d * 3, 0, 2.999)                                   # 3 soft layers
    base = np.floor(q)
    fr = q - base
    fr = np.clip((fr - 0.15) / 0.7, 0, 1)                         # wide, soft transitions
    d = (base + fr * fr * (3 - 2 * fr)) / 3
    return cv2.resize(d.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)


def estimate_depth(path, cache_dir, size="small", log=print):
    """-> (depth float32 0..1 near=1 at the photo's size, source).  Cached in cache_dir/depth."""
    import cv2
    be = depth_backend()
    tag = ("da2" + size) if be == "depth-anything" else "pseudo"
    os.makedirs(os.path.join(cache_dir, "depth"), exist_ok=True)
    cp = os.path.join(cache_dir, "depth", "%s_%s.png" % (PL.key_of(PL.file_sig(path), VERSION), tag))
    alt = [os.path.join(cache_dir, "depth", "%s_%s.png" % (PL.key_of(PL.file_sig(path), VERSION), "da2" + s_))
           for s_ in ("base", "small")]
    for c in [cp] + alt:                                           # a GPU depth map (from Colab) always wins
        if os.path.exists(c):
            d = cv2.imread(c, cv2.IMREAD_UNCHANGED)
            if d is not None:
                return d.astype(np.float32) / 65535.0, os.path.basename(c).rsplit("_", 1)[1][:-4]
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise IOError("cannot read " + path)
    k = 1536.0 / max(im.shape[:2])
    if k < 1:
        im = cv2.resize(im, (int(im.shape[1] * k), int(im.shape[0] * k)), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if be == "depth-anything":
        try:
            d = _da_depth(rgb, size)
            lo, hi = np.percentile(d, 2), np.percentile(d, 98)
            d = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)        # DA2 = relative inverse depth: big = near
        except Exception as e:                                     # noqa: BLE001
            log("    depth: Depth Anything failed (%s) -> pseudo depth" % str(e)[:120])
            d, tag = pseudo_depth(rgb), "pseudo"
            cp = cp.rsplit("_", 1)[0] + "_pseudo.png"
    else:
        d = pseudo_depth(rgb)
    cv2.imwrite(cp, (np.clip(d, 0, 1) * 65535).astype(np.uint16))
    return d.astype(np.float32), tag


# ====================================================================== camera
def _ss(u):
    u = min(1.0, max(0.0, u))
    return u * u * u * (u * (u * 6 - 15) + 10)


def camera(move, u, strength=1.0, zoom=0.12):
    """progress u (0..1, eased inside) -> (scale, pan_x, pan_y, par_x, par_y, kz)."""
    e = _ss(u)
    a = 0.032 * strength
    if move == "orbit_left":
        return 1.05, 0.0, 0.0, lerp(-a, a, e), 0.0, 0.0
    if move == "orbit_right":
        return 1.05, 0.0, 0.0, lerp(a, -a, e), 0.0, 0.0
    if move == "crane_up":
        return lerp(1.03, 1.03 + zoom * 0.4, e), 0.0, 0.0, 0.0, lerp(0.85 * a, -0.85 * a, e), 0.0
    if move == "dread_push":                                       # slow push + vertigo: background swells
        ein = u * u * (3 - 2 * u) * 0.6 + 0.4 * u
        return lerp(1.0, 1.0 + zoom * 0.55, ein), 0.0, 0.0, 0.0, 0.0, lerp(0.0, -0.30 * strength, ein)
    return lerp(1.0, 1.0 + zoom, e), 0.0, 0.0, 0.0, lerp(0.0, -0.25 * a, e), lerp(0.0, 0.14 * strength, e)


def lerp(a, b, t):
    return a + (b - a) * t


# ====================================================================== per-photo cache (worker)
_SRC = {}


def _prep(path, cache_dir, ow, oh, dof):
    """Over-scanned, cover-fit source + blurred copy + processed depth + stretch mask, at a
    working size of ~1.15x the output."""
    key = (path, ow, oh, round(dof, 2))
    if key in _SRC:
        return _SRC[key]
    import cv2
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise IOError("cannot read " + path)
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    d, src = estimate_depth(path, cache_dir)
    d = cv2.resize(d, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    # cover-fit crop to 16:9 * overscan, then resize to the working size
    tw, th = int(ow * OVERSCAN), int(oh * OVERSCAN)
    h, w = rgb.shape[:2]
    s = max(tw / w, th / h)
    cw, ch = int(round(tw / s)), int(round(th / s))
    x0, y0 = (w - cw) // 2, (h - ch) // 2
    rgb = cv2.resize(rgb[y0:y0 + ch, x0:x0 + cw], (tw, th), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    d = cv2.resize(d[y0:y0 + ch, x0:x0 + cw], (tw, th), interpolation=cv2.INTER_LINEAR)
    f = rgb.astype(np.float32) / 255.0
    gl = f @ np.array([0.299, 0.587, 0.114], np.float32)          # light documentary unify (as v1 photos)
    f = np.clip((f * 0.9 + gl[..., None] * 0.1 - 0.5) * 1.05 + 0.5, 0, 1) * np.array([1.02, 1.0, 0.96], np.float32)
    # depth: grow near regions, feather edges
    r = max(3, int(0.012 * tw))
    dd = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    dd = cv2.GaussianBlur(dd, (0, 0), 0.6 * r)
    blur = cv2.GaussianBlur(f, (0, 0), max(2.0, 0.004 * tw))
    gx, gy = cv2.Sobel(dd, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(dd, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy) * tw, (0, 0), r)   # depth change per frame width
    hs, ws = th // 2, tw // 2
    small = cv2.resize(dd, (ws, hs), interpolation=cv2.INTER_AREA)
    cen = small[int(hs * 0.3):int(hs * 0.75), int(ws * 0.3):int(ws * 0.7)]
    out = dict(img=f, blur=blur, depth=dd, dsmall=small, grad=grad, src=src, z0=float(np.median(cen)), tw=tw, th=th)
    while len(_SRC) >= 2:
        _SRC.pop(next(iter(_SRC)))
    _SRC[key] = out
    return out


def _maps(S, move_p, ow, oh, z0, strength_scale, xp=np):
    """Source pixel maps (float32) for the output grid -- written with array ops only so the
    same code runs on numpy (CPU) and, via `xp`, mirrors the torch path."""
    import cv2
    s, px, py, ax, ay, kz = move_p
    tw, th = S["tw"], S["th"]
    hs, ws = oh // 2, ow // 2                                      # half-res coordinate grid
    yy, xx = np.mgrid[0:hs, 0:ws].astype(np.float32)
    x = (xx + 0.5) / ws * 2 - 1                                    # -1..1 over the output
    y = (yy + 0.5) / hs * 2 - 1
    dsm = S["dsmall"]
    dh_, dw_ = dsm.shape

    def dsample(qx, qy):
        mx = ((qx / OVERSCAN + 1) * 0.5 * dw_ - 0.5).astype(np.float32)
        my = ((qy / OVERSCAN + 1) * 0.5 * dh_ - 0.5).astype(np.float32)
        return cv2.remap(dsm, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    qx, qy = x / s, y / s
    for _ in range(3):
        z = dsample(qx, qy) - z0
        sc = s * (1 + kz * z)
        qx = x / sc - ax * strength_scale * z * 2 - px
        qy = y / sc - ay * strength_scale * z * 2 - py
    mx = ((qx / OVERSCAN + 1) * 0.5 * tw - 0.5).astype(np.float32)
    my = ((qy / OVERSCAN + 1) * 0.5 * th - 0.5).astype(np.float32)
    mx = cv2.resize(mx, (ow, oh), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize(my, (ow, oh), interpolation=cv2.INTER_LINEAR)
    return mx, my


@functools.lru_cache(maxsize=4)
def _leak(ow, oh):
    import cv2
    yy, xx = np.mgrid[0:oh // 8, 0:ow // 8].astype(np.float32) * 8
    m = np.exp(-(((xx - ow * 0.15) / (ow * 0.35)) ** 2 + ((yy - oh * 0.1) / (oh * 0.45)) ** 2))
    m = cv2.resize(m.astype(np.float32), (ow, oh))
    return m[..., None] * np.array([1.0, 0.62, 0.30], np.float32)


def scene_photo(scene, media):
    p = scene.get("p", {})
    ref = p.get("key") or p.get("img")
    if ref and os.path.isfile(str(ref)):
        return ref
    files = [f for f in (media or {}).get(ref, []) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))]
    if not files:
        return None
    return files[int(p.get("n", 0)) % len(files)]


def frame(scene, t, media, cache_dir, ow, oh, genre_move=None):
    """One float RGB frame (before grade / finish / captions).  CPU path."""
    import cv2
    from . import doc_kit as D
    p = scene.get("p", {})
    path = scene_photo(scene, media)
    if not path:
        img = D.background("night").copy()
        D.dust(img, t, seed=scene.get("i", 0))
        if p.get("label") or (p.get("lower_third") or {}).get("title"):
            D.blit(img, D.text_fit(p.get("label") or p["lower_third"]["title"], 84, D.W * 0.8, color=D.CREAM, shadow=4),
                   D.W / 2, D.SAFE * 0.5)
        return img
    dof = float(p.get("dof", 0.35))
    S = _prep(path, cache_dir, ow, oh, dof)
    T = max(0.5, float(scene["dur"]))
    move = p.get("move") or genre_move or "dolly_in"
    pseudo = S["src"] == "pseudo"
    strength = float(p.get("strength", 1.0)) * (0.55 if pseudo else 1.0)
    cam = camera(move, t / T, strength, float(p.get("zoom", 0.12)))
    z0 = float(p.get("focus", S["z0"]))
    mx, my = _maps(S, cam, ow, oh, z0, 1.0)
    out = cv2.remap(S["img"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    amp = max(abs(cam[3]), abs(cam[4]), abs(cam[5]) * 0.3) * strength
    if amp > 1e-4 or dof > 0:
        bl = cv2.remap(S["blur"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        g = cv2.remap(S["grad"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        m = np.clip(g * amp * (1.5 if pseudo else 6.0) - 0.15, 0, 0.85)   # stretched (disoccluded) zones
        if dof > 0:
            z = cv2.remap(S["depth"], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            m = np.maximum(m, np.clip((z0 - 0.12 - z) * 2.0, 0, 1) * dof)       # only what lies behind the focus
        out += (bl - out) * m[..., None]
    if p.get("light_leak", True):
        out += _leak(ow, oh) * (0.035 + 0.015 * math.sin(t * 0.7)) * (0.5 + 0.5 * _ss(t / 1.2))
    if p.get("dust", True):
        D.dust(out, t, n=34, seed=scene.get("i", 0) + 5, op=0.08)
    lt = p.get("lower_third")
    if lt:
        lower_third(out, lt, t, T)
    if p.get("credit_line"):
        D._credit(out, p["credit_line"])
    return out


def lower_third(img, lt, t, T):
    """Kinetic lower third (design units, above the caption band): accent bar wipes in, title
    slides + unblurs, sub fades; leaves 0.4 s before the cut."""
    from . import doc_kit as D
    a = D.sm((t - 0.35) / 0.5)
    x = D.sm((T - 0.35 - t) / 0.35)
    al = a * x
    if al <= 0.003:
        return img
    ttl = D.text(lt.get("title", ""), 52, D.CREAM, shadow=3)
    y = 0.70 * D.H
    w = D.dw(ttl) + 60
    bar = D.surf(int(10), int(D.dh(ttl) + 40))
    D.rrect(bar, 0, 0, 9, int(D.dh(ttl) + 39), 4, lt.get("color", D.GOLD))
    D.blit(img, D.to_f(bar), 70, y, anchor=(0, 0.5), alpha=al)
    D.blit(img, ttl, 96 - 60 * (1 - a), y - 10, anchor=(0, 0.5), alpha=al)
    if lt.get("sub"):
        sub = D.text(lt["sub"], 30, D.mix(D.CREAM, D.SHADOW, 0.15), bold=False, shadow=2)
        D.blit(img, sub, 98, y + D.dh(ttl) / 2 + 8, anchor=(0, 0.5), alpha=al * D.sm((t - 0.7) / 0.5))
    _ = w
    return img


def cues(scene):
    p = scene.get("p", {})
    out = [(0.0, "whoosh")]
    if p.get("lower_third"):
        out.append((0.4, "slide"))
    if p.get("reveal"):
        out.append((float(p.get("reveal_at", 0.5)) * scene["dur"], "reveal"))
    return out


def spec(scene, media):
    path = scene_photo(scene, media)
    return dict(v=VERSION, p=scene.get("p", {}), dur=round(scene["dur"], 3), photo=PL.file_sig(path) if path else None)


# ====================================================================== GPU path (torch)
def render_plate_gpu(scene, media, cache_dir, out_mp4, key, ow, oh, genre_move=None, log=print):
    """Same picture as frame(), the warp done with torch.grid_sample on CUDA (atmosphere and
    lower third are still drawn by frame()'s CPU helpers on the warped result)."""
    import cv2
    import torch
    import torch.nn.functional as F
    from . import doc_kit as D
    p = scene.get("p", {})
    path = scene_photo(scene, media)
    if not path:
        raise RuntimeError("no photo")
    dof = float(p.get("dof", 0.35))
    S = _prep(path, cache_dir, ow, oh, dof)
    dev = "cuda"
    tt = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)            # noqa: E731
    img = tt(S["img"]).permute(2, 0, 1)[None]
    blr = tt(S["blur"]).permute(2, 0, 1)[None]
    dep = tt(S["depth"])[None, None]
    grd = tt(S["grad"])[None, None]
    dsm = tt(S["dsmall"])[None, None]
    T = max(0.5, float(scene["dur"]))
    move = p.get("move") or genre_move or "dolly_in"
    strength = float(p.get("strength", 1.0)) * (0.55 if S["src"] == "pseudo" else 1.0)
    z0 = float(p.get("focus", S["z0"]))
    n = max(1, int(round(T * PL.FPS)))
    ys = (torch.arange(oh, device=dev, dtype=torch.float32) + 0.5) / oh * 2 - 1
    xs = (torch.arange(ow, device=dev, dtype=torch.float32) + 0.5) / ow * 2 - 1
    y, x = torch.meshgrid(ys, xs, indexing="ij")
    wr = PL.PlateWriter(out_mp4, ow, oh, key)
    try:
        for k in range(n):
            t = k / PL.FPS
            s, px, py, ax, ay, kz = camera(move, t / T, strength, float(p.get("zoom", 0.12)))
            qx, qy = x / s, y / s
            for _ in range(3):
                g = torch.stack([qx / OVERSCAN, qy / OVERSCAN], -1)[None]
                z = F.grid_sample(dsm, g, mode="bilinear", padding_mode="border", align_corners=False)[0, 0] - z0
                sc = s * (1 + kz * z)
                qx = x / sc - ax * z * 2 - px
                qy = y / sc - ay * z * 2 - py
            g = torch.stack([qx / OVERSCAN, qy / OVERSCAN], -1)[None]
            out = F.grid_sample(img, g, mode="bilinear", padding_mode="reflection", align_corners=False)
            amp = max(abs(ax), abs(ay), abs(kz) * 0.3) * strength
            if amp > 1e-4 or dof > 0:
                ks = 1.5 if S["src"] == "pseudo" else 6.0
                bl = F.grid_sample(blr, g, mode="bilinear", padding_mode="reflection", align_corners=False)
                m = (F.grid_sample(grd, g, mode="bilinear", padding_mode="border", align_corners=False) * amp * ks - 0.15).clamp(0, 0.85)
                if dof > 0:
                    zz = F.grid_sample(dep, g, mode="bilinear", padding_mode="border", align_corners=False)
                    m = torch.maximum(m, ((z0 - 0.12 - zz) * 2.0).clamp(0, 1) * dof)
                out = out + (bl - out) * m
            fr = np.ascontiguousarray(out[0].permute(1, 2, 0).float().cpu().numpy())
            if p.get("light_leak", True):
                fr += _leak(ow, oh) * (0.035 + 0.015 * math.sin(t * 0.7)) * (0.5 + 0.5 * _ss(t / 1.2))
            if p.get("dust", True):
                D.dust(fr, t, n=34, seed=scene.get("i", 0) + 5, op=0.08)
            if p.get("lower_third"):
                lower_third(fr, p["lower_third"], t, T)
            wr.write(fr)
        wr.close()
    except Exception:
        wr.abort()
        raise
    _ = cv2
    log("    2.5D %s  %d frames (CUDA grid_sample, depth: %s)" % (os.path.basename(out_mp4), n, S["src"]))
    return out_mp4
