#!/usr/bin/env python3
"""panda_remit Reels: hybrid A-roll (iPhone talking head) / B-roll (hand-inked 2.5D cel).

  P=.tools/bin/python3
  $P projects/panda_remit/reel.py --plan            shot list + caption chunks, nothing rendered
  $P projects/panda_remit/reel.py --qa              caption-over-face / caption-over-button check
  $P projects/panda_remit/reel.py --preview         one still per shot + contact sheet
  $P projects/panda_remit/reel.py --frames 30 900   chosen frames to PNG
  $P projects/panda_remit/reel.py --draft           half-res B-roll, quick finish, VT 8 Mb/s
  $P projects/panda_remit/reel.py                   final -> projects/panda_remit/panda_remit_reels.mp4
        [--force] [--jobs N] [--encoder vt|x264]

Reuses kit/ (ink, sprite cache + compositor, finish, captions, SFX, camera easing) and lib/cast
(figure rig) unchanged.  The voice is the cleaned iPhone audio (build/audio/voice_clean.wav),
word timings come from align.py (build/align/words.json, your script text).  The real-face
A-roll gets only a light warm grade; the full old-cartoon finish is applied to B-roll art only
(screenshots and the logo are composited after the finish so they stay crisp).
Segments resume: unchanged shots are skipped (build/shorts[/draft]/seg_*.mp4.ok).
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ["CV_FORMAT"] = "shorts"

from kit.config import CFG, set_format, ENCODERS, VT_RATE, KIT_VERSION   # noqa: E402
set_format("shorts")
from kit.raster import FFMPEG                                              # noqa: E402
from kit.sprite import Mat, _draw_items, render_layer, over, _layer_sigma, place, fade   # noqa: E402
from kit.finish import old_cartoon, quick, to_u8                           # noqa: E402
from kit.caption import render_caption                                     # noqa: E402
from kit.camera import spring, ease, ease_out, glide, kick, lerp           # noqa: E402
from kit.voice import chunk_captions                                       # noqa: E402
from kit import audio as AU                                                # noqa: E402
from kit.palette import INK, CREAM, CRIMSON, GOLD, COBALT, SKY, mix        # noqa: E402
import kit.motion as MO                                                    # noqa: E402
import lib.cast as C                                                       # noqa: E402
import library as L                                                        # noqa: E402

NAME = "panda_remit"
SRC = os.path.join(HERE, "IMG_3274.MOV")
VOICE = os.path.join(HERE, "build", "audio", "voice_clean.wav")
WORDS = os.path.join(HERE, "build", "align", "words.json")
BDIR = os.path.join(HERE, "build", "shorts")
FPS = CFG.FPS
W, H = CFG.W, CFG.H
CAP_LOW, CAP_TOP = 0.805, 0.15
FACE = (566.0, 960.0)          # face centre in the 1080x1920 source frame (measured)

# ------------------------------------------------------------------ shot plan (cuts on word starts)
# (start s, kind, variant).  A = your iPhone video.  Times are snapped to the nearest word start.
PLAN = [
    (0.00, "hook", ""),
    (1.20, "A", "punch"),            # 1.25x punch-in
    (3.84, "worker", "confused"),
    (6.46, "logo", "rate"),
    (8.67, "worker", "puzzle"),
    (11.14, "phone", "easy"),
    (13.20, "youtube", "wide"),
    (16.47, "phone", "video"),
    (18.99, "watch", ""),
    (21.25, "worker", "shrug"),
    (23.68, "logo", "plain"),
    (26.20, "flow", "plain"),
    (29.27, "fee", "zero"),
    (32.50, "fee", "others"),
    (34.78, "rate", ""),
    (37.79, "A", "mid1"),
    (40.72, "family", "benefit"),
    (43.79, "phone", "send"),
    (45.80, "youtube", "thumb"),
    (47.57, "tiktok", "mini"),
    (50.66, "phone", "signup"),
    (53.59, "worker", "happy"),
    (55.99, "bonus", "800"),
    (59.03, "flow", "bonus"),
    (61.11, "bank", "steps"),
    (63.75, "bank", "building"),
    (66.70, "youtube", "wide2"),
    (69.20, "tiktok", "mini2"),
    (72.09, "phone", "send2"),
    (74.55, "family", "arrive"),
    (77.56, "A", "mid2"),
    (80.59, "logo", "rate2"),
    (83.00, "youtube", "thumb2"),
    (85.52, "tiktok", "main"),       # "मेरो प्रोफाइलमा रहेको क्लिक टु च्याटमा गएर ..."
    (88.39, "tiktok", "code"),
    (92.87, "bonus", "nocode"),
    (95.31, "fee", "zero2"),
    (98.16, "flow", "family"),
    (101.20, "A", "outro1"),
    (104.31, "share", ""),
    (107.87, "A", "outro2"),
]

# SFX cues per template (local seconds, or fraction of the shot if < 0: -0.5 = half way)
CUES = {
    "hook": [(0.55, "thud"), (0.58, "coin")],
    "logo": [(0.12, "thud"), (0.16, "coin")],
    "flow": [(-0.72, "coin")],
    "fee:zero": [(0.30, "thud"), (0.34, "coin")], "fee:zero2": [(0.30, "thud"), (0.34, "coin")],
    "fee:others": [(-0.55, "pop")],
    "bonus:800": [(0.25, "coin"), (0.55, "coin")], "bonus:nocode": [(0.45, "pop")],
    "phone": [(-0.45, "tap"), (-0.78, "coin")],
    "youtube": [(0.45, "pop")],
    "tiktok:mini": [(1.34, "pop")], "tiktok:mini2": [(0.35, "tap")],
    "tiktok:main": [(1.20, "pop"), (2.08, "tap")], "tiktok:code": [(0.80, "pop"), (2.95, "coin")],
    "share": [(0.30, "pop"), (2.30, "tap")],
    "watch": [(0.25, "pop")], "rate": [(-0.6, "coin")], "bank": [(-0.35, "pop"), (-0.7, "pop")],
    "worker": [(0.3, "pop")], "family": [(-0.5, "coin")],
}


# ------------------------------------------------------------------ timeline
def load_timeline():
    d = json.load(open(WORDS, encoding="utf-8"))
    words = d["words"]
    dur = d["dur"]
    starts = np.array([w["t0"] for w in words])
    shots = []
    for i, (t, kind, var) in enumerate(PLAN):
        if i > 0:
            j = int(np.argmin(np.abs(starts - t)))
            if abs(starts[j] - t) < 0.15:
                t = float(starts[j])
        shots.append(dict(i=i, kind=kind, var=var, t0=t))
    nf = int(round(dur * FPS))
    for s in shots:
        s["f0"] = int(round(s["t0"] * FPS))
    for i, s in enumerate(shots):
        s["f1"] = shots[i + 1]["f0"] if i + 1 < len(shots) else nf
        s["t1"] = s["f1"] / FPS
        s["cap_y"] = CAP_TOP if (s["kind"] == "tiktok" and s["var"] in ("main", "code")) else CAP_LOW
        if s["kind"] == "A":
            s["jump"] = _jump_time(s, starts)
    caps = chunk_captions(words, 1, 3)
    return dict(words=words, dur=dur, frames=nf, shots=shots, caps=caps)


def _jump_time(s, starts):
    """A-roll longer than ~3.4 s gets one jump-cut punch at the word start nearest its middle."""
    if s["t1"] - s["t0"] < 3.4:
        return None
    mid = 0.5 * (s["t0"] + s["t1"])
    j = int(np.argmin(np.abs(starts - mid)))
    return float(starts[j])


TL = load_timeline()


def shot_at(f):
    for s in TL["shots"]:
        if s["f0"] <= f < s["f1"]:
            return s
    return TL["shots"][-1]


def cap_at(t):
    for c in TL["caps"]:
        if c["t0"] <= t < c["t1"]:
            return c
    return None


class Ctx:
    def __init__(self, s, f):
        self.s, self.f = s, f
        self.var = s["var"]
        self.t = f / FPS - s["t0"]
        self.T = s["t1"] - s["t0"]
        fp = (f // 2) * 2
        self.tp = fp / FPS - s["t0"]          # pose time, on twos
        self.u = float(np.clip(self.t / max(self.T, 1e-3), 0, 1))


# ------------------------------------------------------------------ helpers for templates
def cam(c, z0=1.0, z1=1.06, cx=540, cy=880, dx=0.0, dy=0.0):
    z = lerp(z0, z1, glide(c.t / max(c.T, 0.1)))
    return Mat.T(cx + dx * glide(c.u), cy + dy * glide(c.u)) @ Mat.S(z) @ Mat.T(-cx, -cy)


def sp(c, t0, amp=0.3):
    """Spring pop scale (0 before t0)."""
    return spring(c.t - t0, amp)


def pop(M, s):
    return M @ Mat.S(max(s, 1e-3))


def shake(c, t0, amp=18):
    (dx, dy), r = kick(c.t - t0, amp)
    return Mat.T(540 + dx, 960 + dy) @ Mat.R(r) @ Mat.T(-540, -960)


def ink_op(items, blur=0.0):
    return ("ink", items, blur)


def blink(c, seed):
    return MO.blink(c.t + seed * 0.37, seed)


def figure(name, M, s, E, armL, armR, head_rot=0.0):
    P = dict(E=E, head_rot=head_rot, armL=armL, armR=armR)
    return C.figure(name, P, M @ Mat.S(s), s * CFG.VIEW)


def face(c, name, kind, seed, **kw):
    e = C.expr(kind, **kw)
    k = blink(c, seed)
    if k < 1 and not e.get("shock"):
        e["eo"] = round(e["eo"] * k, 1)
    return e


def logo_card(M, alpha=1.0):
    card = L.part("logocard", lambda: L.shape(L.rrect(-300, -300, 300, 300, 40), CREAM, 301, w=6, smooth=False) +
                  L.blob(L.rrect(-282, 250, 282, 286, 12), mix(CREAM, L.SHADOW, 0.25), 302, smooth=False, op=0.7))
    shadow = L.part("logoshadow", lambda: L.blob(L.rrect(-300, -300, 300, 300, 40), L.SHADOW, 303, smooth=False,
                                                 op=0.35))
    return [ink_op(L.I(shadow, M @ Mat.T(22, 26), alpha) + L.I(card, M, alpha)),
            ("img", "logo", M @ Mat.T(-270, -270) @ Mat.S(540 / 1200.0), alpha)]


def ripple(c, M, t0, n=2, r0=30, r1=150, color=CREAM):
    out = []
    for k in range(n):
        u = (c.t - t0 - 0.12 * k) / 0.5
        if 0 <= u <= 1:
            r = lerp(r0, r1, ease_out(u))
            out += L.ring(M @ Mat.S(r / 100.0), 100, w=10, color=color, key="rip")
            out[-1].alpha = (1 - u) ** 1.2
    return out


# ------------------------------------------------------------------ B-roll templates
def T_hook(c):
    M = cam(c, 1.08, 1.0)
    ops = [ink_op(L.bg("sky")),
           ink_op(place(L.fuji(Mat.T(250, 1250) @ Mat.S(0.6)) + L.himal(Mat.T(860, 1250) @ Mat.S(0.55)), M), 0),
           ink_op(place(L.flag_jp(Mat.T(140, 880) @ Mat.S(0.8)) + L.flag_np(Mat.T(860, 860) @ Mat.S(0.8)), M))]
    path = L.bezier((260, 900), (540, 420), (860, 900))
    items = L.dash_path(M, path, key="hook")
    for k in range(4):
        u = np.clip((c.t - 0.07 * k) / 0.5, 0, 1)
        if 0 < u < 1:
            p = path[int(u * (len(path) - 1))]
            items += L.coin("yen" if u < 0.5 else "rupee", M @ Mat.T(*p) @ Mat.R(30 * u), r=62,
                            flip=np.cos(u * np.pi * 3))
    ops.append(ink_op(items))
    s = sp(c, 0.55, 0.35)
    if s > 0:
        ops += logo_card(shake(c, 0.55) @ Mat.T(540, 860) @ Mat.S(0.82 * s))
        ops.append(ink_op(L.sparkle(Mat.T(540, 860), np.clip((c.t - 0.55) / 0.5, 0, 1), n=12, r=360, seed=2)))
    return dict(ops=ops)


def T_logo(c):
    M = cam(c, 1.0, 1.07)
    kind = "crimson" if c.var == "plain" else "night"
    ops = [ink_op(L.bg(kind))]
    s = sp(c, 0.10, 0.3)
    if s > 0:
        ops += logo_card(shake(c, 0.12) @ M @ Mat.T(540, 760) @ Mat.S(1.0 * s))
    ops.append(ink_op(L.sparkle(M @ Mat.T(540, 760), np.clip((c.t - 0.12) / 0.6, 0, 1), n=14, r=420, seed=3)))
    if c.var.startswith("rate"):
        a = ease_out((c.t - 0.45) / 0.5)
        if a > 0:
            items = L.arrow(M @ Mat.T(250, 1330) @ Mat.R(-32) @ Mat.S(a, 1), 520, 0.18, 22, color=GOLD, key="up")
            items += place(L.tag("राम्रो रेट", 80, fill=GOLD, seed=5), M @ Mat.T(700, 1180) @ Mat.S(sp(c, 0.6)))
            ops.append(ink_op(items))
    else:
        t = sp(c, 0.5)
        if t > 0:
            ops.append(ink_op(place(L.tag("पाण्डा रेमिट", 84, fill=CREAM, seed=6), M @ Mat.T(540, 1200) @ Mat.S(t))))
    return dict(ops=ops)


def T_worker(c):
    M = cam(c, 1.0, 1.05)
    ops = [ink_op(L.bg("sky")),
           ink_op(place(L.fuji(Mat.T(780, 1180) @ Mat.S(0.9)), cam(c, 1.0, 1.02)), 1.5),
           ink_op(place(L.flag_jp(Mat.T(90, 520) @ Mat.S(0.9)), M))]
    hb = 3 * np.sin(c.tp * 2.2)
    v = c.var
    items = []
    root = M @ Mat.T(540, 720)
    if v == "confused":
        E = face(c, "worker", "grimace", 1, look=(0.3, -0.4))
        items += figure("worker", root, 1.25, E, (-130, 300, 90, "relax", False), (90, -150, -120, "relax", False), hb)
        for k, (x, y) in enumerate(((800, 330), (300, 380))):
            s = sp(c, 0.2 + 0.3 * k)
            if s > 0:
                items += L.qmark(M @ Mat.T(x, y + 10 * np.sin(c.t * 5 + k)) @ Mat.R(12 - 24 * k) @ Mat.S(s), size=170)
    elif v == "puzzle":
        E = face(c, "worker", "alarm", 2, look=(-0.2, 0.6))
        items += figure("worker", root, 1.25, E, (-60, 190, -60, "grip", False), (60, 200, -120, "grip", False), hb)
        items += L.phone(root @ Mat.T(0, 300) @ Mat.R(-8) @ Mat.S(0.36))
        s = sp(c, 0.35)
        if s > 0:
            items += L.qmark(M @ Mat.T(790, 420) @ Mat.S(s), size=200)
    elif v == "shrug":
        E = face(c, "worker", "grimace", 3, mo=0.3)
        a = ease_out(c.t / 0.4)
        items += figure("worker", root, 1.25, E, (-130 - 110 * a, 300 - 200 * a, 200, "spread", False),
                        (130 + 110 * a, 300 - 200 * a, -20, "spread", False), hb)
        s = sp(c, 0.4)
        if s > 0:
            items += L.play_badge(M @ Mat.T(800, 380) @ Mat.S(0.9 * s)) + L.cross(M @ Mat.T(800, 380) @ Mat.S(0.8 * s))
    else:  # happy
        E = face(c, "worker", "passion", 4, smile=0.6)
        items += figure("worker", root, 1.25, E, (-130, 300, 90, "relax", False), (150, -170, -100, "grip", False), hb)
        items += L.phone(root @ Mat.T(250, -310) @ Mat.R(10) @ Mat.S(0.36))
        s = sp(c, 0.5)
        if s > 0:
            items += L.check(root @ Mat.T(250, -310) @ Mat.S(0.8 * s), color=GOLD)
            items += L.sparkle(root @ Mat.T(250, -310), np.clip((c.t - 0.5) / 0.6, 0, 1), n=10, r=200, seed=4)
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_family(c):
    M = cam(c, 1.0, 1.06)
    ops = [ink_op(L.bg("warm")),
           ink_op(place(L.himal(Mat.T(540, 1060) @ Mat.S(1.1)), cam(c, 1.0, 1.02)), 1.5),
           ink_op(place(L.flag_np(Mat.T(880, 360) @ Mat.S(0.9)), M))]
    hb = 2.5 * np.sin(c.tp * 2.0)
    up = ease_out((c.t - 0.3) / 0.5)
    items = []
    E1 = face(c, "elder", "passion", 5, smile=0.7, mo=0.5)
    E2 = face(c, "brother", "passion", 6, smile=0.8, mo=0.6)
    items += figure("elder", M @ Mat.T(330, 760), 1.0, E1, (-120 - 30 * up, 300 - 330 * up, -110, "spread", False),
                    (120, 300 - 330 * up, -70, "spread", False), hb)
    items += figure("brother", M @ Mat.T(760, 860), 1.05, E2, (-120, 260 - 300 * up, -110, "spread", False),
                    (120 + 30 * up, 260 - 300 * up, -70, "spread", False), -hb)
    for k in range(7):
        u = (c.t - 0.15 * k) / 1.2
        if 0 < u < 1:
            x = 220 + 640 * ((k * 0.37) % 1)
            y = lerp(-120, 760, ease(u))
            items += L.coin("rupee", M @ Mat.T(x, y), r=56, flip=np.cos(u * 9 + k))
    s = sp(c, 0.5 * c.T)
    if s > 0:
        word = {"benefit": "फाइदा", "arrive": "नेपालमै फाइदा"}.get(c.var, "फाइदा")
        items += place(L.tag(word, 92, fill=GOLD, seed=7), M @ Mat.T(540, 1330) @ Mat.S(s))
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_flow(c):
    M = cam(c, 1.0, 1.06)
    ops = [ink_op(L.bg("paper")),
           ink_op(place(L.fuji(Mat.T(250, 1080) @ Mat.S(0.55)) + L.himal(Mat.T(840, 1080) @ Mat.S(0.5)), M), 0),
           ink_op(place(L.flag_jp(Mat.T(140, 640) @ Mat.S(0.75)) + L.flag_np(Mat.T(870, 620) @ Mat.S(0.75)) +
                        place(L.tag("जापान", 72, seed=8), Mat.T(250, 1180)) +
                        place(L.tag("नेपाल", 72, seed=9), Mat.T(840, 1180)), M))]
    path = L.bezier((260, 820), (540, 330), (840, 820))
    items = L.dash_path(M, path, key="flow")
    n = 3 if c.var != "bonus" else 1
    for k in range(n):
        u = np.clip((c.t - 0.2 - 0.35 * k) / (0.55 * c.T), 0, 1)
        if 0 < u < 1:
            p = path[int(u * (len(path) - 1))]
            if c.var == "bonus":
                items += L.gift_card(M @ Mat.T(*p) @ Mat.S(0.32) @ Mat.R(-8 + 16 * u))
            else:
                items += L.coin("yen" if u < 0.5 else "rupee", M @ Mat.T(*p), r=66, flip=np.cos(u * np.pi * 4))
    s = sp(c, 0.75 * c.T)
    if s > 0:
        items += L.sparkle(M @ Mat.T(840, 820), np.clip((c.t - 0.75 * c.T) / 0.5, 0, 1), n=10, r=150, seed=5)
        lab = {"bonus": "रु ८०० पनि", "family": "जिरो येन फी"}.get(c.var)
        if lab:
            items += place(L.tag(lab, 84, fill=GOLD, seed=10), M @ Mat.T(540, 1340) @ Mat.S(s))
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_fee(c):
    M = cam(c, 1.0, 1.07)
    if c.var.startswith("zero"):
        ops = [ink_op(L.bg("night"))]
        items = []
        for k in range(6):
            a = c.t * 1.4 + k * np.pi / 3
            items += L.coin("yen", M @ Mat.T(540 + 380 * np.cos(a), 780 + 380 * np.sin(a)), r=54,
                            flip=np.cos(a * 2))
        s = sp(c, 0.3, 0.4)
        ops.append(ink_op(items))
        if s > 0:
            ops.append(ink_op(L.stamp_badge(shake(c, 0.3, 26) @ M @ Mat.T(540, 780) @ Mat.R(-6) @ Mat.S(1.15 * s))))
            ops.append(ink_op(L.sparkle(M @ Mat.T(540, 780), np.clip((c.t - 0.3) / 0.6, 0, 1), n=16, r=330, seed=6)))
        return dict(ops=ops)
    # others: coins pulled into a crimson fee box
    ops = [ink_op(L.bg("paper"))]
    box = L.part("feebox", lambda: L.shape(L.rrect(-170, -150, 170, 150, 26), CRIMSON, 311, w=5, smooth=False))
    items = place(L.tag("अरू रेमिट", 84, fill=CREAM, seed=11), M @ Mat.T(540, 360))
    items += L.I(box, M @ Mat.T(760, 860)) + L.I(L.text_part("फी", 120, fill=CREAM, stroke=L.INK, sw=7),
                                                M @ Mat.T(760, 850))
    for k in range(4):
        u = np.clip((c.t - 0.15 - 0.3 * k) / 0.7, 0, 1)
        p = L.bezier((220, 1150), (420, 600), (760, 860))[int(u * 59)]
        if u < 1:
            items += L.coin("yen", M @ Mat.T(*p) @ Mat.S(1 - 0.5 * u), r=60, flip=np.cos(u * 8))
    items += L.arrow(M @ Mat.T(200, 1250) @ Mat.R(-50), 380, 0.2, 14, key="fee")
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_rate(c):
    M = cam(c, 1.0, 1.06)
    k = ease_out(c.t / (0.7 * c.T))
    ops = [ink_op(L.bg("sky")), ink_op(L.rate_board(M @ Mat.T(540, 860), k))]
    a = ease_out((c.t - 0.3) / 0.6)
    items = []
    if a > 0:
        items += L.arrow(M @ Mat.T(240, 1040) @ Mat.R(-38) @ Mat.S(a, 1), 640, 0.12, 26, color=CRIMSON, key="rate")
    s = sp(c, 0.2)
    if s > 0:
        items += place(L.tag("राम्रो रेट", 96, fill=GOLD, seed=12), M @ Mat.T(540, 450) @ Mat.S(s))
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_phone(c):
    M = cam(c, 1.0, 1.05)
    v = c.var
    ops = [ink_op(L.bg("crimson" if v in ("video",) else "sky"))]
    P = M @ Mat.T(540, 830)
    items = L.phone(P @ Mat.S(1.04), 540, 1000)
    tap_t = 0.45 * c.T
    if v == "video":
        items += L.screen_box(P, -230, -300, 230, 60, L.NIGHT, 1)
        items += L.play_badge(P @ Mat.T(0, -120) @ Mat.S(1.1 + 0.06 * np.sin(c.t * 8)))
        items += L.bar_fill(P, -200, 110, 200, 136, 1, mix(CREAM, L.SHADOW, 0.3), 2)
        items += L.bar_fill(P, -200, 110, 200, 136, ease(c.u), CRIMSON, 3)
        items += place(L.tag("गाइड भिडियो", 70, seed=13), P @ Mat.T(0, 300))
        ops.append(ink_op(items))
        return dict(ops=ops)
    header = {"easy": "पाण्डा रेमिट", "send": "पैसा पठाउनुहोस्", "send2": "पैसा पठाउनुहोस्",
              "signup": "एकाउन्ट बनाउनुहोस्"}[v]
    items += L.I(L.text_part(header, 56, fill=L.INK, stroke=L.INK, sw=0), P @ Mat.T(0, -380))
    if v == "signup":
        for k in range(3):
            items += L.screen_box(P, -210, -280 + 120 * k, 210, -200 + 120 * k, mix(CREAM, SKY, 0.4), 20 + k)
            items += L.bar_fill(P, -180, -250 + 120 * k, 180, -232 + 120 * k, ease((c.t - 0.2 * k) / 0.4),
                                mix(L.INK, CREAM, 0.5), 30 + k)
    else:
        items += L.screen_box(P, -210, -300, 210, -160, mix(CREAM, SKY, 0.4), 4)
        items += L.screen_box(P, -210, -40, 210, 100, mix(CREAM, GOLD, 0.35), 5)
        items += L.I(L.text_part("¥", 80, fill=L.INK, stroke=L.INK, sw=0), P @ Mat.T(-150, -232))
        items += L.I(L.text_part("रु", 72, fill=L.INK, stroke=L.INK, sw=0), P @ Mat.T(-150, 28))
        items += L.bar_fill(P, -90, -246, 170, -218, 1, mix(L.INK, CREAM, 0.45), 6)
        items += L.bar_fill(P, -90, 14, 170, 42, ease((c.t - 0.2) / 0.5), mix(L.INK, CREAM, 0.45), 7)
        items += L.arrow(P @ Mat.T(0, -150) @ Mat.R(90), 100, 0.0, 10, key="ph")
    items += L.screen_box(P, -200, 200, 200, 300, CRIMSON, 8)
    items += L.I(L.text_part("ठिक छ" if v == "signup" else "पठाउनुहोस्", 52, fill=CREAM, stroke=CREAM, sw=0),
                 P @ Mat.T(0, 246))
    # pointing hand comes in and taps the button
    a = ease_out(c.t / max(tap_t, 0.2))
    press = 1.0 - 0.08 * max(0.0, 1 - abs(c.t - tap_t) / 0.1)
    hx, hy = lerp(380, 70, a), lerp(760, 330, a)
    items += L.pointing_hand(P @ Mat.T(hx, hy) @ Mat.R(-125) @ Mat.S(press), side=-1, scale=2.8)
    items += ripple(c, P @ Mat.T(0, 250), tap_t, color=GOLD)
    if c.t > tap_t:
        items += L.bar_fill(P, -200, 140, 200, 166, ease((c.t - tap_t) / (0.3 * c.T)), GOLD, 9)
    if c.t > 0.78 * c.T:
        s = sp(c, 0.78 * c.T)
        items += L.check(P @ Mat.T(0, -100) @ Mat.S(1.4 * s), color=GOLD)
        items += L.sparkle(P @ Mat.T(0, -100), np.clip((c.t - 0.78 * c.T) / 0.5, 0, 1), n=10, r=220, seed=7)
        if v == "signup":
            items += L.gift_card(M @ Mat.T(820, 380) @ Mat.R(10) @ Mat.S(0.42 * s))
    if v == "easy":
        s = sp(c, 0.3)
        if s > 0:
            items += place(L.tag("सजिलो", 96, fill=GOLD, seed=14), M @ Mat.T(820, 300) @ Mat.R(8) @ Mat.S(s))
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_youtube(c):
    """Your YouTube channel page; 'thumb' zooms to the Panda Remit + JP Post Bank guide thumbnail."""
    v = c.var
    img_w = 2362.0
    ops = [ink_op(L.bg("night"))]
    if v in ("wide", "wide2"):
        z = lerp(1.0, 1.12, glide(c.u)) if v == "wide" else lerp(1.18, 1.0, glide(c.u))
        s = 1000.0 / img_w * z
        x0, y0 = 540 - 1181 * s, 820 - 757 * s
        frame = L.part("ytframe", lambda: L.shape(L.rrect(-530, -360, 530, 360, 30), L.INK, 321, w=6, smooth=False))
        ops.append(ink_op(L.I(frame, Mat.T(540, 820) @ Mat.S(z * 1.0, z * 0.95))))
        ops.append(("finish",))
        ops.append(("img", "youtube", Mat.T(x0, y0) @ Mat.S(s), 1.0))
        thumb = (x0 + 380 * s, y0 + 1150 * s)
        items = []
        a = ease_out((c.t - 0.35) / 0.4)
        if a > 0:
            items += L.arrow(Mat.T(thumb[0] + 330, thumb[1] + 420) @ Mat.R(-122) @ Mat.S(a, 1), 260, 0.2, 18,
                             color=GOLD, key="yt")
        tg = sp(c, 0.45)
        if tg > 0:
            items += place(L.tag("युट्युब गाइड भिडियो", 74, fill=GOLD, seed=15), Mat.T(540, 330) @ Mat.S(tg))
        ops.append(ink_op(items))
        return dict(ops=ops)
    # thumb: zoom into the first thumbnail (image px x 0..757, y 940..1365)
    z = lerp(1.0, 1.08, glide(c.u))
    s = 980.0 / 757.0 * z
    cx, cy = 378, 1152
    x0, y0 = 540 - cx * s, 800 - cy * s
    border = L.part("thumbframe", lambda: L.shape(L.rrect(-510, -300, 510, 300, 24), GOLD, 331, w=6, smooth=False))
    ops.append(ink_op(L.I(border, Mat.T(540, 800) @ Mat.S(z))))
    ops.append(("finish",))
    ops.append(("img", "youtube", Mat.T(x0, y0) @ Mat.S(s), 1.0))
    items = []
    b = sp(c, 0.45)
    if b > 0:
        items += L.play_badge(Mat.T(900, 1010) @ Mat.S(0.85 * b * (1 + 0.05 * np.sin(c.t * 7))))
        items += place(L.tag("पूरा गाइड", 84, fill=GOLD, seed=16), Mat.T(540, 330) @ Mat.S(b))
    ops.append(ink_op(items))
    return dict(ops=ops)


# Click To Chat in the cleaned screenshot (image px): button text box + icon
CTC = (1000.0, 1045.0)          # centre
CTC_W, CTC_H = 440.0, 80.0


def tiktok_view(c):
    """-> (image->screen Mat, zoom factor) for the TikTok screenshot shots."""
    v = c.var
    base = 760.0 / 1242.0                      # screenshot width on the phone screen at zoom 1
    if v in ("mini", "mini2"):
        z = lerp(1.0, 1.55, glide((c.t - 0.2) / 1.6)) if v == "mini" else lerp(1.55, 1.7, glide(c.u))
        target = (540, 800)
        fy = 880
    elif v == "main":
        z = lerp(1.0, 2.4, glide((c.t - 0.45) / 1.0))
        target = (540, 900)
        fy = 1010
    else:  # code
        z = lerp(2.4, 2.1, glide(c.u))
        target = (540, 860)
        fy = 1010
    s = base * z
    # at z=1 the screenshot centre sits at (540, fy); move toward 'target' for the button as z grows
    k = np.clip((z - 1.0) / 1.4, 0, 1)
    full = (540 - 621 * s, fy - 994 * s)
    aim = (target[0] - CTC[0] * s, target[1] - CTC[1] * s)
    x0 = lerp(full[0], aim[0], k)
    y0 = lerp(full[1], aim[1], k)
    return Mat.T(x0, y0) @ Mat.S(s), z


def T_tiktok(c):
    v = c.var
    Mi, z = tiktok_view(c)
    ops = [ink_op(L.bg("night"))]
    if z < 1.6:          # phone body around the screenshot while it is still small
        pz = z
        ph = L.part("ttphone", lambda: L.shape(L.rrect(-420, -660, 420, 660, 80), L.COBALT_D, 341, w=6,
                                               smooth=False))
        cen = Mi.apply([[621, 994]])[0]
        ops.append(ink_op(L.I(ph, Mat.T(*cen) @ Mat.S(pz))))
    ops.append(("finish",))
    ops.append(("img", "tiktok", Mi, 1.0))
    bc = Mi.apply([[CTC[0], CTC[1]]])[0]
    sx = Mi.m[0, 0]
    items = []
    ring_t = {"mini": 1.3, "mini2": 0.0, "main": 1.2, "code": 0.0}[v]
    rs = sp(c, ring_t, 0.25)
    if rs > 0:
        rx, ry = CTC_W * sx * 0.62, CTC_H * sx * 0.95
        Mr = Mat.T(*bc) @ Mat.S(rx / 100.0 * rs, ry / 100.0 * rs)
        pulse = 1 + 0.04 * np.sin(c.t * 9)
        ops.append(ink_op(fade(L.ring(Mr @ Mat.S(pulse), 100, w=18, color=GOLD, key="glow"), 0.75), 5.0))  # glow
        items += L.ring(Mr @ Mat.S(pulse), 100, w=12, color=GOLD, key="ring")
    if v in ("main", "code", "mini"):
        a = ease_out((c.t - ring_t - 0.1) / 0.35)
        if a > 0:
            bob = 14 * np.sin(c.t * 6)
            tip = (bc[0] - CTC_W * sx * 0.22, bc[1] + CTC_H * sx * 0.62 + 6)
            items += L.arrow(Mat.T(tip[0] - 250 + bob, tip[1] + 330 + bob) @ Mat.R(-53) @ Mat.S(a, 1), 380, 0.22, 22,
                             color=CRIMSON, key="tt")
    tap = {"main": 2.08, "mini2": 0.35}.get(v)
    if tap is not None:
        items += ripple(c, Mat.T(*bc), tap, n=3, r0=40, r1=60 * sx * 2.2 + 120, color=CREAM)
        if c.t > tap - 0.3:
            ht = np.clip((c.t - tap + 0.3) / 0.3, 0, 1)
            items += L.pointing_hand(Mat.T(bc[0] + 120 + 100 * (1 - ht), bc[1] + 150 + 160 * (1 - ht)) @ Mat.R(-120),
                                     side=-1, scale=2.4)
    if v == "main":
        b = sp(c, 2.2)
        if b > 0:
            items += L.play_badge(Mat.T(bc[0] + 260, bc[1] - 250) @ Mat.S(0.9 * b))
            items += place(L.tag("युट्युब भिडियो", 64, fill=GOLD, seed=17), Mat.T(bc[0] + 140, bc[1] - 430) @ Mat.S(b))
    if v == "code":
        b = sp(c, 0.8)
        if b > 0:
            items += place(L.tag("रेफरर कोड", 88, fill=CREAM, seed=18), Mat.T(540, 1250) @ Mat.R(-4) @ Mat.S(b))
        g = sp(c, 2.95, 0.4)
        if g > 0:
            items += L.gift_card(Mat.T(560, 1560) @ Mat.R(6) @ Mat.S(0.62 * g))
            items += place(L.tag("+ एक्स्ट्रा", 64, fill=GOLD, seed=19), Mat.T(330, 1380) @ Mat.R(-8) @ Mat.S(g))
            items += L.sparkle(Mat.T(560, 1560), np.clip((c.t - 2.95) / 0.6, 0, 1), n=12, r=260, seed=8)
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_bonus(c):
    M = cam(c, 1.0, 1.06)
    ops = [ink_op(L.bg("night" if c.var == "nocode" else "crimson"))]
    items = []
    s = sp(c, 0.2, 0.35)
    if c.var == "800":
        for k in range(8):
            u = (c.t - 0.1 * k) / 1.3
            if 0 < u < 1:
                items += L.coin("rupee", M @ Mat.T(160 + 110 * k, lerp(-100, 1300, ease(u))), r=50,
                                flip=np.cos(u * 10 + k))
        if s > 0:
            items += L.gift_card(shake(c, 0.2) @ M @ Mat.T(540, 820) @ Mat.R(-5) @ Mat.S(1.05 * s))
            items += L.sparkle(M @ Mat.T(540, 820), np.clip((c.t - 0.2) / 0.7, 0, 1), n=16, r=420, seed=9)
            items += place(L.tag("बोनस", 96, fill=GOLD, seed=20), M @ Mat.T(540, 380) @ Mat.S(s))
    else:
        if s > 0:
            items += place(L.tag("रेफरर कोड: ______", 72, fill=CREAM, seed=21), M @ Mat.T(540, 470) @ Mat.S(s))
            items += L.gift_card(M @ Mat.T(540, 900) @ Mat.S(0.95), alpha=0.45)
        x = sp(c, 0.45, 0.4)
        if x > 0:
            items += L.cross(M @ Mat.T(540, 900) @ Mat.S(1.9 * x))
            items += place(L.tag("कोड नहाले बोनस छैन", 70, fill=CRIMSON, fg=CREAM, seed=22),
                           M @ Mat.T(540, 1290) @ Mat.S(x))
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_bank(c):
    M = cam(c, 1.0, 1.06)
    ops = [ink_op(L.bg("paper"))]
    items = []
    if c.var == "steps":
        items += place(L.tag("स्टेप बाई स्टेप", 90, fill=GOLD, seed=23), M @ Mat.T(540, 330) @ Mat.S(sp(c, 0.1)))
        for k, lab in enumerate(("१  एप डाउनलोड", "२  एकाउन्ट", "३  बैंक जोड्ने")):
            s = sp(c, 0.3 + 0.55 * k)
            if s > 0:
                y = 640 + 250 * k
                items += place(L.tag(lab, 76, fill=CREAM, seed=24 + k), M @ Mat.T(500, y) @ Mat.S(s))
                if c.t > 0.6 + 0.55 * k:
                    items += L.check(M @ Mat.T(900, y) @ Mat.S(0.9 * sp(c, 0.6 + 0.55 * k)), color=GOLD)
    else:
        items += L.bank(M @ Mat.T(540, 700) @ Mat.S(1.1))
        items += place(L.tag("जेपी बैंक", 84, fill=CREAM, seed=27), M @ Mat.T(540, 380) @ Mat.S(sp(c, 0.15)))
        items += L.phone(M @ Mat.T(170, 1200) @ Mat.R(-10) @ Mat.S(0.28))
        path = L.bezier((260, 1150), (420, 1060), (620, 1180))
        items += L.dash_path(M, path, key="bank")
        if c.t > 0.65 * c.T:
            items += L.check(M @ Mat.T(760, 1190) @ Mat.S(1.1 * sp(c, 0.65 * c.T)), color=GOLD)
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_watch(c):
    M = cam(c, 1.0, 1.06)
    ops = [ink_op(L.bg("sky"))]
    items = L.stopwatch(M @ Mat.T(540, 820) @ Mat.S(1.15), ang=c.t * 360 / 1.1)
    s = sp(c, 0.25)
    if s > 0:
        items += place(L.tag("२–३ मिनेट", 110, fill=GOLD, seed=28), M @ Mat.T(540, 1260) @ Mat.S(s))
        items += place(L.tag("आफैँ", 76, fill=CREAM, seed=29), M @ Mat.T(820, 420) @ Mat.R(8) @ Mat.S(s))
    ops.append(ink_op(items))
    return dict(ops=ops)


def T_share(c):
    M = cam(c, 1.0, 1.06)
    ops = [ink_op(L.bg("crimson"))]
    s = sp(c, 0.3)
    items = []
    if s > 0:
        items += L.share_icon(M @ Mat.T(540, 760) @ Mat.S(1.5 * s))
        items += place(L.tag("सेयर गर्नुहोस्", 92, fill=GOLD, seed=30), M @ Mat.T(540, 380) @ Mat.S(s))
    f = sp(c, 2.25, 0.4)
    if f > 0:
        items += L.follow_btn(M @ Mat.T(540, 1220) @ Mat.S(1.3 * f))
        items += ripple(c, M @ Mat.T(540, 1220), 2.3, color=GOLD)
    ops.append(ink_op(items))
    return dict(ops=ops)


TEMPLATES = dict(hook=T_hook, logo=T_logo, worker=T_worker, family=T_family, flow=T_flow, fee=T_fee, rate=T_rate,
                 phone=T_phone, youtube=T_youtube, tiktok=T_tiktok, bonus=T_bonus, bank=T_bank, watch=T_watch,
                 share=T_share)


# ------------------------------------------------------------------ compositing
def draw_image(acc, pyr, M, alpha):
    m = M.m
    s = float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
    lvl = 0
    while lvl + 1 < len(pyr) and s * 2 ** (lvl + 1) <= 1.0:
        lvl += 1
    img = pyr[lvl]
    A = m[:2, :2] * (2 ** lvl)
    b = m[:2, 2] + m[:2, :2] @ np.array([(2 ** lvl - 1) / 2.0] * 2)
    h, w = img.shape[:2]
    Hc, Wc = acc.shape[:2]
    cor = np.array([[0, 0], [w, 0], [0, h], [w, h]], float) @ A.T + b
    x0, y0 = np.maximum(np.floor(cor.min(0)).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(cor.max(0)).astype(int) + 1, [Wc, Hc])
    if x1 <= x0 or y1 <= y0:
        return
    T = np.hstack([A, (b - [x0, y0])[:, None]])
    flag = cv2.INTER_CUBIC if s * 2 ** lvl > 1.05 else cv2.INTER_LINEAR
    reg = cv2.warpAffine(img, T, (x1 - x0, y1 - y0), flags=flag, borderMode=cv2.BORDER_CONSTANT,
                         borderValue=(0, 0, 0, 0))
    if flag == cv2.INTER_CUBIC:
        np.clip(reg, 0, 1, out=reg)
    if alpha < 1:
        reg *= alpha
    over(acc[y0:y1, x0:x1], reg)


BG = (0.09, 0.05, 0.04)


def _to_rgb(acc):
    r, g, b = BG
    T = np.float32([[1, 0, 0, -r, r], [0, 1, 0, -g, g], [0, 0, 1, -b, b]])
    return cv2.transform(acc, T)


def render_b(s, f, draft):
    c = Ctx(s, f)
    r = TEMPLATES[s["kind"]](c)
    sc = 0.5 if draft else 1.0
    Wd, Hd = int(W * sc), int(H * sc)
    pre = Mat.S(sc) if sc != 1 else None
    acc = np.zeros((Hd, Wd, 4), np.float32)
    state = {"empty": True}
    finished = False
    t = f / FPS
    for op in r["ops"]:
        if op[0] == "ink":
            items, blur = op[1], op[2]
            if not items:
                continue
            if _layer_sigma(blur) > 0:
                over(acc, render_layer(items, Wd, Hd, blur, sc))
                state["empty"] = False
            else:
                _draw_items(acc, items, pre, state)
        elif op[0] == "img":
            draw_image(acc, L.image(op[1]), (pre @ op[2]) if pre is not None else op[2], op[3])
            state["empty"] = False
        elif op[0] == "finish":
            rgb = _to_rgb(acc)
            rgb = quick(rgb) if draft else old_cartoon(rgb, t, f)
            acc = np.dstack([rgb, np.ones(rgb.shape[:2], np.float32)])
            state["empty"] = False
            finished = True
    rgb = _to_rgb(acc)
    if not finished:
        rgb = quick(rgb) if draft else old_cartoon(rgb, t, f)
    u8 = to_u8(rgb)
    if draft:
        u8 = cv2.resize(u8, (W, H), interpolation=cv2.INTER_LINEAR)
    return u8


# ------------------------------------------------------------------ A-roll
def _grade_lut():
    x = np.arange(256) / 255.0
    curve = np.clip(0.5 + (x - 0.5) * 1.06 + 0.012, 0, 1)            # gentle contrast, lifted blacks
    r = np.clip(curve * 1.035 + 0.004, 0, 1)
    g = np.clip(curve * 1.008, 0, 1)
    b = np.clip(curve * 0.955, 0, 1)
    return np.stack([r, g, b], 1)[:, None, :].astype(np.float32) * 255


LUT = np.clip(_grade_lut(), 0, 255).astype(np.uint8).reshape(256, 1, 3)


def a_zoom(s, t):
    v = s["var"]
    lt = t - s["t0"]
    if v == "punch":
        return lerp(1.25, 1.19, glide(lt / max(s["t1"] - s["t0"], 0.1)))
    z0, z1 = {"mid1": (1.10, 1.22), "mid2": (1.12, 1.24), "outro1": (1.08, 1.2), "outro2": (1.1, 1.24)}[v]
    j = s.get("jump")
    if j is not None and t >= j:
        return z1 + 0.02 * glide((t - j) / max(s["t1"] - j, 0.1))
    return z0 + 0.03 * glide(lt / max((j or s["t1"]) - s["t0"], 0.1))


def a_matrix(z):
    cx, cy = FACE
    sx, sy = 540.0, 900.0                                  # keep the face a little above centre
    sx = np.clip(sx, W - (W - cx) * z, cx * z)
    sy = np.clip(sy, H - (H - cy) * z, cy * z)
    return np.float64([[z, 0, sx - cx * z], [0, z, sy - cy * z]])


def a_process(src_rgb, s, t, draft=False):
    M = a_matrix(a_zoom(s, t))
    out = cv2.warpAffine(src_rgb, M, (W, H), flags=cv2.INTER_LINEAR if draft else cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_REPLICATE)
    return cv2.LUT(out, LUT)


def a_reader(t0, n):
    cmd = [FFMPEG, "-v", "error", "-ss", "%.4f" % t0, "-i", SRC, "-t", "%.4f" % (n / FPS + 0.3), "-an",
           "-vf", "fps=%d,scale=%d:%d:flags=lanczos" % (FPS, W, H), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    # reads 0.3 s past the shot and closes early, so ffmpeg's broken-pipe message is expected: silenced
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    sz = W * H * 3
    last, short = None, 0
    for _ in range(n):
        buf = p.stdout.read(sz)
        if len(buf) == sz:
            last = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        else:
            short += 1
        yield last
    if short:
        print("warning: A-roll decode at %.2fs returned %d frame(s) short (held last frame)" % (t0, short), flush=True)
    p.stdout.close()
    p.wait()


# ------------------------------------------------------------------ per-frame finishing (whip + caption)
def whip(img, w, d):
    if w <= 0.01:
        return img
    k = int(1 + w * 110)
    out = cv2.blur(img, (k, max(1, k // 6)))
    return np.roll(out, int(d * w * 160), axis=1)


_CAP = {}


def cap_patch(text, alpha, y):
    k = (text, round(alpha, 2), y)
    if k not in _CAP:
        ov = render_caption(text, alpha, y)
        ys, xs = np.nonzero(ov[..., 3])
        y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        a = ov[y0:y1, x0:x1, 3:4].astype(np.float32) / 255.0
        _CAP[k] = (y0, x0, ov[y0:y1, x0:x1, :3].astype(np.float32) * a, a)
        if len(_CAP) > 64:
            _CAP.pop(next(iter(_CAP)))
    return _CAP[k]


def cap_box(text, y):
    y0, x0, rgb, a = cap_patch(text, 1.0, y)
    return x0, y0, x0 + a.shape[1], y0 + a.shape[0]


def post(u8, s, f):
    """Whip blur at cuts (2 frames out + 3 in), then the caption (after the finish)."""
    shots = TL["shots"]
    i = s["i"]
    fo, fi = s["f1"] - f, f - s["f0"]
    w, d = 0.0, (1 if i % 2 == 0 else -1)
    jump = s.get("jump")
    if i < len(shots) - 1 and fo <= 2:
        w = [0, 0.9, 0.5][fo]
    if i > 0 and fi < 3:
        w, d = max(w, [1.0, 0.6, 0.25][fi]), (1 if (i - 1) % 2 == 0 else -1)
    u8 = np.ascontiguousarray(whip(u8, w, d))
    t = f / FPS
    cap = cap_at(t)
    if cap:
        age = f - int(round(cap["t0"] * FPS))
        y0, x0, rgb, a = cap_patch(cap["text"], 0.42 if age < 3 else 1.0, s["cap_y"])
        h, w_ = a.shape[:2]
        reg = u8[y0:y0 + h, x0:x0 + w_].astype(np.float32)
        u8[y0:y0 + h, x0:x0 + w_] = (reg * (1 - a) + rgb + 0.5).astype(np.uint8)
    return u8


# ------------------------------------------------------------------ workers
G = {}


def _init(draft):
    set_format("shorts")
    G["draft"] = draft


def work_b(f):
    s = shot_at(f)
    u8 = post(render_b(s, f, G.get("draft", False)), s, f)
    return u8.tobytes()


# ------------------------------------------------------------------ audio
def sfx(kind, seed=0):
    SR = AU.SR
    if kind == "whoosh":
        return AU.whoosh(0.42, seed=seed, up=True, lo=400, hi=6000)
    t = np.arange(int(0.6 * SR)) / SR
    if kind == "coin":
        y = np.zeros_like(t)
        for d0, f0 in ((0.0, 2093.0), (0.07, 3136.0)):
            tt = np.clip(t - d0, 0, None)
            y += (t >= d0) * (np.sin(2 * np.pi * f0 * tt) + 0.4 * np.sin(2 * np.pi * f0 * 2.76 * tt)) * np.exp(-tt / 0.09)
    elif kind == "pop":
        f = 900 * np.exp(-t / 0.05) + 280
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.05)
    elif kind == "tap":
        rng = np.random.RandomState(seed + 5)
        y = rng.normal(0, 1, len(t)) * np.exp(-t / 0.004) * 0.6 + np.sin(2 * np.pi * 1500 * t) * np.exp(-t / 0.012)
        y += 0.5 * np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.03)
    else:  # thud
        rng = np.random.RandomState(seed + 9)
        f = 95 * np.exp(-t / 0.12) + 45
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.16)
        y += AU.lowpass(rng.normal(0, 1, len(t)), 900) * np.exp(-t / 0.02) * 0.5
    y = y / (np.abs(y).max() + 1e-9)
    return np.stack([y, y], 1)


DB20 = 10 ** (-20 / 20.0)        # SFX peaks at -20 dBFS, well under the -14 LUFS voice


def build_mix(out_dir):
    SR = AU.SR
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", VOICE, "-ar", str(SR), "-ac", "2", "-f", "f32le", "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    voice = np.frombuffer(raw, np.float32).reshape(-1, 2).astype(np.float64)
    n = max(len(voice), int(TL["frames"] / FPS * SR))
    bus = np.zeros((n, 2))
    gains = dict(whoosh=1.0, coin=0.8, pop=1.0, tap=1.0, thud=1.1)
    cues = []
    for s in TL["shots"]:
        if s["i"] > 0:
            cues.append((s["t0"] - 0.28, "whoosh"))
        T = s["t1"] - s["t0"]
        for key in ("%s:%s" % (s["kind"], s["var"]), s["kind"]):
            if key in CUES:
                for lt, kind in CUES[key]:
                    cues.append((s["t0"] + (lt if lt >= 0 else -lt * T), kind))
                break
    for k, (t, kind) in enumerate(cues):
        AU.place(bus, sfx(kind, k) * DB20 * gains[kind], t)
    mix_ = voice[:n] if len(voice) >= n else np.vstack([voice, np.zeros((n - len(voice), 2))])
    mix_ = mix_ + bus
    pre = os.path.join(out_dir, "mix_pre.wav")
    from scipy.io import wavfile
    wavfile.write(pre, SR, np.clip(mix_, -1, 1).astype(np.float32))
    # measure, then gain to -14 LUFS with a -1 dBTP limiter
    m = subprocess.run([FFMPEG, "-hide_banner", "-i", pre, "-af", "ebur128=framelog=quiet", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    I = float([l for l in m.splitlines() if l.strip().startswith("I:")][-1].split()[1])
    out = os.path.join(out_dir, "mix.wav")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", pre, "-af",
                    "volume=%.2fdB,alimiter=limit=0.89:level=false" % (-14.0 - I), "-c:a", "pcm_s16le", out],
                   check=True)
    m = subprocess.run([FFMPEG, "-hide_banner", "-i", out, "-af", "ebur128=peak=true:framelog=quiet", "-f", "null",
                        "-"], capture_output=True, text=True).stderr
    I2 = [l.strip() for l in m.splitlines() if l.strip().startswith(("I:", "Peak:"))]
    print("mix: %d SFX cues, voice+SFX %.1f LUFS -> %s" % (len(cues), I, " ".join(I2[-2:])))
    return out


# ------------------------------------------------------------------ QA
def qa():
    """Caption box vs face (Haar, on the graded A-roll frames) and vs the Click-To-Chat button."""
    casc = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    flags = []
    n_checked = 0
    for s in TL["shots"]:
        if s["kind"] == "A":
            for t in np.arange(s["t0"] + 0.1, s["t1"], 0.5):
                cap = cap_at(t)
                if not cap:
                    continue
                f = int(t * FPS)
                src = next(a_reader(t, 1))
                img = a_process(src, s, t, True)
                g = cv2.cvtColor(cv2.resize(img, (W // 2, H // 2)), cv2.COLOR_RGB2GRAY)
                faces = casc.detectMultiScale(g, 1.1, 5, minSize=(120, 120))
                n_checked += 1
                bx = cap_box(cap["text"], s["cap_y"])
                for (x, y, w, h) in faces:
                    fx0, fy0, fx1, fy1 = 2 * x, 2 * y, 2 * (x + w), int(2 * (y + h * 1.18))   # include chin
                    ix = max(0, min(fx1, bx[2]) - max(fx0, bx[0])) * max(0, min(fy1, bx[3]) - max(fy0, bx[1]))
                    frac = ix / float((fx1 - fx0) * (fy1 - fy0))
                    if frac > 0.0:
                        flags.append("f%d %.2fs A-roll: caption '%s' overlaps face %.0f%%" % (f, t, cap["text"], 100 * frac))
                if len(faces) == 0:
                    flags.append("f%d %.2fs A-roll: no face found (check still)" % (f, t))
        if s["kind"] == "tiktok":
            for f in range(s["f0"], s["f1"], 6):
                c = Ctx(s, f)
                Mi, _ = tiktok_view(c)
                bc = Mi.apply([[CTC[0], CTC[1]]])[0]
                sx = Mi.m[0, 0]
                btn = (bc[0] - CTC_W * sx / 2, bc[1] - CTC_H * sx / 2, bc[0] + CTC_W * sx / 2, bc[1] + CTC_H * sx / 2)
                cap = cap_at(f / FPS)
                n_checked += 1
                if cap:
                    bx = cap_box(cap["text"], s["cap_y"])
                    if not (bx[2] < btn[0] or bx[0] > btn[2] or bx[3] < btn[1] or bx[1] > btn[3]):
                        flags.append("f%d %.2fs TikTok: caption '%s' over the Click To Chat button" % (f, f / FPS, cap["text"]))
    print("QA: %d checks, %d flags" % (n_checked, len(flags)))
    for x in flags:
        print("  " + x)
    return flags


# ------------------------------------------------------------------ main
def code_hash():
    h = hashlib.sha1(KIT_VERSION.encode())
    for p in sorted(glob.glob(os.path.join(ROOT, "kit", "*.py")) + glob.glob(os.path.join(ROOT, "lib", "*.py")) +
                    [os.path.join(HERE, "reel.py"), os.path.join(HERE, "library.py"), WORDS]):
        h.update(open(p, "rb").read())
    return h.hexdigest()[:12]


def enc_args(encoder, draft):
    rate = VT_RATE["draft" if draft else "final"]
    if encoder == "x264" and draft:
        return ["-c:v", "libx264", "-crf", "26", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    return [a.format(rate="%dM" % rate, peak="%dM" % int(rate * 1.5)) for a in ENCODERS[encoder]]


def writer(path, encoder, draft):
    return subprocess.Popen([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
                             "-r", str(FPS), "-i", "-"] + enc_args(encoder, draft) + ["-r", str(FPS), path],
                            stdin=subprocess.PIPE)


def thumb(u8, d, f):
    if f % 12 == 0:
        th = cv2.resize(u8, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(d, "%06d.jpg" % f), cv2.cvtColor(th, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def contact_sheet(thumb_dir, out, n_max=48):
    files = sorted(glob.glob(os.path.join(thumb_dir, "*.jpg")))
    if not files:
        return
    pick = [files[int(i)] for i in np.linspace(0, len(files) - 1, min(n_max, len(files)))]
    ims = [cv2.imread(p) for p in pick]
    h, w = ims[0].shape[:2]
    cols = 8
    rows = (len(ims) + cols - 1) // cols
    sheet = np.full((rows * (h + 30) + 8, cols * (w + 8) + 8, 3), (8, 11, 23), np.uint8)
    for i, (p, im) in enumerate(zip(pick, ims)):
        x, y = 8 + (i % cols) * (w + 8), 8 + (i // cols) * (h + 30)
        sheet[y:y + h, x:x + w] = cv2.resize(im, (w, h))
        f = int(os.path.basename(p)[:-4])
        s = shot_at(f)
        cv2.putText(sheet, "%.1fs %s" % (f / FPS, s["kind"] if s["kind"] != "A" else "FACE"), (x + 4, y + h + 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (214, 234, 245), 1, cv2.LINE_AA)
    cv2.imwrite(out, sheet)


def pick_encoder(want):
    if want != "vt":
        return want
    p = subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=256x256:d=0.2", "-frames:v", "4"]
                       + enc_args("vt", False) + ["-f", "null", "-"], capture_output=True)
    return "vt" if p.returncode == 0 else "x264"


def print_plan():
    print("%d frames @ %d fps (%.2f s), %d shots, %d caption chunks" % (
        TL["frames"], FPS, TL["frames"] / FPS, len(TL["shots"]), len(TL["caps"])))
    for s in TL["shots"]:
        txt = " ".join(w["w"] for w in TL["words"] if s["t0"] <= w["t0"] < s["t1"])
        print("  %2d %6.2f-%6.2f %-8s %-9s cap@%.0f%% %s%s" % (
            s["i"], s["t0"], s["t1"], "FACE" if s["kind"] == "A" else s["kind"], s["var"], s["cap_y"] * 100,
            ("[jump %.2f] " % s["jump"]) if s.get("jump") else "", txt[:70]))


def render_frames(frames, draft, jobs):
    """-> {f: u8} for arbitrary frames (A-roll decoded one by one)."""
    out = {}
    bf = [f for f in frames if shot_at(f)["kind"] != "A"]
    with ProcessPoolExecutor(max(1, min(jobs, len(bf) or 1)), initializer=_init, initargs=(draft,)) as ex:
        for f, buf in zip(bf, ex.map(work_b, bf)):
            out[f] = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
    for f in frames:
        s = shot_at(f)
        if s["kind"] == "A":
            src = next(a_reader(f / FPS, 1))
            out[f] = post(a_process(src, s, f / FPS, draft), s, f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--qa", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--frames", nargs="*", type=int)
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--encoder", choices=["vt", "x264"], default="vt")
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    t_start = time.time()
    if a.plan:
        print_plan()
        return
    if a.qa:
        qa()
        return
    os.makedirs(BDIR, exist_ok=True)
    if a.preview or a.frames:
        frames = a.frames or [int((s["f0"] + s["f1"]) / 2) for s in TL["shots"]]
        sd = os.path.join(BDIR, "stills")
        os.makedirs(sd, exist_ok=True)
        imgs = render_frames(frames, a.draft, a.jobs)
        for f in frames:
            cv2.imwrite(os.path.join(sd, "%06d.png" % f), cv2.cvtColor(imgs[f], cv2.COLOR_RGB2BGR))
        if a.preview:
            th = os.path.join(sd, "thumbs")
            os.makedirs(th, exist_ok=True)
            for f in glob.glob(os.path.join(th, "*.jpg")):
                os.remove(f)
            for f in frames:
                cv2.imwrite(os.path.join(th, "%06d.jpg" % f),
                            cv2.cvtColor(cv2.resize(imgs[f], (W // 4, H // 4), interpolation=cv2.INTER_AREA),
                                         cv2.COLOR_RGB2BGR))
            contact_sheet(th, os.path.join(HERE, "preview_sheet.png"), n_max=len(frames))
            print("wrote %s" % os.path.join(HERE, "preview_sheet.png"))
        print("%d stills in %s (%.0fs)" % (len(frames), sd, time.time() - t_start))
        return

    draft = a.draft
    sdir = os.path.join(BDIR, "draft") if draft else BDIR
    tdir = os.path.join(sdir, "thumbs")
    os.makedirs(tdir, exist_ok=True)
    mix = build_mix(BDIR)
    enc = pick_encoder(a.encoder)
    ch = code_hash()
    print("encoder: %s%s | jobs %d | %d shots" % (enc, " (draft)" if draft else "", a.jobs, len(TL["shots"])), flush=True)
    segs = []
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(draft,)) as ex:
        for s in TL["shots"]:
            seg = os.path.join(sdir, "seg_%04d.mp4" % s["i"])
            caps = [c for c in TL["caps"] if c["t1"] > s["t0"] and c["t0"] < s["t1"]]
            stamp = hashlib.sha1(json.dumps([ch, s, caps, draft, enc], sort_keys=True, ensure_ascii=False).encode()
                                 ).hexdigest()
            segs.append(seg)
            if not a.force and os.path.exists(seg) and os.path.exists(seg + ".ok") and open(seg + ".ok").read() == stamp:
                continue
            t0 = time.time()
            wr = writer(seg, enc, draft)
            frames = range(s["f0"], s["f1"])
            if s["kind"] == "A":
                for f, src in zip(frames, a_reader(s["t0"], len(frames))):
                    u8 = post(a_process(src, s, f / FPS, draft), s, f)
                    thumb(u8, tdir, f)
                    wr.stdin.write(u8.tobytes())
            else:
                for f, buf in zip(frames, ex.map(work_b, frames, chunksize=2)):
                    if f % 12 == 0:
                        thumb(np.frombuffer(buf, np.uint8).reshape(H, W, 3), tdir, f)
                    wr.stdin.write(buf)
            wr.stdin.close()
            wr.wait()
            open(seg + ".ok", "w").write(stamp)
            print("  shot %2d %-8s %-8s %3d frames %6.1fs (%.2f s/frame)" % (
                s["i"], s["kind"], s["var"], len(frames), time.time() - t0, (time.time() - t0) / max(1, len(frames))),
                flush=True)
    lst = os.path.join(sdir, "concat.txt")
    open(lst, "w").write("".join("file '%s'\n" % p for p in segs))
    final = os.path.join(HERE, "%s_reels%s.mp4" % (NAME, "_draft" if draft else ""))
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", mix,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest", final], check=True)
    contact_sheet(tdir, os.path.join(HERE, "contact_reels%s.png" % ("_draft" if draft else "")))
    print("wrote %s  (%.0fs total)" % (final, time.time() - t_start))


if __name__ == "__main__":
    main()
