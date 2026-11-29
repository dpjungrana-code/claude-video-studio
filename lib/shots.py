"""Four reusable shot templates (the rhythm cycle):

    medium_wide -> close_up -> reaction -> wide_drift

Each template: fn(c) -> dict(layers=[(items, blur)], flash, cool, desat, whip)
where c is a ShotCtx.  Character poses run on twos (c.tp); camera runs on ones (c.t).
Scene keys each template understands are listed in its docstring.
"""
import numpy as np

from kit import Mat, seed_for
from kit.camera import Camera, spring, ease, ease_out, lerp, kick
from kit import motion as MO
from kit.config import CFG
from kit.sprite import P as PI, S as SI, place, fade
import lib.cast as C
import lib.sets as Z
from lib.sets import X


class ShotCtx:
    def __init__(self, f, t0, t1, scene, project, set_, events, venv, words):
        self.f, self.t0, self.t1 = f, t0, t1
        self.T = t1 - t0
        self.t = f / CFG.FPS - t0
        fp = (f // CFG.POSE_STEP) * CFG.POSE_STEP
        self.fp = fp
        self.tp = fp / CFG.FPS - t0                    # pose time, on twos
        self.scene, self.project, self.set = scene, project, set_
        self.events = [dict(e, lt=e["t"] - t0) for e in events]
        self.venv, self.words = venv, words

    def cast(self, key, default):
        return self.scene.get(key, self.project.get("cast", {}).get(key, default))

    def event(self, kind):
        for e in self.events:
            if e["type"] == kind and -0.05 <= e["lt"] < self.T:
                return e["lt"]
        return None

    def since(self, kind):
        """Seconds since the most recent event of this kind (global), or None."""
        best = None
        for e in self.events:
            if e["type"] == kind and e["lt"] <= self.t:
                best = self.t - e["lt"] if best is None else min(best, self.t - e["lt"])
        return best


# ----------------------------------------------------------- helpers
def step(t, keys):
    cur, t0, prev = keys[0][1], keys[0][0], keys[0][1]
    for k, (tk, v) in enumerate(keys):
        if t >= tk:
            prev = keys[k - 1][1] if k else v
            cur, t0 = v, tk
    return cur, t - t0, prev


def spr(t, keys, amp=0.28, freq=19.0, damp=7.5):
    """Pose values that snap in one frame and overshoot on a spring."""
    cur, dt, prev = step(t, keys)
    cur, prev = np.asarray(cur, float), np.asarray(prev, float)
    if np.allclose(cur, prev):
        return cur
    return prev + (cur - prev) * spring(dt, amp, freq, damp)


def schedule(T, first, loop, seed, lo=0.38, hi=0.72):
    """Face changes every 0.3-0.8 s: `first` once, then `loop` repeats."""
    rng = np.random.RandomState(seed)
    out, t, names = [], 0.0, list(first)
    k = 0
    while t < T:
        if not names:
            names = list(loop)
        n = names.pop(0)
        out.append((t, n))
        t += 0.12 if n == "blink" else rng.uniform(lo, hi)
        k += 1
    return out


def flap(c, base=1.0):
    """Mouth opening from the voice: dual-lock lip-sync (kit.motion.lip) - open only inside a
    word AND while the voice sounds, shut within 2 frames of a pause, vowel-shaped width from
    the Devanagari matras (stored on c.wide).  Quantised to 0.1 so head sprites are reused."""
    mo, c.wide = MO.lip(c.words, c.venv, c.fp, CFG.FPS, base)
    return mo


def talk(c, name):
    """Speaker face for schedule entry `name`: lip-sync + vowel width + shaped blinks."""
    mo = flap(c)
    eye = MO.blink(c.fp / CFG.FPS, seed_for("blink" + str(c.cast("lead", "abe"))))
    return speaker_expr(name, mo, getattr(c, "wide", 0.0), eye)


def speaker_expr(name, mo, wd=0.0, eye=1.0):
    if name == "solemn":
        E = C.expr("solemn", mo=mo * 0.4)
    elif name == "blink":
        E = C.expr("speak", eo=0.0, mo=mo * 0.6)
    elif name == "speak":
        E = C.expr("speak", mo=mo * 0.7, look=(0.2, 0.0))
    elif name == "speak2":
        E = C.expr("speak", mo=mo * 0.75, bk=0.4, look=(-0.2, 0.1))
    elif name == "passion":
        E = C.expr("passion", mo=0.4 + mo * 0.6)
    else:
        E = C.expr("passion", mo=0.4 + mo * 0.6, bk=1.0, eo=0.45, look=(-0.3, 0))
    if wd and E["mo"] >= 0.1:
        E["wide"] = round(float(np.clip(E["wide"] + wd, -0.4, 1.0)), 1)
    if eye < 1 and not E.get("shock"):
        E["eo"] = round(E["eo"] * eye, 1)
    return E


MIC_ARM = (-87, -9, 10, "grip", True, True, (-170, 135))


# =========================================================== 1. MEDIUM-WIDE
def medium_wide(c):
    """Lead on a podium addressing a crowd; flags, far crowd, foreground backs.
    scene keys: lead, behind (list), action ('speech'|'idle'), podium (bool)"""
    lead = c.cast("lead", "abe")
    behind = c.cast("guards", ["guard"])[:1] if "behind" not in c.scene else c.scene["behind"]
    u = c.t / c.T
    cam = Camera(lerp(540, 575, ease(u)), lerp(960, 900, ease(u)), lerp(1.0, 1.17, ease(u)),
                 rot=0.6 * np.sin(c.t * 1.3), ref=(540, 960))
    E = Z.ext()
    bg = c.set.wide_bg(cam, c.t)
    Ms = cam.layer(1.0, E)
    subj = []
    for i, who in enumerate(behind):
        gE = C.expr("neutral", look=(round(0.6 * np.sin(c.tp * 1.4), 1), 0.0),
                    eo=round(0.85 * MO.blink(c.fp / CFG.FPS, seed_for("blink" + who) + i), 1))
        gP = dict(E=gE, head_rot=3 * np.sin(c.tp * 1.1), armL=(-130, 300, 90, "relax", False),
                  armR=(130, 300, 90, "relax", False))
        subj += C.figure(who, gP, Mat.T(X(340 + 260 * i), 1000) @ Mat.S(0.5), 0.5 * CFG.VIEW)
    subj = place(subj, Ms)
    subj += c.set.wide_stage(cam, X(-320), X(440))
    lead_items = []
    if c.scene.get("podium", True):
        lead_items += PI(Z.podium_part(400, 200), Mat.T(560, 1500))
    speech = c.scene.get("action", "speech") == "speech"
    sch = schedule(c.T, ["solemn", "speak", "blink", "speak", "passion", "passion2"],
                   ["speak", "passion", "blink", "speak2", "passion2", "speak"], c.f // 1000 + 3)
    name, _, _ = step(c.tp, sch)
    E_ = talk(c, name) if speech else speaker_expr(name, 0.0)
    nd = MO.nod(c.words, c.fp / CFG.FPS + 0.06) if speech else 0.0     # lands just before the word
    t_pas = next((tt for tt, n in sch if n.startswith("passion")), c.T)
    tr = spr(c.tp, [(0, 0.0), (t_pas, -2.5)]) + 1.2 * np.sin(c.tp * 2.4)
    hr = spr(c.tp, [(0, 4.0), (0.45, -1.0), (t_pas, -5.0), (t_pas + 0.55, 2.0)]) + 2.0 * np.sin(c.tp * 3.3)
    armR = spr(c.tp, [(0, (150, 330, 90)), (t_pas, (205, -40, -100)), (t_pas + 0.55, (240, -10, -75))])
    P = dict(E=E_, torso_rot=float(tr), head_rot=float(hr) - 1.5 * nd, head_off=(0, 5.0 * nd - 1.5 * abs(np.sin(c.tp * 2))),
             armL=MIC_ARM if speech else (-150, 330, 90, "relax", False),
             armR=(armR[0], armR[1], armR[2], "relax" if c.tp < t_pas else "fist", False),
             torso_off=(0, 2 * np.sin(c.tp * 2.4)))
    lead_items += C.figure(lead, P, Mat.T(560, 880) @ Mat.S(0.78), 0.78 * CFG.VIEW)
    subj += place(lead_items, Ms)
    fore = c.set.wide_fore(cam, c.t)
    return dict(layers=[(bg, 0), (subj + fore, 0)])


# =========================================================== 2. CLOSE-UP
def close_up(c):
    """Tight close-up on the lead, set thrown out of focus.  If a 'boom' event
    falls in this shot: smoke + shockwave + flash, punch-in, shock face, the held
    prop flies out of the hand.  scene keys: lead, mic (bool)"""
    lead = c.cast("lead", "abe")
    tb = c.event("boom")
    db = c.t - tb if tb is not None else -99.0
    dbp = c.tp - tb if tb is not None else -99.0
    if db < 0:
        zoom = lerp(1.0, 1.05, ease(c.t / max(tb if tb is not None else c.T, 0.1)))
    else:
        zoom = 1.05 + 0.11 * spring(db, 0.35, 16, 6)
    shake, kroll = kick(db, 24.0, 8)          # sign flips every frame, gone in 8 frames
    cam = Camera(540 + 30 * min(1, max(0, db) * 4) + shake[0], 820 - 10 * ease(c.t / c.T) + shake[1], zoom,
                 rot=(-1.5 * spring(db, 0.4, 14, 5) + kroll if db >= 0 else 0.4 * np.sin(c.t * 2)), ref=(540, 820))
    E = Z.ext()
    layers = [(c.set.closeup_bg(cam, c.t), 7.0)]
    if db >= 0:
        Mw = cam.layer(0.6, E)
        fx = (Z.smoke(db, X(320), 1000, seed_for("smoke2"), 1.0, 1.6, 90) +
              Z.smoke(db - 0.05, X(220), 1080, seed_for("smoke2b"), 1.0, 1.1, 120))
        ring = Z.shockwave(db, X(320), 1000, seed_for("ring2"), 1.0, 1300)
        layers.append((place(fx + SI(ring), Mw), 2.0))
    s = 2.55
    mic = c.scene.get("mic", True)
    if dbp < 0:
        sch = schedule(c.T, ["passion", "speak", "blink", "speak", "speak2"],
                       ["speak", "speak2", "blink", "passion", "speak"], 11)
        name, _, _ = step(c.tp, sch)
        E_ = talk(c, name)
        armL = MIC_ARM if mic else (-150, 330, 90, "relax", False)
    else:
        name, _, _ = step(dbp, [(0, "s1"), (0.38, "s2"), (0.85, "s3"), (1.4, "s4")])
        E_ = {"s1": C.expr("shock"), "s2": C.expr("shock", look=(0.8, -0.2)),
              "s3": C.expr("shock", look=(0.9, 0.1), mo=0.8, wide=0.1),
              "s4": C.expr("shock", look=(0.3, 0.0), mo=0.9)}[name]
        a = spr(dbp, [(0, (-87, -9, 10)), (0.02, (-230, 60, -140))], 0.35)
        armL = (a[0], a[1], a[2], "spread", False)
    nd = MO.nod(c.words, c.fp / CFG.FPS + 0.06) if dbp < 0 else 0.0
    hr = spr(dbp, [(-99, 0.0), (0, -9.0), (0.5, -6.0)], 0.4) + (1.5 * np.sin(c.tp * 3) - 1.2 * nd if dbp < 0 else 0)
    ho = spr(dbp, [(-99, (0.0, 0.0)), (0, (14.0, -22.0)), (0.5, (10.0, -16.0))], 0.4) + np.array([0.0, 2.5 * nd])
    tr = spr(dbp, [(-99, 0.0), (0, -3.5)], 0.45) + (0.8 * np.sin(c.tp * 2.6) if dbp < 0 else 0)
    P = dict(E=E_, head_rot=float(hr), head_off=(float(ho[0]), float(ho[1])), torso_rot=float(tr),
             armL=armL, armR=(150, 330, 90, "relax", False), legs=False)
    subj = C.figure(lead, P, Mat.T(540, 1235) @ Mat.S(s), s * CFG.VIEW)
    if mic and dbp >= 0:                     # the held prop flies out of the hand
        mt = db
        mx, my = 260 - 420 * mt, 1120 + 600 * mt + 1800 * mt * mt
        subj += PI(C.mic_part(s * 1.25 * CFG.VIEW), Mat.T(mx, my) @ Mat.R(-30 - 400 * mt) @ Mat.S(s * 1.25) @ Mat.T(-44, -20))
    layers.append((place(subj, cam.layer(1.0, E)), 0))
    out = dict(layers=layers)
    if db >= 0:
        layers.append((SI(Z.flash_wedge(db, seed_for("flash2"))), 0))
        out.update(flash=max(0.0, 1 - db / 0.25), cool=min(1, db * 3) * 0.6, whip=max(0.0, 1 - db / 0.12))
    return out


# =========================================================== 3. REACTION
REACT_POS = [(-255, 1010, 1.0), (70, 1290, 0.82), (280, 1020, 0.95)]


def reaction(c):
    """Low-angle reaction: up to 3 people recoil, hands flying up; blurred crowd.
    scene keys: cast (list of up to 3 character keys), mood ('shock'|'calm')"""
    who = c.scene.get("cast", c.project.get("cast", {}).get("reactors", ["guard", "short", "elder"]))[:3]
    shock = c.scene.get("mood", "shock") == "shock"
    u = c.t / c.T
    punch = 1 + 0.06 * (spring(c.t, 0.5, 15, 6) - 1) if (c.t < 0.6 and shock) else 1.0
    cam = Camera(lerp(520, 560, ease(u)), lerp(930, 880, ease(u)), lerp(1.13, 1.21, ease(u)) * punch,
                 rot=lerp(2.2, -1.0, ease(u)), ref=(540, 960))
    E = Z.ext()
    sb = c.since("boom")
    bg = c.set.lowangle_bg(cam, c.t, (sb + 0.9) if sb is not None else None)
    crowd = []
    n = int(CFG.WW / 210) + 2
    for k in range(n):
        x = 540 + (k - (n - 1) / 2) * 215
        jit = 14 * np.sin(c.tp * 5 + k * 2) * np.exp(-c.tp * 0.8)
        crowd += PI(C.extra_part(300 + k % 6, 0.62 * CFG.VIEW, "front", int(shock and k % 2),
                                 round(0.6 * np.sin(k), 1)),
                    Mat.T(x + jit, 1500 + 10 * np.sin(c.tp * 2 + k)) @ Mat.S(0.62))
    subj = []
    order = sorted(range(len(who)), key=lambda i: {0: 2, 1: 1, 2: 0}[i])   # back to front
    for i in order:
        name = who[i]
        dx, y, sc = REACT_POS[i]
        side = -1 if dx < 0 else 1
        t = c.tp - 0.04 * i
        if shock:
            sch = [(0, C.expr("shock", look=(0.6 * -side, 0))), (0.45 + 0.1 * i, C.expr("alarm", look=(0.9 * -side, 0))),
                   (1.05 + 0.1 * i, C.expr("grimace", mo=0.7, look=(0.7 * -side, 0))),
                   (1.65 + 0.1 * i, C.expr("shock", look=(-0.5 * side, -0.1), mo=0.8)),
                   (2.2 + 0.1 * i, C.expr("solemn", eo=0.5, mo=0.25))]
            E_ = step(t, sch)[0]
            up = [(-1, (-120, 260)), (0, (-150, -150)), (1.4, (-125, -100))]
            upR = [(-1, (120, 260)), (0, (160, -160)), (1.4, (130, -105))]
            if i == 0:                          # the guard throws an arm out and checks the earpiece
                upR = [(-1, (130, 300)), (0, (300, -190)), (1.0, (320, -230))]
            aL, aR = spr(t, up, 0.35), spr(t, upR, 0.35)
            P = dict(E=E_, head_rot=float(spr(t, [(-1, 0.0), (0, -8.0 * side), (1.0, 4.0 * side)], 0.4)),
                     head_off=(0, float(spr(t, [(-1, 0.0), (0, -12.0)], 0.4))),
                     torso_rot=float(spr(t, [(-1, 0.0), (0, 4.0 * side)], 0.4)) + 0.6 * np.sin(t * 3),
                     armL=(aL[0], aL[1], -110, "spread", False),
                     armR=(aR[0], aR[1], -20 if i == 0 else -70, "spread", False), earside=-1)
        else:
            sch = schedule(c.T, ["neutral"], ["neutral", "blink", "neutral", "solemn"], 40 + i)
            nm = step(t, sch)[0]
            eye = MO.blink(c.fp / CFG.FPS, seed_for("blink" + name) + i)
            E_ = C.expr("neutral" if nm != "blink" else "blink", look=(round(0.4 * np.sin(t + i), 1), 0))
            E_["eo"] = round(E_["eo"] * eye, 1)
            P = dict(E=E_, head_rot=2 * np.sin(t * 1.3 + i), armL=(-130, 300, 90, "relax", False),
                     armR=(130, 300, 90, "relax", False))
        subj += C.figure(name, P, Mat.T(X(dx), y) @ Mat.S(sc), sc * CFG.VIEW)
    fore = Z.leaves(c.t, int(6 * Z.spread()), (E[0], -100, E[2], 2100), seed_for("leaves3"), 1.0, 18)
    return dict(layers=[(bg, 5.0), (place(crowd, cam.layer(0.6, E)), 3.5), (place(subj, cam.layer(1.0, E)), 0),
                        (place(fore, cam.layer(1.3, E)), 1.2)], cool=0.35 if shock else 0.0)


# =========================================================== 4. WIDE DRIFT
def wide_drift(c):
    """Slow high-angle drift out over the set's ground plane and props.
    scene keys: props (list: 'podium', 'mic', 'banner'), mood ('somber'|'day')"""
    props = c.scene.get("props", ["podium", "mic", "banner"])
    u = c.t / c.T
    cam = Camera(lerp(600, 540, ease(u)), lerp(1080, 960, ease(u)), lerp(1.32, 1.02, ease_out(u)),
                 rot=lerp(4.0, 0.5, ease(u)), ref=(540, 960))
    E = Z.ext()
    Mg = cam.layer(1.0, E)
    items = c.set.topdown(cam, c.t)
    g = []
    if "podium" in props:
        g += PI(Z.podium_part(470, 170, 190, 4), Mat.T(520, 1060))
    if "mic" in props:
        ms = 1.35
        gl = 0.5 + 0.5 * np.sin(c.t * 5.0)
        g += PI(C.mic_part(ms * CFG.VIEW), Mat.T(760, 1360) @ Mat.R(-72) @ Mat.S(ms) @ Mat.T(-44, 0))
        g += PI(Z.glint_part(), Mat.T(706, 1342) @ Mat.S(0.8 + 0.4 * gl), 0.3 + 0.6 * gl)
    g += Z.smoke(c.t + 2.4, X(-240), 1300, seed_for("smoke4"), 1.0, 1.2, 50, op=0.35)
    items += place(g, Mg)
    fore = place(Z.leaves(c.t + 1, int(8 * Z.spread()), (E[0], -100, E[2], 2100), seed_for("leaves4"), 1.0, 20),
                 cam.layer(1.25, E))
    layers = [(items, 0), (fore, 0.8)]
    if "banner" in props:
        layers.append((place(SI(Z.banner_across(c.t - 0.25, 1, x_start=540 + CFG.WW / 2 + 450)), cam.layer(1.5, E)), 1.5))
    somber = c.scene.get("mood", "somber") == "somber"
    return dict(layers=layers, cool=0.45 if somber else 0.0, desat=0.25 if somber else 0.0)


TEMPLATES = {"medium_wide": medium_wide, "close_up": close_up, "reaction": reaction, "wide_drift": wide_drift}
CYCLE = ["medium_wide", "close_up", "reaction", "wide_drift"]
