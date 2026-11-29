"""Project -> timeline -> scene plan -> soundtrack.

project.json (see projects/_template/project.json):
  title, format, duration (null = follow the voice), script (text or list),
  voice {engine:'edge', name, rate, tight}, cast {lead, guards, reactors}, set,
  events [{type:'boom', word:'...'}], scenes [{shot, from_word|at, ...}] (optional)
"""
import hashlib
import importlib.util
import json
import os
import re

import numpy as np
from scipy.io import wavfile

from kit import audio as A
from kit.config import CFG
from kit import voice as V
from lib.shots import CYCLE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_project(pdir):
    pj = json.load(open(os.path.join(pdir, "project.json")))
    pj["_dir"] = os.path.abspath(pdir)
    lib = os.path.join(pdir, "library.py")          # optional: extra cast / sets for this story
    if os.path.exists(lib):
        spec = importlib.util.spec_from_file_location("project_library", lib)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return pj


def _h(*parts):
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ timeline
def build_timeline(pj, out_dir, audio=None):
    sents = V.split_sentences(pj["script"])
    vcfg = dict(engine="edge", name="ne-NP-SagarNeural", rate="+30%", tight=False, gap=0.22)
    vcfg.update(pj.get("voice", {}))
    key = _h(json.dumps(sents, ensure_ascii=False), json.dumps(vcfg, sort_keys=True), CFG.name, pj.get("duration"),
             audio and (os.path.abspath(audio), os.path.getsize(audio), os.path.getmtime(audio)))
    tl_path = os.path.join(out_dir, "timeline.json")
    if os.path.exists(tl_path):
        tl = json.load(open(tl_path))
        if tl.get("key") == key and os.path.exists(tl["voice_wav"]):
            return tl
    lead = 0.12
    if audio:
        v, words, spans = V.align_audio(audio, sents)
        lead = 0.0                                  # keep the recording's own timing
        source = "audio:" + os.path.basename(audio)
    else:
        v, words, spans = V.build_tts(sents, vcfg["name"], vcfg["rate"], vcfg["gap"], vcfg["tight"])
        source = "edge-tts %s %s" % (vcfg["name"], vcfg["rate"])
    for w in words:
        w["t0"] += lead
        w["t1"] += lead
    vend = lead + len(v) / V.SR
    dur = float(pj.get("duration") or round(vend + 0.6, 2))
    if vend > dur:
        print("WARNING: voice (%.2fs) is longer than duration %.2fs - raise the rate or trim the script" % (vend, dur))
    wav = os.path.join(out_dir, "voice.wav")
    full = np.zeros(int(dur * V.SR), np.float32)
    i = int(lead * V.SR)
    n = min(len(v), len(full) - i)
    full[i:i + n] = v[:n]
    wavfile.write(wav, V.SR, (np.clip(full, -1, 1) * 32767).astype(np.int16))
    env = A.env_follow(full, 0.04)
    nf = int(round(dur * CFG.FPS))
    venv = [float(env[min(len(env) - 1, int(f / CFG.FPS * V.SR))]) for f in range(nf)]
    wmin, wmax = CFG.cap["cap_words"]
    caps = V.chunk_captions(words, wmin, wmax)
    tl = dict(key=key, source=source, format=CFG.name, fps=CFG.FPS, dur=dur, frames=nf, sentences=sents,
              words=words, captions=caps, voice_wav=wav, venv=venv, voice_end=vend)
    json.dump(tl, open(tl_path, "w"), ensure_ascii=False)
    return tl


def word_time(tl, stem, after=0.0):
    ns = V.norm(stem)
    for w in tl["words"]:
        if w["t0"] >= after - 1e-6 and V.norm(w["w"]).startswith(ns):
            return w["t0"]
    raise KeyError("word '%s' not found after %.2fs" % (stem, after))


# ------------------------------------------------------------------ scenes
def plan(pj, tl):
    dur, fps = tl["dur"], CFG.FPS
    events = []
    for e in pj.get("events", []):
        t = e["at"] if "at" in e else word_time(tl, e["word"])
        events.append(dict(type=e["type"], t=float(t)))
    starts = [w["t0"] for w in tl["words"]]
    scenes = []
    if pj.get("scenes"):
        t_prev = 0.0
        for i, s in enumerate(pj["scenes"]):
            s = dict(s)
            if i == 0:
                t0 = 0.0
            elif "at" in s:
                t0 = float(s["at"])
            else:
                t0 = word_time(tl, s["from_word"], t_prev + 0.3)
            s["t0"] = t0
            scenes.append(s)
            t_prev = t0
    else:
        every = pj.get("cut_every", CFG.cap["cut_every"])
        t, k = 0.0, 0
        while t < dur - every * 0.6:
            scenes.append(dict(shot=CYCLE[k % 4], t0=t))
            nominal = t + every
            near = [s for s in starts if abs(s - nominal) <= 0.6 and s > t + 1.0]
            t = min(near, key=lambda s: abs(s - nominal)) if near else nominal
            k += 1
        # every boom event must land inside a close-up with >= 0.6 s before the cut
        for e in events:
            for i, s in enumerate(scenes):
                t1 = scenes[i + 1]["t0"] if i + 1 < len(scenes) else dur
                if s["t0"] <= e["t"] < t1:
                    s["shot"] = "close_up"
                    if t1 - e["t"] < 0.6 and i + 1 < len(scenes):
                        scenes[i + 1]["t0"] = min(e["t"] + 0.9, scenes[i + 2]["t0"] - 0.5 if i + 2 < len(scenes) else dur - 0.5)
                    if i + 1 < len(scenes) and scenes[i + 1]["shot"] == "close_up":
                        scenes[i + 1]["shot"] = "reaction"
                    if i > 0 and scenes[i - 1]["shot"] == "close_up":
                        scenes[i - 1]["shot"] = "medium_wide"
    for i, s in enumerate(scenes):
        s["t0"] = round(s["t0"] * fps) / fps
    for i, s in enumerate(scenes):
        s["t1"] = scenes[i + 1]["t0"] if i + 1 < len(scenes) else dur
        s["f0"], s["f1"] = int(round(s["t0"] * fps)), int(round(s["t1"] * fps))
        s["i"] = i
    return scenes, events


# ------------------------------------------------------------------ soundtrack
def _bed(fn, dur, loop=20.0, **kw):
    """Long ambience = a 20 s loop tiled with crossfades (keeps long-form memory flat)."""
    L = min(dur, loop)
    clip = fn(L + 1.0, **kw)
    n, xf = int(dur * A.SR), int(1.0 * A.SR)
    out = np.zeros((n, 2))
    step_ = len(clip) - xf
    fi = np.linspace(0, 1, xf)[:, None]
    pos = 0
    while pos < n:
        c = clip.copy()
        if pos > 0:
            c[:xf] *= fi
        if pos + len(c) < n:
            c[-xf:] *= fi[::-1]
        m = min(len(c), n - pos)
        out[pos:pos + m] += c[:m]
        pos += step_
    return out


def soundtrack(pj, tl, scenes, events, out_dir):
    sfx_cfg = dict(crowd=0.16, cuts=0.22, boom=0.95, sting=0.32, wind=0.22, chime=0.30)
    sfx_cfg.update(pj.get("sfx", {}) if isinstance(pj.get("sfx"), dict) else {})
    key = _h(tl["key"], json.dumps([(s["shot"], s["t0"]) for s in scenes]), json.dumps(events), sfx_cfg)
    out = os.path.join(out_dir, "mix.wav")
    stamp = out + ".key"
    if os.path.exists(out) and os.path.exists(stamp) and open(stamp).read() == key:
        return out
    dur = tl["dur"]
    n = int(dur * A.SR)
    sr, v = wavfile.read(tl["voice_wav"])
    v = v.astype(np.float32) / 32767.0
    vbus = np.zeros((n, 2))
    vbus[:min(n, len(v))] = np.stack([v[:n], v[:n]], 1)
    sfx = np.zeros((n, 2))
    tt = np.arange(n) / A.SR
    booms = [e["t"] for e in events if e["type"] == "boom"]
    # crowd agitation follows the story: dips at a hit, rises in reactions, falls in drifts
    keys_t, keys_v = [0.0], [0.55]
    for s in scenes:
        lvl = {"medium_wide": 0.6, "close_up": 0.5, "reaction": 1.0, "wide_drift": 0.2}[s["shot"]]
        keys_t += [s["t0"] + 0.2]
        keys_v += [lvl]
    for b in booms:
        keys_t += [b - 0.05, b + 0.05, b + 0.6]
        keys_v += [0.6, 0.1, 0.5]
    o = np.argsort(keys_t)
    agit = np.interp(tt, np.array(keys_t)[o], np.array(keys_v)[o])
    if sfx_cfg["crowd"] > 0:
        sfx += _bed(A.crowd_murmur, dur, seed=1) * agit[:, None] * sfx_cfg["crowd"]
    for b in booms:
        A.place(sfx, A.whoosh(0.42, 2, True, 200, 3800), b - 0.40, 0.35)
        A.place(sfx, A.boom(3), b, sfx_cfg["boom"])
        A.place(sfx, A.shock_sting(5), b + 0.06, sfx_cfg["sting"])
    for i, s in enumerate(scenes[1:]):
        A.place(sfx, A.whoosh(0.22, 10 + i % 6, i % 2 == 0, 600, 7000), s["t0"] - 0.08, sfx_cfg["cuts"])
    for s in scenes:
        if s["shot"] == "wide_drift":
            L = s["t1"] - s["t0"] + 0.2
            A.place(sfx, _bed(A.wind, L, seed=7) if L > 20 else A.wind(L, 7), s["t0"] - 0.2, sfx_cfg["wind"])
            if s.get("mood", "somber") == "somber":
                A.place(sfx, A.chime(392.0, 3.0, 6), s["t0"] + 0.05, sfx_cfg["chime"])
                A.place(sfx, A.chime(293.66, 2.0, 8), s["t0"] + 1.15, sfx_cfg["chime"] * 0.66)
    e = A.env_follow(vbus, 0.08)
    duck = 1 - 0.45 * np.clip(e * 3, 0, 1)
    for b in booms:
        duck[int(max(0, b - 0.02) * A.SR):int((b + 0.5) * A.SR)] = 1.0
    sfx *= duck[:, None]
    mix = vbus * 0.92 + sfx
    f = int(0.35 * A.SR)
    mix[-f:] *= np.linspace(1, 0, f)[:, None]
    mix = np.tanh(mix * 1.1) / np.tanh(1.1)
    mix *= 0.93 / (np.abs(mix).max() + 1e-9)
    wavfile.write(out, A.SR, (mix * 32767).astype(np.int16))
    open(stamp, "w").write(key)
    return out
