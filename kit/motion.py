"""Voice-driven acting helpers (pure functions of time, deterministic per frame).

Ported from the junggo-podcast-3d Remotion rig (src/utils/audio.tsx dual-lock lip-sync,
src/utils/hostGaze.ts blink timing) and the ricksclips motion study (shaped blinks), adapted
to Nepali/Devanagari and to this kit's 0.1-quantised expression sprites.

    lip(words, venv, fp, fps)   -> (mo, wide)   mouth open + width offset, closes in <=2 frames
    blink(t, seed)              -> eye-open factor 1 / 0.5 / 0.0 (half, shut, on twos)
    nod(words, t)               -> 0..1 head dip that lands on every word onset
"""
import bisect

import numpy as np

# ------------------------------------------------------------------ Devanagari vowels
_MATRA = {"ा": "aa", "ि": "i", "ी": "i", "ु": "u", "ू": "u", "ृ": "ri",
          "े": "e", "ै": "e", "ो": "o", "ौ": "o", "ॉ": "o", "ॅ": "e"}
_INDEP = {"अ": "a", "आ": "aa", "इ": "i", "ई": "i", "उ": "u", "ऊ": "u",
          "ऋ": "ri", "ए": "e", "ऐ": "e", "ओ": "o", "औ": "o"}
_VIRAMA, _NUKTA = "्", "़"
# vowel -> (open multiplier, mouth width offset).  'a' is the Nepali inherent vowel (~ʌ/ɔ).
SHAPE = {"a": (0.9, 0.0), "aa": (1.12, 0.1), "i": (0.6, 0.35), "u": (0.62, -0.35),
         "e": (0.8, 0.25), "o": (0.95, -0.3), "ri": (0.7, 0.0)}


def _is_cons(ch):
    o = ord(ch)
    return 0x0915 <= o <= 0x0939 or 0x0958 <= o <= 0x095F


def vowels(word):
    """Spoken vowel sequence of a Devanagari word (inherent 'a', matras, schwa deletion)."""
    out, i, w = [], 0, word
    while i < len(w):
        ch = w[i]
        if _is_cons(ch):
            j = i + 1
            while j < len(w) and w[j] == _NUKTA:
                j += 1
            nxt = w[j] if j < len(w) else ""
            if nxt == _VIRAMA:
                i = j + 1
                continue
            out.append(_MATRA.get(nxt, "a"))
            i = j + (1 if nxt in _MATRA else 0)
            continue
        if ch in _INDEP:
            out.append(_INDEP[ch])
        i += 1
    if len(out) > 1 and out[-1] == "a" and w and _is_cons(w.rstrip("।,!?-—.").rstrip()[-1:] or "x"):
        out.pop()                                    # Nepali drops the final inherent vowel
    return out


# ------------------------------------------------------------------ lip-sync
_IDX = {}


def _index(words):
    k = id(words)
    if k not in _IDX:
        _IDX.clear()
        _IDX[k] = ([w["t0"] for w in words], [vowels(w["w"]) for w in words])
    return _IDX[k]


def lip(words, venv, fp, fps, base=1.0, thr=0.08, lead=0.02, tail=0.075):
    """Dual-lock mouth: open only while (a) inside a word window AND (b) the voice is
    actually sounding; release 1.0 -> 0.52 -> 0.2 over the next frames, so the mouth
    shuts within 2 frames of every pause.  Returns (mo, wide), both rounded to 0.1."""
    if not words or not len(venv):
        return 0.0, 0.0
    t = fp / fps
    t0s, vw = _index(words)
    k = bisect.bisect_right(t0s, t + lead) - 1
    win, word, prog = 0.0, None, 0.5
    for j in (k, k - 1):
        if 0 <= j < len(words):
            w = words[j]
            a, b = w["t0"] - lead, w["t1"] + tail
            if a <= t <= b:
                e = min(1.0, (t - a) / lead) if t < w["t0"] else (max(0.0, 1 - (t - w["t1"]) / tail) if t > w["t1"] else 1.0)
                if e > win:
                    win, word, prog = e, j, (t - w["t0"]) / max(0.04, w["t1"] - w["t0"])
    n = len(venv)
    e0, e1, e2 = (float(venv[min(n - 1, max(0, fp - d))]) for d in (0, 1, 2))
    gate, en = (1.0, e0) if e0 >= thr else (0.52, e1) if e1 >= thr else (0.2, e2) if e2 >= thr else (0.0, 0.0)
    g = win * gate
    if g <= 0.01:
        return 0.0, 0.0
    vs = vw[word] if word is not None else []
    om, wd = SHAPE[vs[min(len(vs) - 1, max(0, int(prog * len(vs))))]] if vs else (0.9, 0.0)
    mo = min(1.0, max(en, 0.26) ** 0.72 * om * g * base)
    if mo < 0.06:
        return 0.0, 0.0
    return round(mo, 1), round(wd * min(1.0, g * 0.95), 1)


# ------------------------------------------------------------------ blinks
def blink(t, seed, lo=1.6, hi=4.0, double=0.18):
    """Shaped blink overlay for any expression: half -> shut, two frames each (on twos at
    24 fps), every lo..hi s with an occasional double blink.  Returns eye-open factor."""
    rng = np.random.RandomState(seed % (2 ** 31))
    s = rng.uniform(0.2, hi)
    while s <= t:
        for k in range(2 if rng.rand() < double else 1):
            d = t - (s + 0.3 * k)
            if 0 <= d < 1 / 12:
                return 0.5
            if 1 / 12 <= d < 1 / 6:
                return 0.0
        s += rng.uniform(lo, hi)
    return 1.0


# ------------------------------------------------------------------ beat nods
def nod(words, t, decay=0.16, every=1):
    """Head dip that lands on word onsets (0..1): quick down, eased recovery."""
    if not words:
        return 0.0
    t0s, _ = _index(words)
    k = bisect.bisect_right(t0s, t) - 1
    if k < 0 or k % every:
        return 0.0
    d = t - t0s[k]
    return float(np.exp(-d / decay) * min(1.0, d / 0.04))
