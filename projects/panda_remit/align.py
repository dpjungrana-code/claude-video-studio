#!/usr/bin/env python3
"""Script -> word timings for panda_remit.

The typed script (script.txt) is the only text that is ever shown.  whisper.cpp
(large-v3-turbo q5_0, -ml 1 -sow) is used only as a *timing* source: its words are
matched to the script character-by-character (difflib on normalised Devanagari),
each script word takes the times of its matched characters, unmatched words are
spread between their matched neighbours, and every word is clamped into the voiced
phrases found by kit.voice._voiced.  Without a whisper JSON it falls back to the
char-length spread over voiced time (same idea as kit.voice.align_audio).

  .tools/bin/python3 projects/panda_remit/align.py        -> build/align/words.json + table.md
"""
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
from kit.voice import load_audio, _voiced, norm, SR, split_sentences   # noqa: E402

VOICE = os.path.join(HERE, "build", "audio", "voice_clean.wav")
WJSON = os.path.join(HERE, "build", "audio", "whisper.json")
OUT = os.path.join(HERE, "build", "align")

DIG = str.maketrans("०१२३४५६७८९", "0123456789")


def nrm(w):
    return norm(w.translate(DIG)).replace("–", "")


def phrases(m, min_gap=25):
    segs, i, n = [], 0, len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            segs.append([i, j])
            i = j
        else:
            i += 1
    ph = []
    for a, b in segs:
        if ph and a - ph[-1][1] < min_gap:
            ph[-1][1] = b
        else:
            ph.append([a, b])
    return [(a / 100, b / 100) for a, b in ph]


MID = (36.7, 84.0, os.path.join(HERE, "build", "audio", "whisper_mid.json"))   # re-run with -mc 0


def _load(path, off=0.0):
    d = json.load(open(path, encoding="utf-8", errors="replace"))
    out = []
    for seg in d.get("transcription", []):
        t = seg["text"].strip()
        if t and "�" not in t:
            out.append((t, seg["offsets"]["from"] / 1000 + off, seg["offsets"]["to"] / 1000 + off))
    return out


def _dehallucinate(ws):
    """Drop whisper's loop output: a word that repeats >= 3 times within its last 8 words."""
    out, bad = [], {"सब्सक्राइब"}
    for i, w in enumerate(ws):
        win = [x[0] for x in ws[max(0, i - 8):i]]
        if w[0] in bad or win.count(w[0]) >= 2 and len(w[0]) > 2:
            continue
        out.append(w)
    return out


def whisper_words():
    if not os.path.exists(WJSON):
        return None
    ws = _load(WJSON)
    m0, m1, mp = MID
    if os.path.exists(mp):
        ws = [w for w in ws if not (m0 <= w[1] < m1)] + [w for w in _load(mp, m0) if w[1] < m1]
        ws.sort(key=lambda w: w[1])
    # per-phrase re-runs (short clips, -mc 0): most reliable where they exist
    lst = os.path.join(HERE, "build", "audio", "ph", "list.txt")
    if os.path.exists(lst):
        rows = [l.split() for l in open(lst) if l.strip()]
        got = []
        for k, a0, b0 in rows:
            jp = os.path.join(HERE, "build", "audio", "ph", "ph_%s.json" % k)
            if os.path.exists(jp):
                got.append((float(a0), float(b0), _dehallucinate(_load(jp, float(a0)))))
        for a0, b0, pw in got:
            ws = [w for w in ws if not (a0 <= w[1] < b0)] + [w for w in pw if w[1] < b0]
        ws.sort(key=lambda w: w[1])
        print("per-phrase whisper clips:", len(got))
    return _dehallucinate(ws)


# ---- consonant skeleton: ASR spellings differ mostly in vowel signs and aspiration
_CLS = {}
for grp, rep in [("कखक़ख़", "क"), ("गघग़", "ग"), ("चछ", "च"), ("जझज़", "ज"), ("टठ", "ट"), ("डढड़ढ़", "ड"),
                 ("तथ", "त"), ("दध", "द"), ("नणञङ", "न"), ("पफफ़", "प"), ("बभव", "ब"), ("म", "म"),
                 ("य", "य"), ("र", "र"), ("ल", "ल"), ("सशष", "स"), ("ह", "ह"),
                 ("अआइईउऊएऐओऔऋ", "अ")]:
    for ch in grp:
        _CLS[ch] = rep
SPOKEN = {"८००": "आठसय", "२–३": "दुईतिन", "0N": "जिरोयेन"}


def skel(w):
    w = SPOKEN.get(w.strip("।,!?"), w)
    return "".join(_CLS.get(c, "") for c in w)


def nw_align(S, T):
    """Needleman-Wunsch on two skeleton strings -> list of matched (i, j)."""
    n, m = len(S), len(T)
    G, MA, MI = -1, 2, -1
    H = np.zeros((n + 1, m + 1), np.int32)
    H[:, 0] = np.arange(n + 1) * G
    H[0, :] = np.arange(m + 1) * G
    Tarr = np.frombuffer(T.encode("utf-32-le"), np.uint32)
    for i in range(1, n + 1):
        sc = np.where(Tarr == ord(S[i - 1]), MA, MI)
        diag = H[i - 1, :-1] + sc
        up = H[i - 1, 1:] + G
        row = np.maximum(diag, up)
        # left gaps: running max of (row[j] - j*G) ... prefix scan
        h = np.empty(m + 1, np.int32)
        h[0] = H[i, 0]
        h[1:] = row
        idx = np.arange(m + 1)
        h = np.maximum.accumulate(h - idx * G) + idx * G
        H[i] = h
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        sc = MA if S[i - 1] == T[j - 1] else MI
        if H[i, j] == H[i - 1, j - 1] + sc:
            if S[i - 1] == T[j - 1]:
                pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif H[i, j] == H[i - 1, j] + G:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def main():
    text = open(os.path.join(HERE, "script.txt"), encoding="utf-8").read().strip()
    sents = split_sentences(text)
    words = []
    for si, s in enumerate(sents):
        for w in s.split():
            words.append(dict(w=w, s=si))
    v = load_audio(VOICE)
    m = _voiced(v)
    ph = phrases(m)
    dur = len(v) / SR

    hw = whisper_words()
    times = [None] * len(words)
    src = "fallback (char-length over voiced time)"
    if hw:
        src = "phrase DP (speaking rate + punctuation + whisper large-v3-turbo anchors), script text"
        S, sidx = "", []
        for i, w in enumerate(words):
            k = skel(w["w"])
            S += k
            sidx += [i] * len(k)
        T, tt = "", []
        for t, a0, b0 in hw:
            k = skel(t)
            if not k:
                continue
            T += k
            tt += [(x, y) for x, y in zip(np.linspace(a0, b0, len(k) + 1)[:-1], np.linspace(a0, b0, len(k) + 1)[1:])]
        hits = {}
        for i, j in nw_align(S, T):
            hits.setdefault(sidx[i], []).append(tt[j])
        for i, w in enumerate(words):
            h = hits.get(i)
            if h and len(h) >= max(1, 0.5 * len(skel(w["w"]))):
                times[i] = [min(x[0] for x in h), max(x[1] for x in h)]
        # keep only anchors that move forward in time (longest increasing run of starts)
        idx = [i for i, t in enumerate(times) if t is not None]
        st = [times[i][0] for i in idx]
        best, prev = [1] * len(idx), [-1] * len(idx)
        for q in range(len(idx)):
            for r in range(max(0, q - 40), q):
                if st[r] <= st[q] and best[r] + 1 > best[q]:
                    best[q], prev[q] = best[r] + 1, r
        q = int(np.argmax(best)) if best else -1
        keep = set()
        while q >= 0:
            keep.add(idx[q])
            q = prev[q]
        for i in idx:
            if i not in keep:
                times[i] = None
        matched = len(keep)
        print("whisper words %d, script words %d, anchored %d (%.0f%%)" % (
            len(hw), len(words), matched, 100 * matched / len(words)))
    # ---- 1. split the script into the voiced phrases (DP) --------------------------
    # cost per phrase = speaking-rate deviation (syllable proxy / voiced seconds, log-ratio,
    # weighted by phrase length) - bonus when a phrase ends on punctuation + distance of
    # whisper anchors from the phrase they would land in.  Empty phrase (breath/noise) allowed.
    K, N = len(ph), len(words)
    syl = np.array([len(skel(w["w"])) + 0.6 for w in words])
    C = np.concatenate([[0], np.cumsum(syl)])
    vdur = np.array([max(0.05, m[int(a0 * 100):int(b0 * 100)].sum() / 100) for a0, b0 in ph])
    R = C[-1] / vdur.sum()
    bonus = np.zeros(N + 1)
    for i, w in enumerate(words):
        bonus[i + 1] = 2.5 if re.search(r"[।?!]$", w["w"]) else (1.2 if w["w"].endswith(",") else 0.0)
    bonus[N] = 0
    anc = [None if t is None else 0.5 * (t[0] + t[1]) for t in times]
    # pins (align_pins.json): [{"w": word, "nth": 1, "phrase": k}] force a word into a phrase
    pins = {}
    pp = os.path.join(HERE, "align_pins.json")
    for pin in (json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else []):
        hits = [i for i, w in enumerate(words) if w["w"].strip("।,") == pin["w"]]
        if len(hits) >= pin.get("nth", 1):
            pins[hits[pin.get("nth", 1) - 1]] = pin["phrase"]
    pen = np.zeros((K, N + 1))
    for k, (a0, b0) in enumerate(ph):
        d = np.array([0.0 if t is None else min(2.5, max(0.0, a0 - 0.08 - t, t - b0 - 0.08)) for t in anc])
        for i, kk in pins.items():
            d[i] = 0.0 if kk == k else 60.0
        pen[k, 1:] = np.cumsum(1.6 * d)
    INF = 1e18
    F = np.full((K + 1, N + 1), INF)
    back = np.zeros((K + 1, N + 1), int)
    F[0, 0] = 0
    for k in range(K):
        D = vdur[k]
        wgt = 3.0 * (0.5 + min(D, 6.0))
        for j in range(N + 1):
            best, arg = F[k, j] + 3.0 * D, j                    # empty phrase
            i_lo = max(0, j - int(D * R / 1.2) - 8)
            for i in range(i_lo, j):
                if F[k, i] >= INF:
                    continue
                r = (C[j] - C[i]) / D / R
                c = F[k, i] + wgt * np.log(r) ** 2 - bonus[j] + pen[k, j] - pen[k, i]
                if c < best:
                    best, arg = c, i
            F[k + 1, j], back[k + 1, j] = best, arg
    seg, j = [], N
    for k in range(K, 0, -1):
        i = back[k, j]
        seg.append((i, j))
        j = i
    seg = seg[::-1]
    # ---- 2. inside each phrase: words spread over voiced time by syllables,
    #         bent through whisper anchors that fall inside that phrase -------------
    for k, (i, j) in enumerate(seg):
        if i == j:
            continue
        a0, b0 = ph[k]
        fr = np.arange(int(a0 * 100), int(b0 * 100))
        vv = np.concatenate([[0], np.cumsum(m[fr[0]:fr[-1] + 1])]).astype(float)
        cc = (C[i:j + 1] - C[i]) / (C[j] - C[i])                 # 0..1 syllable position
        kx, ky = [0.0], [0.0]
        for q in range(i, j):
            t = anc[q]
            if t is not None and a0 + 0.05 < t < b0 - 0.05:
                y = np.interp(t * 100 - fr[0], np.arange(len(vv)), vv) / vv[-1]
                x = 0.5 * (cc[q - i] + cc[q - i + 1])
                slope = (y - ky[-1]) / max(x - kx[-1], 1e-6)
                if x > kx[-1] + 0.02 and 0.5 < slope < 2.0 and abs(y - x) < 0.3:
                    kx.append(x)
                    ky.append(y)
        kx.append(1.0)
        ky.append(1.0)
        pos = np.interp(cc, kx, ky) * vv[-1]
        tt = (np.interp(pos, vv, np.arange(len(vv))) + fr[0]) / 100
        for q in range(i, j):
            words[q]["t0"], words[q]["t1"], words[q]["p"] = round(tt[q - i], 2), round(tt[q - i + 1], 2), k

    # spoken repeats that the script writes once ("dup": true in align_pins.json): caption twice,
    # splitting the word's time between the two utterances
    for pin in (json.load(open(pp, encoding="utf-8")) if os.path.exists(pp) else []):
        if not pin.get("dup"):
            continue
        hits = [i for i, w in enumerate(words) if w["w"].strip("।,") == pin["w"]]
        if len(hits) >= pin.get("nth", 1):
            i = hits[pin.get("nth", 1) - 1]
            w = words[i]
            mid = round((w["t0"] + w["t1"]) / 2, 2)
            words.insert(i + 1, dict(w, t0=mid, dup=True))
            w["t1"] = mid
    os.makedirs(OUT, exist_ok=True)
    json.dump(dict(source=src, dur=dur, phrases=ph, words=words), open(os.path.join(OUT, "words.json"), "w"),
              ensure_ascii=False, indent=0)
    lines = ["# panda_remit word timings", "", "source: " + src, "",
             "| # | phrase | words (start s) |", "|---|---|---|"]
    for k, (a, b) in enumerate(ph):
        ws = [w for w in words if w["p"] == k]
        lines.append("| %d | %.2f–%.2f | %s |" % (k, a, b, " ".join("%s `%.2f`" % (w["w"], w["t0"]) for w in ws)))
    open(os.path.join(OUT, "table.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
