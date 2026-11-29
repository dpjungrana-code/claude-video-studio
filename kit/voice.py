"""Voice track + word timings.

Two sources, same output (a Timeline dict):
  * edge-tts (default ne-NP-SagarNeural, +30%): synthesised sentence by sentence,
    cached in assets/tts/ (keyed by text+voice+rate) so re-renders are free.
  * your own recording (--audio file.wav/mp3/m4a): words are aligned to the
    script by silence detection: sentence breaks are snapped to the longest
    pauses in order, words spread over voiced time by character length.
"""
import asyncio
import hashlib
import json
import os
import re
import subprocess

import numpy as np
from scipy.io import wavfile

from .raster import FFMPEG, ROOT

SR = 48000
TTS_CACHE = os.path.join(ROOT, "assets", "tts")
DEV = re.compile(r"[^ऀ-ॿ0-9A-Za-z]")


# ------------------------------------------------------------------ text
def split_sentences(text):
    if isinstance(text, (list, tuple)):
        out = []
        for t in text:
            out.extend(split_sentences(t))
        return out
    parts = re.split(r"(?<=[।!?\.])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def norm(s):
    return DEV.sub("", s.replace("।", ""))


def load_audio(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", path, "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"],
                         stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def _env(v, win=0.01):
    n = int(SR * win)
    k = len(v) // n
    return np.sqrt((v[:k * n].reshape(k, n) ** 2).mean(1) + 1e-12)


def _voiced(v, win=0.01):
    e = _env(v, win)
    thr = max(np.percentile(e, 15) * 3.0, e.max() * 0.04)
    m = e > thr
    # hangover: fill gaps shorter than 80 ms
    run = 0
    for i in range(len(m)):
        if m[i]:
            if 0 < run < 8:
                m[i - run:i] = True
            run = 0
        else:
            run += 1
    return m


def trim(v):
    m = _voiced(v)
    if not m.any():
        return v, 0.0
    i0 = max(0, np.argmax(m) * 480 - 1200)
    i1 = min(len(v), (len(m) - np.argmax(m[::-1])) * 480 + 2400)
    return v[i0:i1], i0 / SR


def squeeze_pauses(v, max_pause=0.22, keep=0.14):
    """Shorten internal pauses longer than max_pause to `keep`. Returns (v, tmap)."""
    m = _voiced(v)
    segs, i, n = [], 0, len(m)
    while i < n:
        if not m[i]:
            j = i
            while j < n and not m[j]:
                j += 1
            if (j - i) * 0.01 > max_pause and i > 0 and j < n:
                segs.append((i * 480, j * 480))
            i = j
        else:
            i += 1
    out, src, dst, pos, acc = [], [0.0], [0.0], 0, 0
    h = int(keep * SR) // 2
    fd = np.linspace(1, 0, h, dtype=np.float32)
    for a, b in segs:
        out += [v[pos:a], v[a:a + h] * fd, v[b - h:b] * fd[::-1]]
        acc += a - pos
        src += [a / SR, b / SR]
        dst += [acc / SR, (acc + 2 * h) / SR]
        acc += 2 * h
        pos = b
    out.append(v[pos:])
    acc += len(v) - pos
    src.append(len(v) / SR)
    dst.append(acc / SR)
    return np.concatenate(out), (lambda t: float(np.interp(t, src, dst)))


# ------------------------------------------------------------------ edge-tts
async def _stream(text, voice, rate, mp3):
    import edge_tts
    com = edge_tts.Communicate(text, voice, rate=rate, boundary="WordBoundary")
    bounds = []
    with open(mp3, "wb") as f:
        async for ch in com.stream():
            if ch["type"] == "audio":
                f.write(ch["data"])
            elif ch["type"] == "WordBoundary":
                bounds.append((ch["offset"] / 1e7, (ch["offset"] + ch["duration"]) / 1e7, ch["text"]))
    return bounds


def _match(tokens, bounds, dur):
    """Token -> (t0, t1) from TTS word boundaries; proportional fill for misses."""
    times = [None] * len(tokens)
    j = 0
    for i, w in enumerate(tokens):
        nw = norm(w)
        for k in range(j, min(j + 4, len(bounds))):
            nb = norm(bounds[k][2])
            if nb and nw and (nb == nw or nw.startswith(nb) or nb.startswith(nw)):
                times[i] = (bounds[k][0], bounds[k][1])
                j = k + 1
                break
    lens = np.array([max(1, len(norm(w))) for w in tokens], float)
    if all(t is None for t in times):
        c = np.concatenate([[0], np.cumsum(lens)]) / lens.sum()
        return [(dur * c[i], dur * c[i + 1]) for i in range(len(tokens))]
    for i in range(len(times)):
        if times[i] is None:
            prev = next((times[k][1] for k in range(i - 1, -1, -1) if times[k]), 0.0)
            nxt = next((times[k][0] for k in range(i + 1, len(times)) if times[k]), dur)
            times[i] = (prev, prev + max(0.05, (nxt - prev) * 0.5))
    return times


def tts_sentence(text, voice="ne-NP-SagarNeural", rate="+30%"):
    """-> (audio float32, [(token, t0, t1)]) trimmed; cached on disk."""
    os.makedirs(TTS_CACHE, exist_ok=True)
    h = hashlib.sha1(("%s|%s|%s" % (text, voice, rate)).encode()).hexdigest()[:20]
    wav, js = os.path.join(TTS_CACHE, h + ".wav"), os.path.join(TTS_CACHE, h + ".json")
    if os.path.exists(wav) and os.path.exists(js):
        sr, v = wavfile.read(wav)
        return v.astype(np.float32) / 32767.0, [tuple(x) for x in json.load(open(js))]
    mp3 = os.path.join(TTS_CACHE, h + ".mp3")
    bounds = asyncio.run(_stream(text, voice, rate, mp3))
    v = load_audio(mp3)
    os.remove(mp3)
    tokens = text.split()
    times = _match(tokens, bounds, len(v) / SR)
    v, off = trim(v)
    words = [(w, max(0.0, a - off), max(0.0, b - off)) for w, (a, b) in zip(tokens, times)]
    wavfile.write(wav, SR, (np.clip(v, -1, 1) * 32767).astype(np.int16))
    json.dump(words, open(js, "w"), ensure_ascii=False)
    return v, words


def build_tts(sentences, voice="ne-NP-SagarNeural", rate="+30%", gap=0.22, tight=False):
    parts, words, spans, t = [], [], [], 0.0
    for si, s in enumerate(sentences):
        v, ws = tts_sentence(s, voice, rate)
        if tight:
            v, tm = squeeze_pauses(v)
            ws = [(w, tm(a), tm(b)) for w, a, b in ws]
        parts.append(v)
        words += [dict(w=w, t0=t + a, t1=t + b, s=si) for w, a, b in ws]
        spans.append((t, t + len(v) / SR))
        t += len(v) / SR
        g = np.zeros(int(gap * SR), np.float32)
        parts.append(g)
        t += gap
    return np.concatenate(parts), words, spans


# ------------------------------------------------------------------ your own voice
def align_audio(path, sentences):
    """Align a recorded voiceover to the script (no ASR needed)."""
    v = load_audio(path)
    m = _voiced(v)
    n = len(m)
    on = np.flatnonzero(m)
    if len(on) == 0:
        raise ValueError("no speech found in %s" % path)
    f0, f1 = on[0], on[-1] + 1
    # candidate pauses (>=150 ms) inside the speech
    pauses, i = [], f0
    while i < f1:
        if not m[i]:
            j = i
            while j < f1 and not m[j]:
                j += 1
            if j - i >= 15:
                pauses.append(((i + j) / 2, j - i))
            i = j
        else:
            i += 1
    clen = np.array([max(1, len(norm(s))) for s in sentences], float)
    # voiced-time coordinate so expected positions ignore silence
    vc = np.concatenate([[0], np.cumsum(m[f0:f1])]).astype(float)
    total_v = vc[-1]

    def vpos(frame):
        return vc[int(np.clip(frame - f0, 0, len(vc) - 1))]

    N = len(sentences)
    expect = np.cumsum(clen)[:-1] / clen.sum() * total_v
    bounds = []
    if N > 1 and len(pauses) >= N - 1:
        # DP: pick N-1 ordered pauses close to expected voiced positions, prefer long pauses
        P = len(pauses)
        cost = np.full((N, P + 1), np.inf)
        back = np.zeros((N, P + 1), int)
        cost[0, :] = 0
        pv = np.array([vpos(pp[0]) for pp in pauses])
        plog = np.log(np.array([pp[1] for pp in pauses]) / 15.0)
        for k in range(1, N):
            c = np.abs(pv - expect[k - 1]) / max(total_v, 1) * 10 - plog
            if k == 1:
                cost[k, 1:] = c
                back[k, 1:] = 0
                continue
            row = cost[k - 1]
            pm = np.minimum.accumulate(row)                  # best previous choice up to index
            am = np.zeros(len(row), int)
            best = 0
            for q in range(len(row)):
                if row[q] < row[best]:
                    best = q
                am[q] = best
            cost[k, 1:] = pm[:P] + c                         # previous pause index < p
            back[k, 1:] = am[:P]
        p = int(np.argmin(cost[N - 1, 1:])) + 1
        chosen = []
        for k in range(N - 1, 0, -1):
            chosen.append(p - 1)
            p = back[k, p]
        bounds = [pauses[c][0] for c in sorted(chosen)]
    else:
        inv = np.interp(expect, vc, np.arange(len(vc)) + f0)
        bounds = list(inv)
    edges = [f0] + bounds + [f1]
    words, spans = [], []
    for si, s in enumerate(sentences):
        a, b = edges[si], edges[si + 1]
        seg = m[int(a):int(b)]
        on = np.flatnonzero(seg)
        a2, b2 = (a + on[0], a + on[-1] + 1) if len(on) else (a, b)
        spans.append((a2 * 0.01, b2 * 0.01))
        toks = s.split()
        lens = np.array([max(1, len(norm(w))) for w in toks], float)
        c = np.concatenate([[0], np.cumsum(lens)]) / lens.sum()
        lv = np.concatenate([[0], np.cumsum(m[int(a2):int(b2)])]).astype(float)
        frames = np.interp(c * lv[-1], lv, np.arange(len(lv))) + a2
        for i, w in enumerate(toks):
            words.append(dict(w=w, t0=frames[i] * 0.01, t1=frames[i + 1] * 0.01, s=si))
    return v, words, spans


# ------------------------------------------------------------------ captions
def chunk_captions(words, wmin=1, wmax=3, max_chars=None):
    """1-3 (shorts) or 2-5 (youtube) words per caption; break after punctuation."""
    max_chars = max_chars or (16 if wmax <= 3 else 34)
    caps, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        L = sum(len(x["w"]) for x in cur)
        nxt_sent = i + 1 < len(words) and words[i + 1]["s"] != w["s"]
        punct = bool(re.search(r"[,!?।—]$", w["w"]))
        if punct or nxt_sent or len(cur) >= wmax or L > max_chars or (len(cur) >= 2 and L > max_chars * 0.7):
            if len(cur) >= wmin or punct or nxt_sent:
                caps.append(cur)
                cur = []
    if cur:
        caps.append(cur)
    out = []
    for k, c in enumerate(caps):
        t1 = caps[k + 1][0]["t0"] if k + 1 < len(caps) else c[-1]["t1"] + 0.5
        if c[-1]["t1"] + 0.6 < t1:
            t1 = c[-1]["t1"] + 0.6
        out.append(dict(text=" ".join(x["w"] for x in c).rstrip(",—"), t0=c[0]["t0"], t1=t1))
    return out
