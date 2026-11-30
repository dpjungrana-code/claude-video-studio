"""Exact-script <-> ASR word alignment (Nepali + Latin + kana, works with any ASR word list),
locked to the real voice with an energy VAD, plus a voice-vs-caption audit.

The typed text is the only text that is ever shown; the ASR (faster-whisper on Colab,
whisper.cpp on the Mac) is used only as a *timing* source.

  1. every word -> consonant skeleton (Devanagari aspiration/vowel signs, chandrabindu/anusvara,
     व/ब, स/श/ष, ि/ी, ु/ू folded; geminates collapsed (क्क = क); non-initial independent vowels
     dropped (डोक्काई = Dokkai, जाइरु = Zairyu); Latin and kana transliterated to the same
     classes; digits kept), so "Mock Test" == "मक टेस्ट" and しかし == "शिकाशी";
  2. word-level difflib anchors (exact skeleton matches);
  3. inside every non-matching gap, character-level Needleman-Wunsch on the joined skeletons;
  4. optional pins (align_pins.json): phrase / word index -> exact seconds, never dropped;
  5. script words with no match are spread over the *voiced* time (VAD) between matched
     neighbours (by length), so interpolation never drifts through pauses;
  6. snap: sentence starts move to the real voice onset, words never start/end in silence.

    segs  = vad(pcm_mono, sr)                              # [(t0, t1)] speech
    words = align(script_words(text)[0], asr_words, vad=segs, pins=[(idx, t)])
    caps  = captions(words, 2, 5, segs)                    # chunks with their words
    issues = audit(words, caps, asr_words, segs)           # drift / mismatch / gaps
"""
import difflib
import json
import re

import numpy as np

# ---------------------------------------------------------------- skeleton
_CLS = {}
for grp, rep in [("कखक़ख़", "क"), ("गघग़", "ग"), ("चछ", "च"), ("जझज़", "ज"), ("टठ", "ट"), ("डढड़ढ़", "ड"),
                 ("तथ", "त"), ("दध", "द"), ("नणञङ", "न"), ("पफफ़", "प"), ("बभवव़", "ब"), ("म", "म"),
                 ("य", "य"), ("र", "र"), ("ल", "ल"), ("सशष", "स"), ("ह", "ह"),
                 ("अआइईउऊएऐओऔऋ", "अ")]:
    for ch in grp:
        _CLS[ch] = rep
for d, a in zip("०१२३४५६७८९", "0123456789"):
    _CLS[d] = a
for a in "0123456789":
    _CLS[a] = a

# Latin -> Nepali-English consonant classes (English t/d are retroflex in Nepali speech)
_LAT = [("tch", "च"), ("ch", "च"), ("sh", "स"), ("th", "ट"), ("ph", "प"), ("ck", "क"), ("qu", "कब"),
        ("x", "कस"), ("k", "क"), ("c", "क"), ("q", "क"), ("g", "ग"), ("j", "ज"), ("z", "ज"), ("t", "ट"),
        ("d", "ड"), ("n", "न"), ("p", "प"), ("f", "प"), ("b", "ब"), ("v", "ब"), ("w", "ब"), ("m", "म"),
        ("y", "य"), ("r", "र"), ("l", "ल"), ("s", "स"), ("h", "ह")]
# kana rows -> consonant class ('' = vowel row)
_KANA_ROWS = {"क": "かきくけこカキクケコ", "ग": "がぎぐげごガギグゲゴ", "स": "さしすせそサシスセソ",
              "ज": "ざじずぜぞザジズゼゾ", "ट": "たてとタテト", "च": "ちチ", "त": "つツ", "ड": "だぢづでどダヂヅデド",
              "न": "なにぬねのナニヌネノんン", "ह": "はひへほハヒヘホ", "प": "ふフぱぴぷぺぽパピプペポ",
              "ब": "ばびぶべぼバビブベボわをワヲ", "म": "まみむめもマミムメモ", "य": "やゆよヤユヨ",
              "र": "らりるれろラリルレロ", "अ": "あいうえおアイウエオ"}
_KANA = {c: k for k, s in _KANA_ROWS.items() for c in s}
SPOKEN = {}          # optional overrides: script token -> how it is said (e.g. {"N3": "एनथ्री"})


_VOWELS = set("अआइईउऊएऐओऔऋ")
_DEV_FIX = [("ज्ञ", "ग्य"), ("क्ष", "क्स")]          # spoken values (whisper writes either form)
_GEMINATE = re.compile(r"([^\d])\1+")


def _dev_skel(w):
    """Devanagari / kana -> classes.  Independent vowels count only at the start of a word
    (whisper writes डोक्काई / डोकाई / Dokkai, जाइरु / Zairyu interchangeably)."""
    for a, b in _DEV_FIX:
        w = w.replace(a, b)
    out = []
    for c in w:
        k = _CLS.get(c, _KANA.get(c, ""))
        if k == "अ" and out:
            continue
        out.append(k)
    return "".join(out)


def skel(w):
    w = SPOKEN.get(w.strip("।,!?:;()“”\"'"), w)
    out = []
    lat = re.sub(r"[^a-z]", " ", w.lower())
    if lat.strip():
        s = re.sub(r"(?<=[bcdfghjklmnpqrstvwxz])y", "", lat)     # ryu/kyo/nyu: glide is not written
        s = s.replace("ng", "n")
        for a, b in _LAT:
            s = s.replace(a, b)
        # word-initial vowel -> अ
        s = re.sub(r"(^|\s)[aeiou]", r"\1अ", s)
        out.append(re.sub(r"[a-z\s]", "", s))
    out.append(_dev_skel(w))
    return _GEMINATE.sub(r"\1", "".join(out))           # क्क = क, tt = t (महत्त्व = महत्व)


def set_spoken(d):
    """doc.json "spoken": {"N3": "एन थ्री"} - how a script token is actually said."""
    SPOKEN.clear()
    SPOKEN.update(d or {})


# ---------------------------------------------------------------- script parsing
HEADER = re.compile(r"^\s*\[([^\]]*)\]\s*(.*)$")
SENT_END = re.compile(r"[।!?]+[”\"]?$")


def script_words(text):
    """Script text -> (words, sections).  `[0:45 – 2:15] Title` lines start a section and are
    not part of the spoken words; leading '- ' bullets are dropped."""
    words, sections, s = [], [], 0
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = HEADER.match(line)
        if m:
            sections.append(dict(i=len(sections), stamp=m.group(1).strip(), title=m.group(2).strip(),
                                 w0=len(words)))
            continue
        if not sections:
            sections.append(dict(i=0, stamp="", title="", w0=0))
        line = re.sub(r"^[-–•]\s+", "", line)
        line = line.replace("—", "— ").replace("  ", " ")
        for tok in line.split():
            words.append(dict(w=tok, s=s, sec=len(sections) - 1, line=line[:40]))
            if SENT_END.search(tok):
                s += 1
        s += 1                                   # a line break always ends a sentence
    # compact sentence ids
    ids = {v: k for k, v in enumerate(sorted({w["s"] for w in words}))}
    for w in words:
        w["s"] = ids[w["s"]]
    for k, sec in enumerate(sections):
        sec["w1"] = sections[k + 1]["w0"] if k + 1 < len(sections) else len(words)
    return words, sections


# ---------------------------------------------------------------- ASR word lists
def load_asr(path):
    """faster-whisper words JSON ([{w,t0,t1,p}]) or whisper.cpp -ojf JSON -> [(w, t0, t1)]."""
    d = json.load(open(path, encoding="utf-8", errors="replace"))
    if isinstance(d, dict) and "transcription" in d:            # whisper.cpp
        out = []
        for seg in d["transcription"]:
            t = seg["text"].strip()
            if t and "�" not in t:
                out.append((t, seg["offsets"]["from"] / 1000, seg["offsets"]["to"] / 1000))
        return out
    if isinstance(d, dict):
        d = d.get("words", [])
    return [(x["w"].strip(), float(x["t0"]), float(x["t1"])) for x in d if x["w"].strip()]


_STUTTER = re.compile(r"(.{2,6})\1{2,}")


def dehallucinate(ws):
    """Drop whisper loop / garbage output:
    - runs of >= 3 consecutive words with the same start time (whisper.cpp replays a phrase
      at one timestamp when it loops; the real take follows with proper times),
    - tokens with a syllable stuttering 3+ times ("डिस्क्रिप्ट्रिप्ट्रिप्ट...") or > 24 chars,
    - a word repeated >= 2 times in its previous 8 words."""
    keep = [True] * len(ws)
    i = 0
    while i < len(ws):
        j = i
        while j + 1 < len(ws) and abs(ws[j + 1][1] - ws[i][1]) < 1e-3:
            j += 1
        if j - i + 1 >= 3:
            for k in range(i, j + 1):
                keep[k] = False
        i = j + 1
    out = []
    for i, w in enumerate(ws):
        if not keep[i] or len(w[0]) > 24 or _STUTTER.search(w[0]):
            continue
        win = [x[0] for x in out[-8:]]
        if win.count(w[0]) >= 2 and len(w[0]) > 2:
            continue
        out.append(w)
    return out


# ---------------------------------------------------------------- alignment
def nw_align(S, T, G=-1, MA=2, MI=-1):
    """Needleman-Wunsch on two strings -> matched (i, j) pairs (row-vectorised)."""
    n, m = len(S), len(T)
    if n == 0 or m == 0:
        return []
    H = np.zeros((n + 1, m + 1), np.int32)
    H[:, 0] = np.arange(n + 1) * G
    H[0, :] = np.arange(m + 1) * G
    Tarr = np.frombuffer(T.encode("utf-32-le"), np.uint32)
    idx = np.arange(m + 1)
    for i in range(1, n + 1):
        sc = np.where(Tarr == ord(S[i - 1]), MA, MI)
        row = np.maximum(H[i - 1, :-1] + sc, H[i - 1, 1:] + G)
        h = np.empty(m + 1, np.int32)
        h[0] = H[i, 0]
        h[1:] = row
        H[i] = np.maximum.accumulate(h - idx * G) + idx * G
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


def _char_owner(sk):
    own = []
    for k, s in enumerate(sk):
        own += [k] * len(s)
    return "".join(sk), own


def align(words, asr, min_word=0.06, max_gap_chars=6000, min_q=0.5, outlier_s=2.5, vad=None, pins=None,
          span=None, min_cov=0.25):
    """words: script_words()[0]; asr: [(w, t0, t1)] -> words with t0/t1/ok/spoken (copy).

    Matching keeps only solid anchors (exact skeleton words, or char-level hits covering
    >= min_q of the word's skeleton), then removes anchors that contradict the speaking rate:
    local outliers (> outlier_s off the running median), anchors that leave a gap too short
    for the words between them, and sparse stray matches at either end.  Inside the spoken
    span every script word is treated as spoken (the take follows the script), so ASR misses
    only cost timing precision, never a caption.

    vad:  [(t0, t1)] speech segments of the same audio -> interpolated words are spread over
          voiced time only, then everything is snapped to the voice (see snap_words).
    pins: [(word_index, seconds)] hard anchors (align_pins.json); never dropped.
    span: (t0, t1) when the text covers the whole recording (your start/end transcripts): words
          before the first / after the last anchor are spread over the voice up to the span edges,
          and a text that matches the voice < min_cov (a rewrite, not verbatim) is spread over the
          voiced time as a whole (pins still hold) instead of trusting a few stray anchors."""
    words = [dict(w) for w in words]
    pins = sorted((int(i), float(t)) for i, t in (pins or []) if 0 <= int(i) < len(words))
    asr = dehallucinate(sorted(asr, key=lambda x: x[1]))
    sw = [skel(w["w"]) for w in words]
    aw = [skel(a[0]) for a in asr]
    hits = [[] for _ in words]                       # script word -> asr word indices
    q = [0.0] * len(words)                           # matched fraction of the word's skeleton
    sm = difflib.SequenceMatcher(None, sw, aw, autojunk=False)
    for tag, i0, i1, j0, j1 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i1 - i0):
                if sw[i0 + k]:
                    hits[i0 + k].append(j0 + k)
                    q[i0 + k] = 1.0
        elif tag == "replace":
            S, so = _char_owner(sw[i0:i1])
            T, to = _char_owner(aw[j0:j1])
            if len(S) * len(T) > max_gap_chars ** 2:
                continue
            cnt = {}
            for a, b in nw_align(S, T):
                hits[i0 + so[a]].append(j0 + to[b])
                cnt[i0 + so[a]] = cnt.get(i0 + so[a], 0) + 1
            for k, c in cnt.items():
                q[k] = c / max(1, len(sw[k]))
    for k, (w, h) in enumerate(zip(words, hits)):
        h = sorted(set(h))
        if len(h) > 1:                               # keep the densest run of asr indices
            runs, cur = [], [h[0]]
            for x in h[1:]:
                if x - cur[-1] <= 2:
                    cur.append(x)
                else:
                    runs.append(cur)
                    cur = [x]
            runs.append(cur)
            h = max(runs, key=len)
        w["q"] = round(q[k], 2)
        w["ok"] = bool(h) and len(sw[k]) > 0 and q[k] >= min_q
        if w["ok"]:
            w["t0"], w["t1"] = asr[h[0]][1], asr[h[-1]][2]
    for i, t in pins:
        w = words[i]
        d = w["t1"] - w["t0"] if w["ok"] and 0.05 < w["t1"] - w["t0"] < 1.2 else \
            min(0.6, max(0.15, 0.07 * len(w["w"])))
        w.update(ok=True, q=1.0, t0=t, t1=t + d, pinned=True)
    _monotone(words)
    _sentence_clusters(words)
    _outliers(words, outlier_s)
    _feasible(words, min_word)
    _trim_ends(words)
    if span and sum(1 for w in words if w["ok"]) < min_cov * len(words):
        for w in words:
            if not w.get("pinned"):
                w["ok"] = False
    _fill(words, min_word, vad)
    if span:
        _fill_span(words, span, vad)
    else:
        _finish_sentence(words, asr)
    if vad:
        snap_words(words, vad)
    for w in words:
        w.pop("q", None)
    return words


def _finish_sentence(words, asr, max_words=3, per_word=0.32):
    """If the take keeps talking after the last matched word, close that sentence (<= 3 words
    the ASR misheard, e.g. 'हुँदैन' -> 'हो देना'), placed after it at ~0.32 s per word."""
    sp = [k for k, w in enumerate(words) if w["spoken"]]
    if not sp or not asr:
        return
    last = sp[-1]
    rest = []
    for k in range(last + 1, len(words)):
        if words[k]["s"] != words[last]["s"]:
            break
        rest.append(k)
    t_end = max(b for _, _, b in asr)
    t = words[last]["t1"]
    if not rest or len(rest) > max_words or t_end - t < 0.25:
        return
    step = min(per_word, (t_end - t) / len(rest))
    for k in rest:
        words[k].update(t0=t, t1=t + step, spoken=True)
        t += step


def _chars_before(words):
    c, out = 0, []
    for w in words:
        out.append(c)
        c += max(1, len(w["w"]))
    return out


def _residuals(words, idx, cpos, win=10):
    """Offset of each anchor from the local speaking-rate line (running median, seconds)."""
    t = np.array([words[i]["t0"] for i in idx])
    c = np.array([cpos[i] for i in idx], float)
    if len(idx) < 4:
        return np.zeros(len(idx))
    rate = max(1e-3, (t[-1] - t[0]) / max(1.0, c[-1] - c[0]))
    off = t - rate * c
    med = np.array([np.median(off[max(0, k - win):k + win + 1]) for k in range(len(idx))])
    return np.abs(off - med)


def _outliers(words, limit):
    cpos = _chars_before(words)
    for _ in range(3):
        idx = [k for k, w in enumerate(words) if w["ok"]]
        if len(idx) < 8:
            return
        res = _residuals(words, idx, cpos)
        bad = [idx[k] for k in range(len(idx)) if res[k] > limit and not words[idx[k]].get("pinned")]
        if not bad:
            return
        for i in bad:
            words[i]["ok"] = False


def _feasible(words, min_word):
    """Drop anchors until every gap has >= min_word seconds per unmatched word between them."""
    cpos = _chars_before(words)
    for _ in range(len(words)):
        idx = [k for k, w in enumerate(words) if w["ok"]]
        if len(idx) < 2:
            return
        res = _residuals(words, idx, cpos)
        worst = None
        for m in range(len(idx) - 1):
            k, j = idx[m], idx[m + 1]
            g = j - k - 1
            if g and words[j]["t0"] - words[k]["t1"] < min_word * g:
                # drop the anchor further off the speaking-rate line (ties: the weaker match)
                cand = (m if (res[m], -words[k]["q"]) >= (res[m + 1], -words[j]["q"]) else m + 1)
                if words[idx[cand]].get("pinned"):
                    cand = m + 1 if cand == m else m
                if words[idx[cand]].get("pinned"):
                    continue                          # two pins too close: user's call, keep both
                worst = idx[cand]
                break
        if worst is None:
            return
        words[worst]["ok"] = False


def _trim_ends(words, win=20, dens=0.25):
    """Matches at the very start/end only count when they sit in a dense matched region
    (stray hits in an ad-lib or outro noise would otherwise stretch the spoken span)."""
    m = np.array([w["ok"] for w in words], float)
    if m.sum() < 3:
        return
    d = np.convolve(m, np.ones(win) / win, mode="same")
    good = np.nonzero(d >= dens)[0]
    if not len(good):
        return
    a, b = good[0] - win // 2, good[-1] + win // 2
    for k, w in enumerate(words):
        if w["ok"] and (k < a or k > b) and not w.get("pinned"):
            w["ok"] = False


def _monotone(words):
    """Drop matches that run backwards in time (keeps the longest increasing chain).  Pins are
    fixed: anchors that contradict a pin go first, then the chain is built between pins."""
    pins = [(k, w["t0"]) for k, w in enumerate(words) if w.get("pinned")]
    if pins:
        for k, w in enumerate(words):
            if w["ok"] and not w.get("pinned"):
                if any((k < i and w["t0"] >= t) or (k > i and w["t0"] <= t) for i, t in pins):
                    w["ok"] = False
        edges = [-1] + [i for i, _ in pins] + [len(words)]
        for a, b in zip(edges[:-1], edges[1:]):
            _chain(words, [k for k in range(a + 1, b) if words[k]["ok"]])
        return
    _chain(words, [k for k, w in enumerate(words) if w["ok"]])


def _chain(words, idx):
    if not idx:
        return
    t = [words[k]["t0"] for k in idx]
    # longest non-decreasing subsequence (patience, O(n log n))
    import bisect
    tails, tails_i, prev = [], [], [-1] * len(t)
    for k, v in enumerate(t):
        p = bisect.bisect_right(tails, v)
        if p == len(tails):
            tails.append(v)
            tails_i.append(k)
        else:
            tails[p] = v
            tails_i[p] = k
        prev[k] = tails_i[p - 1] if p else -1
    keep, k = set(), tails_i[-1] if tails_i else -1
    while k >= 0:
        keep.add(idx[k])
        k = prev[k]
    for k in idx:
        if k not in keep:
            words[k]["ok"] = False


def _sentence_clusters(words, gap=3.0, per_word=0.7):
    """A sentence is said in one go: if its anchors fall into clusters far apart in time (a
    stray hit inside an ad-lib or a header read aloud), keep the biggest cluster only."""
    by = {}
    for k, w in enumerate(words):
        if w["ok"]:
            by.setdefault(w["s"], []).append(k)
    for ks in by.values():
        if len(ks) < 2:
            continue
        cl = [[ks[0]]]
        for a, b in zip(ks, ks[1:]):
            allow = gap + per_word * (b - a - 1)
            if words[b]["t0"] - words[a]["t1"] > allow:
                cl.append([b])
            else:
                cl[-1].append(b)
        if len(cl) < 2:
            continue
        best = max(cl, key=lambda c: (any(words[k].get("pinned") for k in c), len(c), sum(words[k]["q"] for k in c)))
        for c in cl:
            if c is not best:
                for k in c:
                    if not words[k].get("pinned"):
                        words[k]["ok"] = False


def _rate(words):
    """Seconds per character of this speaker (median over matched words)."""
    r = [(w["t1"] - w["t0"]) / max(1, len(w["w"])) for w in words if w["ok"] and 0.05 < w["t1"] - w["t0"] < 1.5]
    return float(np.clip(np.median(r), 0.045, 0.11)) if r else 0.07


def _fill(words, min_word, vad=None, slack=1.8):
    n = len(words)
    rate = _rate(words)
    ok = [k for k in range(n) if words[k]["ok"]]
    for w in words:
        w["spoken"] = w["ok"]
    if not ok:
        return
    first, last = ok[0], ok[-1]
    for k in range(n):
        if k < first or k > last:                   # outside the recorded span
            words[k]["spoken"] = False
            words[k]["t0"] = words[k]["t1"] = words[first if k < first else last]["t0" if k < first else "t1"]
    k = first
    while k < last:
        if words[k + 1]["ok"]:
            if words[k + 1]["t0"] < words[k]["t1"]:
                words[k]["t1"] = words[k + 1]["t0"]
            k += 1
            continue
        j = k + 1
        while not words[j]["ok"]:
            j += 1
        a, b = words[k]["t1"], words[j]["t0"]
        gap = list(range(k + 1, j))
        lens = np.array([max(1, len(words[g]["w"])) for g in gap], float)
        spoken = True                                 # anchors were made feasible: all spoken
        if not spoken:                                # not in the take: borrow from neighbours
            a = max(words[k]["t0"], a - 0.15 * len(gap))
            b = min(words[j]["t1"], b + 0.15 * len(gap))
        frac = np.concatenate([[0], np.cumsum(lens) / lens.sum()])
        nat = rate * lens + 0.06
        avail = (voiced(vad, a, b) if vad else 0) or (b - a)
        if nat.sum() * slack < avail:                # far more voice than words: an ad-lib / aside
            edges = _packed(words, k, j, gap, nat, a, b, vad)
        else:
            edges = _voiced_edges(a, b, frac, vad, min_word * len(gap)) if vad else a + (b - a) * frac
        for q, g in enumerate(gap):
            if isinstance(edges, _Pairs):
                words[g]["t0"], words[g]["t1"] = float(edges.t0s[q]), float(edges.t1s[q])
            else:
                words[g]["t0"], words[g]["t1"] = float(edges[q]), float(edges[q + 1])
            words[g]["spoken"] = bool(spoken)
        if not spoken:
            words[k]["t1"] = min(words[k]["t1"], a)
            words[j]["t0"] = max(words[j]["t0"], b)
        k = j


def _fill_span(words, span, vad):
    """Text covers the whole take: head/tail words (or everything, without anchors) are spread
    by length over the voiced time between the span edges and the nearest anchor."""
    ok = [k for k, w in enumerate(words) if w["ok"]]
    groups = [(list(range(len(words))), span[0], span[1])] if not ok else \
        [(list(range(0, ok[0])), span[0], words[ok[0]]["t0"]), (list(range(ok[-1] + 1, len(words))), words[ok[-1]]["t1"], span[1])]
    for idx, a, b in groups:
        if not idx or b - a < 0.1:
            continue
        lens = np.array([max(1, len(words[g]["w"])) for g in idx], float)
        frac = np.concatenate([[0], np.cumsum(lens) / lens.sum()])
        e = _voiced_edges(a, b, frac, vad, 0) if vad else a + (b - a) * frac
        for q, g in enumerate(idx):
            words[g].update(t0=float(e[q]), t1=float(e[q + 1]), spoken=True)


def _packed(words, k, j, gap, nat, a, b, vad):
    """Gap much longer than its words need (ad-lib / long pause): words of the left anchor's
    sentence follow it at natural pace, words of the right anchor's sentence lead into it,
    any whole sentences in between are spread over the voiced time that is left."""
    L = [q for q, g in enumerate(gap) if words[g]["s"] == words[k]["s"]]
    R = [q for q, g in enumerate(gap) if words[g]["s"] == words[j]["s"] and q not in L]
    M = [q for q in range(len(gap)) if q not in L and q not in R]
    t0s, t1s = np.zeros(len(gap)), np.zeros(len(gap))
    t = a
    for q in L:
        t0s[q], t1s[q] = t, t + nat[q]
        t = t1s[q]
    lo = t
    t = b
    for q in reversed(R):
        t0s[q], t1s[q] = t - nat[q], t
        t = t0s[q]
    hi = max(lo, t)
    if M:
        if vad:
            on = _next_onset(vad, lo + 0.05)
            lo = on if on is not None and on < hi else lo
        lens = nat[M]
        frac = np.concatenate([[0], np.cumsum(lens) / lens.sum()])
        span = min(hi - lo, lens.sum() * 1.8) if hi > lo else 0
        e = _voiced_edges(lo, lo + span, frac, vad, 0) if vad and span > 0 else lo + span * frac
        for m, q in enumerate(M):
            t0s[q], t1s[q] = e[m], e[m + 1]
    return _Pairs(t0s, t1s)


class _Pairs:
    """Explicit (t0, t1) per gap word (packed words leave pauses between them)."""

    def __init__(self, t0s, t1s):
        self.t0s, self.t1s = t0s, t1s


def coverage(words):
    """Fraction of script words matched + the spoken span (t0, t1)."""
    ok = [w for w in words if w["ok"]]
    sp = [w for w in words if w.get("spoken")]
    if not sp:
        return 0.0, (0.0, 0.0)
    return len(ok) / max(1, len(words)), (sp[0]["t0"], sp[-1]["t1"])


# ================================================================ voice activity (energy VAD)
def vad(x, sr, hop=0.01, win=0.03, min_speech=0.12, min_gap=0.25, pad=0.05):
    """Speech segments [(t0, t1)] from a mono float waveform: 100 Hz-4 kHz band energy in
    30 ms frames, adaptive floor (10th pct) / speech level (95th pct), hysteresis thresholds,
    short blips dropped, short pauses merged.  Robust for a close mic in a quiet room."""
    from scipy import signal
    x = np.asarray(x, np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if len(x) < sr * 0.2:
        return []
    y = signal.sosfilt(signal.butter(4, [100, 4000], "band", fs=sr, output="sos"), x)
    h, wn = int(hop * sr), int(win * sr)
    n = max(1, (len(y) - wn) // h + 1)
    c = np.concatenate([[0.0], np.cumsum(y.astype(np.float64) ** 2)])
    e = 10 * np.log10((c[np.arange(n) * h + wn] - c[np.arange(n) * h]) / wn + 1e-11)
    e = signal.medfilt(e, 5)
    floor, peak = np.percentile(e, 10), np.percentile(e, 95)
    span = max(peak - floor, 1e-3)
    on = floor + max(9.0, 0.38 * span)
    off = floor + max(6.0, 0.26 * span)
    if peak - floor < 12:                       # no clear speech/noise separation: all voiced
        return [(0.0, len(x) / sr)]
    segs, st = [], None
    for i, v in enumerate(e):
        if st is None and v > on:
            st = i
            while st > 0 and e[st - 1] > off:      # back-track to where it crossed the low line
                st -= 1
        elif st is not None and v < off:
            segs.append([st, i])
            st = None
    if st is not None:
        segs.append([st, n])
    out = []
    for a, b in segs:
        t0, t1 = a * hop + win / 2 - pad, b * hop + win / 2 + pad
        if out and t0 - out[-1][1] < min_gap:
            out[-1][1] = t1
        else:
            out.append([t0, t1])
    dur = len(x) / sr
    return [(round(max(0.0, a), 3), round(min(dur, b), 3)) for a, b in out if b - a >= min_speech + 2 * pad]


def voiced(segs, a, b):
    """Seconds of speech inside [a, b]."""
    return sum(max(0.0, min(b, s1) - max(a, s0)) for s0, s1 in segs) if b > a else 0.0


def _seg_at(segs, t):
    for k, (s0, s1) in enumerate(segs):
        if s0 <= t <= s1:
            return k
    return None


def _next_onset(segs, t):
    for s0, s1 in segs:
        if s0 >= t:
            return s0
    return None


def _voiced_edges(a, b, frac, segs, need):
    """Map cumulative fractions onto the voiced time inside [a, b] (falls back to wall time
    when the VAD found less speech there than the words need)."""
    parts = [(max(a, s0), min(b, s1)) for s0, s1 in segs if s1 > a and s0 < b]
    parts = [(p, q) for p, q in parts if q > p]
    V = sum(q - p for p, q in parts)
    if V < max(need, 0.25 * (b - a)) or not parts:
        return a + (b - a) * frac
    cum = np.concatenate([[0], np.cumsum([q - p for p, q in parts])])
    out = []
    for f in frac:
        v = f * V
        k = min(len(parts) - 1, int(np.searchsorted(cum, v, side="right") - 1))
        out.append(parts[k][0] + (v - cum[k]))
    out[0], out[-1] = max(a, min(out[0], parts[0][0])) if frac[0] == 0 else out[0], out[-1]
    return np.array(out)


def snap_words(words, segs, onset_pull=0.35, onset_push=0.6, tail=0.12):
    """Lock word timing to the voice:
    - a sentence's first word starts at the voice onset (whisper often starts late, and
      interpolated starts can sit in the pause before the sentence);
    - no word starts in silence when speech begins within `onset_push`;
    - no word ends more than `tail` after the voice stops."""
    if not segs:
        return words
    sp = [k for k, w in enumerate(words) if w.get("spoken")]
    for n, k in enumerate(sp):
        w = words[k]
        prev = words[sp[n - 1]] if n else None
        first = prev is None or prev["s"] != w["s"]
        if w.get("pinned"):
            continue
        i = _seg_at(segs, w["t0"])
        lo = prev["t1"] if prev else 0.0
        if i is None:                                       # starts in silence
            on = _next_onset(segs, w["t0"])
            if on is not None and on - w["t0"] <= onset_push and on < w["t1"] + onset_push:
                d = w["t1"] - w["t0"]
                w["t0"] = on
                w["t1"] = max(w["t1"], on + min(d, 0.25))
        elif first:
            s0 = segs[i][0]
            if 0 < w["t0"] - s0 <= onset_pull and s0 >= lo - 1e-3:
                w["t0"] = s0
        j = _seg_at(segs, w["t1"])
        if j is None:                                       # ends in silence: pull back to the voice
            ends = [s1 for s0, s1 in segs if s0 < w["t1"] and s1 > w["t0"]]
            if ends:
                w["t1"] = max(w["t0"] + 0.08, min(w["t1"], ends[-1] + tail))
    # keep order
    for n in range(1, len(sp)):
        a, b = words[sp[n - 1]], words[sp[n]]
        if b["t0"] < a["t0"]:
            b["t0"] = a["t0"]
        if a["t1"] > b["t0"] and not a.get("pinned"):
            a["t1"] = max(a["t0"] + 0.04, b["t0"])
        b["t1"] = max(b["t1"], b["t0"] + 0.04)
    return words


# ================================================================ pins (align_pins.json)
def _norm(w):
    return re.sub(r"[^\wऀ-ॿ]", "", w.lower())


def find_phrase(words, phrase, start=0, occurrence=1):
    toks = [_norm(x) for x in phrase.split() if _norm(x)]
    seen = 0
    for i in range(start, len(words) - len(toks) + 1):
        if toks and all((_norm(words[i + k]["w"]) == t) if k < len(toks) - 1 else _norm(words[i + k]["w"]).startswith(t)
                        for k, t in enumerate(toks)):
            seen += 1
            if seen >= occurrence:
                return i
    return None


def load_pins(path):
    """align_pins.json -> {role: [(kind, key, seconds, occurrence)]}.  Accepted forms:
      {"middle": {"अब आउँछ भिडियोको": 123.4, "#120": 98.2}, "start": [{"phrase": "...", "t": 3.1}]}
      [{"role": "end", "word_index": 12, "t": 20.5}, {"role": "start", "phrase": "...", "t": 4, "n": 2}]
    Seconds are times in that source file (the audit prints them as `src 12.3s`)."""
    import os
    if not path or not os.path.exists(path):
        return {}
    d = json.load(open(path, encoding="utf-8-sig"))
    out = {}

    def add(role, item):
        if "word_index" in item or "index" in item:
            out.setdefault(role, []).append(("index", int(item.get("word_index", item.get("index"))),
                                             float(item["t"]), 1))
        elif "phrase" in item:
            out.setdefault(role, []).append(("phrase", item["phrase"], float(item["t"]), int(item.get("n", 1))))

    if isinstance(d, list):
        for it in d:
            add(it.get("role", "middle"), it)
    else:
        for role, v in d.items():
            if role.startswith("_"):
                continue
            if isinstance(v, dict):
                for key, t in v.items():
                    add(role, {"word_index": key[1:], "t": t} if key.startswith("#") else {"phrase": key, "t": t})
            else:
                for it in v:
                    add(role, it)
    return out


def resolve_pins(words, pins):
    """-> ([(word_index, t)], [problems])"""
    out, bad = [], []
    for kind, key, t, occ in pins or []:
        i = key if kind == "index" else find_phrase(words, key, 0, occ)
        if i is None or not 0 <= i < len(words):
            bad.append("pin not found: %r" % (key,))
            continue
        out.append((i, t))
    out.sort()
    for (i, a), (j, b) in zip(out, out[1:]):
        if b <= a:
            bad.append("pins out of order: word %d @%.2fs then word %d @%.2fs" % (i, a, j, b))
    return out, bad


# ================================================================ captions (with their words)
def captions(words, wmin=2, wmax=5, segs=None, max_chars=None, hold=0.3):
    """Same chunking as kit.voice.chunk_captions (1-3 / 2-5 words, break on punctuation and
    sentence ends), but every caption keeps its words, and with `segs` a caption never hangs
    on screen in silence: it ends at most `hold` s after the voice stops."""
    max_chars = max_chars or (16 if wmax <= 3 else 34)
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        L = sum(len(x["w"]) for x in cur)
        nxt_sent = i + 1 < len(words) and words[i + 1]["s"] != w["s"]
        punct = bool(re.search(r"[,!?।—]$", w["w"]))
        if punct or nxt_sent or len(cur) >= wmax or L > max_chars or (len(cur) >= 2 and L > max_chars * 0.7):
            if len(cur) >= wmin or punct or nxt_sent:
                chunks.append(cur)
                cur = []
    if cur:
        chunks.append(cur)
    out = []
    for k, c in enumerate(chunks):
        t1 = chunks[k + 1][0]["t0"] if k + 1 < len(chunks) else c[-1]["t1"] + 0.5
        if c[-1]["t1"] + 0.6 < t1:
            t1 = c[-1]["t1"] + 0.6
        t0 = c[0]["t0"]
        if segs:
            ends = [s1 for s0, s1 in segs if s0 < c[-1]["t1"] + 0.05 and s1 > t0]
            if ends:
                t1 = min(t1, max(ends[-1], c[-1]["t1"]) + hold)
            t1 = max(t1, min(t0 + 0.5, chunks[k + 1][0]["t0"] if k + 1 < len(chunks) else t0 + 0.5))
        out.append(dict(text=" ".join(x["w"] for x in c).replace("—", " ").strip().rstrip(",—").strip(),
                        t0=t0, t1=t1, words=c))
    return out


# ================================================================ voice-vs-caption audit
_AKSHARA = re.compile("[क-हक़-य़ॐ]़?(?:्[क-ह]़?)*|[अ-औ]"
                      "|[a-zA-Z]+|[0-9०-९]+|[぀-ヿ一-鿿]")


def syllables(text):
    """Rough syllable count (Devanagari aksharas, Latin words ~ 2, kana/kanji 1 each)."""
    n = 0
    for m in _AKSHARA.findall(text):
        n += max(1, len(m) // 3) if m.isascii() and m.isalpha() else 1
    return max(1, n)


def _sim(a, b):
    sa, sb = "".join(skel(x) for x in a.split()), "".join(skel(x) for x in b.split())
    if not sa or not sb:
        return 1.0 if sa == sb else 0.0
    return difflib.SequenceMatcher(None, sa, sb, autojunk=False).ratio()


def audit(words, caps, asr, segs, fast=2.1, slow=0.42, fast_abs=5.5, slow_abs=0.8, mismatch=0.45,
          gap=1.2, silent=0.25):
    """Compare the voice (VAD + whisper words) with the final captions.  All times are seconds
    in the source audio.  -> [dict(kind, t0, t1, caption, heard, detail)] with kind in
      pace_fast / pace_slow   caption speed (words/s) abnormal for this speaker = drift
      mismatch                whisper heard something else (ad-lib, changed wording, misalignment)
      voice_no_caption        > `gap` s of detected voice with no caption on screen
      caption_in_silence      caption shown while < `silent` of its time is voiced"""
    asr = dehallucinate(sorted(asr, key=lambda x: x[1]))
    issues = []
    rates = []
    for c in caps:
        ws = c.get("words") or []
        d = (ws[-1]["t1"] - ws[0]["t0"]) if ws else 0
        if len(ws) >= 2 and d > 0.25:
            rates.append(syllables(c["text"]) / d)
    med = float(np.median(rates)) if rates else 5.0
    for c in caps:
        ws = c.get("words") or []
        if not ws:
            continue
        d = ws[-1]["t1"] - ws[0]["t0"]
        heard = " ".join(a[0] for a in asr if c["t0"] - 0.15 <= (a[1] + a[2]) / 2 <= c["t1"] + 0.15)
        interp = sum(1 for w in ws if not w.get("ok")) / len(ws)
        base = dict(t0=c["t0"], t1=c["t1"], caption=c["text"], heard=heard)
        if len(ws) >= 2 and d > 0.05:
            r, wps = syllables(c["text"]) / max(d, 0.05), len(ws) / max(d, 0.05)
            if r > fast * med and wps > fast_abs:
                issues.append(dict(base, kind="pace_fast",
                                   detail="%.1f words/s (%.0f %% interpolated; speaker median %.1f syl/s)"
                                   % (wps, interp * 100, med)))
            elif r < slow * med and wps < slow_abs and d > 1.5:
                issues.append(dict(base, kind="pace_slow",
                                   detail="%.1f words/s over %.1fs (%.0f %% interpolated)" % (wps, d, interp * 100)))
        if segs and c["t1"] - c["t0"] >= 0.5:
            v = voiced(segs, c["t0"], c["t1"]) / (c["t1"] - c["t0"])
            if v < silent:
                issues.append(dict(base, kind="caption_in_silence", detail="only %.0f %% of it is voiced" % (v * 100)))
        hs = "".join(skel(x) for x in heard.split())
        cs = "".join(skel(x) for x in c["text"].split())
        if len(hs) >= 5 and len(cs) >= 5:
            sim = _sim(c["text"], heard)
            if sim < mismatch:
                issues.append(dict(base, kind="mismatch", sim=round(sim, 2),
                                   detail="text similarity %.0f %%" % (sim * 100)))
    # merge neighbouring mismatches into stretches
    merged = []
    for it in issues:
        if merged and it["kind"] == "mismatch" and merged[-1]["kind"] == "mismatch" and it["t0"] - merged[-1]["t1"] < 0.8:
            m = merged[-1]
            m["t1"], m["caption"] = it["t1"], m["caption"] + " / " + it["caption"]
            m["heard"] = (m["heard"] + " " + " ".join(x for x in it["heard"].split() if x not in m["heard"].split()[-6:])).strip()
            m["sim"] = min(m["sim"], it["sim"])
            m["detail"] = "text similarity %.0f %% (lowest)" % (m["sim"] * 100)
        else:
            merged.append(it)
    issues = [m for m in merged if m["kind"] != "mismatch" or m["sim"] < mismatch - 0.1 or " / " in m["caption"]]
    # voice with no caption
    if segs:
        runs = []
        for s0, s1 in segs:
            if runs and s0 - runs[-1][1] < 0.3:
                runs[-1][1] = s1
            else:
                runs.append([s0, s1])
        for s0, s1 in runs:
            if s1 - s0 < gap:
                continue
            cov = sum(max(0.0, min(s1, c["t1"]) - max(s0, c["t0"])) for c in caps) / (s1 - s0)
            if cov < 0.25:
                heard = " ".join(a[0] for a in asr if s0 - 0.1 <= (a[1] + a[2]) / 2 <= s1 + 0.1) or \
                    "(whisper produced no usable words here - listen to the clip)"
                issues.append(dict(kind="voice_no_caption", t0=s0, t1=s1, caption="", heard=heard,
                                   detail="%.1fs of voice, %.0f %% captioned" % (s1 - s0, cov * 100)))
    return sorted(issues, key=lambda x: x["t0"])


def quiet_point(x, sr, t, before=0.3, after=0.1, win=0.02, hop=0.005):
    """Time (s) of the quietest 20 ms inside [t-before, t+after] of mono x: cut points for
    voice clips land between syllables, never inside one."""
    a, b = max(0, int((t - before) * sr)), min(len(x), int((t + after) * sr))
    w, h = int(win * sr), int(hop * sr)
    if b - a <= w:
        return t
    seg = np.asarray(x[a:b], np.float64)
    c = np.concatenate([[0.0], np.cumsum(seg * seg)])
    st = np.arange(0, len(seg) - w, h)
    e = c[st + w] - c[st]
    # prefer points near t when energies are close (+2 % per 100 ms)
    e = e * (1 + 0.2 * np.abs((a + st + w / 2) / sr - t))
    return (a + st[int(np.argmin(e))] + w / 2) / sr
