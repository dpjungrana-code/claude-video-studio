"""Exact-script <-> ASR word alignment (Nepali + Latin + kana, works with any ASR word list).

The typed text is the only text that is ever shown; the ASR (faster-whisper on Colab,
whisper.cpp on the Mac) is used only as a *timing* source.

  1. every word -> consonant skeleton (Devanagari aspiration/vowel signs folded; Latin and
     kana transliterated to the same classes; digits kept), so "Mock Test" == "मक टेस्ट" and
     しかし == "शिकाशी";
  2. word-level difflib anchors (exact skeleton matches);
  3. inside every non-matching gap, character-level Needleman-Wunsch on the joined skeletons
     (small, so a 7-minute voiceover aligns in ~1 s);
  4. script words with no match are spread over the free time between matched neighbours
     (by length); a run squeezed into < 60 ms/word is marked spoken=False (not in the take).

    words = align(script_words(text), asr_words)      # -> [{w, t0, t1, s, sec, ok, spoken}]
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


def skel(w):
    w = SPOKEN.get(w.strip("।,!?:;()“”\"'"), w)
    out = []
    lat = re.sub(r"[^a-z]", " ", w.lower())
    if lat.strip():
        s = lat
        for a, b in _LAT:
            s = s.replace(a, b)
        # word-initial vowel -> अ
        s = re.sub(r"(^|\s)[aeiou]", r"\1अ", s)
        out.append(re.sub(r"[a-z\s]", "", s))
    out.append("".join(_CLS.get(c, _KANA.get(c, "")) for c in w))
    return "".join(out)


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


def align(words, asr, min_word=0.06, max_gap_chars=6000, min_q=0.5, outlier_s=2.5):
    """words: script_words()[0]; asr: [(w, t0, t1)] -> words with t0/t1/ok/spoken (copy).

    Matching keeps only solid anchors (exact skeleton words, or char-level hits covering
    >= min_q of the word's skeleton), then removes anchors that contradict the speaking rate:
    local outliers (> outlier_s off the running median), anchors that leave a gap too short
    for the words between them, and sparse stray matches at either end.  Inside the spoken
    span every script word is treated as spoken (the take follows the script), so ASR misses
    only cost timing precision, never a caption."""
    words = [dict(w) for w in words]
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
    _monotone(words)
    _outliers(words, outlier_s)
    _feasible(words, min_word)
    _trim_ends(words)
    _fill(words, min_word)
    _finish_sentence(words, asr)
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
        bad = [idx[k] for k in range(len(idx)) if res[k] > limit]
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
        if w["ok"] and (k < a or k > b):
            w["ok"] = False


def _monotone(words):
    """Drop matches that run backwards in time (keeps the longest increasing chain)."""
    idx = [k for k, w in enumerate(words) if w["ok"]]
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


def _fill(words, min_word):
    n = len(words)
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
        edges = a + (b - a) * np.concatenate([[0], np.cumsum(lens) / lens.sum()])
        for q, g in enumerate(gap):
            words[g]["t0"], words[g]["t1"] = float(edges[q]), float(edges[q + 1])
            words[g]["spoken"] = bool(spoken)
        if not spoken:
            words[k]["t1"] = min(words[k]["t1"], a)
            words[j]["t0"] = max(words[j]["t0"], b)
        k = j


def coverage(words):
    """Fraction of script words matched + the spoken span (t0, t1)."""
    ok = [w for w in words if w["ok"]]
    sp = [w for w in words if w.get("spoken")]
    if not sp:
        return 0.0, (0.0, 0.0)
    return len(ok) / max(1, len(words)), (sp[0]["t0"], sp[-1]["t1"])
