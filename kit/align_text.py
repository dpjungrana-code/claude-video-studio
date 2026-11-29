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


def dehallucinate(ws):
    """Drop whisper loop output: a word repeated >= 2 times in its previous 8 words."""
    out = []
    for i, w in enumerate(ws):
        win = [x[0] for x in ws[max(0, i - 8):i]]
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


def align(words, asr, min_word=0.06, max_gap_chars=6000):
    """words: script_words()[0]; asr: [(w, t0, t1)] -> words with t0/t1/ok/spoken (copy)."""
    words = [dict(w) for w in words]
    asr = dehallucinate(sorted(asr, key=lambda x: x[1]))
    sw = [skel(w["w"]) for w in words]
    aw = [skel(a[0]) for a in asr]
    hits = [[] for _ in words]                       # script word -> asr word indices
    sm = difflib.SequenceMatcher(None, sw, aw, autojunk=False)
    for tag, i0, i1, j0, j1 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i1 - i0):
                if sw[i0 + k]:
                    hits[i0 + k].append(j0 + k)
        elif tag == "replace":
            S, so = _char_owner(sw[i0:i1])
            T, to = _char_owner(aw[j0:j1])
            if len(S) * len(T) > max_gap_chars ** 2:
                continue
            for a, b in nw_align(S, T):
                hits[i0 + so[a]].append(j0 + to[b])
    for w, h in zip(words, hits):
        h = sorted(set(h))
        # reject isolated far-off char hits: keep the densest run of asr indices
        if len(h) > 1:
            runs, cur = [], [h[0]]
            for x in h[1:]:
                if x - cur[-1] <= 2:
                    cur.append(x)
                else:
                    runs.append(cur)
                    cur = [x]
            runs.append(cur)
            h = max(runs, key=len)
        ok = bool(h) and len(skel(w["w"])) > 0
        w["ok"] = ok
        if ok:
            w["t0"], w["t1"] = asr[h[0]][1], asr[h[-1]][2]
    _monotone(words)
    _fill(words, min_word)
    return words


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
        spoken = (b - a) >= min_word * len(gap)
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
