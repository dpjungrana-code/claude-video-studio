"""v2 language support: English (and mixed English + Japanese) projects next to the Nepali default.

project.json "language": "ne" (default, unchanged behaviour) | "en"

  apply(lang)            switch the HTML plates (motion cards, maps, SVG scenes) to a Latin-first font
                         stack (Montserrat / Inter, Noto Sans JP for kana / kanji); "ne" leaves kit.plates as is
  ttf(role, weight)      a TrueType file for Pillow (karaoke captions): role "latin" | "jp" | "mono"
  faces_css()            @font-face rules (file://) for the downloaded TTFs
  norm_asr(words)        English ASR clean-up before alignment: "15" -> "fifteen", "72" -> "seventy-two"
  resplit(words)         script words: "." / ":" / ";" end an English sentence (the v1 parser only
                         knows । ! ?), so captions and beats break where an English reader expects
  has_jp(s)              True when s contains kana / kanji

Fonts are free (SIL OFL) Google Fonts, fetched ONCE as plain TTF (the CSS API serves TrueType to a
non-browser user agent) into ~/.cache/claude_video/fonts/en (override: STUDIO_FONT_DIR); offline the
system fonts are used (macOS: Avenir Next / Hiragino Sans; Colab: DejaVu / Noto Sans CJK from
apt fonts-noto-cjk).  Nothing here needs a key.
"""
import json
import os
import re

from . import plates as PL

LANG = {"v": "ne"}
FONT_DIR = os.path.join(PL.FONT_DIR, "en")
GF_URL = ("https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700;800;900&family=Inter:wght@500;600;700;800"
          "&family=Noto+Sans+JP:wght@700;900&family=JetBrains+Mono:wght@500;700&display=block")
FAMILIES = {"latin": ("Montserrat", "Inter"), "jp": ("Noto Sans JP",), "mono": ("JetBrains Mono",)}
FONT_STACK_EN = ("'Montserrat','Inter','Noto Sans JP','Hiragino Sans','Hiragino Kaku Gothic ProN','Noto Sans CJK JP',"
                 "'Helvetica Neue',Arial,sans-serif")
SYSTEM = {
    "latin": [("/System/Library/Fonts/Avenir Next.ttc", 8), ("/System/Library/Fonts/HelveticaNeue.ttc", 1),
              ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 0),
              ("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 0)],
    "jp": [("/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc", 0), ("/System/Library/Fonts/Hiragino Sans GB.ttc", 0),
           ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 0),
           ("/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc", 0), ("/Library/Fonts/Arial Unicode.ttf", 0)],
    "mono": [("/System/Library/Fonts/Menlo.ttc", 1), ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 0)],
}
_JP = re.compile(r"[぀-ヿ㐀-䶿一-鿿ｦ-ﾟ　-〿]")
_MAN = {}


def has_jp(s):
    return bool(_JP.search(str(s or "")))


def is_en():
    return LANG["v"] == "en"


# ====================================================================== fonts
def _manifest():
    """{family|weight: ttf path} -- downloads the TTFs once (silently empty when offline)."""
    if "m" in _MAN:
        return _MAN["m"]
    mp = os.path.join(FONT_DIR, "fonts_en_v1.json")
    man = {}
    if os.path.exists(mp):
        try:
            man = {k: v for k, v in json.load(open(mp)).items() if os.path.exists(v)}
        except ValueError:
            man = {}
    if not man and not os.environ.get("STUDIO_OFFLINE"):
        import urllib.request
        try:
            os.makedirs(FONT_DIR, exist_ok=True)
            css = urllib.request.urlopen(urllib.request.Request(GF_URL, headers={"User-Agent": "Mozilla/5.0"}),
                                         timeout=20).read().decode()
            for blk in re.findall(r"@font-face\s*{[^}]*}", css):
                fam = re.search(r"font-family:\s*'([^']+)'", blk)
                wt = re.search(r"font-weight:\s*(\d+)", blk)
                url = re.search(r"url\((https://[^)]+\.ttf)\)", blk)
                if not (fam and wt and url):
                    continue
                fn = os.path.join(FONT_DIR, "%s-%s.ttf" % (fam.group(1).replace(" ", ""), wt.group(1)))
                if not os.path.exists(fn):
                    data = urllib.request.urlopen(urllib.request.Request(url.group(1), headers={"User-Agent": "Mozilla/5.0"}),
                                                  timeout=60).read()
                    open(fn + ".part", "wb").write(data)
                    os.replace(fn + ".part", fn)
                man["%s|%s" % (fam.group(1), wt.group(1))] = fn
            if man:
                json.dump(man, open(mp, "w"), indent=1)
        except Exception as e:                                         # noqa: BLE001
            print("  (English fonts not downloaded: %s) -> system fonts" % str(e)[:90])
    _MAN["m"] = man
    return man


def ttf(role="latin", weight=800):
    """(path, index) of a TrueType font for Pillow: the downloaded OFL font nearest to `weight`,
    else a system font.  role: latin | jp | mono."""
    man = _manifest()
    for fam in FAMILIES[role]:
        ws = sorted((int(k.split("|")[1]), v) for k, v in man.items() if k.split("|")[0] == fam)
        if ws:
            return min(ws, key=lambda x: abs(x[0] - weight))[1], 0
    for p, idx in SYSTEM[role]:
        if os.path.exists(p):
            return p, idx
    if role != "latin":
        return ttf("latin", weight)
    from .caption import font_path
    return font_path()


def faces_css():
    """@font-face rules for the downloaded TTFs ('' offline: the stack falls back to system fonts)."""
    out = []
    for k, v in sorted(_manifest().items()):
        fam, wt = k.split("|")
        out.append("@font-face{font-family:'%s';font-weight:%s;font-style:normal;font-display:block;src:url('file://%s')"
                   " format('truetype');}" % (fam, wt, v))
    return "\n".join(out)


def apply(lang):
    """Set the project language for this process (the engine calls it on load and in every worker)."""
    lang = (lang or "ne").lower()
    LANG["v"] = lang
    if lang == "en":
        PL.FONT_STACK = FONT_STACK_EN
        PL.EXTRA_CSS = faces_css()
    return lang


# ====================================================================== ASR / script text (English)
_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
        "seventeen eighteen nineteen".split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def num_words(n):
    """0..9999 -> 'seventy-two', 'one hundred five', 'two thousand twenty-six'."""
    n = int(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return _ONES[n // 100] + " hundred" + (" " + num_words(n % 100) if n % 100 else "")
    return num_words(n // 1000) + " thousand" + (" " + num_words(n % 1000) if n % 1000 else "")


_NUM_TOK = re.compile(r"^([\"'(]*)(\d{1,4})([.,!?;:%)\"']*)$")


def norm_asr(words):
    """[(w, t0, t1)] English ASR -> digits spelled out (whisper writes '15', scripts say 'fifteen'),
    multi-word numbers spread over the token's time.  Other tokens are left alone ('N5', '2B')."""
    out = []
    for w, a, b in words:
        m = _NUM_TOK.match(w)
        if not m:
            out.append((w, a, b))
            continue
        parts = num_words(m.group(2)).split()
        if m.group(3).startswith("%"):
            parts.append("percent")
        step = (b - a) / len(parts)
        for k, pw in enumerate(parts):
            out.append((pw + (m.group(3).lstrip("%") if k == len(parts) - 1 else ""), round(a + k * step, 3),
                        round(a + (k + 1) * step, 3)))
    return out


_EN_END = re.compile(r"[.!?:;]+[\"”')\]]*$")
_ABBR = {"mr.", "mrs.", "dr.", "vs.", "e.g.", "i.e.", "etc.", "no.", "st."}


def resplit(words):
    """Re-number script sentences so '.', ':' and ';' (and the v1 ! ? line ends) close a sentence."""
    s, prev_s, out = 0, None, []
    for k, w in enumerate(words):
        if prev_s is not None and w["s"] != prev_s and out and not _EN_END.search(out[-1]["w"]):
            s += 1                                                 # v1 boundary (line break) kept
        prev_s = w["s"]
        out.append(dict(w, s=s))
        tok = w["w"].lower()
        if _EN_END.search(w["w"]) and tok not in _ABBR:
            s += 1
    return out
