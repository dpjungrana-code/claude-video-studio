"""v2 Universal Documentary Video Factory -- the project-driven pipeline behind run_project.py.

  [cold open 10-14 s] -> [starting video in the virtual studio] -> [documentary on the voiceover:
  3D maps, 2.5D photos, motion graphics, real photos] -> [ending video]        (24 fps, SDR BT.709)

Forked from projects/jlpt_exam/build_doc.py (v1, kept untouched as the working archive) and
generalised: every choice lives in projects/<slug>/project.json (validated by
kit/validate_project.py).  Proven v1 foundations are kept as they were: native 4K, NVENC with
libx264 fallback, explicit SDR BT.709 tags + HDR tone-map guard, VAD-locked Devanagari caption sync
(kit/align_text.py) with the sync audit + inline players, user transcripts never overwritten,
RVM resnet50 mattes cached in Drive, `--sample` (PREVIEW_TEST) check renders, resumable segments.

New in v2: genre profiles (kit/audio_genres.py), 3D map plates (kit/maps_3d.py), HTML motion
graphics plates (kit/motion_gfx.py), 2.5D depth scenes (kit/depth_25d.py), the virtual studio
(kit/virtual_studio.py), `aroll_mode: none` (faceless), scene transitions per genre, -1 dBTP
true-peak master, compact credits.txt.

Stages: transcribe align check_sync fetch plates plan preview render matte credits
"""
import glob
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from kit.raster import FFMPEG, FFPROBE                       # noqa: E402
from kit import doc_kit as D                                 # noqa: E402
from kit import align_text as AL                             # noqa: E402
from kit import audio_genres as AG                           # noqa: E402
from kit import plates as PL                                 # noqa: E402
from kit import lang as LG                                   # noqa: E402
from kit import svg_scenes as SV                             # noqa: E402

FPS = D.FPS
SR = D.SR
W, H = D.OW, D.OH
ALL_ROLES = ("start", "middle", "end")
MEDIA_EXT = {".mov", ".mp4", ".m4v", ".mkv", ".webm", ".m4a", ".wav", ".mp3", ".aac", ".flac", ".ogg"}
MAP_TYPES = ("map_3d_flyover",)
GFX_TYPES = ("evidence_board", "document_highlight", "dossier_card", "timeline_3d", "stat_kinetic", "split_compare",
             "quote_cinema", "chapter_title", "checklist_pro")
SVG_TYPES = SV.TYPES                                          # 2.5D animated SVG scenes (kit/svg_scenes.py)
V2_TYPES = MAP_TYPES + ("scene_25d",) + GFX_TYPES + SVG_TYPES
V1_TYPES = tuple(D.RENDERERS)
ALL_TYPES = V2_TYPES + V1_TYPES
MAXLEN = dict(photo=5.0, clip=5.5, title=5.0, statement=5.5, numbered=5.5, news_highlight=7.5, keyword_spotlight=16.0,
              omr_animation=13.0, exam_checklist=8.0, calendar_countdown=8.0, map_3d_flyover=7.5, scene_25d=6.5,
              evidence_board=8.0, document_highlight=7.5, dossier_card=7.5, timeline_3d=10.0, stat_kinetic=7.0,
              split_compare=7.5, quote_cinema=8.0, chapter_title=4.5, checklist_pro=8.5)
MAXLEN.update({t: SV.MAXLEN.get(t, 8.0) for t in SVG_TYPES})
ENGINE_VER = "v2.0"

# ====================================================================== configuration
DEFAULTS = {
    "title": "", "genre": "case_doc", "aroll_mode": "studio", "language": "ne",
    "sources": {"start": ["starting.*", "start.*", "start_*.*"],
                "middle": ["voiceover.*", "middle.*", "*.m4a", "*.M4A", "*.mp3", "*.wav", "*.aac", "*.flac"],
                "end": ["ending.*", "end.*", "end_*.*"]},
    "auto_trim": True, "trim": {}, "xfade": None, "cut_lead": 0.12,
    "asr_model": "large-v3-turbo", "asr_prompt": {},
    "audio": {"lufs": -14, "true_peak": -1.0, "sfx_db": -20, "music_lufs": -35.5, "music_gap_lufs": -31,
              "transition_swell_db": 3, "hype_voice_lufs": -27, "hype_burst_lufs": -18, "cold_sfx_db": 2,
              "callout_sfx_db": -4, "music_seed": 4},
    "captions": {"words": [2, 5], "size": 70},
    "spoken": {}, "sync": {"max_clips": 40, "thresholds": {}},
    "sample": {"start": 8, "end": 7, "window": 6.0, "windows": 3},
    "cold_open": {"enabled": True, "hooks": [], "shots": "auto", "min": 10, "max": 14, "lead": 0.35, "hook_gap": 0.3,
                  "max_pause": 0.22, "burst": 3.4, "burst_min": 3.0, "xfade": 0.12, "seed": 7,
                  "badge": ["HIGHLIGHTS", "यो भिडियोमा..."], "end_card": None},
    "studio": {"preset": None, "photo": None, "bokeh": 1.0},
    "aroll": {"matte_model": "resnet50", "matte_width": 1920, "matte_ratio": 0.25, "chunk_s": 8, "fallback": "soft",
              "topic": "", "callouts": {"start": [], "end": []}},
    "media": {}, "media_drop": [], "captures": {}, "fill_pool": {}, "beats": [],
    "depth": {"model": "small"}, "deva_digits": False,
    # v2.1 (all optional; defaults keep the Nepali / stock-photo behaviour unchanged)
    "media_mode": "stock",          # "digital_only": no Wikimedia / Pexels fetch, no stock credits
    "caption_style": "classic",     # "karaoke": word-by-word highlight (kit/karaoke.py)
    "overlays": [],                 # [{"type": "subscribe_popup", "cue": "...", "dur": 3.2}]
    "brand": {},                    # logo / channel screenshot / handle / url for subscribe_outro + pop-up
    "theme": {},                    # colour overrides of the genre theme (bg0, accent, alert, gold, ...)
    "look": {"grade": 1.0, "finish": 1.0, "grain": 0.022},
}
CFG = {}
PROJ = None                      # projects/<slug> folder (project.json, script.txt)


def _merge(a, b):
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_project(path):
    """project.json (or its folder) -> merged config; sets the module globals."""
    global CFG, PROJ
    if os.path.isdir(path):
        path = os.path.join(path, "project.json")
    raw = json.load(open(path, encoding="utf-8-sig"))
    cfg = _merge(DEFAULTS, raw)
    cfg["slug"] = raw.get("slug") or os.path.basename(os.path.dirname(os.path.abspath(path)))
    prof = AG.profile(cfg.get("genre"))
    cfg["genre"] = prof["name"]
    if not cfg["studio"].get("preset"):
        cfg["studio"]["preset"] = prof["studio"]
    if cfg.get("xfade") is None:
        cfg["xfade"] = prof["part_xfade_s"]
    cfg["output"] = cfg.get("output") or "%s_final.mp4" % cfg["slug"]
    CFG.clear()
    CFG.update(cfg)
    _lang_setup()
    PROJ = os.path.dirname(os.path.abspath(path))
    os.environ["STUDIO_PROJECT"] = os.path.abspath(path)
    return CFG


def _lang_setup():
    """Language fonts for the HTML plates + karaoke caption style (main process and every worker)."""
    LG.apply(CFG.get("language", "ne"))
    if karaoke():
        from kit import karaoke as KA
        KA.configure(CFG.get("captions"))


def karaoke():
    return CFG.get("caption_style") == "karaoke"


def digital_only():
    return CFG.get("media_mode") == "digital_only"


def theme():
    """Genre theme + project.json "theme" overrides (unchanged dict when there are none)."""
    th = AG.THEMES[CFG["genre"]]
    ov = CFG.get("theme") or {}
    return dict(th, **ov) if ov else th


def look(k):
    return float((CFG.get("look") or {}).get(k, DEFAULTS["look"][k]))


def roles():
    return ("middle",) if CFG.get("aroll_mode") == "none" else ALL_ROLES


def script_path():
    for c in (os.path.join(PROJ, "script.txt"), os.path.join(P_WORK or PROJ, "script.txt")):
        if os.path.exists(c):
            return c
    sys.exit("no script.txt in %s" % PROJ)


P_WORK = None


# ====================================================================== paths / sources
class Paths:
    def __init__(self, work, build):
        global P_WORK
        self.work = os.path.abspath(work)
        P_WORK = self.work
        self.build = os.path.abspath(build or os.path.join(self.work, "build"))
        self.tr = os.path.join(self.work, "transcripts")
        self.al = os.path.join(self.work, "aligned")
        self.media = os.path.join(self.work, "media")
        self.cache = os.path.join(self.work, "cache")
        self.final = os.path.join(self.work, CFG["output"])
        self.sheet = os.path.join(self.work, "preview_sheet.png")
        self.pins = os.path.join(self.work, "align_pins.json")
        self.audit_json = os.path.join(self.al, "sync_audit.json")
        self.audit_txt = os.path.join(self.al, "sync_audit.txt")
        self.clips = os.path.join(self.build, "sync_clips")
        for d in (self.build, self.tr, self.al, self.cache):
            os.makedirs(d, exist_ok=True)
        PL_P["P"] = self

    def transcript_txt(self, role):
        return os.path.join(self.work, "%s_transcript.txt" % role)

    def whisper_txt(self, role):
        return os.path.join(self.tr, "%s_whisper.txt" % role)


def read_text(path):
    return open(path, encoding="utf-8-sig").read().replace("﻿", "")


def find_sources(P):
    out = {}
    slug = CFG["slug"]
    for role in roles():
        hits = []
        for pat in CFG["sources"][role]:
            hits += [p for p in glob.glob(os.path.join(P.work, pat)) if os.path.isfile(p)]
        hits = [h for h in hits if not os.path.basename(h).startswith((slug + "_final", slug + "_preview", "mix"))
                and os.path.splitext(h)[1].lower() in MEDIA_EXT]
        out[role] = sorted(set(hits))[0] if hits else None
    missing = [r for r in roles() if not out[r]]
    if missing:
        sys.exit("missing source(s) %s in %s  (patterns: project.json 'sources'; aroll_mode none needs only the "
                 "voiceover)" % (missing, P.work))
    return out


def probe_dur(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    return float(r.stdout.strip())


def has_video(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v", "-show_entries", "stream=codec_type",
                        "-of", "csv=p=0", path], capture_output=True, text=True)
    return "video" in r.stdout


def load_pcm(path, ss=0.0, dur=None, af=None, ch=2, sr=None):
    cmd = [FFMPEG, "-v", "error", "-ss", "%.3f" % ss, "-i", path]
    if dur:
        cmd += ["-t", "%.3f" % dur]
    if af:
        cmd += ["-af", af]
    cmd += ["-vn", "-ar", str(sr or SR), "-ac", str(ch), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, ch).copy()


# ====================================================================== transcription
def asr_faster_whisper(path, role, model_cache={}):
    from faster_whisper import WhisperModel
    if "m" not in model_cache:
        name = CFG.get("asr_model", "large-v3-turbo")
        try:
            model_cache["m"] = WhisperModel(name, device="cuda", compute_type="float16")
        except Exception as e:                                         # noqa: BLE001
            print("  CUDA unavailable (%s) -> CPU int8 (slow)" % e)
            model_cache["m"] = WhisperModel(name, device="cpu", compute_type="int8")
    segs, _info = model_cache["m"].transcribe(path, language=CFG.get("language", "ne"), word_timestamps=True,
                                              beam_size=5, vad_filter=True,
                                              initial_prompt=CFG.get("asr_prompt", {}).get(role) or None,
                                              condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in s.words or []:
            if w.word.strip():
                words.append(dict(w=w.word.strip(), t0=round(w.start, 3), t1=round(w.end, 3), p=round(w.probability, 3)))
    return words


def asr_whisper_cpp(path, P, role):
    home = os.path.expanduser("~/.cache/whisper.cpp")
    exe = os.path.join(home, "build", "bin", "whisper-cli")
    model = os.path.join(home, "models", "ggml-large-v3-turbo-q5_0.bin")
    if not (os.path.exists(exe) and os.path.exists(model)):
        sys.exit("no faster-whisper and no whisper.cpp: pip install faster-whisper (Colab)")
    wav = os.path.join(P.build, "asr_%s.wav" % role)
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
    base = os.path.join(P.build, "asr_%s" % role)
    subprocess.run([exe, "-m", model, "-l", CFG.get("language", "ne"), "-t", str(os.cpu_count() or 4), "-ml", "1", "-sow",
                    "-oj", "-of", base, "-f", wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return [dict(w=w, t0=a, t1=b, p=1.0) for w, a, b in AL.load_asr(base + ".json")]


def stage_transcribe(a, P):
    src = find_sources(P)
    eng = a.engine
    if eng == "auto":
        try:
            import faster_whisper  # noqa: F401
            eng = "faster-whisper"
        except ImportError:
            eng = "whisper.cpp"
    print("ASR engine:", eng)
    for role in roles():
        out = os.path.join(P.tr, "%s.words.json" % role)
        if os.path.exists(out) and not a.force:
            print("  %-6s cached  %s" % (role, os.path.relpath(out, P.work)))
            continue
        t0 = time.time()
        words = asr_faster_whisper(src[role], role) if eng == "faster-whisper" else asr_whisper_cpp(src[role], P, role)
        json.dump(dict(source=os.path.basename(src[role]), engine=eng, words=words), open(out, "w"), ensure_ascii=False,
                  indent=0)
        print("  %-6s %4d words  %.1fs  %s" % (role, len(words), time.time() - t0, os.path.basename(src[role])))
    stage_align(a, P)


def _asr(P, role):
    p = os.path.join(P.tr, "%s.words.json" % role)
    if not os.path.exists(p):
        sys.exit("no transcript for %s: run the `transcribe` stage first" % role)
    asr = [(w["w"], w["t0"], w["t1"]) for w in json.load(open(p, encoding="utf-8"))["words"]]
    return LG.norm_asr(asr) if CFG.get("language") == "en" else asr


def _lines_from_asr(asr, gap=0.7):
    lines, cur, last = [], [], None
    for w, a, b in asr:
        if cur and (a - last > gap or re.search(r"[।?!]$", cur[-1])):
            lines.append(" ".join(cur))
            cur = []
        cur.append(w)
        last = b
    if cur:
        lines.append(" ".join(cur))
    return lines


def ensure_transcript(P, role, asr):
    """start/end transcripts are the user's: created from whisper ONLY if missing (exclusive
    create) and never written again; whisper's own text -> transcripts/<role>_whisper.txt."""
    lines = "\n".join(_lines_from_asr(AL.dehallucinate(asr))) + "\n"
    open(P.whisper_txt(role), "w", encoding="utf-8").write(lines)
    tp = P.transcript_txt(role)
    if os.path.exists(tp):
        if not read_text(tp).strip():
            print("  WARNING %s is empty -> no captions for %s (file left untouched)" % (os.path.basename(tp), role))
        return False
    try:
        with open(tp, "x", encoding="utf-8") as f:
            f.write(lines)
    except FileExistsError:
        return False
    print("\n%s: wrote %s  <- review/edit the words, then run `align` again" % (role, tp))
    return True


def voice_segments(P, role, src):
    p = os.path.join(P.al, "vad_%s.json" % role)
    key = "%s|%d|vad1" % (os.path.basename(src), os.path.getsize(src))
    if os.path.exists(p):
        d = json.load(open(p))
        if d.get("key") == key:
            return [tuple(s) for s in d["segs"]]
    x = load_pcm(src, ch=1, sr=16000)[:, 0]
    segs = AL.vad(x, 16000)
    json.dump(dict(key=key, segs=segs), open(p, "w"))
    return [tuple(s) for s in segs]


def speech_span(asr, segs):
    clean = AL.dehallucinate(asr)
    if not clean and not segs:
        return None
    a = clean[0][1] if clean else segs[0][0]
    b = clean[-1][2] if clean else segs[-1][1]
    for s0, s1 in segs:
        if s0 <= a <= s1:
            a = s0
        if s0 <= b <= s1:
            b = s1
    if segs:
        on = AL._next_onset(segs, a)
        if on is not None and on - a < 1.5 and AL.voiced(segs, a, on) == 0:
            a = on
    return (a, b)


def stage_align(a, P):
    src = find_sources(P)
    AL.set_spoken(CFG.get("spoken"))
    pins_all = AL.load_pins(P.pins)
    if pins_all:
        print("pins from %s: %s" % (os.path.basename(P.pins), {r: len(v) for r, v in pins_all.items()}))
    for role in roles():
        asr = _asr(P, role)
        segs = voice_segments(P, role, src[role])
        if role == "middle":
            words, secs = AL.script_words(read_text(script_path()))
        else:
            ensure_transcript(P, role, asr)
            words, secs = AL.script_words(read_text(P.transcript_txt(role)))
        if CFG.get("language") == "en":
            words = LG.resplit(words)                     # '.' ':' ';' end English sentences
        pins, bad = AL.resolve_pins(words, pins_all.get(role))
        for b in bad:
            print("  %s: %s" % (role, b))
        span = None if role == "middle" else speech_span(asr, segs)
        al = AL.align(words, asr, vad=segs, pins=pins, span=span)
        cov, span = AL.coverage(al)
        json.dump(dict(words=al, sections=secs, coverage=cov, span=span, pins=pins),
                  open(os.path.join(P.al, "%s.json" % role), "w"), ensure_ascii=False, indent=0)
        print("%-6s %4d words, %3.0f %% matched to the voice, spoken %.1f-%.1f s, %d pins, voice %.0f s in %d segments" %
              (role, len(words), cov * 100, span[0], span[1], len(pins), sum(b - a for a, b in segs), len(segs)))
    stage_check_sync(a, P)


# ====================================================================== voice vs caption audit
KIND_LABEL = {"mismatch": "VOICE != CAPTION", "voice_no_caption": "VOICE, NO CAPTION",
              "caption_in_silence": "CAPTION IN SILENCE", "pace_fast": "PACE TOO FAST (drift?)",
              "pace_slow": "PACE TOO SLOW (drift?)"}
KIND_RANK = {"voice_no_caption": 0, "mismatch": 1, "caption_in_silence": 2, "pace_fast": 3, "pace_slow": 4}


def mmss(t):
    t = max(0.0, t)
    return "%02d:%04.1f" % (int(t // 60), t % 60)


def _role_captions(words, segs):
    cw = CFG["captions"]["words"]
    sp = [w for w in words if w.get("spoken", True)]
    return AL.captions(sp, cw[0], cw[1], segs) if sp else []


def stage_check_sync(a, P):
    src = find_sources(P)
    S = CFG.get("sync", {})
    try:
        TL = build_timeline(P, verbose=False, plates=False)
        place = {}
        for p in TL["parts"]:
            if p["role"] in ALL_ROLES and p["role"] not in place:
                place[p["role"]] = (p["g0"] / FPS, p["t_in"], p["n"] / FPS)
    except SystemExit as e:
        print("  (final-video times unavailable: %s)" % e)
        place = {}
    issues = []
    for role in roles():
        al = _aligned(P, role)
        segs = voice_segments(P, role, src[role])
        caps = _role_captions(al["words"], segs)
        found = AL.audit(al["words"], caps, _asr(P, role), segs, **S.get("thresholds", {}))
        g0, t_in, dur = place.get(role, (None, 0.0, 1e9))
        for it in found:
            it["role"] = role
            it["final"] = (g0 + it["t0"] - t_in) if g0 is not None and t_in - 0.5 <= it["t0"] <= t_in + dur else None
            for k in ("t0", "t1"):
                it[k] = round(it[k], 2)
            issues.append(it)
    issues.sort(key=lambda x: (KIND_RANK.get(x["kind"], 9), x["final"] if x["final"] is not None else 1e9))
    shutil.rmtree(P.clips, ignore_errors=True)
    os.makedirs(P.clips, exist_ok=True)
    for k, it in enumerate(issues[:S.get("max_clips", 40)]):
        t0, t1 = max(0.0, it["t0"] - 1.5), min(it["t1"] + 1.5, it["t0"] + 14)
        out = os.path.join(P.clips, "%02d_%s_%s.wav" % (k + 1, it["role"], it["kind"]))
        r = subprocess.run([FFMPEG, "-v", "error", "-y", "-ss", "%.2f" % t0, "-i", src[it["role"]], "-t", "%.2f" % (t1 - t0),
                            "-vn", "-ac", "1", "-ar", "22050", out], capture_output=True)
        if r.returncode == 0:
            it["clip"], it["clip_t0"] = out, round(t0, 2)
    lines = ["Voice-vs-caption audit  (%d issue%s)   times: [final video MM:SS]  src = seconds in that source file"
             % (len(issues), "" if len(issues) == 1 else "s"),
             "Fix: edit script.txt / start_transcript.txt / end_transcript.txt to what you really said, or pin a stubborn",
             "word in align_pins.json ({\"middle\": {\"phrase\": seconds}}), then re-run `align`.", ""]
    by = {}
    for it in issues:
        by[it["kind"]] = by.get(it["kind"], 0) + 1
    lines.append("summary: " + (", ".join("%s %d" % (KIND_LABEL[k], v) for k, v in sorted(by.items(), key=lambda x: KIND_RANK[x[0]]))
                                or "no problems found"))
    lines.append("")
    for k, it in enumerate(issues):
        when = mmss(it["final"]) if it["final"] is not None else "--:--.-"
        lines.append("%2d [%s] %-6s %-24s src %.1f-%.1f s   %s" % (k + 1, when, it["role"].upper(), KIND_LABEL[it["kind"]],
                                                               it["t0"], it["t1"], it.get("detail", "")))
        if it["kind"] in ("mismatch", "voice_no_caption"):
            lines.append("      Voice heard : %s" % (it.get("heard") or "-")[:160])
        lines.append("      Caption text: %s" % (it.get("caption") or "-")[:160])
    txt = "\n".join(lines)
    open(P.audit_txt, "w", encoding="utf-8").write(txt + "\n")
    json.dump(dict(issues=issues, summary=by), open(P.audit_json, "w"), ensure_ascii=False, indent=1)
    print("\n" + txt)
    print("\n-> %s" % P.audit_txt)
    return issues


def show_audit(work, max_players=30, players=True):
    """Notebook helper: audit summary + an inline audio player per flagged moment (+-1.5 s)."""
    from IPython.display import Audio, HTML, display
    import html
    p = os.path.join(work, "aligned", "sync_audit.json")
    if not os.path.exists(p):
        print("no sync audit yet: run Cell 2 / 2b")
        return
    issues = json.load(open(p, encoding="utf-8"))["issues"]
    if not issues:
        display(HTML("<b>check_sync: voice and captions agree everywhere.</b>"))
        return
    display(HTML("<b>check_sync: %d moment(s) to listen to</b> (edit the text or align_pins.json, then re-run 2b)"
                 % len(issues)))
    for k, it in enumerate(issues[:max_players]):
        when = mmss(it["final"]) if it.get("final") is not None else "--:--"
        rows = "<tr><td><b>Caption</b></td><td>%s</td></tr>" % html.escape(it.get("caption") or "-")
        if it.get("heard"):
            rows += "<tr><td><b>Voice heard</b></td><td>%s</td></tr>" % html.escape(it["heard"])
        display(HTML("<div style='margin-top:10px'><b>%d. [%s] %s · %s</b> &nbsp; <small>src %.1f–%.1f s · %s</small>"
                     "<table style='font-size:14px'>%s</table></div>"
                     % (k + 1, when, it["role"].upper(), KIND_LABEL.get(it["kind"], it["kind"]), it["t0"], it["t1"],
                        html.escape(it.get("detail", "")), rows)))
        if players and it.get("clip") and os.path.exists(it["clip"]):
            display(Audio(filename=it["clip"]))


# ====================================================================== timeline
def _nk(w):
    return re.sub(r"[^\wऀ-ॿ]", "", w.lower())


def _find(words, cue, start):
    toks = [_nk(x) for x in cue.split() if _nk(x)]
    if not toks:
        return None
    for i in range(start, len(words) - len(toks) + 1):
        if all((_nk(words[i + k]["w"]) == t) if k < len(toks) - 1 else _nk(words[i + k]["w"]).startswith(t)
               for k, t in enumerate(toks)):
            return i
    return None


def _aligned(P, role):
    p = os.path.join(P.al, "%s.json" % role)
    if not os.path.exists(p):
        sys.exit("no %s: run `transcribe` (or `align`) first" % os.path.relpath(p, P.work))
    return json.load(open(p, encoding="utf-8"))


def _trim(words, dur, auto, asr=None, segs=None, pad_in=0.45, pad_out=0.7, min_lead=1.2):
    sp = [w for w in words if w.get("spoken", True)]
    t_in, t_out = 0.0, dur
    if auto and sp:
        first, last = sp[0]["t0"], sp[-1]["t1"]
        if asr:
            clean = AL.dehallucinate(asr)
            if clean:
                first, last = min(first, clean[0][1]), max(last, clean[-1][2])
        for s0, s1 in segs or []:
            if s0 <= first <= s1:
                first = s0
            if s0 <= last <= s1:
                last = s1
        if first > min_lead:
            t_in = max(0.0, first - pad_in)
        if dur - last > min_lead + 0.5:
            t_out = min(dur, last + pad_out)
    return t_in, t_out


def _part(TL, role):
    return next((p for p in TL["parts"] if p["role"] == role), None)


def _cap_at(caps, t):
    for c in caps:
        if c["t0"] <= t < c["t1"]:
            return c
    return None


def build_timeline(P, limit=None, verbose=True, limits=None, sample=False, plates=True):
    """Parts in order (cold, start, middle | middle windows, end) with frames, captions, scenes,
    callouts, global offsets g0 and the crossfade (frames) after each part."""
    src = find_sources(P)
    limits = dict(limits or {})
    if limit:
        for r in roles():
            limits.setdefault(r, limit)
    rec = {}
    for role in roles():
        al = _aligned(P, role)
        dur = probe_dur(src[role])
        segs = voice_segments(P, role, src[role])
        tr = CFG.get("trim", {}).get(role)
        t_in, t_out = _trim(al["words"], dur, CFG.get("auto_trim", True), _asr(P, role), segs)
        if tr:
            t_in = tr[0] if tr[0] is not None else t_in
            t_out = tr[1] if len(tr) > 1 and tr[1] is not None else t_out
        lim = limit if role == "middle" else limits.get(role)        # sample windows cut the middle, not this
        if lim:
            t_out = min(t_out, t_in + lim)
        n = int(round((t_out - t_in) * FPS))
        L = n / FPS
        words = [dict(w, t0=max(0.0, w["t0"] - t_in), t1=w["t1"] - t_in) for w in al["words"]
                 if w.get("spoken", True) and w["t0"] >= t_in - 0.05 and w["t1"] <= t_out + 0.3]
        caps = []
        for c in _role_captions(al["words"], segs):
            a_, b_ = c["t0"] - t_in, min(c["t1"] - t_in, L)
            if b_ > 0.05 and a_ < L - 0.05:
                caps.append(dict(text=c["text"], t0=max(0.0, a_), t1=b_))
                if karaoke():
                    caps[-1]["words"] = [[w["w"], round(w["t0"] - t_in, 3), round(w["t1"] - t_in, 3)] for w in c["words"]]
        rec[role] = dict(role=role, name=role, src=src[role], t_in=t_in, n=n, words=words, caps=caps, segs=segs,
                         limited=bool(limits.get(role)), al_words=al["words"], video=has_video(src[role]),
                         sections=al.get("sections", []))
    mid = rec["middle"]
    media = media_index(P)
    mid["scenes"] = plan_scenes(mid, CFG.get("beats", []), media)
    mid["overlays"] = plan_overlays(mid)
    for role in ("start", "end"):
        if role in rec:
            rec[role]["callouts"] = plan_callouts(rec[role])
    if sample:
        mids = sample_windows(mid, limits.get("window", CFG["sample"].get("window", 6.0)),
                              CFG["sample"].get("windows", 3) + (1 if CFG.get("aroll_mode") == "none" else 0))
    else:
        mids = [mid]
    parts = ([rec["start"]] if "start" in rec else []) + mids + ([rec["end"]] if "end" in rec else [])
    pxf = AG.profile(CFG["genre"])
    xfs = [CFG.get("xfade", 0.3)] * (len(parts) - 1)
    cold = plan_cold(rec, mid) if (CFG.get("cold_open") or {}).get("enabled", True) else None
    if cold:
        parts = [cold] + parts
        xfs = [CFG["cold_open"].get("xfade", 0.12)] + xfs
    xfs = [max(2, int(round(x * FPS))) for x in xfs]
    g = 0
    for k, p in enumerate(parts):
        p["g0"] = g
        g += p["n"] - (xfs[k] if k < len(xfs) else 0)
    TL = dict(parts=parts, total=g, xfs=xfs, xfade_kind=pxf["part_xfade"], genre=CFG["genre"])
    resolve_sides(TL, P)
    if verbose:
        for p in parts:
            print("%-9s %-28s in %6.2fs  %6.2fs (%5d f)  starts %7.2fs  %3d captions%s%s" % (
                p["name"], os.path.basename(p.get("src") or "(highlights)")[:28], p.get("t_in", 0), p["n"] / FPS, p["n"],
                p["g0"] / FPS, len(p["caps"]), "  %d scenes" % len(p["scenes"]) if "scenes" in p else "",
                "  %d callouts" % len(p["callouts"]) if p.get("callouts") else ""))
        print("total %.2fs (%d frames), crossfades %s s, genre %s, aroll_mode %s" % (
            g / FPS, g, ", ".join("%.2f" % (x / FPS) for x in xfs), CFG["genre"], CFG["aroll_mode"]))
    return TL


def sample_windows(mid, win, nwin):
    """PREVIEW_TEST: windows of the documentary around the first 3D map, the first 2.5D scene and
    the first motion card (then anything else), each `win` seconds, in time order."""
    sc = mid["scenes"]
    picks = []
    for cat in (MAP_TYPES, ("scene_25d",) + SVG_TYPES, GFX_TYPES):
        s = next((x for x in sc if x["type"] in cat and x["i"] not in picks), None)
        if s:
            picks.append(s["i"])
    for s in sc:
        if len(picks) >= nwin:
            break
        if s["i"] not in picks:
            picks.append(s["i"])
    picks = sorted(picks[:nwin])
    out = []
    used_to = -1
    for k, i in enumerate(picks):
        s = sc[i]
        a = max(s["f0"], used_to)
        b = min(s["f1"], a + int(win * FPS))                       # the picked scene only (no spill-over plates)
        if b - a < 3 * FPS:
            b = min(mid["n"], a + 3 * FPS)
        if b - a < FPS:
            continue
        used_to = b
        out.append(_window(mid, a, b, k))
    return out or [_window(mid, 0, min(mid["n"], int(win * FPS)), 0)]


def _window(mid, a, b, k):
    scenes = []
    for s in mid["scenes"]:
        if s["f1"] > a and s["f0"] < b:
            c = dict(s)
            c["lt_off"] = max(0, a - s["f0"]) / FPS
            c["f0"], c["f1"] = max(s["f0"], a) - a, min(s["f1"], b) - a
            if c["lt_off"] > 0:
                c["prev"] = None
            scenes.append(c)
    caps = [dict(c, t0=max(0.0, c["t0"] - a / FPS), t1=min(c["t1"], b / FPS) - a / FPS) for c in mid["caps"]
            if c["t1"] > a / FPS and c["t0"] < b / FPS]
    for c in caps:
        if c.get("words"):
            c["words"] = [[w, round(x - a / FPS, 3), round(y - a / FPS, 3)] for w, x, y in c["words"]]
    words = [dict(w, t0=w["t0"] - a / FPS, t1=w["t1"] - a / FPS) for w in mid["words"] if a / FPS <= w["t0"] < b / FPS]
    ovs = [dict(o, t0=o["t0"] - a / FPS, t1=o["t1"] - a / FPS) for o in mid.get("overlays") or []
           if o["t1"] > a / FPS and o["t0"] < b / FPS]
    return dict(mid, name="middle_w%d" % k, t_in=mid["t_in"] + a / FPS, n=b - a, scenes=scenes, caps=caps, words=words,
                win_off=a, overlays=ovs)


# ---------------------------------------------------------------------- cold open
COLD_PRIORITY = ("map_3d_flyover", "red_card_hazard", "marks_spike", "kinetic_text", "phone_alarm", "quiz_countdown",
                 "evidence_board", "stat_kinetic", "document_highlight", "dossier_card", "scene_25d",
                 "split_compare", "timeline_3d", "quote_cinema", "checklist_pro", "chapter_title") + V1_TYPES + \
    tuple(t for t in SVG_TYPES if t not in ("red_card_hazard", "marks_spike", "kinetic_text", "phone_alarm", "quiz_countdown"))


def pick_hooks(rec, C):
    out = []
    for h in C.get("hooks", []):
        p = rec.get(h.get("role", "middle"))
        if not p:
            continue
        ws = p["al_words"]
        i0 = AL.find_phrase(ws, h["from"])
        i1 = AL.find_phrase(ws, h["to"], i0 or 0) if i0 is not None else None
        if i0 is None or i1 is None:
            print("  cold open: hook %r ... %r not found in %s" % (h["from"], h["to"], p["role"]))
            continue
        sel = [w for w in ws[i0:i1 + len(h["to"].split())] if w.get("spoken")]
        if sel:
            out.append(dict(role=p["role"], src=p["src"], segs=p["segs"], words=sel, t0=sel[0]["t0"], t1=sel[-1]["t1"]))
    if out:
        return out
    kws = C.get("auto_keywords", [])
    cands = []
    for role in ("middle", "start"):
        p = rec.get(role)
        if not p:
            continue
        sent = {}
        for w in p["al_words"]:
            if w.get("spoken"):
                sent.setdefault(w["s"], []).append(w)
        for ws in sent.values():
            d = ws[-1]["t1"] - ws[0]["t0"]
            okr = sum(1 for w in ws if w.get("ok")) / len(ws)
            if not 2.0 <= d <= 6.5 or okr < 0.6:
                continue
            txt = " ".join(w["w"] for w in ws)
            sc = 2 * sum(1 for k in kws if k.lower() in txt.lower()) + okr - 0.25 * abs(d - 4.5) + \
                (0.6 if re.search(r"[?!]", txt) else 0)
            cands.append((sc, role, ws))
    cands.sort(key=lambda x: -x[0])
    for _sc, role, ws in cands[:2]:
        p = rec[role]
        out.append(dict(role=role, src=p["src"], segs=p["segs"], words=ws, t0=ws[0]["t0"], t1=ws[-1]["t1"]))
    if out:
        print("  cold open: auto-picked hooks: " + " | ".join(" ".join(w["w"] for w in h["words"])[:60] for h in out))
    return out


def _hook_pieces(h, cur, max_pause):
    a, b = h["t0"], h["t1"]
    off = max(0.0, a - 0.6)
    x = load_pcm(h["src"], off, (b - a) + 1.4, ch=1, sr=16000)[:, 0]
    a2 = off + AL.quiet_point(x, 16000, a - off, 0.25, 0.06)
    b2 = off + AL.quiet_point(x, 16000, b - off, 0.06, 0.30)
    segs = [[max(s0, a2), min(s1, b2)] for s0, s1 in h["segs"] if s1 > a2 and s0 < b2] or [[a2, b2]]
    segs[0][0], segs[-1][1] = a2, b2
    merged = [segs[0]]
    for s0, s1 in segs[1:]:
        if s0 - merged[-1][1] <= max_pause:
            merged[-1][1] = s1
        else:
            merged.append([s0, s1])
    pieces, t = [], cur
    for k, (s0, s1) in enumerate(merged):
        if k:
            t += max_pause
        pieces.append(dict(src=h["src"], a=s0, b=s1, at=t))
        t += s1 - s0

    def mp(tt):
        for pc in pieces:
            if tt <= pc["b"]:
                return pc["at"] + max(0.0, tt - pc["a"])
        return pieces[-1]["at"] + pieces[-1]["b"] - pieces[-1]["a"]

    ws = [dict(w, t0=mp(w["t0"]), t1=mp(w["t1"])) for w in h["words"]]
    return pieces, ws, t


def cold_scenes(mid):
    """The highlight reel: the documentary's strongest visual scenes (distinct types first) or
    project.json cold_open.shots = [{"cue": "...", "t": 2.0} | inline scene specs]."""
    C = CFG.get("cold_open") or {}
    shots = C.get("shots")
    scenes = mid["scenes"]
    out = []
    if isinstance(shots, list) and shots:
        for s in shots:
            if s.get("cue"):
                k = _find(mid["words"], s["cue"], 0)
                sc = next((x for x in reversed(scenes) if k is not None and x["w0"] <= k), None)
                if sc:
                    out.append(dict(scene=sc, lt0=s.get("t", sc["dur"] * 0.6), kw=s.get("kw", [])))
            elif s.get("type"):
                sc = dict(type=s["type"], p=s.get("p", {}), dur=s.get("dur", 6.0), i=900 + len(out),
                          cues={k: float(v) for k, v in (s.get("cues") or {}).items()})
                out.append(dict(scene=sc, lt0=s.get("t", 2.0), kw=s.get("kw", [])))
        if out:
            return out
    seen = set()
    ranked = sorted(scenes, key=lambda s: (COLD_PRIORITY.index(s["type"]) if s["type"] in COLD_PRIORITY else 99, s["i"]))
    for s in ranked:
        if s["type"] in seen or s["type"] in ("photo", "clip"):
            continue
        seen.add(s["type"])
        lt = {"map_3d_flyover": 0.78, "stat_kinetic": 0.6, "chapter_title": 0.5}.get(s["type"], 0.62) * s["dur"]
        out.append(dict(scene=s, lt0=lt, kw=[]))
        if len(out) >= 7:
            break
    for s in scenes:                                           # top up with photos if the doc is short
        if len(out) >= 4:
            break
        if s["type"] in ("photo", "clip", "scene_25d") and all(o["scene"] is not s for o in out):
            out.append(dict(scene=s, lt0=s["dur"] * 0.5, kw=[]))
    return out


def plan_cold(rec, mid):
    C = CFG.get("cold_open") or {}
    hooks = pick_hooks(rec, C)
    if not hooks:
        print("  cold open: no hook line found -> skipped")
        return None
    reel = cold_scenes(mid)
    if not reel:
        print("  cold open: no scenes to show -> skipped")
        return None
    lead, gap, maxp = C.get("lead", 0.35), C.get("hook_gap", 0.3), C.get("max_pause", 0.22)
    st = C.get("sting") or None                                    # riser -> dead silence -> drop + title flash
    sl = (float(st.get("silence", 0.2)) + float(st.get("hold", 1.0))) if st else 0.0
    lo, hi = C.get("min", 10.0) - sl, C.get("max", 14.0) - sl
    burst = C.get("burst", 3.4)
    while True:
        pieces, words, cur = [], [], lead
        for k, h in enumerate(hooks):
            ps, ws, cur = _hook_pieces(h, cur + (gap if k else 0), maxp)
            pieces += ps
            words += [dict(w, s=w["s"] + 100000 * k) for w in ws]
        vend = cur + 0.15
        if vend + max(C.get("burst_min", 3.0), min(burst, hi - vend)) <= hi + 1e-6 or len(hooks) == 1:
            break
        print("  cold open: %.1fs with %d hooks > %.0fs -> dropping the last hook" % (vend + burst, len(hooks), hi))
        hooks = hooks[:-1]
    burst = min(max(burst, lo - vend), max(C.get("burst_min", 3.0), hi - vend))
    mont = vend + burst
    total = mont + sl
    n = int(round(total * FPS))
    cw = C.get("caption_words") or CFG["captions"]["words"]
    mc = C.get("caption_chars")
    caps = [dict(text=c["text"], t0=c["t0"], t1=min(c["t1"], vend)) for c in AL.captions(words, cw[0], cw[1], max_chars=mc)]
    if karaoke():
        for c, cc in zip(caps, AL.captions(words, cw[0], cw[1], max_chars=mc)):
            c["words"] = [[w["w"], round(w["t0"], 3), round(w["t1"], 3)] for w in cc["words"]]
    nm = int(round(mont * FPS))
    shots = _cold_shots(C, reel, nm / FPS, vend, words)
    sting = None
    if st:
        sp = dict(st, silence=float(st.get("silence", 0.2)))
        reel = reel + [dict(scene=dict(type="title_sting", p=sp, dur=(n - nm) / FPS, i=950, cues={}), lt0=0.0, kw=[])]
        shots.append(dict(ref=len(reel) - 1, lt0=0.0, t0=nm / FPS, t1=n / FPS, f0=nm, f1=n, burst=False, sting=True))
        sting = dict(t0=nm / FPS, silence=sp["silence"], hold=(n - nm) / FPS - sp["silence"])
    return dict(role="cold", name="cold", src=None, t_in=0.0, n=n, words=words, caps=caps, pieces=pieces, vend=vend,
                video=True, hooks=[" ".join(w["w"] for w in h["words"]) for h in hooks], reel=reel,
                plan=dict(shots=shots, dur=n / FPS, mont=nm / FPS, sting=sting, glitch=bool(C.get("glitch")),
                          badge=C.get("badge", ["HIGHLIGHTS", "यो भिडियोमा..."])))


def _cold_shots(C, reel, total, vend, words):
    rng = np.random.RandomState(C.get("seed", 7))
    cut = AG.profile(CFG["genre"])["cold"]
    out, t, use, prev, cyc = [], 0.0, {}, None, 0
    while t < total - 0.2:
        burst = t >= vend - 0.05
        lo, hi = C.get("burst_cut", cut["burst_cut"]) if burst else C.get("voice_cut", cut["voice_cut"])
        L = float(rng.uniform(lo, hi))
        if not burst and C.get("snap_hooks"):                     # cuts land on hook starts, no sliver cuts
            starts = sorted({w["t0"] for w in words if w["s"] >= 100000 and w is next(
                x for x in words if x["s"] // 100000 == w["s"] // 100000)})
            seg_end = next((h - 0.04 for h in starts if h - 0.04 > t + 0.3), vend)
            rem = seg_end - t
            L = rem if rem < max(hi + 0.15, 2 * lo) else (rem / 2 if rem < lo + hi else L)
        elif not burst and t + L > vend - 0.25:
            L = vend - t
        elif burst and C.get("snap_hooks") and total - t < lo + hi:
            L = total - t if total - t <= hi + 0.2 else (total - t) / 2
        L = min(L, total - t)
        said = " ".join(w["w"] for w in words if t - 0.2 <= w["t0"] < t + L).lower()
        hit = [k for k, s in enumerate(reel) if (k != prev or C.get("snap_hooks")) and use.get(k, 0) < 2
               and any(kw.lower() in said for kw in s.get("kw", []))]
        if hit:
            k = hit[0]
        else:
            k = cyc % len(reel)
            if k == prev and len(reel) > 1:
                cyc += 1
                k = cyc % len(reel)
            cyc += 1
        n_used = use.get(k, 0)
        use[k] = n_used + 1
        sc = reel[k]["scene"]
        lt0 = min(sc["dur"] - 0.3, reel[k]["lt0"] + 0.35 * n_used)
        out.append(dict(ref=k, lt0=max(0.0, lt0), t0=t, t1=t + L, burst=burst))
        prev = k
        t += L
    nf = int(round(total * FPS))
    for k, s in enumerate(out):
        s["f0"] = int(round(s["t0"] * FPS))
        s["f1"] = int(round(s["t1"] * FPS)) if k + 1 < len(out) else nf
    return [s for s in out if s["f1"] > s["f0"]]


# ---------------------------------------------------------------------- A-roll callouts
def plan_callouts(p):
    specs = ((CFG.get("aroll") or {}).get("callouts") or {}).get(p["role"], [])
    dur = p["n"] / FPS
    out = []
    for c in specs:
        i = _find(p["words"], c["cue"], 0) if c.get("cue") else None
        if i is not None:
            t0 = p["words"][i]["t0"] + c.get("offset", -0.1)
        elif "at" in c:
            t0 = c["at"] * dur if c["at"] <= 1 else c["at"]
            if c.get("cue"):
                print("  %s callout: cue %r not in the transcript -> at %.1fs" % (p["role"], c["cue"], t0))
        else:
            if not p.get("limited"):
                print("  %s callout: cue %r not found (skipped)" % (p["role"], c.get("cue")))
            continue
        out.append(dict(kind=c.get("kind", "glass"), t0=max(0.1, t0), p=c.get("p", {}), side=c.get("side", "auto"),
                        hold=c.get("dur", 4.2)))
    out.sort(key=lambda x: x["t0"])
    for k, co in enumerate(out):
        nxt = out[k + 1]["t0"] if k + 1 < len(out) else dur
        co["t1"] = min(co["t0"] + co.pop("hold"), nxt - 0.2, dur - 0.15)
    return [co for co in out if co["t1"] - co["t0"] >= 1.0]


def plan_overlays(p):
    """project.json "overlays" -> [{type, t0, t1, p, x, y}] on the documentary (middle) timeline."""
    out = []
    dur = p["n"] / FPS
    for o in CFG.get("overlays") or []:
        i = _find(p["words"], o["cue"], 0) if o.get("cue") else None
        if i is not None:
            t0 = p["words"][i]["t0"] + o.get("offset", 0.0)
        elif "at" in o:
            t0 = float(o["at"])
        else:
            print("  overlay %s: cue %r not found (skipped)" % (o.get("type"), o.get("cue")))
            continue
        t1 = min(dur - 0.1, t0 + float(o.get("dur", 3.2)))
        if t1 - t0 >= 1.0:
            out.append(dict(type=o.get("type", "subscribe_popup"), t0=round(t0, 3), t1=round(t1, 3), p=o.get("p", {}),
                            x=o.get("x", 40), y=o.get("y", 640)))
    return out


_BRAND = {}


def brand_assets(P):
    """logo.png + channel screenshot (auto-detected) of the media folder, prepared once per run."""
    if "a" not in _BRAND:
        _BRAND["a"] = SV.assets(P.work, P.cache, CFG.get("brand"))
    return _BRAND["a"]


ZONE = {"left": (0.03, 0.34), "right": (0.66, 0.97)}
ZONE_Y = (0.16, 0.56)


def source_vf_small(src):
    return source_vf(src, 640, 360)


def _face_box(src, t):
    raw = subprocess.run([FFMPEG, "-v", "error", "-ss", "%.2f" % t, "-i", src, "-frames:v", "1", "-vf",
                          source_vf(src, 640, 360), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    if len(raw) < 640 * 360 * 3:
        return None
    fs = _faces(np.frombuffer(raw, np.uint8)[:640 * 360 * 3].reshape(360, 640, 3))
    if not fs:
        return None
    x0, y0, x1, y1 = max(fs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    return (x0 / 640, y0 / 360, x1 / 640, y1 / 360)


def resolve_sides(TL, P):
    cp = os.path.join(P.al, "callout_faces.json")
    cache = json.load(open(cp)) if os.path.exists(cp) else {}
    dirty = False
    for p in TL["parts"]:
        for k, co in enumerate(p.get("callouts") or []):
            if co["side"] in ZONE:
                continue
            t = p["t_in"] + co["t0"] + 0.4
            key = "%s|%d|%.1f" % (os.path.basename(p["src"]), os.path.getsize(p["src"]), t)
            if key not in cache:
                cache[key] = _face_box(p["src"], t) if p.get("video") else None
                dirty = True
            fb = cache[key]
            pref = ["right", "left"] if k % 2 == 0 else ["left", "right"]
            if fb:
                fx = (fb[0] + fb[2]) / 2
                pref = ["right", "left"] if fx < 0.45 else ["left", "right"] if fx > 0.55 else pref

                def ov(side):
                    z = ZONE[side]
                    ix = max(0, min(z[1], fb[2] + 0.03) - max(z[0], fb[0] - 0.03))
                    iy = max(0, min(ZONE_Y[1], fb[3] + 0.03) - max(ZONE_Y[0], fb[1] - 0.03))
                    return ix * iy
                pref.sort(key=ov)
                if ov(pref[0]) > 0:
                    co["p"] = dict(co["p"], scale=0.82)
            co["side"] = pref[0]
            co["face"] = fb
    if dirty:
        json.dump(cache, open(cp, "w"))


# ---------------------------------------------------------------------- scenes
def plan_scenes(mid, beats, media=None):
    """Beats (cue word -> scene) -> scenes with frame ranges.  Photo keys without files are
    swapped for an available key (or a statement card); long holds are split into B-roll."""
    words = mid["words"]
    media = media or {}
    have = [k for k, v in media.items() if k != "_credits" and v]
    M = mid["n"] / FPS
    lead = CFG.get("cut_lead", 0.12)
    out, idx = [], 0
    for b in beats:
        i = _find(words, b["cue"], idx) if b.get("cue") else (0 if not out else None)
        if i is None:
            continue
        t0 = 0.0 if not out else max(0.0, words[i]["t0"] - lead)
        if out and t0 - out[-1]["t0"] < 1.2:
            if len(out) > 1:
                out.pop()
            else:
                continue
        idx = i
        bt, bp = b["type"], dict(b.get("p", {}))
        if bt in ("photo", "clip") and not media.get(bp.get("key")):
            if have:
                bp["key"] = have[len(out) % len(have)]
            else:
                bt, bp = "statement", dict(lines=[bp.get("label") or CFG.get("title", "")[:40]], size=96)
        sc = dict(type=bt, p=bp, t0=t0, w0=i, fill=b.get("fill"), max=b.get("max"), cue_words=b.get("cues", {}),
                  sec=words[i].get("sec", 0) if words else 0, cue=b.get("cue", ""))
        if b.get("chapter"):
            sc["chapter"] = b["chapter"]                          # YouTube chapter label (chapters.txt)
        out.append(sc)
    if not out:
        out = [dict(type="photo", p={}, t0=0.0, w0=0, cue_words={}, sec=0)]
    out[0]["t0"] = 0.0
    for k, sc in enumerate(out):
        sc["t1"] = out[k + 1]["t0"] if k + 1 < len(out) else M
    pools = CFG.get("fill_pool", {})
    final = []
    for sc in out:
        dur = sc["t1"] - sc["t0"]
        mx = sc.get("max") or MAXLEN.get(sc["type"], 5.0)
        if dur <= mx + 1.0:
            final.append(sc)
            continue
        keep = min(dur, max(3.5, mx if sc["type"] not in ("photo", "statement", "title", "numbered") else 4.2))
        pool = sc.get("fill") or pools.get(str(sc["sec"]), pools.get("default", []))
        pool = [q for q in pool if media.get(q)] or have
        rest = dur - keep
        k = max(1, int(round(rest / 4.5)))
        if not pool:
            final.append(sc)
            continue
        a = dict(sc, t1=sc["t0"] + keep)
        final.append(a)
        move = AG.profile(CFG["genre"])["pacing"]["move"]
        for j in range(k):
            prev = final[-1]["p"].get("key") if final[-1]["type"] in ("photo", "scene_25d") else None
            cands = [q for q in pool if q != prev and q != sc["p"].get("key")] or pool
            key = cands[(len(final) + j) % len(cands)]
            ty = "scene_25d" if (j % 2 == 0 and CFG.get("fill_25d", True)) else "photo"
            pp = dict(key=key, n=len(final), move=["dolly_in", "orbit_left", "orbit_right", move][(len(final) + j) % 4]) \
                if ty == "scene_25d" else dict(key=key, n=len(final))
            final.append(dict(type=ty, p=pp, t0=a["t1"] + rest * j / k, t1=a["t1"] + rest * (j + 1) / k,
                              cue_words={}, sec=sc["sec"], w0=sc["w0"], fill_of=sc["i"] if "i" in sc else None))
    for k, sc in enumerate(final):
        sc["i"] = k
        sc["f0"] = int(round(sc["t0"] * FPS))
        sc["f1"] = int(round(sc["t1"] * FPS)) if k + 1 < len(final) else mid["n"]
        sc["dur"] = (sc["f1"] - sc["f0"]) / FPS
        cues = {}
        for name, phrase in (sc.get("cue_words") or {}).items():
            j = _find(words, phrase, sc.get("w0", 0))
            if j is not None and sc["t0"] <= words[j]["t0"] < sc["t1"]:
                cues[name] = words[j]["t0"] - sc["t0"]
        sc["cues"] = cues
    for k in range(len(final) - 1):
        final[k]["f1"] = final[k + 1]["f0"]
        final[k]["dur"] = (final[k]["f1"] - final[k]["f0"]) / FPS
    final = [s for s in final if s["f1"] > s["f0"]]
    for k, s in enumerate(final):
        s["prev"] = _slim(final[k - 1]) if k else None
    return final


def _slim(s):
    return {k: v for k, v in s.items() if k not in ("prev",)}


# ====================================================================== media
def media_index(P):
    man_p = os.path.join(P.media, "manifest.json")
    man = json.load(open(man_p, encoding="utf-8")) if os.path.exists(man_p) else {}
    drop = [d.lower() for d in CFG.get("media_drop", [])]
    out = {}
    for k, files in man.items():
        if not isinstance(files, list):
            continue
        out[k] = [os.path.join(P.media, f) for f in files if not any(d in f.lower() for d in drop)
                  and os.path.exists(os.path.join(P.media, f))]
    for k, v in (CFG.get("local_media") or {}).items():         # user photos in the Drive folder
        out[k] = [os.path.join(P.work, f) for f in (v if isinstance(v, list) else [v]) if os.path.exists(os.path.join(P.work, f))]
    credits = {}
    cp = os.path.join(P.media, "credits.txt")
    if os.path.exists(cp):
        for ln in open(cp, encoding="utf-8"):
            parts = [x.strip() for x in ln.split("|")]
            if len(parts) >= 4 and parts[0].startswith(("wm_", "px_")):
                if any(d in (parts[0] + parts[1]).lower() for d in drop):
                    out = {k: [f for f in v if os.path.basename(f) != parts[0]] for k, v in out.items()}
                    continue
                author = re.sub(r"\s+", " ", parts[2])[:40]
                credits[parts[0]] = ("Photo: %s / %s" % (author, parts[3])) if parts[0].startswith("wm_") \
                    else "Video: %s / Pexels" % author
    out["_credits"] = credits
    return out


def stage_fetch(a, P):
    if digital_only():
        print("media: media_mode digital_only -> no Wikimedia / Pexels downloads (motion graphics, maps and SVG scenes only)")
        if CFG.get("media"):
            print("  (project.json 'media' entries are ignored in digital_only mode)")
        return
    from kit.media_fetch import fetch_plan
    plan = dict(CFG.get("media", {}))
    if not a.no_capture:
        for k, v in CFG.get("captures", {}).items():
            plan[k] = dict(capture=v, n=1)
    st = CFG.get("studio") or {}
    if st.get("photo_query") and not st.get("photo"):
        plan["_studio_bg"] = dict(commons=[st["photo_query"]], n=1)
    if not plan:
        print("media: nothing to fetch (project.json 'media' is empty)")
        return
    man = fetch_plan(plan, P.media, refresh=a.force, thumb_w=3840 if a.res == "4k" else 1920)
    man = {k: v for k, v in man.items() if isinstance(v, list)}
    print("media: %d files in %s (licenses: media/credits.txt)" % (sum(len(v) for v in man.values()), P.media))
    empty = [k for k, v in man.items() if not v]
    if empty:
        print("  no files for:", ", ".join(empty), "(those scenes fall back to drawn cards / other photos)")


# ====================================================================== plates (maps, motion graphics, GPU 2.5D)
def _plate_path(P, kind, key):
    return os.path.join(P.cache, kind, "%s_%s.mp4" % (key, "4k" if W > 1920 else "1080p"))


def plate_key(sc, media):
    th = theme()
    if sc["type"] in SVG_TYPES:
        return "plates", PL.key_of(SV.spec(sc, th, brand_assets(PL_P["P"])), W)
    if sc["type"] in MAP_TYPES:
        from kit import maps_3d as M
        return "maps", PL.key_of(M.spec(sc, th), W)
    if sc["type"] in GFX_TYPES:
        from kit import motion_gfx as G
        return "gfx", PL.key_of(G.spec(sc, th, media), W, CFG.get("deva_digits"))
    from kit import depth_25d as DZ
    return "depth_plates", PL.key_of(DZ.spec(sc, media), W, CFG["genre"], DZ.depth_backend())


def _all_scenes(TL):
    seen, out = set(), []
    for p in TL["parts"]:
        cand = list(p.get("scenes") or [])
        if p["role"] == "cold":
            cand += [r["scene"] for r in p["reel"]]
        for s in cand:
            if id(s) not in seen:
                seen.add(id(s))
                out.append(s)
    return out


def _plate_kind(sc, cuda):
    ty = sc["type"]
    return ty in MAP_TYPES + GFX_TYPES + SVG_TYPES or (ty == "scene_25d" and cuda)


PL_P = {"P": None}                                                 # Paths of this run (brand assets for plate keys)


def _render_plate(sc, kind, key, path, media, P, times=None, log=print):
    """-> plate path (maps never raise: they fall back to the static map)."""
    from kit import depth_25d as DZ
    th = theme()
    if kind == "plates":
        if not PL.have_browser():
            return None
        return SV.render_plate(sc, th, brand_assets(P), path, key, W, H, os.path.join(P.cache, "plates"), times=times, log=log)[1]
    if kind == "maps":
        from kit import maps_3d as M
        return M.render_plate(sc, th, path, key, W, H, os.path.join(P.cache, "maps"), times=times, log=log)[1]
    if kind == "gfx":
        from kit import motion_gfx as G
        if not PL.have_browser():
            return None
        return G.render_plate(sc, th, media, path, key, W, H, os.path.join(P.cache, "gfx"), times=times, log=log,
                              deva=CFG.get("deva_digits"))[1]
    if times is not None:                                          # 2.5D: partial plates are not worth it
        return None
    return DZ.render_plate_gpu(sc, media, P.cache, path, key, W, H, AG.profile(CFG["genre"])["pacing"]["move"], log=log)


def attach_plates(TL, P, media, make=True, log=print):
    """Plates for every map / motion-graphic scene (and, on CUDA, every 2.5D scene):
    1. scenes on the timeline -> full plates (cached by content hash in <work>/cache/<kind>/)
    2. their `prev` copies (dissolves) -> reuse only, never rendered for that alone
    3. cold-open highlight scenes without a full plate -> a partial plate holding exactly the
       frames the highlight shots show (scene['plate_times'])."""
    from kit import depth_25d as DZ
    cuda = DZ._cuda()
    need, opt, cold = [], [], None
    for p in TL["parts"]:
        if p["role"] == "cold":
            cold = p
            continue
        for s in p.get("scenes") or []:
            need.append(s)
            if s.get("prev"):
                opt.append(s["prev"])
    keyed, todo, cached = {}, [], 0
    for sc in need:
        if sc["type"] == "scene_25d" and not cuda and make:     # CPU path: depth once here, not in every worker
            ph = DZ.scene_photo(sc, media)
            if ph:
                try:
                    DZ.estimate_depth(ph, P.cache)
                except Exception as e:                             # noqa: BLE001
                    log("    depth %s: %s" % (os.path.basename(ph), e))
        if not _plate_kind(sc, cuda):
            continue
        kind, key = plate_key(sc, media)
        path = _plate_path(P, kind, key)
        sc["plate_key"] = key
        for c in (path, path.replace(".mp4", "_fb.mp4")):
            if PL.plate_ok(c, key):
                sc["plate"] = keyed[key] = c
                cached += 1
                break
        else:
            todo.append((sc, kind, key, path))
    t0, made = time.time(), 0
    if todo and make:
        log("plates: %d to render, %d cached  (%dx%d -> %s)" % (len(todo), cached, W, H, P.cache))
    for sc, kind, key, path in todo:
        if key in keyed:
            sc["plate"] = keyed[key]
            continue
        if not make:
            continue
        try:
            out = _render_plate(sc, kind, key, path, media, P, log=log)
            if out:
                sc["plate"] = keyed[key] = out
                made += 1
        except Exception as e:                                     # noqa: BLE001
            log("    plate %s (%s) failed: %s -> fallback" % (sc["type"], key, str(e).splitlines()[0][:160]))
    for sc in opt:
        if _plate_kind(sc, cuda):
            k = plate_key(sc, media)[1]
            if k in keyed:
                sc["plate"] = keyed[k]
    if cold:
        times_by = {}
        for s in cold["plan"]["shots"]:
            times_by.setdefault(s["ref"], []).extend(s["lt0"] + j / FPS for j in range(s["f1"] - s["f0"]))
        for ref, times in sorted(times_by.items()):
            sc = cold["reel"][ref]["scene"]
            if not _plate_kind(sc, cuda) or (sc.get("plate") and not sc.get("plate_times")):
                continue
            kind, key = plate_key(sc, media)
            full = _plate_path(P, kind, key)
            got = keyed.get(key) or next((c for c in (full, full.replace(".mp4", "_fb.mp4")) if PL.plate_ok(c, key)), None)
            if got:
                sc["plate"] = got
                sc.pop("plate_times", None)
                continue
            times = sorted(set(round(t, 4) for t in times))
            pk = key + "c" + PL.key_of(times)[:6]
            pp = _plate_path(P, kind, pk)
            got = next((c for c in (pp, pp.replace(".mp4", "_fb.mp4")) if PL.plate_ok(c, pk)), None)
            if not got and make:
                try:
                    got = _render_plate(sc, kind, pk, pp, media, P, times=times, log=log)
                    made += 1 if got else 0
                except Exception as e:                             # noqa: BLE001
                    log("    cold plate %s failed: %s" % (sc["type"], str(e)[:120]))
            if got:
                sc["plate"], sc["plate_times"] = got, times
    if made:
        log("plates: %d rendered in %.0fs" % (made, time.time() - t0))
    elif cached:
        log("plates: %d cached" % cached)


# ====================================================================== frame rendering (workers)
_G = {}


def _init(media, cfg, proj, work):
    global PROJ, P_WORK
    _G["media"] = media
    CFG.clear()
    CFG.update(cfg)
    PROJ, P_WORK = proj, work
    _lang_setup()
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def render_scene(sc, t, f, media, cache):
    """Float RGB frame (output px) of a documentary scene at local time t (before grade)."""
    ty = sc["type"]
    if sc.get("plate"):
        pt = sc.get("plate_times")
        if pt:                                                     # partial plate: nearest stored time
            import bisect
            j = min(len(pt) - 1, bisect.bisect_left(pt, t - 0.5 / FPS))
            img = PL.plate_frame(sc["plate"], j, W, H)
        else:
            img = PL.plate_frame(sc["plate"], int(round(t * FPS)), W, H)
    elif ty == "scene_25d":
        from kit import depth_25d as DZ
        img = DZ.frame(sc, t, media, cache, W, H, AG.profile(CFG["genre"])["pacing"]["move"])
    elif ty in GFX_TYPES:
        from kit import motion_gfx as G
        img = D.render(G.fallback_scene(sc), t, f, media)
    elif ty in SVG_TYPES:
        img = D.render(SV.fallback_scene(sc), t, f, media)
    elif ty in MAP_TYPES:                                          # no plate at all (preview without browser)
        from kit import maps_3d as M
        tmp = os.path.join(cache, "maps", "still_%s.mp4" % PL.key_of(sc.get("p"), round(t, 2), W))
        if not PL.plate_ok(tmp.replace(".mp4", "_fb.mp4"), "still"):
            M.render_fallback(sc, AG.THEMES[CFG["genre"]], tmp, "still", W, H, os.path.join(cache, "maps"), [t])
        img = PL.PlateReader(tmp.replace(".mp4", "_fb.mp4"), W, H).frame(0)
    else:
        img = D.render(sc, t, f, media)
        return img
    a = D.sm(t / 0.25)
    if a < 1 and sc.get("fade_in", True):
        img = img * (0.82 + 0.18 * a)
    return np.ascontiguousarray(img, np.float32)


def _transition(img, sc, k, media, cache):
    """Genre scene transition over the first frames of scene sc (k = frame in the scene)."""
    tr = AG.profile(CFG["genre"])["transition"]
    kind, n = tr["kind"], tr["frames"]
    if kind == "cut" or not n or k >= n or sc.get("lt_off") or sc.get("i", 0) == 0:
        return img
    u = (k + 1) / (n + 1)
    if kind == "dissolve" and sc.get("prev"):
        pv = sc["prev"]
        prev = render_scene(pv, pv["dur"] + k / FPS, pv["f1"] + k, media, cache)
        e = u * u * (3 - 2 * u)
        return prev * (1 - e) + img * e
    if kind == "flash":
        a = 0.55 * (1 - u) ** 1.5
        return img * (1 - a) + a * np.array([1.0, 0.97, 0.92], np.float32)
    if kind == "glitch":
        return _glitch(img, u, sc.get("i", 0) * 31 + k)
    if kind == "dip":
        return img * (0.25 + 0.75 * u)
    return img


def _glitch(img, u, seed):
    """Digital glitch (RGB split + torn slices) fading out as u -> 1."""
    s = int((1 - u) * 18 * W / 1920)
    out = img.copy()
    out[..., 0] = np.roll(img[..., 0], s, axis=1)
    out[..., 2] = np.roll(img[..., 2], -s, axis=1)
    rng = np.random.RandomState(seed)
    for _ in range(6):
        y = rng.randint(0, H - 40)
        h = rng.randint(6, max(8, H // 30))
        out[y:y + h] = np.roll(out[y:y + h], rng.randint(-60, 60) * W // 1920, axis=1)
    out *= 0.85 + 0.15 * u
    return out


def _finish_frame(img, f, caps, t, size, grade_strength=1.0, overlays=None):
    AG.grade(img, CFG["genre"], strength=grade_strength * look("grade"))
    D.doc_finish(img, f, grain=look("grain"), strength=look("finish"))
    c = _cap_at(caps, t)
    if not karaoke() and not overlays:
        if c:
            D.burn_caption(img, c["text"], 0.55 if t - c["t0"] < 3 / FPS else 1.0, D.CAP_Y, size)
        return D.to_u8(img)
    u8 = D.to_u8(img)
    for ov in overlays or []:
        _ov_blit(u8, ov, t)
    if c:
        if karaoke():
            from kit import karaoke as KA
            KA.burn(u8, c, t)
        else:
            D.burn_caption_u8(u8, c["text"], 0.55 if t - c["t0"] < 3 / FPS else 1.0, D.CAP_Y, size)
    return u8


_OVC = {}


def _ov_blit(u8, ov, t):
    """Composite one RGBA overlay frame (subscribe pop-up) onto a uint8 frame (design x/y -> px)."""
    import cv2
    fr = ov.get("frames")
    if not fr:
        return
    d, m = fr
    k = int((t - ov["t0"]) * FPS)
    if k < 0 or k >= m["n"]:
        return
    key = (d, k)
    if key not in _OVC:
        if len(_OVC) > 160:
            _OVC.clear()
        im = cv2.imread(os.path.join(d, "%03d.png" % k), cv2.IMREAD_UNCHANGED)
        _OVC[key] = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA) if im is not None and im.ndim == 3 and im.shape[2] == 4 else None
    im = _OVC[key]
    if im is None:
        return
    s = W / 1920.0
    x, y = int(ov.get("x", 40) * s), int(ov.get("y", 640) * s)
    h, w = min(im.shape[0], H - y), min(im.shape[1], W - x)
    if h <= 0 or w <= 0:
        return
    a = im[:h, :w, 3:4].astype(np.float32) * (1 / 255.0)
    reg = u8[y:y + h, x:x + w].astype(np.float32)
    u8[y:y + h, x:x + w] = (im[:h, :w, :3].astype(np.float32) * a + reg * (1 - a) + 0.5).astype(np.uint8)


def _doc_frames(job):
    sc, caps, media = job["scene"], job["caps"], _G.get("media", {})
    size = CFG["captions"].get("size", 70)
    off = sc.get("lt_off", 0.0)
    for k in range(sc["f1"] - sc["f0"]):
        f = sc["f0"] + k
        t = k / FPS + off
        img = render_scene(sc, t, f, media, job["cache"])
        img = _transition(img, sc, k, media, job["cache"])
        yield _finish_frame(img, f, caps, f / FPS, size, overlays=job.get("overlays"))


def _cold_frames(job):
    media = _G.get("media", {})
    size = CFG["captions"].get("size", 70)
    plan, reel = job["plan"], job["reel"]
    shots = plan["shots"]
    for f in range(job["f0"], job["f1"]):
        s = next((x for x in shots if x["f0"] <= f < x["f1"]), shots[-1])
        dt = (f - s["f0"]) / FPS
        sc = dict(reel[s["ref"]]["scene"], fade_in=False)
        img = render_scene(sc, s["lt0"] + dt, f, media, job["cache"])
        if s.get("sting"):
            yield _finish_frame(np.ascontiguousarray(img, np.float32), f, job["caps"], f / FPS, size)
            continue
        if plan.get("glitch") and s["f0"] > 0 and f - s["f0"] < 4:
            img = _glitch(np.ascontiguousarray(img, np.float32), (f - s["f0"] + 1) / 5.0, s["f0"])
        burst = s.get("burst")
        z = 1 + (0.15 if burst else 0.085) * math.exp(-dt * 13)
        sx, sy = D.kick(dt, 15 if burst else 7, 6)
        img = D._punch(np.ascontiguousarray(img, np.float32), z, sx, sy)
        if burst and dt < 0.09:
            a = 0.42 * (1 - dt / 0.09)
            img *= 1 - a
            img += a * D.fl(D.CREAM)
        b = plan.get("badge") or ["HIGHLIGHTS", ""]
        D._badge(img, f / FPS, plan.get("mont") or plan["dur"], b[0], b[1] if len(b) > 1 else None)
        yield _finish_frame(img, f, job["caps"], f / FPS, size)


_FACE = {}


def _faces(rgb):
    import cv2
    if "c" not in _FACE:
        _FACE["c"] = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml"))
    k = rgb.shape[1] / 640.0
    g = cv2.cvtColor(cv2.resize(rgb, (640, int(rgb.shape[0] / k)), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    fs = _FACE["c"].detectMultiScale(g, 1.1, 5, minSize=(40, 40))
    return [(x * k, y * k, (x + w) * k, (y + h) * k) for x, y, w, h in fs]


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


class ArollComp:
    """Real-face frame: (RVM matte -> virtual studio | v1 abstract backdrop) or the soft-blur
    fallback -> glass callouts (frosted) -> gentle genre grade + light finish -> caption (moved to
    the top when it would cover the face)."""

    def __init__(self, job):
        self.job = job
        self.prev_a = None
        self.face, self.face_k = None, -99
        self.ypos = {}
        self.size = CFG["captions"].get("size", 70)
        self.cos = sorted(job.get("callouts") or [], key=lambda c: c["t0"])
        self.studio = None
        st = CFG.get("studio") or {}
        if job.get("bg") == "matte" and CFG.get("aroll_mode") != "abstract":
            from kit import virtual_studio as VS
            self.studio = VS.studio_for(st.get("preset"), W, H, job.get("studio_photo"), st.get("bokeh", 1.0),
                                        seed=5 if job["role"] == "start" else 6)

    def _track_face(self, u8, k):
        if k - self.face_k < 12 and self.face_k >= 0:
            return self.face
        self.face_k = k
        fs = _faces(u8)
        if fs:
            x0, y0, x1, y1 = max(fs, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
            nb = np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], np.float64)
            self.face = nb if self.face is None else 0.75 * np.asarray(self.face) + 0.25 * nb
        return self.face

    def frame(self, u8, t, k, alpha=None):
        from kit import virtual_studio as VS
        fg = u8.astype(np.float32) * (1 / 255.0)
        if alpha is not None:
            if self.studio is not None:
                img, self.prev_a = self.studio.composite(fg, alpha, t, self.prev_a)
            else:
                bd = D.aroll_backdrop(t, CFG["aroll"].get("topic") or None, None, 1.0,
                                      seed=1 if self.job["role"] == "start" else 2)
                img, self.prev_a = D.matte_composite(fg, alpha, bd, self.prev_a)
        elif self.job.get("bg") == "soft":
            f = self._track_face(u8, k)
            img = D.soft_background(fg, tuple(f) if f is not None else None)
        else:
            img = fg
        for co in self.cos:
            if co["t0"] <= t <= co["t1"]:
                if co["kind"] in D.CALLOUT_TOPIC:                    # v1 drawn callout kinds still work
                    D.draw_callout(img, co, t)
                else:
                    VS.draw_glass_callout(img, co, t, self.job.get("co_frames", {}).get(_co_id(co)), W / 1920.0)
        AG.grade(img, CFG["genre"], strength=0.45 * look("grade"))
        D.doc_finish(img, k, grain=0.012, strength=0.5 * look("finish"))
        u8 = D.to_u8(img)
        c = _cap_at(self.job["caps"], t)
        if c:
            key = (c["t0"], c["text"])
            if karaoke():
                from kit import karaoke as KA
                if key not in self.ypos:
                    hit = any(_overlap(KA.box(c, H, W), fb) > 0.12 for fb in _faces(u8))
                    self.ypos[key] = 0.12 if hit else None
                KA.burn(u8, c, t, self.ypos[key])
                return u8
            if key not in self.ypos:
                box = D.caption_box(c["text"], D.CAP_Y, self.size, px=True)
                hit = any(_overlap(box, fb) > 0.12 for fb in _faces(u8))
                self.ypos[key] = 0.12 if hit else D.CAP_Y
            D.burn_caption_u8(u8, c["text"], 0.55 if t - c["t0"] < 3 / FPS else 1.0, self.ypos[key], self.size)
        return u8


def _co_id(co):
    return "%s|%.2f|%s" % (co.get("side"), co["t0"], json.dumps(co.get("p", {}), sort_keys=True, ensure_ascii=False))


def _aroll_frames(job):
    n, k0 = job["n"], job.get("k0", 0)
    ss = job["t_in"] + k0 / FPS
    cmd = [FFMPEG, "-v", "error", "-ss", "%.3f" % ss, "-i", job["src"], "-t", "%.3f" % (n / FPS + 0.5),
           "-an", "-vf", job["vf"] + ",fps=%d" % FPS, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    mp, msz = None, 0
    if job.get("matte"):
        mw, mh = job["matte_wh"]
        msz = mw * mh
        mp = subprocess.Popen([FFMPEG, "-v", "error", "-i", job["matte"], "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    comp = ArollComp(job)
    sz = W * H * 3
    last = np.zeros((H, W, 3), np.uint8)
    alpha = None
    for k in range(n):
        buf = p.stdout.read(sz)
        if len(buf) == sz:
            last = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        if mp is not None:
            ab = mp.stdout.read(msz)
            if len(ab) == msz:
                alpha = np.frombuffer(ab, np.uint8).reshape(job["matte_wh"][1], job["matte_wh"][0])
        yield comp.frame(last, (k0 + k) / FPS, k0 + k, alpha)
    for q in (p, mp):
        if q is not None:
            q.stdout.close()
            q.wait()


# ====================================================================== RVM (CUDA)
MATTE_VER = "rvm1"
_RVM = {}


def _cuda():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:                                                  # noqa: BLE001
        return False


def _rvm_model(name, device):
    import torch
    if name not in _RVM:
        try:
            m = torch.hub.load("PeterL1n/RobustVideoMatting", name, trust_repo=True)
        except TypeError:
            m = torch.hub.load("PeterL1n/RobustVideoMatting", name)
        _RVM[name] = m.eval().to(device)
    return _RVM[name]


def matte_settings():
    A = CFG.get("aroll") or {}
    on = CFG.get("aroll_mode") in ("studio", "abstract")
    return on, A.get("matte_model", "resnet50"), A.get("matte_width", 1920), A.get("matte_ratio", 0.25)


def _matte_path(P, job):
    _on, model, mw, ratio = matte_settings()
    key = "|".join(map(str, (os.path.basename(job["src"]), os.path.getsize(job["src"]), "%.3f" % job["t_in"], job["k0"],
                             job["n"], model, mw, ratio, MATTE_VER)))
    return os.path.join(P.cache, "matte", "%s_%s_%s.mp4" % (job["role"], job["name"].split("_")[-1],
                                                             hashlib.sha1(key.encode()).hexdigest()[:10]))


def run_rvm(job, out, model_name="resnet50", ratio=0.25, device="cuda", T=12):
    import torch
    mw, mh = job["matte_wh"]
    model = _rvm_model(model_name, device)
    n = job["n"]
    ss = job["t_in"] + job["k0"] / FPS
    dec = subprocess.Popen([FFMPEG, "-v", "error", "-ss", "%.3f" % ss, "-i", job["src"], "-t", "%.3f" % (n / FPS + 0.5),
                            "-an", "-vf", source_vf(job["src"], mw, mh) + ",fps=%d" % FPS, "-f", "rawvideo",
                            "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tmp = out + ".tmp.mp4"
    enc = subprocess.Popen([FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "%dx%d" % (mw, mh),
                            "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "10",
                            "-pix_fmt", "gray", tmp], stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def step(frames, rec):
        x = torch.from_numpy(np.stack(frames)).to(device).permute(0, 3, 1, 2).float().div_(255).unsqueeze(0)
        with torch.inference_mode():
            _fgr, pha, *rec = model(x, *rec, downsample_ratio=ratio)
        return (pha[0, :, 0] * 255).round().clamp_(0, 255).byte().cpu().numpy(), rec

    rec, batch, last, warm = [None] * 4, [], None, True
    sz = mw * mh * 3
    for k in range(n):
        buf = dec.stdout.read(sz)
        if len(buf) == sz:
            last = np.frombuffer(buf, np.uint8).reshape(mh, mw, 3)
        batch.append(last if last is not None else np.zeros((mh, mw, 3), np.uint8))
        if len(batch) == T or k == n - 1:
            if warm:
                _, rec = step(batch, rec)
                warm = False
            al, rec = step(batch, rec)
            enc.stdin.write(al.tobytes())
            batch = []
    dec.stdout.close()
    dec.wait()
    enc.stdin.close()
    err = enc.stderr.read().decode(errors="replace")
    if enc.wait() != 0:
        raise RuntimeError("matte encode failed: " + err[-300:])
    os.replace(tmp, out)
    open(out + ".ok", "w").write("ok")
    return out


def attach_mattes(jobs, P, compute=True, verbose=True):
    on, model, mw, ratio = matte_settings()
    ar = [j for j in jobs if j["kind"] == "aroll"]
    if not ar:
        return
    fb = (CFG.get("aroll") or {}).get("fallback", "soft")
    if CFG.get("aroll_mode") == "original":
        fb = "off"
    if not on:
        for j in ar:
            j["matte"], j["bg"] = None, fb
        if verbose:
            print("A-roll: aroll_mode %s -> no background removal (%s)" % (CFG.get("aroll_mode"), fb))
        return
    cuda = _cuda() if compute else False
    made, cached, t0 = 0, 0, time.time()
    for j in ar:
        j["matte_wh"] = (mw, int(round(mw * 9 / 16)))
        path = _matte_path(P, j)
        if os.path.exists(path) and os.path.exists(path + ".ok"):
            j["matte"], j["bg"] = path, "matte"
            cached += 1
        elif cuda:
            run_rvm(j, path, model, ratio)
            j["matte"], j["bg"] = path, "matte"
            made += 1
            if verbose:
                print("  matte %-18s %4d frames  (%.0fs)" % (j["name"], j["n"], time.time() - t0), flush=True)
        else:
            j["matte"], j["bg"] = None, fb
    if verbose:
        if made or cached:
            print("A-roll: RVM %s mattes %d (%d new, %d cached in %s) -> %s" % (
                model, made + cached, made, cached, os.path.join(P.cache, "matte"),
                "virtual studio " + CFG["studio"]["preset"] if CFG.get("aroll_mode") == "studio" else "abstract backdrop"))
        if any(j["bg"] != "matte" for j in ar):
            print("A-roll: no CUDA here -> %s background for %d chunk(s) (Colab GPU computes the RVM mattes once)"
                  % (fb, sum(1 for j in ar if j["bg"] != "matte")))


def studio_photo(P):
    st = CFG.get("studio") or {}
    cands = []
    if st.get("photo"):
        cands.append(st["photo"] if os.path.isabs(st["photo"]) else os.path.join(P.work, st["photo"]))
    cands += [os.path.join(P.work, n) for n in ("studio_bg.jpg", "studio_bg.jpeg", "studio_bg.png")]
    for c in cands:
        if os.path.exists(c):
            return c
    m = media_index(P).get(st.get("photo") or "_studio_bg") or []
    return m[0] if m else None


def attach_callouts(jobs, P, log=print):
    """Render (or reuse) the RGBA glass-panel frames of every A-roll callout."""
    from kit import motion_gfx as G
    th = theme()
    done = {}
    for j in jobs:
        if j["kind"] != "aroll":
            continue
        j["co_frames"] = {}
        for co in j.get("callouts") or []:
            if co["kind"] in D.CALLOUT_TOPIC:
                continue
            cid = _co_id(co)
            if cid not in done:
                try:
                    done[cid] = G.callout_frames(co, th, P.cache, W / 1920.0, log=log)
                except Exception as e:                             # noqa: BLE001
                    log("  callout panel failed (%s) -> drawn panel" % str(e)[:120])
                    done[cid] = None
            j["co_frames"][cid] = done[cid]


# ====================================================================== audio
def lufs(path):
    return AG.measure(path)[0]


def _wav(path, x):
    from scipy.io import wavfile
    wavfile.write(path, SR, np.clip(x, -1, 1).astype(np.float32))


CTL = 100


def _smooth_db(target, attack=0.08, release=0.6):
    g = np.empty_like(target)
    cur = target[0]
    a_dn, a_up = 1 - np.exp(-1 / (attack * CTL)), 1 - np.exp(-1 / (release * CTL))
    for j, tv in enumerate(target):
        cur += (tv - cur) * (a_dn if tv < cur else a_up)
        g[j] = cur
    return g


def _apply_db(x, db_ctl, i0=0):
    n = len(x)
    tc = (i0 + np.arange(n)) / SR * CTL
    g = 10 ** (np.interp(tc, np.arange(len(db_ctl)), db_ctl) / 20)
    return x * g[:, None].astype(np.float32)


def scene_cues(sc, media=None):
    """Concrete (local t, kind) SFX of a documentary scene for this genre."""
    g = CFG["genre"]
    ty = sc["type"]
    if ty in V1_TYPES:
        sem = list(D.SFX_CUES(sc))
    elif ty in MAP_TYPES:
        from kit import maps_3d as M
        sem = M.cues(sc)
    elif ty == "scene_25d":
        from kit import depth_25d as DZ
        sem = DZ.cues(sc)
    elif ty in SVG_TYPES:
        sem = SV.cues(sc, _BRAND.get("a"))
    else:
        from kit import motion_gfx as G
        sem = G.cues(sc, media)
    return AG.resolve_cues(g, sem)


def sfx_cues(TL, media=None):
    prof = AG.profile(CFG["genre"])
    cues = []
    parts = TL["parts"]
    for k, p in enumerate(parts):
        g = p["g0"] / FPS
        if p["role"] == "cold":
            CS = (CFG.get("cold_open") or {}).get("sfx") or {}
            st = p["plan"].get("sting")
            cues.append((g, "whoosh", "cold"))
            for j, s in enumerate(p["plan"]["shots"]):
                t0 = g + s["f0"] / FPS
                if s.get("sting"):
                    continue
                if j:
                    cues.append((t0 - 0.02, CS.get("cut") or ("shutter" if s.get("burst") else "whoosh_s"), "cold"))
                    if CS.get("tick"):
                        cues.append((t0, "clock_tick", "cold"))
                sc = p["reel"][s["ref"]]["scene"]
                L = (s["f1"] - s["f0"]) / FPS
                for lt, kind in scene_cues(sc, media):
                    if s["lt0"] <= lt < s["lt0"] + L and kind in ("thud", "boom", "chime_s", "pop", "bass_hit", "stinger",
                                                                   "bass_drop", "check", "stamp", "card_slam", "glass_crack",
                                                                   "radar_ping", "phone_buzz", "buzzer"):
                        cues.append((t0 + lt - s["lt0"], kind, "cold"))
            riser = "horror_riser" if CFG["genre"] == "suspense_thriller" else "riser"
            if st:                                             # riser ends exactly where the dead-silence beat starts
                rl = len(AG.sfx(riser, 0)) / SR
                cues.append((g + st["t0"] - rl, riser, "cold"))
                hit = g + st["t0"] + st["silence"]
                cues += [(hit, "bass_drop", "sting"), (hit, "bass_hit", "sting")]
                hb = float(CS.get("heartbeat") or 0)
                tt = g + 0.25
                while hb and tt < g + st["t0"] - rl:
                    cues.append((tt, "heartbeat", ""))
                    tt += hb
            else:
                cues.append((g + max(0.0, p["plan"]["dur"] - 1.75), riser, "cold"))
        elif k > 0 and parts[k - 1]["role"] == "cold" and parts[k - 1]["plan"].get("sting"):
            pass                                               # the drop already hit on the title flash
        elif k > 0 and parts[k - 1]["role"] == "cold":
            cues.append((g, "bass_drop" if CFG["genre"] in ("case_doc", "suspense_thriller") else "subdrop", "cold"))
        elif k > 0:
            cues.append((g - 0.25, prof["scene_sfx"], ""))
        if p["role"] == "middle":
            for sc in p["scenes"]:
                t0 = g + sc["f0"] / FPS
                off = sc.get("lt_off", 0.0)
                L = (sc["f1"] - sc["f0"]) / FPS
                if sc["i"] > 0 and not off and not sc["p"].get("no_whoosh"):
                    cues.append((t0 - (0.6 if prof["scene_sfx"] == "swell" else 0.22), prof["scene_sfx"], ""))
                for lt, kind in scene_cues(sc, media):
                    if off <= lt < off + L:
                        cues.append((t0 + lt - off, kind, ""))
        for ov in p.get("overlays") or []:
            if ov["type"] == "subscribe_popup":
                cues += [(g + ov["t0"] + lt, kind, "") for lt, kind in SV.overlay_cues(ov)]
        for co in p.get("callouts") or []:
            if co["kind"] in D.CALLOUT_TOPIC:
                cues += [(g + t, kind, "callout") for t, kind in D.callout_cues(co)]
            else:
                cues += [(g + co["t0"], AG.CUE_MAP[CFG["genre"]]["slide"] or "whoosh_s", "callout")]
    return sorted((c for c in cues if c[1]), key=lambda c: c[0])


def build_mix(P, TL, media=None):
    """Voice parts EQ'd + levelled to -14 LUFS; genre cold-open bed then one continuous genre
    underscore at -35.5 LUFS under speech / -31 in pauses (VAD ducking, swells at part joins);
    genre SFX palette; master -14 LUFS / -1 dBTP (4x oversampled limiter, measured)."""
    A = CFG["audio"]
    genre = CFG["genre"]
    target = A.get("lufs", -14)
    total_s = TL["total"] / FPS
    n_tot = int(total_s * SR)
    nc = int(total_s * CTL) + 2
    voice = np.zeros((n_tot, 2), np.float32)
    music = np.zeros((n_tot, 2), np.float32)
    fx = np.zeros((n_tot, 2), np.float32)
    speech = np.zeros(nc, bool)
    eq = A.get("voice_chain", "highpass=f=80,lowpass=f=15000,afftdn=nr=6:nf=-35,"
                              "equalizer=f=250:t=q:w=1.0:g=-1.5,equalizer=f=3500:t=q:w=1.2:g=1.5,"
                              "acompressor=threshold=-22dB:ratio=2.5:attack=8:release=180:makeup=2")
    parts, xfs = TL["parts"], TL["xfs"]

    def mark(a, b):
        speech[max(0, int(a * CTL)):max(0, min(nc, int(b * CTL) + 1))] = True

    for k, p in enumerate(parts):
        g0s = p["g0"] / FPS
        need = p["n"] * SR // FPS
        if p["role"] == "cold":
            seg = np.zeros((need, 2), np.float32)
            fd = int(0.008 * SR)
            for pc in p["pieces"]:
                x = load_pcm(pc["src"], pc["a"], pc["b"] - pc["a"], eq)
                if len(x) > 2 * fd:
                    x[:fd] *= np.linspace(0, 1, fd, dtype=np.float32)[:, None]
                    x[-fd:] *= np.linspace(1, 0, fd, dtype=np.float32)[:, None]
                a = int(pc["at"] * SR)
                m = max(0, min(len(x), need - a))
                seg[a:a + m] += x[:m]
                mark(g0s + pc["at"], g0s + pc["at"] + pc["b"] - pc["a"])
        else:
            seg = load_pcm(p["src"], p["t_in"], p["n"] / FPS, eq)
            seg = seg[:need] if len(seg) >= need else np.vstack([seg, np.zeros((need - len(seg), 2), np.float32)])
            for s0, s1 in p["segs"]:
                a, b = max(s0, p["t_in"]), min(s1, p["t_in"] + p["n"] / FPS)
                if b > a:
                    mark(g0s + a - p["t_in"], g0s + b - p["t_in"])
        L = D.lufs_np(seg)
        if np.isfinite(L):
            seg *= 10 ** ((target - L) / 20)
        if k > 0:
            nx = xfs[k - 1] * SR // FPS
            seg[:nx] *= np.sin(np.linspace(0, np.pi / 2, nx)).astype(np.float32)[:, None]
        if k < len(parts) - 1:
            nx = xfs[k] * SR // FPS
            seg[-nx:] *= np.cos(np.linspace(0, np.pi / 2, nx)).astype(np.float32)[:, None]
        i0 = p["g0"] * SR // FPS
        m = min(len(seg), n_tot - i0)
        voice[i0:i0 + m] += seg[:m]
        print("  %-9s voice %5.1f LUFS -> %.0f" % (p["name"], L, target))
    look = int(0.12 * CTL)
    near = speech.copy()
    near[:-look] |= speech[look:]
    cold = _part(TL, "cold")
    amb0 = 0.0
    if cold:
        nxt = parts[1] if len(parts) > 1 else None
        dur = (nxt["g0"] / FPS) if nxt else cold["n"] / FPS
        bed, nb = AG.hype_bed(genre, dur, cold["vend"], seed=A.get("music_seed", 4) + 3)
        Lv = D.lufs_np(bed[:nb])
        Lb = D.lufs_np(bed[nb:]) if len(bed) - nb > SR * 0.5 else D.lufs_np(bed)
        tv, tb = A.get("hype_voice_lufs", -27), A.get("hype_burst_lufs", -18)
        db = np.full(int(dur * CTL) + 2, tv - Lv, np.float32)
        cs = int(cold["vend"] * CTL)
        db[cs:] = tb - Lb
        db[:cs] -= 3.0 * near[:cs]
        db = _smooth_db(db, 0.05, 0.25)
        music[:len(bed)] += _apply_db(bed, db)[:n_tot]
        amb0 = dur - 0.05
    amb_dur = total_s - amb0
    bed = AG.music_bed(genre, amb_dur + 0.1, seed=A.get("music_seed", 4))
    L_bed = D.lufs_np(bed[:int(min(len(bed), 90 * SR))])
    t_sp, t_gap = A.get("music_lufs", -35.5), A.get("music_gap_lufs", -31)
    c0 = int(amb0 * CTL)
    tgt = np.where(near[c0:c0 + int(amb_dur * CTL) + 2], t_sp, t_gap).astype(np.float32)
    tt = np.arange(len(tgt)) / CTL + amb0
    for p in parts[1:]:
        if p["role"] != "cold":
            tb_ = p["g0"] / FPS
            bump = np.clip(1 - np.abs(tt - tb_) / 1.6, 0, 1)
            tgt += (A.get("transition_swell_db", 3.0) * bump * (1 - 0.6 * near[c0:c0 + len(tgt)])).astype(np.float32)
    db = _smooth_db(tgt) - L_bed
    i0 = int(amb0 * SR)
    seg = _apply_db(bed[:n_tot - i0], db)
    m = len(seg)
    fade = np.minimum(1, np.minimum(np.arange(m) / (A.get("music_fade_in", 2.0) * SR), (m - np.arange(m)) / (3.0 * SR)))
    music[i0:i0 + m] += seg * fade[:, None].astype(np.float32)
    sfx_g = 10 ** (A.get("sfx_db", -20) / 20)
    grp = {"cold": 10 ** (A.get("cold_sfx_db", 2) / 20), "callout": 10 ** (A.get("callout_sfx_db", -4) / 20)}
    grp["sting"] = grp["cold"]
    cues = sfx_cues(TL, media)
    cache = {}

    def add_fx(k, t, kind, g):
        ck = (kind, k % 4)
        if ck not in cache:
            cache[ck] = AG.sfx(kind, k % 4).astype(np.float32)
        clip = cache[ck] * (sfx_g * AG.TRIM.get(kind, 1.0) * grp.get(g, 1.0))
        i = int(t * SR)
        if i < 0:
            clip, i = clip[-i:], 0
        m = min(len(clip), n_tot - i)
        if m > 0:
            fx[i:i + m] += clip[:m]
    for k, (t, kind, g) in enumerate(cues):
        if g == "sting":
            continue
        add_fx(k, t, kind, g)
    if cold and cold["plan"].get("sting"):
        st = cold["plan"]["sting"]
        a0 = int((cold["g0"] / FPS + st["t0"]) * SR)
        a1 = a0 + int(st["silence"] * SR)
        r = int(0.004 * SR)
        mend = min(n_tot, int(amb0 * SR))
        cut = np.ones(n_tot, np.float32)
        cut[a0:mend] = 0.0                                         # dead silence, then nothing but the drop
        cut[max(0, a0 - r):a0] = np.linspace(1, 0, min(r, a0), dtype=np.float32)
        fx *= cut[:, None]
        for k, (t, kind, g) in enumerate(cues):
            if g == "sting":
                add_fx(k, t, kind, g)
        mcut = np.ones(n_tot, np.float32)
        mcut[a0:mend] = 0.0
        mcut[max(0, a0 - r):a0] = np.linspace(1, 0, min(r, a0), dtype=np.float32)
        music *= mcut[:, None]
        voice[a0:a1] = 0.0
    bus = voice + music + fx
    Lb = D.lufs_np(bus)
    gain = 10 ** ((target - Lb) / 20)
    pre = os.path.join(P.build, "mix_pre.wav")
    _wav(pre, bus * gain * 0.5)                                        # headroom: the master adds it back
    out = os.path.join(P.build, "mix.wav")
    Lm, TPm = AG.master(pre, out, target, A.get("true_peak", -1.0))
    sp = np.repeat(near, SR // CTL)[:n_tot]
    sp[:int(amb0 * SR)] = False
    vL = D.lufs_np(voice[int(amb0 * SR):] * gain)
    m_sp = D.lufs_np((music * gain)[sp[:len(music)]]) if sp.any() else -np.inf
    gap = np.zeros(len(near), bool)                                    # pauses >= 1.5 s, away from the fades
    k = 0
    while k < len(near):
        if not near[k]:
            j = k
            while j < len(near) and not near[j]:
                j += 1
            if j - k >= 1.5 * CTL:
                gap[k + int(0.7 * CTL):j] = True                       # after the duck release
            k = j
        else:
            k += 1
    gap[:int((amb0 + 2.0) * CTL)] = False
    gap[max(0, len(gap) - int(3.5 * CTL)):] = False
    gs = np.repeat(gap, SR // CTL)[:len(music)]
    m_gap = D.lufs_np((music * gain)[gs]) if gs.sum() > SR else float("nan")
    rep = ["audio levels (BS.1770 integrated)  genre: %s" % genre,
           "  final master       %6.1f LUFS, true peak %.1f dBTP  (target %d LUFS / %.1f dBTP)" % (
               Lm, TPm, target, A.get("true_peak", -1.0)),
           "  voice stem         %6.1f LUFS" % vL,
           "  music under voice  %6.1f LUFS  (%.1f dB below the voice; target %.1f)" % (m_sp, vL - m_sp, t_sp),
           "  music in pauses    %6.1f LUFS  (target %.1f; pauses >= 1.5 s%s)" % (
               m_gap, t_gap, "" if np.isfinite(m_gap) else ": none long enough to measure"),
           "  SFX                %d cues, peak %.1f dBFS" % (len(cues), 20 * np.log10(np.abs(fx * gain).max() + 1e-9))]
    if cold:
        hv = D.lufs_np(music[:int(cold["vend"] * SR)] * gain)
        hb = D.lufs_np(music[int(cold["vend"] * SR):int(amb0 * SR)] * gain)
        rep.append("  cold-open bed      %6.1f LUFS under the hooks, %.1f LUFS in the music-only burst" % (hv, hb))
    txt = "\n".join(rep)
    open(os.path.join(P.build, "audio_levels.txt"), "w").write(txt + "\n")
    print(txt)
    return out


# ====================================================================== encoders / colour (as v1)
ENC = {
    "nvenc": dict(seg=["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "16", "-b:v", "0"],
                  final=["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "19",
                         "-b:v", "12M", "-maxrate", "20M", "-bufsize", "24M", "-spatial-aq", "1", "-profile:v", "high"]),
    "nvenc_legacy": dict(seg=["-c:v", "h264_nvenc", "-preset", "slow", "-cq", "16", "-b:v", "0"],
                         final=["-c:v", "h264_nvenc", "-preset", "slow", "-cq", "19", "-b:v", "12M",
                                "-maxrate", "20M", "-bufsize", "24M", "-profile:v", "high"]),
    "vt": dict(seg=["-c:v", "h264_videotoolbox", "-b:v", "30M", "-profile:v", "high", "-allow_sw", "1"],
               final=["-c:v", "h264_videotoolbox", "-b:v", "14M", "-maxrate", "20M", "-bufsize", "20M",
                      "-profile:v", "high", "-allow_sw", "1"]),
    "x264": dict(seg=["-c:v", "libx264", "-preset", "veryfast", "-crf", "15"],
                 final=["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high"]),
}
ENC_4K = {
    "nvenc": dict(final=["-c:v", "h264_nvenc", "-preset", "p6", "-rc", "vbr", "-cq", "18", "-b:v", "45M",
                         "-maxrate", "60M", "-bufsize", "90M"]),
    "nvenc_legacy": dict(final=["-c:v", "h264_nvenc", "-preset", "slow", "-cq", "18", "-b:v", "45M",
                                "-maxrate", "60M", "-bufsize", "90M"]),
    "vt": dict(seg=["-c:v", "h264_videotoolbox", "-b:v", "80M", "-profile:v", "high", "-allow_sw", "1"],
               final=["-c:v", "h264_videotoolbox", "-b:v", "45M", "-maxrate", "60M", "-bufsize", "90M",
                      "-profile:v", "high", "-allow_sw", "1"]),
}


def enc_args(name, kind):
    if W > 1920:
        v = ENC_4K.get(name, {}).get(kind)
        if v:
            return v
    return ENC[name][kind]


def _enc_ok(args):
    size = "%dx%d" % (W, H) if W > 1920 else "640x360"
    r = subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=%s:r=24" % size, "-frames:v",
                        "8"] + args + ["-pix_fmt", "yuv420p", "-f", "null", "-"], capture_output=True, text=True)
    return r.returncode == 0


def pick_encoder(pref="auto"):
    order = {"auto": ["nvenc", "nvenc_legacy", "vt", "x264"], "nvenc": ["nvenc", "nvenc_legacy", "x264"],
             "vt": ["vt", "x264"], "x264": ["x264"]}[pref]
    if pref == "auto" and not shutil.which("nvidia-smi"):
        order = [o for o in order if not o.startswith("nvenc")]
    if platform.system() != "Darwin":
        order = [o for o in order if o != "vt"]
    for name in order:
        if _enc_ok(enc_args(name, "final")) and _enc_ok(enc_args(name, "seg")):
            return name
    return "x264"


BT709_TAGS = PL.BT709_TAGS
SET_709 = PL.SET_709
TO_709 = PL.TO_709
HDR_TRC = {"smpte2084": "HDR10/PQ", "arib-std-b67": "HLG"}
MATRIX = {"bt709": "bt709", "smpte170m": "bt601", "bt470bg": "bt601", "bt2020nc": "bt2020", "bt2020c": "bt2020"}


def color_info(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=pix_fmt,color_range,color_space,color_transfer,color_primaries,bits_per_raw_sample",
                        "-of", "json", path], capture_output=True, text=True)
    try:
        st = json.loads(r.stdout)["streams"][0]
    except (KeyError, IndexError, ValueError):
        return {}
    pf = st.get("pix_fmt", "")
    st["bits"] = 10 if ("10" in pf or "p010" in pf) else 12 if "12" in pf else 8
    st["hdr"] = HDR_TRC.get(st.get("color_transfer", ""))
    st["tin"] = st.get("color_transfer") if st["hdr"] else None
    wide = "bt2020" in (st.get("color_space", "") + st.get("color_primaries", ""))
    if not st["hdr"] and st["bits"] >= 10 and wide:
        st["hdr"], st["tin"] = "HLG (assumed: 10-bit BT.2020, transfer untagged)", "arib-std-b67"
    return st


def describe_color(ci):
    if not ci:
        return "unknown colour"
    return "%d-bit %s %s/%s/%s %s range" % (ci["bits"], ci["hdr"] or "SDR", ci.get("color_primaries", "?"),
                                            ci.get("color_transfer", "?"), ci.get("color_space", "?"),
                                            "limited" if ci.get("color_range") != "pc" else "full")


_ZSCALE = {}


def has_zscale():
    if "v" not in _ZSCALE:
        r = subprocess.run([FFMPEG, "-hide_banner", "-filters"], capture_output=True, text=True)
        _ZSCALE["v"] = " zscale " in r.stdout
    return _ZSCALE["v"]


def source_vf(path, w, h):
    """source -> SDR BT.709 RGB at w x h (lanczos; HDR tone-mapped with zscale/hable)."""
    ci = color_info(path)
    pre = ""
    if ci.get("hdr"):
        if not has_zscale():
            sys.exit("%s is %s HDR; this ffmpeg has no zscale (libzimg) to tone-map it to SDR BT.709.\n"
                     "Use an ffmpeg built with libzimg (Colab's apt ffmpeg has it) or export the clip as SDR."
                     % (os.path.basename(path), ci["hdr"]))
        pre = ("zscale=tin=%s:pin=bt2020:min=bt2020nc:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
               "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p," % ci["tin"])
        m, rng = "bt709", "tv"
    else:
        m = MATRIX.get(ci.get("color_space", ""), "bt709")
        rng = "pc" if ci.get("color_range") == "pc" else "tv"
    return (pre + "scale=%d:%d:force_original_aspect_ratio=increase:flags=lanczos:in_color_matrix=%s:in_range=%s,"
            "crop=%d:%d" % (w, h, m, rng, w, h))


def _encoder_proc(out, enc):
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
           "-r", str(FPS), "-i", "-", "-vf", TO_709] + enc_args(enc, "seg") + \
          ["-pix_fmt", "yuv420p"] + BT709_TAGS + ["-r", str(FPS), "-an", out]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _code_sig():
    here = os.path.dirname(os.path.abspath(__file__))
    return "|".join("%s:%d" % (f, int(os.path.getmtime(os.path.join(here, f))))
                    for f in ("engine.py", "doc_kit.py", "depth_25d.py", "virtual_studio.py", "audio_genres.py", "plates.py", "karaoke.py",
              "lang.py"))


def _job_hash(job):
    j = {k: v for k, v in job.items() if k not in ("out", "enc", "cache")}
    s = json.dumps(j, sort_keys=True, default=str) + _code_sig() + json.dumps(
        {k: CFG.get(k) for k in ("genre", "captions", "studio", "aroll_mode", "caption_style", "look", "language")},
        sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def run_job(job):
    t0 = time.time()
    out, enc = job["out"], job["enc"]
    gen = {"doc": _doc_frames, "cold": _cold_frames, "aroll": _aroll_frames}[job["kind"]]
    for attempt in (enc, "x264"):
        proc = _encoder_proc(out, attempt)
        try:
            for u8 in gen(job):
                proc.stdin.write(u8.tobytes())
            proc.stdin.close()
            err = proc.stderr.read().decode(errors="replace")
            if proc.wait() == 0:
                open(out + ".ok", "w").write(job["hash"])
                return job["name"], time.time() - t0, attempt
            print("  encoder %s failed on %s: %s" % (attempt, job["name"], err[-300:]), flush=True)
        except BrokenPipeError:
            err = proc.stderr.read().decode(errors="replace")
            print("  encoder %s broke on %s: %s" % (attempt, job["name"], err[-300:]), flush=True)
            proc.wait()
    raise RuntimeError("could not encode " + job["name"])


# ====================================================================== stages: plan / preview / render
def _limits(a):
    if getattr(a, "sample", False):
        s = CFG.get("sample", {})
        return dict(start=s.get("start", 8), end=s.get("end", 7), window=s.get("window", 6.0))
    return None


def stage_plan(a, P):
    TL = build_timeline(P, a.limit, limits=_limits(a), sample=a.sample)
    cold = _part(TL, "cold")
    if cold:
        print("\ncold open %.1fs: hooks (voice %.1fs) + music burst %.1fs, %d cuts from %d highlight scenes" % (
            cold["n"] / FPS, cold["vend"], cold["n"] / FPS - cold["vend"], len(cold["plan"]["shots"]), len(cold["reel"])))
        for h in cold["hooks"]:
            print("  hook: %s" % h)
        print("  reel: " + ", ".join("%s#%s" % (r["scene"]["type"], r["scene"].get("i")) for r in cold["reel"]))
    for role in ("start", "end"):
        p = _part(TL, role)
        if not p:
            continue
        print("\n%s callouts:" % role)
        for co in p.get("callouts") or []:
            c = _cap_at(p["caps"], co["t0"] + 0.2)
            print("  %6.2f-%6.2fs  %-6s %-5s %-30s | %s" % (co["t0"], co["t1"], co["kind"], co["side"],
                                                            (co["p"].get("title") or co["p"].get("value") or "")[:30],
                                                            c["text"] if c else ""))
    for mid in [p for p in TL["parts"] if p["role"] == "middle"]:
        lens = [s["dur"] for s in mid["scenes"]]
        print("\n%s scenes: %d, mean %.1fs, max %.1fs" % (mid["name"], len(lens), np.mean(lens), max(lens)))
        for s in mid["scenes"]:
            cap = _cap_at(mid["caps"], s["f0"] / FPS + 0.4)
            print("  %3d %7.2fs %5.1fs  %-19s %-34s | %s" % (
                s["i"], s["f0"] / FPS, (s["f1"] - s["f0"]) / FPS, s["type"], json.dumps(s["p"], ensure_ascii=False)[:34],
                cap["text"] if cap else ""))
        for o in mid.get("overlays") or []:
            print("  overlay %-16s %7.2f-%6.2fs" % (o["type"], o["t0"], o["t1"]))
    if not getattr(a, "sample", False):
        print("\nchapters (final-video times):")
        for t, lab in chapters(TL):
            print("  %d:%02d %s" % (int(t // 60), int(t % 60), lab))
    return TL


def stage_plates(a, P):
    TL = build_timeline(P, a.limit, limits=_limits(a), sample=a.sample, verbose=False)
    attach_plates(TL, P, media_index(P))
    return TL


def _jobs(TL, P, enc, mattes=True):
    jobs = []
    chunk = int((CFG.get("aroll") or {}).get("chunk_s", 8) * FPS)
    sp = studio_photo(P) if CFG.get("aroll_mode") == "studio" else None
    for p in TL["parts"]:
        role = p["role"]
        if role == "middle":
            attach_overlays(p, P)
            for sc in p["scenes"]:
                caps = [c for c in p["caps"] if c["t1"] > sc["f0"] / FPS and c["t0"] < sc["f1"] / FPS]
                ovs = [o for o in p.get("overlays") or [] if o.get("frames") and o["t1"] > sc["f0"] / FPS and o["t0"] < sc["f1"] / FPS]
                jobs.append(dict(kind="doc", part=p["name"], name="%s_scene_%03d" % (p["name"], sc["i"]), scene=sc, caps=caps,
                                 overlays=ovs,
                                 cost=sc["dur"] * (0.6 if sc["type"] == "scene_25d" and not sc.get("plate") else 0.25)))
        elif role == "cold":
            step = 2 * FPS
            for k, f0 in enumerate(range(0, p["n"], step)):
                f1 = min(p["n"], f0 + step)
                caps = [c for c in p["caps"] if c["t1"] > f0 / FPS and c["t0"] < f1 / FPS]
                jobs.append(dict(kind="cold", part="cold", name="cold_%02d" % k, f0=f0, f1=f1, plan=p["plan"],
                                 reel=p["reel"], caps=caps, cost=(f1 - f0) / FPS * 0.3))
        else:
            vf = source_vf(p["src"], W, H)
            for k, k0 in enumerate(range(0, p["n"], chunk)):
                n = min(chunk, p["n"] - k0)
                t0, t1 = k0 / FPS, (k0 + n) / FPS
                jobs.append(dict(kind="aroll", part=p["name"], role=role, name="aroll_%s_%02d" % (role, k), src=p["src"],
                                 vf=vf, t_in=p["t_in"], k0=k0, n=n, studio_photo=sp,
                                 caps=[c for c in p["caps"] if c["t1"] > t0 and c["t0"] < t1],
                                 callouts=[co for co in p.get("callouts") or [] if co["t1"] > t0 and co["t0"] < t1],
                                 cost=n / FPS * 0.2))
    attach_mattes(jobs, P, compute=mattes)
    attach_callouts(jobs, P)
    for j in jobs:
        j["res"] = "%dx%d" % (W, H)
        j["cache"] = P.cache
        j["hash"] = _job_hash(j)
        j["out"] = os.path.join(P.build, _seg_dir(), j["name"] + ".mp4")
        j["enc"] = enc
    os.makedirs(os.path.join(P.build, _seg_dir()), exist_ok=True)
    return jobs


def attach_overlays(part, P, log=print):
    """RGBA frames of every pop-up overlay of a documentary part (rendered once, cached)."""
    for ov in part.get("overlays") or []:
        if ov.get("frames") or ov["type"] != "subscribe_popup":
            continue
        try:
            ov["frames"] = SV.overlay_frames(ov, brand_assets(P), P.cache, W / 1920.0, log=log)
        except Exception as e:                                     # noqa: BLE001
            log("  overlay %s failed (%s) -> skipped" % (ov["type"], str(e)[:120]))
            ov["frames"] = None


def _seg_dir():
    return "seg" if W <= 1920 else "seg_4k"


def _pool(a, media):
    kw = dict(max_workers=a.jobs, initializer=_init, initargs=(media, dict(CFG), PROJ, P_WORK))
    if W > 1920 and sys.version_info >= (3, 11):
        kw["max_tasks_per_child"] = 4
    return ProcessPoolExecutor(**kw)


def _src_size(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:stream_side_data=rotation", "-of", "json", path], capture_output=True, text=True)
    try:
        st = json.loads(r.stdout)["streams"][0]
        w, h = st["width"], st["height"]
        rot = abs(int(next((d.get("rotation", 0) for d in st.get("side_data_list", [])), 0)))
        return (h, w) if rot in (90, 270) else (w, h)
    except (KeyError, IndexError, ValueError):
        return None


def stage_matte(a, P):
    TL = build_timeline(P, a.limit, verbose=False, limits=_limits(a), sample=a.sample)
    _jobs(TL, P, "x264", mattes=True)


def stage_render(a, P):
    TL = build_timeline(P, a.limit, limits=_limits(a), sample=a.sample)
    enc = pick_encoder(a.encoder)
    print("output %dx%d  encoder: %s  jobs: %d  genre: %s  aroll: %s" % (W, H, enc, a.jobs, CFG["genre"], CFG["aroll_mode"]))
    for p in TL["parts"]:
        if p.get("src") and p.get("video") and p["role"] in ("start", "end"):
            sz = _src_size(p["src"])
            if sz:
                how = "native" if sz == (W, H) else "downscaled (lanczos)" if sz[0] >= W and sz[1] >= H else "upscaled (lanczos)"
                ci = color_info(p["src"])
                print("  %-6s source %dx%d -> %dx%d %s; %s -> %s" % (
                    p["role"], sz[0], sz[1], W, H, how, describe_color(ci),
                    "tone-mapped (zscale/hable) to SDR BT.709" if ci.get("hdr") else "SDR BT.709 (no tone-map needed)"))
    media = media_index(P)
    attach_plates(TL, P, media)
    jobs = _jobs(TL, P, enc)
    todo = [j for j in jobs if a.force or not (os.path.exists(j["out"]) and os.path.exists(j["out"] + ".ok")
                                               and open(j["out"] + ".ok").read() == j["hash"])]
    print("segments: %d (%d cached)" % (len(jobs), len(jobs) - len(todo)))
    t0 = time.time()
    if todo:
        todo.sort(key=lambda j: -j["cost"])
        with _pool(a, media) as ex:
            futs = [ex.submit(run_job, j) for j in todo]
            for k, fu in enumerate(as_completed(futs)):
                name, dt, used = fu.result()
                print("  [%3d/%d] %-24s %6.1fs %s  (elapsed %.0fs)" % (k + 1, len(todo), name, dt, used, time.time() - t0),
                      flush=True)
    print("audio mix ...")
    mix = build_mix(P, TL, media)
    sfx4 = "" if W <= 1920 else "_4k"
    ins = []
    for p in TL["parts"]:
        lst = os.path.join(P.build, "%s.txt" % p["name"])
        open(lst, "w").write("".join("file '%s'\n" % j["out"] for j in jobs if j["part"] == p["name"]))
        mp4 = os.path.join(P.build, "part_%s%s.mp4" % (p["name"], sfx4))
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", mp4], check=True)
        ins.append(mp4)
    N = len(ins)
    trans = {"fade": "fade", "fadeblack": "fadeblack", "dissolve": "dissolve"}.get(TL.get("xfade_kind"), "fade")
    fc = "".join("[%d:v]settb=AVTB,fps=%d,format=yuv420p[v%d];" % (i, FPS, i) for i in range(N))
    if N == 1:
        fc += "[v0]format=yuv420p,%s[v]" % SET_709
    prev = "v0"
    for i in range(1, N):
        out_l = "v" if i == N - 1 else "x%d" % i
        tail = ",format=yuv420p," + SET_709 if i == N - 1 else ""
        kind = "fade" if TL["parts"][i - 1]["role"] == "cold" else trans
        fc += "[%s][v%d]xfade=transition=%s:duration=%.4f:offset=%.4f%s[%s]%s" % (
            prev, i, kind, TL["xfs"][i - 1] / FPS, TL["parts"][i]["g0"] / FPS, tail, out_l, ";" if i < N - 1 else "")
        prev = out_l
    tmp = os.path.join(P.build, "final_tmp.mp4")
    cmd = [FFMPEG, "-v", "error", "-stats", "-y"]
    for i in ins:
        cmd += ["-i", i]
    cmd += ["-i", mix, "-filter_complex", fc, "-map", "[v]", "-map", "%d:a" % N]
    for attempt in (enc, "x264"):
        r = subprocess.run(cmd + enc_args(attempt, "final") + ["-pix_fmt", "yuv420p"] + BT709_TAGS +
                           ["-r", str(FPS), "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-shortest",
                            "-movflags", "+faststart", tmp])
        if r.returncode == 0:
            break
        print("final encode with %s failed, retrying with libx264" % attempt)
    else:
        sys.exit("final encode failed")
    slug = CFG["slug"]
    if a.sample:
        out = os.path.join(P.work, "%s_preview_%s.mp4" % (slug, "4k" if W > 1920 else "1080p"))
    else:
        out = P.final if W <= 1920 else P.final.replace(".mp4", "_4k.mp4")
        if a.limit:
            out = out.replace(".mp4", "_test%gs.mp4" % a.limit)
    shutil.move(tmp, out)
    d = probe_dur(out)
    print("\nDONE %s  (%.1fs, %.1f MB, %.0fs wall)" % (out, d, os.path.getsize(out) / 1e6, time.time() - t0))
    if not a.sample:
        write_credits(P, TL)
        write_chapters(P, TL)
    return out


def _still_img(job):
    import cv2
    media = _G.get("media", {})
    size = CFG["captions"].get("size", 70)
    if job["kind"] == "doc":
        sc = job["scene"]
        k = min(sc["f1"] - sc["f0"] - 1, int((sc["f1"] - sc["f0"]) * 0.62))
        f = sc["f0"] + k
        img = render_scene(sc, k / FPS + sc.get("lt_off", 0.0), f, media, job["cache"])
        u8 = _finish_frame(img, f, job["caps"], f / FPS, size, overlays=job.get("overlays"))
        lab = "%d %.1fs %s" % (sc["i"], sc["f0"] / FPS, sc["type"])
    elif job["kind"] == "cold":
        f = job["f"]
        g = _cold_frames(dict(job, f0=f, f1=f + 1))
        u8 = next(g)
        lab = "cold %.1fs %s" % (f / FPS, job["what"])
    else:
        cj, t = job["chunk"], job["t"]
        raw = subprocess.run([FFMPEG, "-v", "error", "-ss", "%.3f" % (cj["t_in"] + t), "-i", cj["src"], "-frames:v", "1",
                              "-vf", cj["vf"], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        u8 = np.frombuffer(raw, np.uint8)[:W * H * 3].reshape(H, W, 3) if len(raw) >= W * H * 3 else np.zeros((H, W, 3), np.uint8)
        u8 = ArollComp(cj).frame(u8, t, 0, _matte_frame(cj, t))
        lab = "%s %.1fs %s %s" % (cj["role"], t, cj.get("bg", ""), job.get("what", ""))
    return lab, cv2.resize(u8, (384, 216), interpolation=cv2.INTER_AREA), u8 if job.get("keep") else None


def _matte_frame(job, t):
    if not job.get("matte"):
        return None
    mw, mh = job["matte_wh"]
    k = int(round(t * FPS)) - job["k0"]
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", job["matte"], "-vf", "select=eq(n\\,%d)" % max(0, k), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8)[:mw * mh].reshape(mh, mw) if len(raw) >= mw * mh else None


def _still_plates(TL, P, media):
    """Preview: a one-frame plate per map / gfx scene without a full plate (fast)."""
    th = theme()
    for sc in _all_scenes(TL):
        if (sc.get("plate") and not sc.get("plate_times")) or sc["type"] not in MAP_TYPES + GFX_TYPES + SVG_TYPES:
            continue
        k = min(sc["f1"] - sc["f0"] - 1, int((sc["f1"] - sc["f0"]) * 0.62)) if "f1" in sc else int(sc["dur"] * FPS * 0.62)
        t = k / FPS + sc.get("lt_off", 0.0)
        kind, key = plate_key(sc, media)
        key = key + "_s%d" % int(t * FPS)
        path = os.path.join(P.cache, "preview", "%s_%s.mp4" % (key, W))
        if PL.plate_ok(path, key) or PL.plate_ok(path.replace(".mp4", "_fb.mp4"), key):
            sc["plate"] = path if os.path.exists(path) else path.replace(".mp4", "_fb.mp4")
            sc["plate_times"] = [t]
            continue
        try:
            if kind == "maps":
                from kit import maps_3d as M
                _how, out = M.render_plate(sc, th, path, key, W, H, os.path.join(P.cache, "maps"), times=[t])
            elif kind == "plates" and PL.have_browser():
                _how, out = SV.render_plate(sc, th, brand_assets(P), path, key, W, H, os.path.join(P.cache, "plates"), times=[t])
            elif kind == "plates":
                continue
            elif PL.have_browser():
                from kit import motion_gfx as G
                _how, out = G.render_plate(sc, th, media, path, key, W, H, os.path.join(P.cache, "gfx"), times=[t],
                                           deva=CFG.get("deva_digits"))
            else:
                continue
            sc["plate"], sc["plate_times"] = out, [t]
        except Exception as e:                                         # noqa: BLE001
            print("  preview still %s failed: %s" % (sc["type"], str(e)[:120]))


def stage_preview(a, P):
    import cv2
    TL = build_timeline(P, a.limit, limits=_limits(a), sample=a.sample)
    media = media_index(P)
    attach_plates(TL, P, media, make=False)
    _still_plates(TL, P, media)
    alljobs = _jobs(TL, P, "x264", mattes=True)
    jobs = []
    for p in TL["parts"]:
        if p["role"] == "middle":
            for sc in p["scenes"]:
                s2 = dict(sc)
                caps = [c for c in p["caps"] if c["t1"] > sc["f0"] / FPS and c["t0"] < sc["f1"] / FPS]
                ovs = [o for o in p.get("overlays") or [] if o.get("frames") and o["t1"] > sc["f0"] / FPS and o["t0"] < sc["f1"] / FPS]
                jobs.append(dict(kind="doc", scene=s2, caps=caps, keep=a.stills, cache=P.cache, overlays=ovs))
        elif p["role"] == "cold":
            for s in p["plan"]["shots"][::2]:
                jobs.append(dict(kind="cold", f=(s["f0"] + s["f1"]) // 2, plan=p["plan"], reel=p["reel"], caps=p["caps"],
                                 what=p["reel"][s["ref"]]["scene"]["type"], keep=a.stills, cache=P.cache))
        else:
            chunks = [j for j in alljobs if j["kind"] == "aroll" and j["role"] == p["role"]]
            times = [(co["t0"] + min(1.6, 0.5 * (co["t1"] - co["t0"])), "%s %s" % (co["kind"], co["side"]))
                     for co in p.get("callouts") or []]
            times = times or [(p["n"] / FPS * fr, "") for fr in (0.2, 0.5, 0.8)]
            for t, what in times:
                cj = next((j for j in chunks if j["k0"] <= t * FPS < j["k0"] + j["n"]), None)
                if cj:
                    jobs.append(dict(kind="aroll", chunk=cj, t=t, what=what, keep=a.stills))
    t0 = time.time()
    with _pool(a, media) as ex:
        res = list(ex.map(_still_img, jobs))
    tiles = []
    sd = os.path.join(P.work, "stills")
    if a.stills:
        os.makedirs(sd, exist_ok=True)
    for k, (lab, im, full) in enumerate(res):
        im = im.copy()
        cv2.rectangle(im, (0, 0), (384, 22), (23, 11, 8), -1)
        lab = re.sub(r"[^\x20-\x7e]+", "", lab).replace("  ", " ")      # cv2 draws ASCII only
        cv2.putText(im, lab[:44], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 234, 214), 1, cv2.LINE_AA)
        tiles.append(im)
        if full is not None:
            cv2.imwrite(os.path.join(sd, "%03d.jpg" % k), cv2.cvtColor(full, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(P.sheet, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("preview sheet: %s  (%d stills, %.0fs)" % (P.sheet, len(res), time.time() - t0))


# ====================================================================== credits
FREE_SKIP = re.compile(r"^(public domain|pd|cc0|no restrictions)", re.I)


def compact_credits(media_credit_lines, map_styles, captures=(), limit=1500):
    """Deduplicated, YouTube-ready credits (< limit chars), CC0 / public domain omitted."""
    from kit import maps_3d as M
    by_lic, pexels, shots = {}, [], []
    for ln in media_credit_lines:
        parts = [x.strip() for x in ln.split("|")]
        if len(parts) < 4:
            continue
        f, _title, author, lic = parts[:4]
        author = re.sub(r"\s+", " ", re.sub(r"\(.*?\)", "", author)).strip(" ,;")[:40] or "unknown"
        if f.startswith("px_"):
            if author not in pexels:
                pexels.append(author)
        elif f.startswith("cap_") or "screenshot of" in ln:
            u = re.search(r"https?://\S+", ln)
            if u and u.group(0) not in shots:
                shots.append(u.group(0))
        elif f.startswith("wm_") and not FREE_SKIP.match(lic):
            by_lic.setdefault(lic, [])
            if author not in by_lic[lic]:
                by_lic[lic].append(author)
    lines = []
    for lic, authors in sorted(by_lic.items()):
        lines.append("Photos (Wikimedia Commons, %s): %s" % (lic, ", ".join(authors)))
    if pexels:
        lines.append("Stock video (Pexels): " + ", ".join(pexels))
    mc = []
    for st in sorted(set(map_styles)):
        for c in M.CREDITS.get(st, []):
            if c not in mc:
                mc.append(c)
    lines += mc
    if shots:
        lines.append("Screenshots (commentary/education): " + ", ".join(shots))
    lines.append("Music & sound design: original, generated for this video.")
    txt = "\n".join(lines)
    k = 0
    while len(txt) > limit and k < 40:                                # shorten the longest author lists first
        i = max(range(len(lines)), key=lambda j: len(lines[j]))
        head, _, names = lines[i].partition(": ")
        nm = names.split(", ")
        if len(nm) <= 2:
            lines[i] = lines[i][:max(60, len(lines[i]) - (len(txt) - limit) - 3)] + "..."
        else:
            more = re.search(r"\+(\d+) more$", nm[-1])
            extra = (int(more.group(1)) if more else 0) + 1
            nm = [x for x in nm if not x.startswith("+")][:-1] + ["+%d more" % extra]
            lines[i] = head + ": " + ", ".join(nm)
        txt = "\n".join(lines)
        k += 1
    return txt[:limit]


def write_credits(P, TL=None):
    cp = os.path.join(P.media, "credits.txt")
    lines = open(cp, encoding="utf-8").read().splitlines() if os.path.exists(cp) else []
    styles = set()
    for b in CFG.get("beats", []):
        if b.get("type") in MAP_TYPES:
            styles.add((b.get("p") or {}).get("style", "satellite_3d"))
    if TL:
        for sc in _all_scenes(TL):
            if sc["type"] in MAP_TYPES and str(sc.get("plate", "")).endswith("_fb.mp4"):
                styles.add("fallback")
    txt = compact_credits(lines, styles)
    out = os.path.join(P.work, "credits.txt")
    open(out, "w", encoding="utf-8").write(txt + "\n")
    print("credits for the YouTube description (%d chars): %s" % (len(txt), out))
    return out


def stage_credits(a, P):
    write_credits(P)


def chapters(TL):
    """[(seconds in the final video, label)]: 0:00 intro, every chapter_title / chapter_hit scene, every beat with
    a "chapter" label; entries closer than 10 s to the previous one are dropped (YouTube's minimum)."""
    out = [(0.0, CFG.get("chapter_intro") or "Intro")]
    for mid in [p for p in TL["parts"] if p["role"] == "middle"][:1]:
        g = mid["g0"] / FPS
        for sc in mid["scenes"]:
            lab = sc.get("chapter")
            if not lab and sc["type"] in ("chapter_title", "chapter_hit"):
                p = sc.get("p") or {}
                lab = " · ".join(str(x) for x in (p.get("kicker"), p.get("title")) if x)
            if lab and g + sc["f0"] / FPS - out[-1][0] >= 10:
                out.append((g + sc["f0"] / FPS, lab))
    return out


def write_chapters(P, TL):
    rows = chapters(TL)
    txt = "\n".join("%d:%02d %s" % (int(t // 60), int(t % 60), lab) for t, lab in rows)
    out = os.path.join(P.work, "chapters.txt")
    open(out, "w", encoding="utf-8").write(txt + "\n")
    print("YouTube chapters (%d): %s" % (len(rows), out))
    return out


# ====================================================================== cli helpers
def set_res(res):
    global W, H
    W, H = D.set_res(res)


def _avail_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except ImportError:
        pass
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 2 ** 20
    except OSError:
        pass
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30 * 0.5
    except (ValueError, OSError):
        return 8.0


def safe_jobs(req, res):
    per = 2.8 if res == "4k" else 1.2
    cpu = os.cpu_count() or 4
    mem_cap = max(1, int((_avail_gb() - 1.5) / per))
    n = min(req or cpu, mem_cap)
    if req and n < req:
        print("--jobs %d -> %d: %.1f GB free RAM at %s (~%.1f GB per worker)" % (req, n, _avail_gb(), res, per))
    return n


STAGES = ("transcribe", "align", "check_sync", "fetch", "plates", "matte", "plan", "preview", "render", "credits")
