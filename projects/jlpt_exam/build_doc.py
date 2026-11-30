#!/usr/bin/env python3
"""jlpt_exam: [cold open] -> [starting video] -> [documentary on the voiceover] -> [ending video], 24 fps.

Stages (run in order; each one resumes / reuses what is already on disk):
  transcribe   GPU faster-whisper (Colab) or local whisper.cpp (Mac) on the 3 sources, then `align`.
               start_transcript.txt / end_transcript.txt are created ONCE from whisper and never
               overwritten afterwards (whisper's own text: transcripts/<role>_whisper.txt)
  align        script.txt / your transcripts -> word timing, locked to the real voice (VAD), with
               optional pins from align_pins.json; then `check_sync`
  check_sync   voice (VAD + whisper) vs final captions for start / middle / end ->
               aligned/sync_audit.txt + .json, a short WAV per flagged moment (build/sync_clips/)
  fetch        free real media (Wikimedia Commons, optional Pexels, Playwright captures)
  matte        RobustVideoMatting (CUDA) alpha mattes for the A-roll, cached in <work>/cache/matte
               (render/preview run it automatically when doc.json "aroll_bg_remove" is true)
  plan         print the timeline: cold-open shots, A-roll callouts, scenes, captions
  preview      stills of the cold open, A-roll callouts and every scene -> <work>/preview_sheet.png
  render       parallel frames + GPU encode + crossfades + -14 LUFS mix -> <work>/jlpt_exam_final.mp4

  python projects/jlpt_exam/build_doc.py <stage> [--work DIR] [--build DIR] [--jobs N]
        [--res 1080p|4k] [--encoder auto|nvenc|vt|x264] [--sample] [--limit SEC] [--force]

--work   folder holding starting.MOV / ending.MOV / the voiceover (default: this folder;
         Colab: /content/drive/MyDrive/claude_video_media/jlpt_exam).  Outputs land here.
--build  scratch folder for segments (default <work>/build; Colab: /content/jlpt_build).
--sample ~45 s check render: whole cold open + first 15 s of start + 15 s of middle + first 10 s
         of end -> <work>/jlpt_exam_preview_<1080p|4k>.mp4
--limit  quick test: only the first SEC seconds of each recorded part.
--res    1080p (default) or 4k = native 3840x2160: cards/text/photos drawn at 4K density, 4K
         sources kept native (1080p sources upscaled with lanczos), NVENC 45 Mb/s VBR, output
         <work>/jlpt_exam_final_4k.mp4.  `fetch --res 4k` upgrades photos to 3840-px thumbnails.
Colour: everything is delivered SDR BT.709 (tv range, tagged); HDR sources are tone-mapped.
Scene beats, cold open, callouts, media queries, levels and captions live in doc.json.
"""
import argparse
import glob
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

from kit.raster import FFMPEG, FFPROBE                       # noqa: E402
from kit import doc_kit as D                                 # noqa: E402
from kit import align_text as AL                             # noqa: E402

FPS = D.FPS
W, H = D.OW, D.OH              # OUTPUT pixels (1920x1080 or 3840x2160; set by --res / DOC_RES)
SR = D.SR
CFG = json.load(open(os.path.join(HERE, "doc.json"), encoding="utf-8"))
SCRIPT = os.path.join(HERE, "script.txt")
ROLES = ("start", "middle", "end")            # recorded parts (ASR / alignment)
PARTS = ("cold", "start", "middle", "end")    # timeline order
MEDIA_EXT = {".mov", ".mp4", ".m4v", ".mkv", ".webm", ".m4a", ".wav", ".mp3", ".aac", ".flac", ".ogg"}


# ====================================================================== paths / sources
class Paths:
    def __init__(self, work, build):
        self.work = os.path.abspath(work)
        self.build = os.path.abspath(build or os.path.join(self.work, "build"))
        self.tr = os.path.join(self.work, "transcripts")
        self.al = os.path.join(self.work, "aligned")
        self.media = os.path.join(self.work, "media")
        self.cache = os.path.join(self.work, "cache")
        self.final = os.path.join(self.work, CFG.get("output", "jlpt_exam_final.mp4"))
        self.sheet = os.path.join(self.work, "preview_sheet.png")
        self.pins = os.path.join(self.work, "align_pins.json")
        self.audit_json = os.path.join(self.al, "sync_audit.json")
        self.audit_txt = os.path.join(self.al, "sync_audit.txt")
        self.clips = os.path.join(self.build, "sync_clips")
        for d in (self.build, self.tr, self.al):
            os.makedirs(d, exist_ok=True)

    def transcript_txt(self, role):
        return os.path.join(self.work, "%s_transcript.txt" % role)

    def whisper_txt(self, role):
        return os.path.join(self.tr, "%s_whisper.txt" % role)


def read_text(path):
    """UTF-8 text with any BOM removed (files edited in Google Docs / Notepad start with one)."""
    return open(path, encoding="utf-8-sig").read().replace("\ufeff", "")


def find_sources(P):
    out = {}
    for role in ROLES:
        hits = []
        for pat in CFG["sources"][role]:
            hits += [p for p in glob.glob(os.path.join(P.work, pat)) if os.path.isfile(p)]
        hits = [h for h in hits if not os.path.basename(h).startswith(("jlpt_exam_final", "mix"))
                and os.path.splitext(h)[1].lower() in MEDIA_EXT]
        out[role] = sorted(set(hits))[0] if hits else None
    missing = [r for r in ROLES if not out[r]]
    if missing:
        sys.exit("missing source(s) %s in %s  (patterns in doc.json 'sources')" % (missing, P.work))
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
def _prompt(role):
    return CFG.get("asr_prompt", {}).get(role, "")


def asr_faster_whisper(path, role, model_cache={}):
    from faster_whisper import WhisperModel
    if "m" not in model_cache:
        name = CFG.get("asr_model", "large-v3-turbo")
        try:
            model_cache["m"] = WhisperModel(name, device="cuda", compute_type="float16")
        except Exception as e:                                         # noqa: BLE001
            print("  CUDA unavailable (%s) -> CPU int8 (slow)" % e)
            model_cache["m"] = WhisperModel(name, device="cpu", compute_type="int8")
    segs, info = model_cache["m"].transcribe(path, language="ne", word_timestamps=True, beam_size=5,
                                             vad_filter=True, initial_prompt=_prompt(role) or None,
                                             condition_on_previous_text=False)
    words = []
    for s in segs:
        for w in s.words or []:
            if w.word.strip():
                words.append(dict(w=w.word.strip(), t0=round(w.start, 3), t1=round(w.end, 3),
                                  p=round(w.probability, 3)))
    return words


def asr_whisper_cpp(path, P, role):
    """Mac fallback: the whisper.cpp build in ~/.cache/whisper.cpp (large-v3-turbo q5_0)."""
    home = os.path.expanduser("~/.cache/whisper.cpp")
    exe = os.path.join(home, "build", "bin", "whisper-cli")
    model = os.path.join(home, "models", "ggml-large-v3-turbo-q5_0.bin")
    if not (os.path.exists(exe) and os.path.exists(model)):
        sys.exit("no faster-whisper and no whisper.cpp: pip install faster-whisper (Colab)")
    wav = os.path.join(P.build, "asr_%s.wav" % role)
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", wav], check=True)
    base = os.path.join(P.build, "asr_%s" % role)
    subprocess.run([exe, "-m", model, "-l", "ne", "-t", str(os.cpu_count() or 4), "-ml", "1", "-sow", "-oj",
                    "-of", base, "-f", wav], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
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
    for role in ROLES:
        out = os.path.join(P.tr, "%s.words.json" % role)
        if os.path.exists(out) and not a.force:
            print("  %-6s cached  %s" % (role, os.path.relpath(out, P.work)))
            continue
        t0 = time.time()
        words = asr_faster_whisper(src[role], role) if eng == "faster-whisper" else asr_whisper_cpp(src[role], P, role)
        json.dump(dict(source=os.path.basename(src[role]), engine=eng, words=words), open(out, "w"),
                  ensure_ascii=False, indent=0)
        print("  %-6s %4d words  %.1fs  %s" % (role, len(words), time.time() - t0, os.path.basename(src[role])))
    stage_align(a, P)


def _asr(P, role):
    p = os.path.join(P.tr, "%s.words.json" % role)
    if not os.path.exists(p):
        sys.exit("no transcript for %s: run the `transcribe` stage first" % role)
    return [(w["w"], w["t0"], w["t1"]) for w in json.load(open(p, encoding="utf-8"))["words"]]


def _lines_from_asr(asr, gap=0.7):
    """Whisper words -> readable lines (break on pauses / sentence ends) for the editable file."""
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
    """Your start/end transcript is the source of truth: it is created from whisper only when it
    does not exist yet (exclusive create, so a file that appears meanwhile is never replaced) and
    never written again.  Whisper's raw text always goes to transcripts/<role>_whisper.txt."""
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
    """Energy-VAD speech segments of a source (seconds in that file), cached next to the
    alignment (keyed by file name + size + VAD version)."""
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
    """(first, last) second of real speech in a clip: whisper's extent, widened to the voice
    segments it falls in (camera noise before / after is ignored)."""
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
    if segs:                                       # whisper often stamps the first word at 0.0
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
    for role in ROLES:
        asr = _asr(P, role)
        segs = voice_segments(P, role, src[role])
        if role == "middle":
            words, secs = AL.script_words(read_text(SCRIPT))
        else:
            ensure_transcript(P, role, asr)
            words, secs = AL.script_words(read_text(P.transcript_txt(role)))
        pins, bad = AL.resolve_pins(words, pins_all.get(role))
        for b in bad:
            print("  %s: %s" % (role, b))
        span = None if role == "middle" else speech_span(asr, segs)
        al = AL.align(words, asr, vad=segs, pins=pins, span=span)
        cov, span = AL.coverage(al)
        json.dump(dict(words=al, sections=secs, coverage=cov, span=span, pins=pins), open(os.path.join(P.al, "%s.json" % role), "w"),
                  ensure_ascii=False, indent=0)
        sp = [w for w in al if w["spoken"]]
        print("%-6s %4d words, %3.0f %% matched to the voice, spoken %.1f-%.1f s, %d pins, voice %.0f s in %d segments%s"
              % (role, len(words), cov * 100, span[0], span[1], len(pins), sum(b - a for a, b in segs), len(segs),
                 "  (text differs from the speech: spread over the voice; check_sync lists where)" if role != "middle"
                 and cov < 0.25 else ""))
        if role == "middle":
            rep = ["voiceover vs script.txt: %.0f %% of script words matched, spoken span %.1f-%.1f s" % (cov * 100, *span)]
            if sp:
                rep.append("first spoken words: " + " ".join(x["w"] for x in sp[:8]))
                rep.append("last spoken words:  " + " ".join(x["w"] for x in sp[-8:]))
            sent = {}
            for w in al:
                sent.setdefault(w["s"], []).append(w)
            weak = ["  %6.1fs  %s" % (ws[0]["t0"], " ".join(w["w"] for w in ws)[:110]) for ws in sent.values()
                    if any(w["spoken"] for w in ws) and len([w for w in ws if w["ok"]]) / len(ws) < 0.5]
            if weak:
                rep.append("sentences with weak matches (timing interpolated over the voice; check_sync lists real problems):")
                rep += weak
            open(os.path.join(P.al, "middle_report.txt"), "w", encoding="utf-8").write("\n".join(rep) + "\n")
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
    """Compare the detected voice (VAD + whisper) with the final captions of all 3 parts."""
    src = find_sources(P)
    S = CFG.get("sync", {})
    try:
        TL = build_timeline(P, verbose=False)
        place = {p["role"]: (p["g0"] / FPS, p["t_in"], p["n"] / FPS) for p in TL["parts"] if p["role"] in ROLES}
    except SystemExit as e:                                       # e.g. a part not aligned yet
        print("  (final-video times unavailable: %s)" % e)
        place = {}
    issues = []
    for role in ROLES:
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
    # one short WAV per flagged moment (+-1.5 s) for the notebook's audio players
    shutil.rmtree(P.clips, ignore_errors=True)
    os.makedirs(P.clips, exist_ok=True)
    maxc = S.get("max_clips", 40)
    for k, it in enumerate(issues):
        if k >= maxc:
            break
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
    """Notebook helper (Cell 2 / 2b): the audit summary + an inline audio player for every
    flagged moment (+-1.5 s), with the caption text next to what whisper heard."""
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
    """Cut long silence at the head/tail.  Uses whichever is wider: the script words, the ASR
    words or the detected voice around them, so ad-libs are never cut off."""
    sp = [w for w in words if w.get("spoken", True)]
    t_in, t_out = 0.0, dur
    if auto and sp:
        first, last = sp[0]["t0"], sp[-1]["t1"]
        if asr:
            clean = AL.dehallucinate(asr)
            if clean:
                first, last = min(first, clean[0][1]), max(last, clean[-1][2])
        for s0, s1 in segs or []:                  # the voice segment the first/last word sits in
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


def build_timeline(P, limit=None, verbose=True, limits=None, sides=True):
    """parts in timeline order (cold, start, middle, end) with frame counts, captions (part-local
    seconds), global offsets g0 (frames) and per-boundary crossfades."""
    src = find_sources(P)
    limits = dict(limits or {})
    if limit:
        for r in ROLES:
            limits.setdefault(r, limit)
    rec = {}
    for role in ROLES:
        al = _aligned(P, role)
        dur = probe_dur(src[role])
        segs = voice_segments(P, role, src[role])
        tr = CFG.get("trim", {}).get(role)
        t_in, t_out = _trim(al["words"], dur, CFG.get("auto_trim", True), _asr(P, role), segs)
        if tr:
            t_in = tr[0] if tr[0] is not None else t_in
            t_out = tr[1] if len(tr) > 1 and tr[1] is not None else t_out
        if limits.get(role):
            t_out = min(t_out, t_in + limits[role])
        n = int(round((t_out - t_in) * FPS))
        L = n / FPS
        words = [dict(w, t0=max(0.0, w["t0"] - t_in), t1=w["t1"] - t_in) for w in al["words"]
                 if w.get("spoken", True) and w["t0"] >= t_in - 0.05 and w["t1"] <= t_out + 0.3]
        caps = []
        for c in _role_captions(al["words"], segs):
            a_, b_ = c["t0"] - t_in, min(c["t1"] - t_in, L)
            if b_ > 0.05 and a_ < L - 0.05:
                caps.append(dict(text=c["text"], t0=max(0.0, a_), t1=b_))
        rec[role] = dict(role=role, src=src[role], t_in=t_in, n=n, words=words, caps=caps, segs=segs,
                         limited=bool(limits.get(role)),
                         al_words=al["words"], video=has_video(src[role]), sections=al.get("sections", []))
    parts = [rec[r] for r in ROLES]
    cold = plan_cold(rec) if (CFG.get("cold_open") or {}).get("enabled", True) else None
    xfs = [CFG.get("xfade", 0.3)] * (len(parts) - 1)
    if cold:
        parts = [cold] + parts
        xfs = [CFG["cold_open"].get("xfade", 0.12)] + xfs
    xfs = [max(2, int(round(x * FPS))) for x in xfs]
    g = 0
    for k, p in enumerate(parts):
        p["g0"] = g
        g += p["n"] - (xfs[k] if k < len(xfs) else 0)
    total = g
    mid = rec["middle"]
    mid["scenes"] = plan_scenes(mid, CFG["beats"], media_index(P))
    for role in ("start", "end"):
        rec[role]["callouts"] = plan_callouts(rec[role])
    TL = dict(parts=parts, total=total, xfs=xfs)
    if sides:
        resolve_sides(TL, P)
    if verbose:
        for p in parts:
            print("%-6s %-28s in %6.2fs  %6.2fs (%5d f)  starts %7.2fs  %3d captions%s%s" % (
                p["role"], os.path.basename(p.get("src") or "(highlights)")[:28], p.get("t_in", 0), p["n"] / FPS, p["n"],
                p["g0"] / FPS, len(p["caps"]), "  %d scenes" % len(p["scenes"]) if "scenes" in p else "",
                "  %d callouts" % len(p["callouts"]) if p.get("callouts") else ""))
        print("total %.2fs (%d frames), crossfades %s s" % (total / FPS, total, ", ".join("%.2f" % (x / FPS) for x in xfs)))
    return TL


# ---------------------------------------------------------------------- cold open
COLD_KW = ["फेल", "गल्ती", "ट्रिक", "मार्क्स", "Red", "Card", "आउट", "बचाउन", "रद्द", "Dokkai", "Listening"]


def pick_hooks(rec, C):
    """Hook lines for the cold open: doc.json cold_open.hooks ({role, from, to}) in that order;
    if none is found, the best-scoring well-matched sentences (keywords, 2-6.5 s)."""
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
    kws = C.get("auto_keywords", COLD_KW)
    cands = []
    for role in ("middle", "start"):
        p = rec[role]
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
            sc = 2 * sum(1 for k in kws if k.lower() in txt.lower()) + okr - 0.25 * abs(d - 4.5)
            cands.append((sc, role, ws))
    cands.sort(key=lambda x: -x[0])
    for sc, role, ws in cands[:2]:
        p = rec[role]
        out.append(dict(role=role, src=p["src"], segs=p["segs"], words=ws, t0=ws[0]["t0"], t1=ws[-1]["t1"]))
    if out:
        print("  cold open: auto-picked hooks: " + " | ".join(" ".join(w["w"] for w in h["words"])[:60] for h in out))
    return out


def _hook_pieces(h, cur, max_pause):
    """Voice pieces of one hook (cut at the quietest point near each end, pauses longer than
    max_pause shortened to it) placed from cold time `cur`; words remapped to cold time."""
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


def plan_cold(rec):
    C = CFG.get("cold_open") or {}
    hooks = pick_hooks(rec, C)
    if not hooks:
        print("  cold open: no hook line found -> skipped")
        return None
    lead, gap, maxp = C.get("lead", 0.35), C.get("hook_gap", 0.3), C.get("max_pause", 0.22)
    lo, hi = C.get("min", 10.0), C.get("max", 14.0)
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
    total = vend + burst
    n = int(round(total * FPS))
    cw = CFG["captions"]["words"]
    caps = [dict(text=c["text"], t0=c["t0"], t1=min(c["t1"], vend)) for c in AL.captions(words, cw[0], cw[1])]
    shots = _cold_shots(C, n / FPS, vend, words)
    return dict(role="cold", src=None, t_in=0.0, n=n, words=words, caps=caps, pieces=pieces, vend=vend, video=True,
                hooks=[" ".join(w["w"] for w in h["words"]) for h in hooks],
                plan=dict(shots=shots, dur=n / FPS, badge=C.get("badge", ["HIGHLIGHTS", "यो भिडियोमा..."])))


def _cold_shots(C, total, vend, words):
    shots = C.get("shots") or []
    if not shots:
        sys.exit("doc.json cold_open.shots is empty")
    rng = np.random.RandomState(C.get("seed", 7))
    endc = C.get("end_card")
    end_len = endc.get("len", 0.7) if endc else 0.0
    out, t, use, prev, cyc = [], 0.0, {}, None, 0
    while t < total - end_len - 0.2:
        burst = t >= vend - 0.05
        lo, hi = C.get("burst_cut", [0.4, 0.5]) if burst else C.get("voice_cut", [0.55, 0.8])
        L = float(rng.uniform(lo, hi))
        if not burst and t + L > vend - 0.25:
            L = vend - t                                   # a cut lands exactly where the burst starts
        L = min(L, total - end_len - t)
        said = " ".join(w["w"] for w in words if t - 0.2 <= w["t0"] < t + L).lower()
        hit = [k for k, s in enumerate(shots) if k != prev and any(kw.lower() in said for kw in s.get("kw", []))
               and use.get(k, 0) < 2]
        if hit:
            k = hit[0]
        else:
            k = cyc % len(shots)
            if k == prev:
                cyc += 1
                k = cyc % len(shots)
            cyc += 1
        n_used = use.get(k, 0)
        use[k] = n_used + 1
        s = shots[k]
        out.append(dict(type=s["type"], p=s.get("p", {}), dur=s.get("dur", 6.0), cues=s.get("cues", {}),
                        lt0=s.get("t", 0.0) + s.get("step", 0.35) * n_used, t0=t, t1=t + L, burst=burst, i=900 + k))
        prev = k
        t += L
    if endc:
        out.append(dict(type=endc.get("type", "title"), p=endc.get("p", {}), dur=endc.get("dur", 3.0), cues={},
                        lt0=endc.get("t", 0.55), t0=t, t1=total, burst=True, i=999))
    else:
        out[-1]["t1"] = total
    nf = int(round(total * FPS))
    for k, s in enumerate(out):
        s["f0"] = int(round(s["t0"] * FPS))
        s["f1"] = int(round(s["t1"] * FPS)) if k + 1 < len(out) else nf
    return [s for s in out if s["f1"] > s["f0"]]


# ---------------------------------------------------------------------- A-roll callouts
def plan_callouts(p):
    """doc.json aroll.callouts[role]: [{kind, cue | at, dur, side, p}] -> timed callouts
    (part-local seconds) synced to the spoken words of your transcript."""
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
                print("  %s callout %s: cue %r not in the transcript -> at %.1fs" % (p["role"], c["kind"], c["cue"], t0))
        else:
            if not p.get("limited"):                    # --sample/--limit: later cues are simply cut off
                print("  %s callout %s: cue %r not found (skipped)" % (p["role"], c["kind"], c.get("cue")))
            continue
        out.append(dict(kind=c["kind"], t0=max(0.1, t0), p=c.get("p", {}), side=c.get("side", "auto"), hold=c.get("dur", 4.2)))
    out.sort(key=lambda x: x["t0"])
    for k, co in enumerate(out):
        nxt = out[k + 1]["t0"] if k + 1 < len(out) else dur
        co["t1"] = min(co["t0"] + co.pop("hold"), nxt - 0.2, dur - 0.15)
    return [co for co in out if co["t1"] - co["t0"] >= 1.0]


ZONE = {"left": (0.03, 0.34), "right": (0.66, 0.97)}
ZONE_Y = (0.16, 0.56)


def _face_box(src, t):
    """Largest detected face (fractions x0, y0, x1, y1) at time t of a source, or None."""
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
    """Pick left/right third for every callout so it never covers the face (alternating
    when both sides are free).  Face boxes are cached in aligned/callout_faces.json."""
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
                cache[key] = _face_box(p["src"], t)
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


MAXLEN = dict(photo=5.0, clip=5.5, title=5.0, statement=5.5, numbered=5.5, news_highlight=7.5,
              keyword_spotlight=16.0, omr_animation=13.0, exam_checklist=8.0, calendar_countdown=8.0)


def plan_scenes(mid, beats, media=None):
    """Beats (cue word -> scene) -> scenes with frame ranges.  Photo keys without downloaded
    files are swapped for an available key (or a drawn statement card if there is no media)."""
    words = mid["words"]
    media = media or {}
    have = [k for k, v in media.items() if k != "_credits" and v]
    M = mid["n"] / FPS
    lead = CFG.get("cut_lead", 0.12)
    out, idx = [], 0
    for b in beats:
        i = _find(words, b["cue"], idx) if b.get("cue") else 0
        if i is None:
            continue
        t0 = 0.0 if not out else max(0.0, words[i]["t0"] - lead)
        if out and t0 - out[-1]["t0"] < 1.2:                 # too close to the previous cut: replace it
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
                bt, bp = "statement", dict(lines=[bp.get("label") or "JLPT · Dec 6"], size=96)
        sc = dict(type=bt, p=bp, t0=t0, w0=i, fill=b.get("fill"), max=b.get("max"),
                  cue_words=b.get("cues", {}), sec=words[i].get("sec", 0))
        out.append(sc)
    if not out:
        out = [dict(type="photo", p={}, t0=0.0, w0=0, cue_words={}, sec=0)]
    out[0]["t0"] = 0.0
    for k, sc in enumerate(out):
        sc["t1"] = out[k + 1]["t0"] if k + 1 < len(out) else M
    # split anything that would hold one picture too long into B-roll fills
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
        k = max(1, int(round(rest / 4.0)))
        if not pool:
            final.append(sc)
            continue
        a = dict(sc, t1=sc["t0"] + keep)
        final.append(a)
        for j in range(k):
            prev = final[-1]["p"].get("key") if final[-1]["type"] == "photo" else None
            cands = [q for q in pool if q != prev and q != sc["p"].get("key")] or pool
            key = cands[(len(final) + j) % len(cands)]
            final.append(dict(type="photo", p=dict(key=key, n=len(final)), t0=a["t1"] + rest * j / k,
                              t1=a["t1"] + rest * (j + 1) / k, cue_words={}, sec=sc["sec"], w0=sc["w0"]))
    # frames + word cues -> local seconds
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
    return [s for s in final if s["f1"] > s["f0"]]


# ====================================================================== media
def media_index(P):
    man_p = os.path.join(P.media, "manifest.json")
    man = json.load(open(man_p, encoding="utf-8")) if os.path.exists(man_p) else {}
    drop = [d.lower() for d in CFG.get("media_drop", [])]
    out = {}
    for k, files in man.items():
        if not isinstance(files, list):              # manifest metadata (e.g. "_thumb_w")
            continue
        keep = []
        for f in files:
            if any(d in f.lower() for d in drop):
                continue
            keep.append(os.path.join(P.media, f))
        out[k] = keep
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
    from kit.media_fetch import fetch_plan
    plan = dict(CFG["media"])
    if not a.no_capture:
        for k, v in CFG.get("captures", {}).items():
            plan[k] = dict(capture=v, n=1)
    man = fetch_plan(plan, P.media, refresh=a.force, thumb_w=3840 if a.res == "4k" else 1920)
    man = {k: v for k, v in man.items() if isinstance(v, list)}
    n = sum(len(v) for v in man.values())
    print("media: %d files in %s (licenses: media/credits.txt)" % (n, P.media))
    empty = [k for k, v in man.items() if not v]
    if empty:
        print("  no files for:", ", ".join(empty), "(those scenes fall back to drawn cards)")


# ====================================================================== encoders
ENC = {
    "nvenc": dict(seg=["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "16", "-b:v", "0"],
                  final=["-c:v", "h264_nvenc", "-preset", "p6", "-tune", "hq", "-rc", "vbr", "-cq", "19",
                         "-b:v", "12M", "-maxrate", "20M", "-bufsize", "24M", "-spatial-aq", "1",
                         "-profile:v", "high"]),
    "nvenc_legacy": dict(seg=["-c:v", "h264_nvenc", "-preset", "slow", "-cq", "16", "-b:v", "0"],
                         final=["-c:v", "h264_nvenc", "-preset", "slow", "-cq", "19", "-b:v", "12M",
                                "-maxrate", "20M", "-bufsize", "24M", "-profile:v", "high"]),
    "vt": dict(seg=["-c:v", "h264_videotoolbox", "-b:v", "30M", "-profile:v", "high", "-allow_sw", "1"],
               final=["-c:v", "h264_videotoolbox", "-b:v", "14M", "-maxrate", "20M", "-bufsize", "20M",
                      "-profile:v", "high", "-allow_sw", "1"]),
    "x264": dict(seg=["-c:v", "libx264", "-preset", "veryfast", "-crf", "15"],
                 final=["-c:v", "libx264", "-preset", "medium", "-crf", "18", "-profile:v", "high"]),
}


# Native 4K (3840x2160): NVENC VBR 45 Mb/s, peaks 60 Mb/s (YouTube re-encodes 4K uploads to
# VP9/AV1, so a high-bitrate master keeps fine text and grain clean).  libx264 is the fallback.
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
    """Encoder flags for 'seg' (intermediate) or 'final' at the current output resolution."""
    if W > 1920:
        v = ENC_4K.get(name, {}).get(kind)
        if v:
            return v
    return ENC[name][kind]


def _enc_ok(args):
    size = "%dx%d" % (W, H) if W > 1920 else "640x360"           # 4K: prove the GPU takes 3840x2160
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


# ====================================================================== workers
_G = {}


def _init(media):
    _G["media"] = media
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _lut():
    x = np.arange(256) / 255.0
    curve = np.clip(0.5 + (x - 0.5) * 1.06 + 0.012, 0, 1)
    r = np.clip(curve * 1.03 + 0.004, 0, 1)
    g = np.clip(curve * 1.008, 0, 1)
    b = np.clip(curve * 0.96, 0, 1)
    return (np.stack([r, g, b], 1) * 255 + 0.5).astype(np.uint8).reshape(256, 1, 3)


def _cap_at(caps, t):
    for c in caps:
        if c["t0"] <= t < c["t1"]:
            return c
    return None


def _cap_alpha(c, t):
    return 0.55 if t - c["t0"] < 3 / FPS else 1.0              # dim for 3 frames, then full


# ---------------------------------------------------------------------- colour (SDR BT.709)
# Everything is delivered as SDR BT.709, limited range, and tagged so.  ffmpeg's RGB<->YUV
# default is BT.601 (ffmpeg 4.x always; untagged output in any version): measured on the channel
# palette that shifts colours by up to 12 levels (crimson 184,41,36 -> 194,53,31), so both
# directions are explicit.  HDR sources (PQ/HLG, e.g. iPhone Dolby Vision) are tone-mapped.
BT709_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
SET_709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"   # frame props: every encoder
TO_709 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p," + SET_709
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
    if not st["hdr"] and st["bits"] >= 10 and wide:      # 10-bit BT.2020, transfer untagged: iPhone HLG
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
    """Filter chain: source -> SDR BT.709 RGB at w x h (lanczos; 4K stays native)."""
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


def _encoder_proc(out, enc, n_hint=None):
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
           "-r", str(FPS), "-i", "-", "-vf", TO_709] + enc_args(enc, "seg") + \
          ["-pix_fmt", "yuv420p"] + BT709_TAGS + ["-r", str(FPS), "-an", out]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def _job_hash(job):
    j = {k: v for k, v in job.items() if k not in ("out", "enc")}
    s = json.dumps(j, sort_keys=True, default=str) + D.__file__ + str(os.path.getmtime(D.__file__))
    return hashlib.sha1(s.encode()).hexdigest()[:16]


def run_job(job):
    """Render one segment (documentary scene, cold-open chunk or A-roll chunk) to an mp4."""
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


def _doc_frames(job):
    sc, caps, media = job["scene"], job["caps"], _G.get("media", {})
    for k in range(sc["f1"] - sc["f0"]):
        f = sc["f0"] + k
        t = k / FPS
        img = D.render(sc, t, f, media)
        D.doc_finish(img, f)
        c = _cap_at(caps, f / FPS)
        if c:
            D.burn_caption(img, c["text"], _cap_alpha(c, f / FPS), D.CAP_Y, CFG["captions"].get("size", 70))
        yield D.to_u8(img)


def _cold_frames(job):
    """Frames [f0, f1) of the cold open (highlights): same scene renderers as the documentary."""
    media = _G.get("media", {})
    size = CFG["captions"].get("size", 70)
    for f in range(job["f0"], job["f1"]):
        img = D.render_cold(job["plan"], f, media)
        D.doc_finish(img, f)
        c = _cap_at(job["caps"], f / FPS)
        if c:
            D.burn_caption(img, c["text"], _cap_alpha(c, f / FPS), D.CAP_Y, size)
        yield D.to_u8(img)


_FACE = {}


def _faces(rgb):
    import cv2
    if "c" not in _FACE:
        _FACE["c"] = cv2.CascadeClassifier(os.path.join(cv2.data.haarcascades,
                                                        "haarcascade_frontalface_default.xml"))
    k = rgb.shape[1] / 640.0                       # detect at 640x360 whatever the output size
    g = cv2.cvtColor(cv2.resize(rgb, (640, int(rgb.shape[0] / k)), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_RGB2GRAY)
    fs = _FACE["c"].detectMultiScale(g, 1.1, 5, minSize=(40, 40))
    return [(x * k, y * k, (x + w) * k, (y + h) * k) for x, y, w, h in fs]


def _overlap(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


class ArollComp:
    """Per-frame A-roll look: warm grade -> (RVM matte over the animated backdrop | soft
    blurred original background) -> callouts in the side thirds -> caption (moved to the top
    when it would cover the face)."""

    def __init__(self, job):
        self.job = job
        self.lut = _lut()
        self.prev_a = None
        self.face, self.face_k = None, -99
        self.ypos = {}
        self.size = CFG["captions"].get("size", 70)
        self.cos = sorted(job.get("callouts") or [], key=lambda c: c["t0"])
        self.default_topic = (CFG.get("aroll") or {}).get("topic", "JLPT")

    def _topic(self, t):
        past = [c for c in self.cos if c["t0"] <= t]
        if not past:
            return self.default_topic, None, 1.0
        cur = past[-1]
        prev = past[-2] if len(past) > 1 else None
        top = lambda c: c["p"].get("topic") or D.CALLOUT_TOPIC.get(c["kind"], self.default_topic)  # noqa: E731
        return top(cur), top(prev) if prev else self.default_topic, D.sm((t - cur["t0"]) / 0.8)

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
        import cv2
        u8 = cv2.LUT(u8, self.lut)
        bg = self.job.get("bg", "off")
        if alpha is not None or bg == "soft" or self.cos:
            fg = u8.astype(np.float32) * (1 / 255.0)
            if alpha is not None:
                topic, prev, mixf = self._topic(t)
                bd = D.aroll_backdrop(t, topic, prev, mixf, seed=1 if self.job["role"] == "start" else 2)
                img, self.prev_a = D.matte_composite(fg, alpha, bd, self.prev_a)
            elif bg == "soft":
                f = self._track_face(u8, k)
                img = D.soft_background(fg, tuple(f) if f is not None else None)
            else:
                img = fg
            for co in self.cos:
                if co["t0"] <= t <= co["t1"]:
                    D.draw_callout(img, co, t)
            u8 = D.to_u8(img)
        c = _cap_at(self.job["caps"], t)
        if c:
            key = (c["t0"], c["text"])
            if key not in self.ypos:
                box = D.caption_box(c["text"], D.CAP_Y, self.size, px=True)
                hit = any(_overlap(box, fb) > 0.12 for fb in _faces(u8))
                self.ypos[key] = 0.12 if hit else D.CAP_Y
                if hit:
                    print("  caption moved to top (face below): %.1fs %s" % (t, c["text"]), flush=True)
            D.burn_caption_u8(u8, c["text"], _cap_alpha(c, t), self.ypos[key], self.size)
        return u8


def _aroll_frames(job):
    """Decode one chunk of the real-face video (scaled, 24 fps) + its matte, compose."""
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
        yield comp.frame(last, (k0 + k) / FPS, k, alpha)
    for q in (p, mp):
        if q is not None:
            q.stdout.close()
            q.wait()


# ====================================================================== background matting (RVM, CUDA)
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
        except TypeError:                                              # torch < 1.12
            m = torch.hub.load("PeterL1n/RobustVideoMatting", name)
        _RVM[name] = m.eval().to(device)
    return _RVM[name]


def matte_settings():
    A = CFG.get("aroll") or {}
    on = CFG.get("aroll_bg_remove", A.get("bg_remove", True))
    return on, A.get("matte_model", "mobilenetv3"), A.get("matte_width", 1920), A.get("matte_ratio", 0.25)


def _matte_path(P, job):
    on, model, mw, ratio = matte_settings()
    key = "|".join(map(str, (os.path.basename(job["src"]), os.path.getsize(job["src"]), "%.3f" % job["t_in"], job["k0"],
                             job["n"], model, mw, ratio, MATTE_VER)))
    return os.path.join(P.cache, "matte", "%s_%s_%s.mp4" % (job["role"], job["name"].split("_")[-1],
                                                             hashlib.sha1(key.encode()).hexdigest()[:10]))


def run_rvm(job, out, model_name="mobilenetv3", ratio=0.25, device="cuda", T=12):
    """Alpha matte (gray mp4, 24 fps, matte_wh) for exactly the frames _aroll_frames decodes.
    RVM's recurrent state is warmed up on the first batch, so the chunk start is steady."""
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
            fgr, pha, *rec = model(x, *rec, downsample_ratio=ratio)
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
    """Set job['matte'] / job['bg'] for every A-roll chunk: cached matte from Drive, or RVM on
    CUDA now; without CUDA (or toggled off) -> soft blurred-background fallback."""
    on, model, mw, ratio = matte_settings()
    ar = [j for j in jobs if j["kind"] == "aroll"]
    if not ar:
        return
    fb = (CFG.get("aroll") or {}).get("fallback", "soft")
    if not on:
        for j in ar:
            j["matte"], j["bg"] = None, fb
        if verbose:
            print("A-roll background removal: off (doc.json aroll_bg_remove) -> %s background" % fb)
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
            print("A-roll background removal: RVM %s, %d chunk mattes (%d new, %d cached in %s)"
                  % (model, made + cached, made, cached, os.path.join(P.cache, "matte")))
        if any(j["bg"] != "matte" for j in ar):
            print("A-roll background removal: no CUDA here -> %s background for %d chunk(s) "
                  "(Colab GPU computes the RVM mattes once and caches them in Drive)"
                  % (fb, sum(1 for j in ar if j["bg"] != "matte")))


# ====================================================================== audio
def lufs(path):
    r = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=framelog=quiet", "-f", "null",
                        "-"], capture_output=True, text=True).stderr
    vals = [ln for ln in r.splitlines() if ln.strip().startswith("I:")]
    return float(vals[-1].split()[1]) if vals else -70.0


def _wav(path, x):
    from scipy.io import wavfile
    wavfile.write(path, SR, np.clip(x, -1, 1).astype(np.float32))


CTL = 100                                                     # control rate (Hz) for masks / gains


def _smooth_db(target, attack=0.08, release=0.6):
    """dB control curve -> fast duck, slow release (one value per 1/CTL s)."""
    g = np.empty_like(target)
    cur = target[0]
    a_dn, a_up = 1 - np.exp(-1 / (attack * CTL)), 1 - np.exp(-1 / (release * CTL))
    for j, tv in enumerate(target):
        cur += (tv - cur) * (a_dn if tv < cur else a_up)
        g[j] = cur
    return g


def _apply_db(x, db_ctl, i0=0):
    """Multiply x (n, 2) by a control-rate dB curve sampled from index i0/SR on."""
    n = len(x)
    tc = (i0 + np.arange(n)) / SR * CTL
    g = 10 ** (np.interp(tc, np.arange(len(db_ctl)), db_ctl) / 20)
    return x * g[:, None].astype(np.float32)


def build_mix(P, TL):
    """Voices EQ'd + levelled to the target LUFS (cold-open hook pieces included); one music
    bed under the whole video: a riser/pulse bed for the cold open, then a soft ambient bed
    under start + documentary + end at -35.5 LUFS under speech / -31 in pauses (swelling a little
    at the part transitions), ducked by the detected voice; procedural SFX; final -14 LUFS /
    -1 dBTP.  Writes <build>/audio_levels.txt."""
    A = CFG["audio"]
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
        print("  %-6s voice %5.1f LUFS -> %.0f" % (p["role"], L, target))
    look = int(0.12 * CTL)                                     # duck a little before the voice starts
    near = speech.copy()
    near[:-look] |= speech[look:]
    lv = {}
    # --- cold open: pulse / riser bed (quiet under the hooks, up front in the burst)
    cold = _part(TL, "cold")
    start = _part(TL, "start")
    amb0 = 0.0
    if cold:
        dur = start["g0"] / FPS
        bed, nb = D.hype_bed(dur, cold["vend"], seed=A.get("music_seed", 4) + 3)
        Lv, Lb = D.lufs_np(bed[:nb]), D.lufs_np(bed[nb:]) if len(bed) - nb > SR * 0.5 else D.lufs_np(bed)
        tv, tb = A.get("hype_voice_lufs", -27), A.get("hype_burst_lufs", -18)
        db = np.full(int(dur * CTL) + 2, tv - Lv, np.float32)
        cs = int(cold["vend"] * CTL)
        db[cs:] = tb - Lb
        db[:cs] -= 3.0 * near[:cs]                             # a further -3 dB under the words
        db = _smooth_db(db, 0.05, 0.25)
        music[:len(bed)] += _apply_db(bed, db)
        lv["hype_voice"], lv["hype_burst"] = tv, tb
        amb0 = dur - 0.05
    # --- ambient bed under start + documentary + end
    amb_dur = total_s - amb0
    bed = D.music_bed(amb_dur + 0.1, seed=A.get("music_seed", 4))
    L_bed = D.lufs_np(bed[:int(min(len(bed), 90 * SR))])
    t_sp, t_gap = A.get("music_lufs", -35.5), A.get("music_gap_lufs", -31)
    c0 = int(amb0 * CTL)
    tgt = np.where(near[c0:c0 + int(amb_dur * CTL) + 2], t_sp, t_gap).astype(np.float32)
    tt = np.arange(len(tgt)) / CTL + amb0
    for p in parts:                                            # gentle swell at the part transitions
        if p["role"] in ("middle", "end"):
            tb_ = p["g0"] / FPS
            bump = np.clip(1 - np.abs(tt - tb_) / 1.6, 0, 1)
            tgt += (A.get("transition_swell_db", 3.0) * bump * (1 - 0.6 * near[c0:c0 + len(tgt)])).astype(np.float32)
    db = _smooth_db(tgt) - L_bed
    i0 = int(amb0 * SR)
    seg = _apply_db(bed[:n_tot - i0], db)
    m = len(seg)
    fade = np.minimum(1, np.minimum(np.arange(m) / (A.get("music_fade_in", 2.0) * SR), (m - np.arange(m)) / (3.0 * SR)))
    music[i0:i0 + m] += seg * fade[:, None].astype(np.float32)
    # --- SFX
    sfx_g = 10 ** (A.get("sfx_db", -20) / 20)
    trim = dict(whoosh=0.8, whoosh_s=0.45, paper=0.9, chime=0.8, chime_s=0.7, thud=1.0, boom=1.5, tick=0.45,
                scratch=0.35, tap=0.8, pop=0.8, shutter=0.65, riser=0.9, subdrop=2.2, heartbeat=1.2)
    grp = {"cold": 10 ** (A.get("cold_sfx_db", 2) / 20), "callout": 10 ** (A.get("callout_sfx_db", -4) / 20)}
    cues = sfx_cues(TL)
    for k, (t, kind, g) in enumerate(cues):
        clip = D.sfx(kind, k).astype(np.float32) * (sfx_g * trim.get(kind, 1.0) * grp.get(g, 1.0))
        i = int(t * SR)
        if i < 0:
            clip, i = clip[-i:], 0
        m = min(len(clip), n_tot - i)
        if m > 0:
            fx[i:i + m] += clip[:m]
    bus = voice + music + fx
    L = D.lufs_np(bus)
    gain = 10 ** ((target - L) / 20)
    pre = os.path.join(P.build, "mix_pre.wav")
    _wav(pre, bus * gain)
    out = os.path.join(P.build, "mix.wav")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", pre, "-af", "alimiter=limit=0.84:level=false", "-c:a", "pcm_s16le",
                    out], check=True)
    # --- level report (stems after the final gain)
    sp = np.repeat(near, SR // CTL)[:n_tot]
    sp[:int(amb0 * SR)] = False                                # ambient bed only (not the cold-open riser)
    vL = D.lufs_np(voice[int(amb0 * SR):] * gain)
    m_sp = D.lufs_np((music * gain)[sp[:len(music)]]) if sp.any() else -np.inf
    m_all = D.lufs_np(music[int(amb0 * SR):] * gain)
    old = L_bed + 20 * np.log10(10 ** (-26 / 20) / 0.25) + 20 * np.log10(gain)
    rep = ["audio levels (BS.1770 integrated, after the final gain)",
           "  final mix          %6.1f LUFS  (ffmpeg ebur128 on mix.wav: %.1f)" % (D.lufs_np(bus * gain), lufs(out)),
           "  voice stem         %6.1f LUFS  (start + documentary + end)" % vL,
           "  music under voice  %6.1f LUFS  (%.1f dB below the voice; the old -26 dB bed would sit at %.1f LUFS -> %.1f dB quieter now)"
           % (m_sp, vL - m_sp, old, old - m_sp),
           "  music overall      %6.1f LUFS  (start + documentary + end, incl. pauses and swells)" % m_all,
           "  SFX peak           %6.1f dBFS  (%d cues)" % (20 * np.log10(np.abs(fx * gain).max() + 1e-9), len(cues))]
    if cold:
        hv = D.lufs_np(music[:int(cold["vend"] * SR)] * gain)
        hb = D.lufs_np(music[int(cold["vend"] * SR):int(amb0 * SR)] * gain)
        rep.append("  cold-open bed      %6.1f LUFS under the hooks, %.1f LUFS in the music-only burst" % (hv, hb))
    txt = "\n".join(rep)
    open(os.path.join(P.build, "audio_levels.txt"), "w").write(txt + "\n")
    print(txt)
    return out


def sfx_cues(TL):
    """(global t, kind, group) for every sound effect on the timeline."""
    cues = []
    parts = TL["parts"]
    for k, p in enumerate(parts):
        g = p["g0"] / FPS
        if p["role"] == "cold":
            cues += [(g + t, kind, "cold") for t, kind in D.cold_cues(p["plan"])]
        elif k > 0 and parts[k - 1]["role"] == "cold":
            cues.append((g, "subdrop", "cold"))                # the drop lands on the first frame of start
        elif k > 0:
            cues.append((g - 0.25, "whoosh", ""))
        if p["role"] == "middle":
            for sc in p["scenes"]:
                t0 = g + sc["f0"] / FPS
                if sc["i"] > 0 and not sc["p"].get("no_whoosh"):
                    cues.append((t0 - 0.22, "whoosh", ""))
                for lt, kind in D.SFX_CUES(sc):
                    cues.append((t0 + lt, kind, ""))
        for co in p.get("callouts") or []:
            cues += [(g + t, kind, "callout") for t, kind in D.callout_cues(co)]
    return sorted(cues)


# ====================================================================== stages: plan / preview / render
def _limits(a):
    """--sample: whole cold open + first 15 s of start + 15 s of middle + first 10 s of end."""
    if getattr(a, "sample", False):
        return dict(CFG.get("sample", {"start": 15, "middle": 15, "end": 10}))
    return None


def stage_plan(a, P):
    TL = build_timeline(P, a.limit, limits=_limits(a))
    cold = _part(TL, "cold")
    if cold:
        print("\ncold open %.1fs: hooks (voice %.1fs) + music burst %.1fs, %d cuts" % (
            cold["n"] / FPS, cold["vend"], cold["n"] / FPS - cold["vend"], len(cold["plan"]["shots"])))
        for h in cold["hooks"]:
            print("  hook: %s" % h)
        for pc in cold["pieces"]:
            print("  voice %-12s %7.2f-%7.2fs -> at %5.2fs" % (os.path.basename(pc["src"])[:12], pc["a"], pc["b"], pc["at"]))
        print("  cuts: " + " ".join("%s%.2f" % ("*" if s["burst"] else "", (s["f1"] - s["f0"]) / FPS) for s in cold["plan"]["shots"]))
        print("  shots: " + ", ".join("%s(%s)" % (s["type"], s["i"] - 900) for s in cold["plan"]["shots"]))
    for role in ("start", "end"):
        p = _part(TL, role)
        print("\n%s callouts:" % role)
        for co in p.get("callouts") or []:
            c = _cap_at(p["caps"], co["t0"] + 0.2)
            print("  %6.2f-%6.2fs  %-9s %-5s | %s" % (co["t0"], co["t1"], co["kind"], co["side"], c["text"] if c else ""))
    mid = _part(TL, "middle")
    lens = [s["dur"] for s in mid["scenes"]]
    print("\nscenes: %d, mean %.1fs, max %.1fs" % (len(lens), np.mean(lens), max(lens)))
    for s in mid["scenes"]:
        cap = _cap_at(mid["caps"], s["t0"] + 0.1)
        print("  %3d %7.2fs %5.1fs  %-19s %-34s | %s" % (
            s["i"], s["t0"], s["dur"], s["type"], json.dumps(s["p"], ensure_ascii=False)[:34],
            cap["text"] if cap else ""))
    return TL


def _jobs(TL, P, enc, mattes=True):
    jobs = []
    chunk = int((CFG.get("aroll") or {}).get("chunk_s", 8) * FPS)
    for p in TL["parts"]:
        role = p["role"]
        if role == "middle":
            for sc in p["scenes"]:
                caps = [c for c in p["caps"] if c["t1"] > sc["f0"] / FPS and c["t0"] < sc["f1"] / FPS]
                jobs.append(dict(kind="doc", part=role, name="scene_%03d" % sc["i"], scene=sc, caps=caps,
                                 cost=sc["dur"] * 0.25))
        elif role == "cold":
            step = 2 * FPS
            for k, f0 in enumerate(range(0, p["n"], step)):
                f1 = min(p["n"], f0 + step)
                caps = [c for c in p["caps"] if c["t1"] > f0 / FPS and c["t0"] < f1 / FPS]
                jobs.append(dict(kind="cold", part=role, name="cold_%02d" % k, f0=f0, f1=f1, plan=p["plan"], caps=caps,
                                 cost=(f1 - f0) / FPS * 0.3))
        else:
            vf = source_vf(p["src"], W, H)
            for k, k0 in enumerate(range(0, p["n"], chunk)):
                n = min(chunk, p["n"] - k0)
                t0, t1 = k0 / FPS, (k0 + n) / FPS
                jobs.append(dict(kind="aroll", part=role, role=role, name="aroll_%s_%02d" % (role, k), src=p["src"], vf=vf,
                                 t_in=p["t_in"], k0=k0, n=n,
                                 caps=[c for c in p["caps"] if c["t1"] > t0 and c["t0"] < t1],
                                 callouts=[co for co in p.get("callouts") or [] if co["t1"] > t0 and co["t0"] < t1],
                                 cost=n / FPS * 0.12))
    attach_mattes(jobs, P, compute=mattes)
    for j in jobs:
        j["res"] = "%dx%d" % (W, H)
        j["hash"] = _job_hash(j)
        j["out"] = os.path.join(P.build, _seg_dir(), j["name"] + ".mp4")
        j["enc"] = enc
    os.makedirs(os.path.join(P.build, _seg_dir()), exist_ok=True)
    return jobs


def _seg_dir():
    return "seg" if W <= 1920 else "seg_4k"        # 1080p and 4K segments never overwrite each other


def _pool(a):
    """Process pool sized for RAM: at 4K each worker recycles after a few segments so sprite /
    photo caches (and 100 MB float frames) never pile up."""
    kw = dict(max_workers=a.jobs, initializer=_init, initargs=(a._media,))
    if W > 1920 and sys.version_info >= (3, 11):
        kw["max_tasks_per_child"] = 4
    return ProcessPoolExecutor(**kw)


def _src_size(path):
    r = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height:stream_side_data=rotation", "-of", "json", path],
                       capture_output=True, text=True)
    try:
        st = json.loads(r.stdout)["streams"][0]
        w, h = st["width"], st["height"]
        rot = abs(int(next((d.get("rotation", 0) for d in st.get("side_data_list", [])), 0)))
        return (h, w) if rot in (90, 270) else (w, h)
    except (KeyError, IndexError, ValueError):
        return None


def stage_matte(a, P):
    TL = build_timeline(P, a.limit, verbose=False, limits=_limits(a))
    _jobs(TL, P, "x264", mattes=True)


def stage_render(a, P):
    TL = build_timeline(P, a.limit, limits=_limits(a))
    enc = pick_encoder(a.encoder)
    print("output %dx%d  encoder: %s  jobs: %d" % (W, H, enc, a.jobs))
    for p in TL["parts"]:
        if p.get("src") and p["video"]:
            sz = _src_size(p["src"])
            if sz:
                how = ("native" if sz == (W, H) else "downscaled (lanczos)" if sz[0] >= W and sz[1] >= H
                       else "upscaled (lanczos)")
                ci = color_info(p["src"])
                print("  %-6s source %dx%d -> %dx%d %s; %s -> %s" % (
                    p["role"], sz[0], sz[1], W, H, how, describe_color(ci),
                    "tone-mapped (zscale/hable) to SDR BT.709" if ci.get("hdr") else "SDR BT.709 (no tone-map needed)"))
    media = media_index(P)
    jobs = _jobs(TL, P, enc)
    todo = [j for j in jobs if a.force or not (os.path.exists(j["out"]) and os.path.exists(j["out"] + ".ok")
                                               and open(j["out"] + ".ok").read() == j["hash"])]
    print("segments: %d (%d cached)" % (len(jobs), len(jobs) - len(todo)))
    t0 = time.time()
    if todo:
        todo.sort(key=lambda j: -j["cost"])                         # long segments first
        a._media = media
        with _pool(a) as ex:
            futs = [ex.submit(run_job, j) for j in todo]
            for k, fu in enumerate(as_completed(futs)):
                name, dt, used = fu.result()
                print("  [%3d/%d] %-16s %6.1fs %s  (elapsed %.0fs)" % (k + 1, len(todo), name, dt, used,
                                                                      time.time() - t0), flush=True)
    print("audio mix ...")
    mix = build_mix(P, TL)
    # each part: concat its segments (same codec settings -> stream copy)
    sfx4 = "" if W <= 1920 else "_4k"
    ins = []
    for p in TL["parts"]:
        lst = os.path.join(P.build, "%s.txt" % p["role"])
        open(lst, "w").write("".join("file '%s'\n" % j["out"] for j in jobs if j["part"] == p["role"]))
        mp4 = os.path.join(P.build, "part_%s%s.mp4" % (p["role"], sfx4))
        subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", mp4],
                       check=True)
        ins.append(mp4)
    # crossfade chain: input i starts at its g0 (each boundary has its own crossfade length)
    N = len(ins)
    fc = "".join("[%d:v]settb=AVTB,fps=%d,format=yuv420p[v%d];" % (i, FPS, i) for i in range(N))
    prev = "v0"
    for i in range(1, N):
        out_l = "v" if i == N - 1 else "x%d" % i
        tail = ",format=yuv420p," + SET_709 if i == N - 1 else ""
        fc += "[%s][v%d]xfade=transition=fade:duration=%.4f:offset=%.4f%s[%s]%s" % (
            prev, i, TL["xfs"][i - 1] / FPS, TL["parts"][i]["g0"] / FPS, tail, out_l, ";" if i < N - 1 else "")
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
    if a.sample:
        out = os.path.join(P.work, "jlpt_exam_preview_%s.mp4" % ("4k" if W > 1920 else "1080p"))
    else:
        out = P.final if W <= 1920 else P.final.replace(".mp4", "_4k.mp4")
        if a.limit:
            out = out.replace(".mp4", "_test%gs.mp4" % a.limit)
    shutil.move(tmp, out)
    d = probe_dur(out)
    print("\nDONE %s  (%.1fs, %.1f MB, %.0fs wall)" % (out, d, os.path.getsize(out) / 1e6, time.time() - t0))
    cr = os.path.join(P.media, "credits.txt")
    if os.path.exists(cr) and not a.sample:
        shutil.copy(cr, os.path.join(P.work, "credits.txt"))
        print("credits for the YouTube description:", os.path.join(P.work, "credits.txt"))


def _matte_frame(job, t):
    """One matte frame (uint8) of an A-roll chunk at part time t, or None."""
    if not job.get("matte"):
        return None
    mw, mh = job["matte_wh"]
    k = int(round(t * FPS)) - job["k0"]
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", job["matte"], "-vf", "select=eq(n\\,%d)" % max(0, k), "-frames:v", "1",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8)[:mw * mh].reshape(mh, mw) if len(raw) >= mw * mh else None


def _still(job):
    """(label, small RGB, full RGB or None) for the preview sheet."""
    import cv2
    if job["kind"] == "doc":
        sc = job["scene"]
        k = min(sc["f1"] - sc["f0"] - 1, int((sc["f1"] - sc["f0"]) * 0.62))
        f = sc["f0"] + k
        img = D.render(sc, k / FPS, f, _G.get("media", {}))
        D.doc_finish(img, f)
        c = _cap_at(job["caps"], f / FPS)
        if c:
            D.burn_caption(img, c["text"], 1.0, D.CAP_Y, CFG["captions"].get("size", 70))
        u8 = D.to_u8(img)
        lab = "%d  %.1fs  %s" % (sc["i"], sc["t0"], sc["type"])
    elif job["kind"] == "cold":
        f = job["f"]
        img = D.render_cold(job["plan"], f, _G.get("media", {}))
        D.doc_finish(img, f)
        c = _cap_at(job["caps"], f / FPS)
        if c:
            D.burn_caption(img, c["text"], 1.0, D.CAP_Y, CFG["captions"].get("size", 70))
        u8 = D.to_u8(img)
        lab = "cold %.1fs %s" % (f / FPS, job["what"])
    else:
        cj, t = job["chunk"], job["t"]
        raw = subprocess.run([FFMPEG, "-v", "error", "-ss", "%.3f" % (cj["t_in"] + t), "-i", cj["src"], "-frames:v", "1",
                              "-vf", cj["vf"], "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        u8 = np.frombuffer(raw, np.uint8)[:W * H * 3].reshape(H, W, 3) if len(raw) >= W * H * 3 else \
            np.zeros((H, W, 3), np.uint8)
        u8 = ArollComp(cj).frame(u8, t, 0, _matte_frame(cj, t))
        lab = "%s %.1fs %s %s" % (cj["role"], t, cj.get("bg", ""), job.get("what", ""))
    return lab, cv2.resize(u8, (384, 216), interpolation=cv2.INTER_AREA), u8 if job.get("keep") else None


def stage_preview(a, P):
    import cv2
    TL = build_timeline(P, a.limit, limits=_limits(a))
    media = media_index(P)
    alljobs = _jobs(TL, P, "x264", mattes=True)
    jobs = []
    for p in TL["parts"]:
        if p["role"] == "middle":
            for sc in p["scenes"]:
                caps = [c for c in p["caps"] if c["t1"] > sc["f0"] / FPS and c["t0"] < sc["f1"] / FPS]
                jobs.append(dict(kind="doc", scene=sc, caps=caps, keep=a.stills))
        elif p["role"] == "cold":
            for s in p["plan"]["shots"][::2]:
                jobs.append(dict(kind="cold", f=(s["f0"] + s["f1"]) // 2, plan=p["plan"], caps=p["caps"], what=s["type"],
                                 keep=a.stills))
        else:
            chunks = [j for j in alljobs if j["kind"] == "aroll" and j["role"] == p["role"]]
            times = [(co["t0"] + min(1.6, 0.5 * (co["t1"] - co["t0"])), co["kind"]) for co in p.get("callouts") or []]
            times = times or [(p["n"] / FPS * fr, "") for fr in (0.2, 0.5, 0.8)]
            for t, what in times:
                cj = next((j for j in chunks if j["k0"] <= t * FPS < j["k0"] + j["n"]), None)
                if cj:
                    jobs.append(dict(kind="aroll", chunk=cj, t=t, what=what, keep=a.stills))
    t0 = time.time()
    a._media = media
    with _pool(a) as ex:
        res = list(ex.map(_still, jobs))
    tiles = []
    sd = os.path.join(P.build, "stills")
    os.makedirs(sd, exist_ok=True)
    for k, (lab, im, full) in enumerate(res):
        im = im.copy()
        cv2.rectangle(im, (0, 0), (384, 22), (23, 11, 8), -1)
        cv2.putText(im, lab[:44], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 234, 214), 1, cv2.LINE_AA)
        tiles.append(im)
        if full is not None:
            cv2.imwrite(os.path.join(sd, "%03d.jpg" % k), cv2.cvtColor(full, cv2.COLOR_RGB2BGR),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    cols = 6
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
    cv2.imwrite(P.sheet, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print("preview sheet: %s  (%d stills, %.0fs)" % (P.sheet, len(res), time.time() - t0))


# ====================================================================== cli
def set_res(res):
    """Output resolution for this process and every worker (DOC_RES is inherited)."""
    global W, H
    W, H = D.set_res(res)


def _avail_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except ImportError:
        pass
    try:                                                     # Linux / Colab
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 2 ** 20
    except OSError:
        pass
    try:                                                     # macOS: total RAM, assume half is free
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30 * 0.5
    except (ValueError, OSError):
        return 8.0


def safe_jobs(req, res):
    """All cores by default, but never more workers than free RAM holds (measured peak RSS of a
    worker with every scene type cached: ~0.9 GB at 1080p, ~2.0 GB at 4K; +25 % headroom)."""
    per = 2.5 if res == "4k" else 1.1
    cpu = os.cpu_count() or 4
    mem_cap = max(1, int((_avail_gb() - 1.5) / per))
    n = min(req or cpu, mem_cap)
    if req and n < req:
        print("--jobs %d -> %d: %.1f GB free RAM at %s (~%.1f GB per worker)" % (req, n, _avail_gb(), res, per))
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["transcribe", "align", "check_sync", "fetch", "matte", "plan", "preview", "render",
                                      "all"])
    ap.add_argument("--work", default=os.environ.get("JLPT_WORK", HERE))
    ap.add_argument("--build", default=os.environ.get("JLPT_BUILD"))
    ap.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores, "
                    "capped by free RAM: ~1 GB/worker at 1080p, ~2.5 GB/worker at 4K)")
    ap.add_argument("--res", default=os.environ.get("DOC_RES", "1080p"), choices=sorted(D.RES))
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "vt", "x264"])
    ap.add_argument("--engine", default="auto", choices=["auto", "faster-whisper", "whisper.cpp"])
    ap.add_argument("--limit", type=float, default=None, help="test: first SEC seconds of each recorded part")
    ap.add_argument("--sample", action="store_true", help="~45 s check: cold open + 15 s start + 15 s middle + 10 s end"
                    " -> jlpt_exam_preview_<res>.mp4")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-capture", action="store_true", help="fetch: skip Playwright page captures")
    ap.add_argument("--stills", action="store_true", help="preview: also save full-size JPG stills")
    a = ap.parse_args()
    set_res(a.res)
    a.jobs = safe_jobs(a.jobs, a.res)
    P = Paths(a.work, a.build)
    stages = ["transcribe", "fetch", "preview", "render"] if a.stage == "all" else [a.stage]
    for s in stages:
        print("\n==== %s ====" % s)
        globals()["stage_" + s](a, P)


if __name__ == "__main__":
    main()
