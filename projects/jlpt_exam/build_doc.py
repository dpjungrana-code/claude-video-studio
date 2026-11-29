#!/usr/bin/env python3
"""jlpt_exam: [starting video] -> [documentary on the voiceover] -> [ending video], 1920x1080 @ 24.

Stages (run in order; each one resumes / reuses what is already on disk):
  transcribe   GPU faster-whisper (Colab) or local whisper.cpp (Mac) on the 3 sources, then
               align the voiceover to script.txt (exact spelling) and write editable
               start_transcript.txt / end_transcript.txt  (edit these, then re-run `align`)
  align        re-run only the alignment (after editing the transcripts or script.txt)
  fetch        free real media (Wikimedia Commons, optional Pexels, Playwright captures)
  plan         print the scene timeline + caption chunks (no rendering)
  preview      one still per scene + A-roll stills -> <work>/preview_sheet.png
  render       parallel frames + GPU encode + 0.3 s crossfades + -14 LUFS mix
               -> <work>/jlpt_exam_final.mp4

  python projects/jlpt_exam/build_doc.py <stage> [--work DIR] [--build DIR] [--jobs N]
        [--res 1080p|4k] [--encoder auto|nvenc|vt|x264] [--limit SEC] [--force]

--work   folder holding starting.MOV / ending.MOV / the voiceover (default: this folder;
         Colab: /content/drive/MyDrive/claude_video_media/jlpt_exam).  Outputs land here.
--build  scratch folder for segments (default <work>/build; Colab: /content/jlpt_build).
--limit  quick test: only the first SEC seconds of each part.
--res    1080p (default) or 4k = native 3840x2160: cards/text/photos drawn at 4K density, 4K
         sources kept native (1080p sources upscaled with lanczos), NVENC 45 Mb/s VBR, output
         <work>/jlpt_exam_final_4k.mp4.  `fetch --res 4k` upgrades photos to 3840-px thumbnails.
Scene beats, media queries, levels and captions live in doc.json next to this file.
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
from kit.voice import chunk_captions                         # noqa: E402

FPS = D.FPS
W, H = D.OW, D.OH              # OUTPUT pixels (1920x1080 or 3840x2160; set by --res / DOC_RES)
SR = D.SR
CFG = json.load(open(os.path.join(HERE, "doc.json"), encoding="utf-8"))
SCRIPT = os.path.join(HERE, "script.txt")
ROLES = ("start", "middle", "end")
MEDIA_EXT = {".mov", ".mp4", ".m4v", ".mkv", ".webm", ".m4a", ".wav", ".mp3", ".aac", ".flac", ".ogg"}


# ====================================================================== paths / sources
class Paths:
    def __init__(self, work, build):
        self.work = os.path.abspath(work)
        self.build = os.path.abspath(build or os.path.join(self.work, "build"))
        self.tr = os.path.join(self.work, "transcripts")
        self.al = os.path.join(self.work, "aligned")
        self.media = os.path.join(self.work, "media")
        self.final = os.path.join(self.work, CFG.get("output", "jlpt_exam_final.mp4"))
        self.sheet = os.path.join(self.work, "preview_sheet.png")
        for d in (self.build, self.tr, self.al):
            os.makedirs(d, exist_ok=True)

    def transcript_txt(self, role):
        return os.path.join(self.work, "%s_transcript.txt" % role)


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


def load_pcm(path, ss=0.0, dur=None, af=None, ch=2):
    cmd = [FFMPEG, "-v", "error", "-ss", "%.3f" % ss, "-i", path]
    if dur:
        cmd += ["-t", "%.3f" % dur]
    if af:
        cmd += ["-af", af]
    cmd += ["-vn", "-ar", str(SR), "-ac", str(ch), "-f", "f32le", "-"]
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


def stage_align(a, P):
    # --- middle: exact script spelling, whisper timing
    words, secs = AL.script_words(open(SCRIPT, encoding="utf-8").read())
    asr = _asr(P, "middle")
    al = AL.align(words, asr)
    cov, span = AL.coverage(al)
    json.dump(dict(words=al, sections=secs, coverage=cov, span=span), open(os.path.join(P.al, "middle.json"), "w"),
              ensure_ascii=False, indent=0)
    rep = ["voiceover vs script.txt: %.0f %% of script words matched, spoken span %.1f-%.1f s" % (cov * 100, *span)]
    sent = {}
    for w in al:
        sent.setdefault(w["s"], []).append(w)
    first = next((w for w in al if w["spoken"]), None)
    last = next((w for w in reversed(al) if w["spoken"]), None)
    rep.append("first spoken words: %s" % " ".join(x["w"] for x in al[al.index(first):al.index(first) + 8]) if first else "")
    rep.append("last spoken words:  %s" % " ".join(x["w"] for x in al[max(0, al.index(last) - 7):al.index(last) + 1]) if last else "")
    weak = []
    for s, ws in sent.items():
        sp = [w for w in ws if w["spoken"]]
        if sp and len([w for w in ws if w["ok"]]) / len(ws) < 0.5:
            weak.append("  %6.1fs  %s" % (ws[0]["t0"], " ".join(w["w"] for w in ws)[:110]))
    if weak:
        rep.append("sentences with weak matches (timing interpolated; check the captions here):")
        rep += weak
    txt = "\n".join(rep)
    open(os.path.join(P.al, "middle_report.txt"), "w", encoding="utf-8").write(txt + "\n")
    print(txt)
    # --- start / end: your reviewed transcript (created from whisper the first time)
    for role in ("start", "end"):
        asr = _asr(P, role)
        tp = P.transcript_txt(role)
        if not os.path.exists(tp):
            open(tp, "w", encoding="utf-8").write("\n".join(_lines_from_asr(asr)) + "\n")
            print("\n%s: wrote %s  <- review/edit the words, then run `align` again" % (role, tp))
        text = open(tp, encoding="utf-8").read()
        ws, _ = AL.script_words(text)
        al2 = AL.align(ws, asr)
        cov2, span2 = AL.coverage(al2)
        json.dump(dict(words=al2, coverage=cov2, span=span2), open(os.path.join(P.al, "%s.json" % role), "w"),
                  ensure_ascii=False, indent=0)
        print("\n=== %s transcript (%s, %.0f %% matched to audio) ===" % (role, os.path.basename(tp), cov2 * 100))
        print(text.strip())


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


def _trim(words, dur, auto, asr=None, pad_in=0.45, pad_out=0.7, min_lead=1.2):
    """Cut long silence at the head/tail.  Uses whichever is wider: the script words or the
    ASR words, so ad-libs that are not in the script are never cut off."""
    sp = [w for w in words if w.get("spoken", True)]
    t_in, t_out = 0.0, dur
    if auto and sp:
        first, last = sp[0]["t0"], sp[-1]["t1"]
        if asr:
            clean = AL.dehallucinate(asr)
            if clean:
                first, last = min(first, clean[0][1]), max(last, clean[-1][2])
        if first > min_lead:
            t_in = max(0.0, first - pad_in)
        if dur - last > min_lead + 0.5:
            t_out = min(dur, last + pad_out)
    return t_in, t_out


def build_timeline(P, limit=None, verbose=True):
    src = find_sources(P)
    x = CFG.get("xfade", 0.3)
    parts = []
    for role in ROLES:
        al = _aligned(P, role)
        dur = probe_dur(src[role])
        tr = CFG.get("trim", {}).get(role)
        t_in, t_out = _trim(al["words"], dur, CFG.get("auto_trim", True), _asr(P, role))
        if tr:
            t_in = tr[0] if tr[0] is not None else t_in
            t_out = tr[1] if len(tr) > 1 and tr[1] is not None else t_out
        if limit:
            t_out = min(t_out, t_in + limit)
        n = int(round((t_out - t_in) * FPS))
        words = []
        for w in al["words"]:
            if w.get("spoken", True) and w["t0"] >= t_in - 0.05 and w["t1"] <= t_out + 0.3:
                words.append(dict(w, t0=max(0.0, w["t0"] - t_in), t1=w["t1"] - t_in))
        cw = CFG["captions"]["words"]
        caps = chunk_captions(words, cw[0], cw[1]) if words else []
        caps = [dict(c, text=c["text"].replace("—", " ").strip()) for c in caps if c["t0"] < n / FPS]
        parts.append(dict(role=role, src=src[role], t_in=t_in, n=n, words=words, caps=caps,
                          video=has_video(src[role]), sections=al.get("sections", [])))
    # global offsets (frames): each part overlaps the previous one by the crossfade
    xf = int(round(x * FPS))
    g = 0
    for p in parts:
        p["g0"] = g
        g += p["n"] - xf
    total = g + xf
    mid = parts[1]
    mid["scenes"] = plan_scenes(mid, CFG["beats"], media_index(P))
    if verbose:
        for p in parts:
            print("%-6s %-28s in %6.2fs  %6.2fs (%5d f)  starts %7.2fs  %3d captions%s" % (
                p["role"], os.path.basename(p["src"])[:28], p["t_in"], p["n"] / FPS, p["n"], p["g0"] / FPS,
                len(p["caps"]), "  %d scenes" % len(p["scenes"]) if "scenes" in p else ""))
        print("total %.2fs (%d frames), crossfades %.2fs" % (total / FPS, total, x))
    return dict(parts=parts, total=total, xf=xf)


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
    """Render one segment (a documentary scene or a whole A-roll part) to an mp4."""
    t0 = time.time()
    out, enc = job["out"], job["enc"]
    for attempt in (enc, "x264"):
        proc = _encoder_proc(out, attempt)
        try:
            frames = _doc_frames(job) if job["kind"] == "doc" else _aroll_frames(job)
            for u8 in frames:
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


def _aroll_frames(job):
    """Decode the real-face video (scaled, 24 fps), warm grade, captions moved to the top
    for any caption whose lower-third box would cover a detected face."""
    import cv2
    n = job["n"]
    vf = job["vf"] + ",fps=%d" % FPS
    cmd = [FFMPEG, "-v", "error", "-ss", "%.3f" % job["t_in"], "-i", job["src"], "-t", "%.3f" % (n / FPS + 0.5),
           "-an", "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    lut = _lut()
    sz = W * H * 3
    last = np.zeros((H, W, 3), np.uint8)
    ypos = {}
    size = CFG["captions"].get("size", 70)
    for k in range(n):
        buf = p.stdout.read(sz)
        if len(buf) == sz:
            last = np.frombuffer(buf, np.uint8).reshape(H, W, 3)
        u8 = cv2.LUT(last, lut)
        t = k / FPS
        c = _cap_at(job["caps"], t)
        if c:
            key = (c["t0"], c["text"])
            if key not in ypos:
                box = D.caption_box(c["text"], D.CAP_Y, size, px=True)
                hit = any(_overlap(box, fb) > 0.12 for fb in _faces(u8))
                ypos[key] = 0.12 if hit else D.CAP_Y
                if hit:
                    print("  caption moved to top (face below): %.1fs %s" % (t, c["text"]), flush=True)
            D.burn_caption_u8(u8, c["text"], _cap_alpha(c, t), ypos[key], size)   # caption band only
        yield u8
    p.stdout.close()
    p.wait()


# ====================================================================== audio
def lufs(path):
    r = subprocess.run([FFMPEG, "-hide_banner", "-nostats", "-i", path, "-af", "ebur128=framelog=quiet", "-f", "null",
                        "-"], capture_output=True, text=True).stderr
    vals = [ln for ln in r.splitlines() if ln.strip().startswith("I:")]
    return float(vals[-1].split()[1]) if vals else -70.0


def _wav(path, x):
    from scipy.io import wavfile
    wavfile.write(path, SR, np.clip(x, -1, 1).astype(np.float32))


def build_mix(P, TL):
    """Each voice part: same EQ + gentle compression, levelled to the target LUFS; equal-power
    0.3 s crossfades; procedural SFX at -20 dB; ambient bed at -26 dB ducked under the voice;
    final -14 LUFS / -1 dBTP."""
    A = CFG["audio"]
    xf = TL["xf"] / FPS
    n_tot = int(TL["total"] / FPS * SR)
    bus = np.zeros((n_tot, 2), np.float32)
    voice_env = np.zeros(n_tot, np.float32)
    eq = A.get("voice_chain", "highpass=f=80,lowpass=f=15000,afftdn=nr=6:nf=-35,"
                              "equalizer=f=250:t=q:w=1.0:g=-1.5,equalizer=f=3500:t=q:w=1.2:g=1.5,"
                              "acompressor=threshold=-22dB:ratio=2.5:attack=8:release=180:makeup=2")
    for p in TL["parts"]:
        seg = load_pcm(p["src"], p["t_in"], p["n"] / FPS, eq)
        need = p["n"] * SR // FPS
        seg = seg[:need] if len(seg) >= need else np.vstack([seg, np.zeros((need - len(seg), 2), np.float32)])
        tmp = os.path.join(P.build, "lvl_%s.wav" % p["role"])
        _wav(tmp, seg)
        L = lufs(tmp)
        seg *= 10 ** ((A.get("lufs", -14) - L) / 20)
        nx = int(xf * SR)
        ramp = np.sin(np.linspace(0, np.pi / 2, nx)).astype(np.float32)[:, None]
        if p["role"] != "start":
            seg[:nx] *= ramp
        if p["role"] != "end":
            seg[-nx:] *= ramp[::-1]
        i0 = p["g0"] * SR // FPS
        m = min(len(seg), n_tot - i0)
        bus[i0:i0 + m] += seg[:m]
        e = np.abs(seg[:m]).max(1)
        k = int(0.05 * SR)
        e = np.convolve(e, np.ones(k, np.float32) / k, mode="same")
        voice_env[i0:i0 + m] = np.maximum(voice_env[i0:i0 + m], e)
        print("  %-6s voice %.1f LUFS -> %.0f" % (p["role"], L, A.get("lufs", -14)))
    # music bed over the documentary part, ducked by the voice envelope
    mid = TL["parts"][1]
    b0 = max(0.0, mid["g0"] / FPS - 1.0)
    b1 = min(TL["total"] / FPS, (mid["g0"] + mid["n"]) / FPS + 0.8)
    bed = D.music_bed(b1 - b0 + 0.1, seed=A.get("music_seed", 4))
    i0, i1 = int(b0 * SR), int(b0 * SR) + len(bed)
    i1 = min(i1, n_tot)
    bed = bed[:i1 - i0]
    speak = voice_env[i0:i1] > (np.percentile(voice_env[voice_env > 0], 30) if (voice_env > 0).any() else 1)
    target = np.where(speak, A.get("music_db", -26), A.get("music_gap_db", -22)).astype(np.float32)
    # smooth: fast duck (0.12 s), slow release (0.7 s)
    g = np.empty_like(target)
    cur = target[0]
    a_dn, a_up = 1 - np.exp(-1 / (0.12 * SR)), 1 - np.exp(-1 / (0.7 * SR))
    step = 480                                               # 10 ms control rate
    for j in range(0, len(target), step):
        tv = target[j:j + step].min()
        a = a_dn * step if tv < cur else a_up * step
        cur = cur + (tv - cur) * min(1.0, a)
        g[j:j + step] = cur
    gain = 10 ** (g / 20) / 0.25                             # bed RMS is 0.25
    nf = len(bed)
    fade = np.minimum(1, np.minimum(np.arange(nf) / (2.0 * SR), (nf - np.arange(nf)) / (2.5 * SR)))
    bus[i0:i1] += bed * (gain * fade)[:, None].astype(np.float32)
    # SFX
    sfx_g = 10 ** (A.get("sfx_db", -20) / 20)
    trim = dict(whoosh=0.8, paper=0.9, chime=0.8, chime_s=0.7, thud=1.0, boom=1.5, tick=0.45, scratch=0.35,
                tap=0.8, pop=0.8)
    cues = sfx_cues(TL)
    for k, (t, kind) in enumerate(cues):
        clip = D.sfx(kind, k).astype(np.float32) * (sfx_g * trim.get(kind, 1.0))
        i = int(t * SR)
        if i < 0:
            clip, i = clip[-i:], 0
        m = min(len(clip), n_tot - i)
        if m > 0:
            bus[i:i + m] += clip[:m]
    pre = os.path.join(P.build, "mix_pre.wav")
    _wav(pre, bus)
    L = lufs(pre)
    out = os.path.join(P.build, "mix.wav")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", pre, "-af",
                    "volume=%.2fdB,alimiter=limit=0.84:level=false" % (A.get("lufs", -14) - L), "-c:a", "pcm_s16le",
                    out], check=True)
    print("  mix: %d SFX cues, %.1f LUFS -> %.1f LUFS (-1 dBTP limiter)" % (len(cues), L, lufs(out)))
    return out


def sfx_cues(TL):
    mid = TL["parts"][1]
    g0 = mid["g0"] / FPS
    cues = [(g0 - 0.25, "whoosh"), ((TL["parts"][2]["g0"]) / FPS - 0.25, "whoosh")]
    for sc in mid["scenes"]:
        t0 = g0 + sc["f0"] / FPS
        if sc["i"] > 0 and not sc["p"].get("no_whoosh"):
            cues.append((t0 - 0.22, "whoosh"))
        for lt, kind in D.SFX_CUES(sc):
            cues.append((t0 + lt, kind))
    return sorted(cues)


# ====================================================================== stages: plan / preview / render
def stage_plan(a, P):
    TL = build_timeline(P, a.limit)
    mid = TL["parts"][1]
    lens = [s["dur"] for s in mid["scenes"]]
    print("\nscenes: %d, mean %.1fs, max %.1fs" % (len(lens), np.mean(lens), max(lens)))
    for s in mid["scenes"]:
        cap = _cap_at(mid["caps"], s["t0"] + 0.1)
        print("  %3d %7.2fs %5.1fs  %-19s %-34s | %s" % (
            s["i"], s["t0"], s["dur"], s["type"], json.dumps(s["p"], ensure_ascii=False)[:34],
            cap["text"] if cap else ""))
    return TL


def _jobs(TL, P, enc):
    jobs = []
    for p in TL["parts"]:
        if p["role"] == "middle":
            for sc in p["scenes"]:
                caps = [c for c in p["caps"] if c["t1"] > sc["f0"] / FPS and c["t0"] < sc["f1"] / FPS]
                job = dict(kind="doc", name="scene_%03d" % sc["i"], scene=sc, caps=caps, cost=sc["dur"] * 0.25)
                jobs.append(job)
        else:
            job = dict(kind="aroll", name="aroll_%s" % p["role"], src=p["src"], vf=source_vf(p["src"], W, H),
                       t_in=p["t_in"], n=p["n"],
                       caps=p["caps"], cost=p["n"] / FPS * 0.06)
            jobs.append(job)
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


def stage_render(a, P):
    TL = build_timeline(P, a.limit)
    enc = pick_encoder(a.encoder)
    print("output %dx%d  encoder: %s  jobs: %d" % (W, H, enc, a.jobs))
    for p in TL["parts"]:
        if p["video"]:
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
        todo.sort(key=lambda j: -j["cost"])                         # long A-roll parts first
        a._media = media
        with _pool(a) as ex:
            futs = [ex.submit(run_job, j) for j in todo]
            for k, fu in enumerate(as_completed(futs)):
                name, dt, used = fu.result()
                print("  [%3d/%d] %-16s %6.1fs %s  (elapsed %.0fs)" % (k + 1, len(todo), name, dt, used,
                                                                      time.time() - t0), flush=True)
    print("audio mix ...")
    mix = build_mix(P, TL)
    # middle: concat scene segments (same codec settings -> stream copy)
    mids = [j for j in jobs if j["kind"] == "doc"]
    lst = os.path.join(P.build, "middle.txt")
    open(lst, "w").write("".join("file '%s'\n" % j["out"] for j in mids))
    mid_mp4 = os.path.join(P.build, "middle.mp4" if W <= 1920 else "middle_4k.mp4")
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", mid_mp4],
                   check=True)
    seg = {j["name"]: j["out"] for j in jobs}
    ins = [seg["aroll_start"], mid_mp4, seg["aroll_end"]]
    n = [p["n"] for p in TL["parts"]]
    xf = TL["xf"] / FPS
    off1 = n[0] / FPS - xf
    off2 = (n[0] + n[1]) / FPS - 2 * xf
    fc = ("[0:v]settb=AVTB,fps=%d,format=yuv420p[v0];[1:v]settb=AVTB,fps=%d,format=yuv420p[v1];"
          "[2:v]settb=AVTB,fps=%d,format=yuv420p[v2];"
          "[v0][v1]xfade=transition=fade:duration=%.3f:offset=%.3f[v01];"
          "[v01][v2]xfade=transition=fade:duration=%.3f:offset=%.3f,format=yuv420p," + SET_709 + "[v]") % (
        FPS, FPS, FPS, xf, off1, xf, off2)
    tmp = os.path.join(P.build, "final_tmp.mp4")
    cmd = [FFMPEG, "-v", "error", "-stats", "-y"]
    for i in ins:
        cmd += ["-i", i]
    cmd += ["-i", mix, "-filter_complex", fc, "-map", "[v]", "-map", "3:a"]
    for attempt in (enc, "x264"):
        r = subprocess.run(cmd + enc_args(attempt, "final") + ["-pix_fmt", "yuv420p"] + BT709_TAGS +
                           ["-r", str(FPS), "-c:a", "aac",
                                                          "-b:a", "192k", "-ar", "48000", "-shortest",
                                                          "-movflags", "+faststart", tmp])
        if r.returncode == 0:
            break
        print("final encode with %s failed, retrying with libx264" % attempt)
    else:
        sys.exit("final encode failed")
    out = P.final if W <= 1920 else P.final.replace(".mp4", "_4k.mp4")
    if a.limit:
        out = out.replace(".mp4", "_test%gs.mp4" % a.limit)
    shutil.move(tmp, out)
    d = probe_dur(out)
    print("\nDONE %s  (%.1fs, %.1f MB, %.0fs wall)" % (out, d, os.path.getsize(out) / 1e6, time.time() - t0))
    cr = os.path.join(P.media, "credits.txt")
    if os.path.exists(cr):
        shutil.copy(cr, os.path.join(P.work, "credits.txt"))
        print("credits for the YouTube description:", os.path.join(P.work, "credits.txt"))


def _still(job):
    """(label, small RGB) for the preview sheet."""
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
    else:
        t = job["t_in"] + job["at"]
        raw = subprocess.run([FFMPEG, "-v", "error", "-ss", "%.2f" % t, "-i", job["src"], "-frames:v", "1", "-vf",
                              source_vf(job["src"], W, H), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True).stdout
        u8 = np.frombuffer(raw, np.uint8)[:W * H * 3].reshape(H, W, 3) if len(raw) >= W * H * 3 else \
            np.zeros((H, W, 3), np.uint8)
        c = _cap_at(job["caps"], job["at"])
        if c:
            u8 = D.burn_caption_u8(u8.copy(), c["text"], 1.0, D.CAP_Y, CFG["captions"].get("size", 70))
        lab = "%s %.1fs" % (job["name"], job["at"])
    return lab, cv2.resize(u8, (384, 216), interpolation=cv2.INTER_AREA), u8 if job.get("keep") else None


def stage_preview(a, P):
    import cv2
    TL = build_timeline(P, a.limit)
    media = media_index(P)
    jobs = []
    for p in TL["parts"]:
        if p["role"] == "middle":
            for sc in p["scenes"]:
                caps = [c for c in p["caps"] if c["t1"] > sc["f0"] / FPS and c["t0"] < sc["f1"] / FPS]
                jobs.append(dict(kind="doc", scene=sc, caps=caps, keep=a.stills))
        else:
            for fr in (0.2, 0.5, 0.8):
                jobs.append(dict(kind="aroll", name=p["role"], src=p["src"], t_in=p["t_in"], at=p["n"] / FPS * fr,
                                 caps=p["caps"]))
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
    ap.add_argument("stage", choices=["transcribe", "align", "fetch", "plan", "preview", "render", "all"])
    ap.add_argument("--work", default=os.environ.get("JLPT_WORK", HERE))
    ap.add_argument("--build", default=os.environ.get("JLPT_BUILD"))
    ap.add_argument("--jobs", type=int, default=None, help="worker processes (default: all cores, "
                    "capped by free RAM: ~1 GB/worker at 1080p, ~2.5 GB/worker at 4K)")
    ap.add_argument("--res", default=os.environ.get("DOC_RES", "1080p"), choices=sorted(D.RES))
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "vt", "x264"])
    ap.add_argument("--engine", default="auto", choices=["auto", "faster-whisper", "whisper.cpp"])
    ap.add_argument("--limit", type=float, default=None, help="test: first SEC seconds of each part")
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
