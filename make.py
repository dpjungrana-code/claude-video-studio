#!/usr/bin/env python3
"""One command: project folder -> finished mp4.

  .tools/bin/python3 make.py projects/<name> [--format shorts|youtube]
                       [--audio my_voice.wav]   (alias --voice)
                       [--preview]              stills + contact sheet only, no encode
                       [--frames 10 50 90]      render single frames to PNG
                       [--sheet]                cast design sheet
                       [--draft]                fast half-res animatic with audio + captions
                                                (-> <name>_<format>_draft.mp4, ~3-4x faster)
                       [--studio]               browser preview: scrub/play the timeline with
                                                audio, no frame rendering (tools/studio)
                       [--encoder vt|x264]      vt = VideoToolbox (default), x264 = CRF 20
                       [--force] [--jobs N]

Outputs land in projects/<name>/: <name>_<format>.mp4, build/<format>/... (segments,
timeline, mix, thumbs), contact_<format>.png.  Re-running resumes: unchanged scenes
are not re-rendered, unchanged sentences are not re-voiced, sprites come from assets/.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np                                    # noqa: E402
import cv2                                            # noqa: E402

from kit.config import CFG, set_format, KIT_VERSION, ENCODERS, VT_RATE   # noqa: E402
from kit.raster import FFMPEG                         # noqa: E402

G = {}          # per-worker state


# ------------------------------------------------------------------ worker
def _init(fmt, pdir, tl_path, plan_path, draft=False, out_dir=None):
    set_format(fmt)
    G["draft"] = draft
    from lib import director, sets
    G["pj"] = director.load_project(pdir)
    G["tl"] = json.load(open(tl_path))
    pl = json.load(open(plan_path))
    G["scenes"], G["events"] = pl["scenes"], pl["events"]
    G["set"] = sets.SETS[G["pj"].get("set", "station_square")]
    G["thumbs"] = os.path.join(out_dir or os.path.dirname(plan_path), "thumbs")
    os.makedirs(G["thumbs"], exist_ok=True)


def _grade(img, r):
    """Cool shift, desaturation and flash folded into one 3x4 colour matrix."""
    cool, ds, fl = r.get("cool", 0.0), r.get("desat", 0.0), r.get("flash", 0.0)
    if not (cool or ds or fl):
        return img
    k = (1 - 0.16 * cool) + 0.16 * cool * np.array([0.72, 0.82, 1.2])
    Mx = np.diag(k)
    if ds:
        L = np.tile([0.299, 0.587, 0.114], (3, 1))
        Mx = ((1 - ds) * np.eye(3) + ds * L) @ Mx
    off = fl * 0.38 * np.array([1.0, 0.95, 0.85])
    return cv2.transform(img, np.hstack([Mx, off[:, None]]).astype(np.float32))


def _whip(img, w, d):
    if w <= 0.01:
        return img
    s = img.shape[1] / 1080.0                # follows the (draft) canvas width
    k = int(1 + w * 110 * s)
    out = cv2.blur(img, (k, max(1, k // 6)))
    return np.roll(out, int(d * w * 160 * s), axis=1)


def render_frame(f):
    from lib.shots import ShotCtx, TEMPLATES
    from kit.sprite import compose
    from kit.finish import old_cartoon, quick, to_u8
    from kit.caption import burn_text
    scenes = G["scenes"]
    s = next(sc for sc in scenes if sc["f0"] <= f < sc["f1"])
    c = ShotCtx(f, s["t0"], s["t1"], s, G["pj"], G["set"], G["events"], G["tl"]["venv"], G["tl"]["words"])
    r = TEMPLATES[s["shot"]](c)
    draft = G.get("draft")
    img = _grade(compose(r["layers"], scale=0.5 if draft else 1.0), r)
    img = quick(img) if draft else old_cartoon(img, f / CFG.FPS, f, r.get("flash", 0.0))
    # blur-whip transitions: 2 frames out + 3 frames in at every cut
    w, d = r.get("whip", 0.0), (1 if s["i"] % 2 == 0 else -1)
    fo, fi = s["f1"] - f, f - s["f0"]
    if s["i"] < len(scenes) - 1 and fo <= 2:
        w = max(w, [0, 0.9, 0.5][fo])
    if s["i"] > 0 and fi < 3:
        w, d = max(w, [1.0, 0.6, 0.25][fi]), (1 if (s["i"] - 1) % 2 == 0 else -1)
    img = _whip(img, w, d)
    u8 = to_u8(img)
    if draft:                                # captions burned at full size: same layout as final
        u8 = cv2.resize(u8, (CFG.W, CFG.H), interpolation=cv2.INTER_LINEAR)
    t = f / CFG.FPS
    for cap in G["tl"]["captions"]:
        if cap["t0"] <= t < cap["t1"]:
            age = f - int(round(cap["t0"] * CFG.FPS))
            u8 = burn_text(u8, cap["text"], 0.42 if age < 3 else 1.0)
            break
    if f % 12 == 0:
        th = cv2.resize(u8, (CFG.W // 4, CFG.H // 4), interpolation=cv2.INTER_AREA)
        cv2.imwrite(os.path.join(G["thumbs"], "%06d.jpg" % f), cv2.cvtColor(th, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    return u8.tobytes()


# ------------------------------------------------------------------ main process
def code_hash():
    h = hashlib.sha1(KIT_VERSION.encode())
    for p in sorted(glob.glob(os.path.join(ROOT, "kit", "*.py")) + glob.glob(os.path.join(ROOT, "lib", "*.py"))):
        h.update(open(p, "rb").read())
    return h.hexdigest()[:12]


def enc_args(encoder, draft=False):
    rate = VT_RATE["draft" if draft else "final"]
    if encoder == "x264" and draft:
        return ["-c:v", "libx264", "-crf", "26", "-preset", "veryfast", "-pix_fmt", "yuv420p"]
    return [a.format(rate="%dM" % rate, peak="%dM" % int(rate * 1.5)) for a in ENCODERS[encoder]]


def pick_encoder(want):
    """VideoToolbox if it can open on this machine, else libx264."""
    if want != "vt":
        return want
    p = subprocess.run([FFMPEG, "-v", "error", "-f", "lavfi", "-i", "color=c=gray:s=256x256:d=0.2", "-frames:v", "4"]
                       + enc_args("vt") + ["-f", "null", "-"], capture_output=True)
    if p.returncode != 0:
        print("note: h264_videotoolbox unavailable, using libx264", flush=True)
        return "x264"
    return "vt"


def ffmpeg_writer(path, encoder="vt", draft=False):
    return subprocess.Popen([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                             "-s", "%dx%d" % (CFG.W, CFG.H), "-r", str(CFG.FPS), "-i", "-"]
                            + enc_args(encoder, draft) + ["-r", str(CFG.FPS), path], stdin=subprocess.PIPE)


def contact_sheet(thumb_dir, out, n_max=48):
    files = sorted(glob.glob(os.path.join(thumb_dir, "*.jpg")))
    if not files:
        return
    pick = [files[int(i)] for i in np.linspace(0, len(files) - 1, min(n_max, len(files)))]
    ims = [cv2.imread(p) for p in pick]
    h, w = ims[0].shape[:2]
    cols = 6 if CFG.H > CFG.W else 4
    rows = (len(ims) + cols - 1) // cols
    sheet = np.full((rows * (h + 30) + 8, cols * (w + 8) + 8, 3), (8, 11, 23), np.uint8)
    for i, (p, im) in enumerate(zip(pick, ims)):
        x, y = 8 + (i % cols) * (w + 8), 8 + (i // cols) * (h + 30)
        sheet[y:y + h, x:x + w] = im
        f = int(os.path.basename(p)[:-4])
        cv2.putText(sheet, "f%d %.2fs" % (f, f / CFG.FPS), (x + 4, y + h + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (214, 234, 245), 1, cv2.LINE_AA)
    cv2.imwrite(out, sheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("--format", choices=["shorts", "youtube"])
    ap.add_argument("--audio", "--voice", dest="audio")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--frames", nargs="*", type=int)
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--draft", action="store_true", help="half-res animatic, quick finish, fast encode")
    ap.add_argument("--studio", action="store_true", help="export the timeline for the browser preview and serve it")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-serve", action="store_true", help="with --studio: export only, don't start the server")
    ap.add_argument("--encoder", choices=["vt", "x264"], default="vt")
    ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30
    try:
        phys = int(subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True).stdout)
    except Exception:
        phys = os.cpu_count()
    ap.add_argument("--jobs", type=int, default=max(1, min(os.cpu_count(), phys + 1, int(ram_gb // 2))),
                    help="worker processes (default: physical cores + 1, ~2 GB RAM each)")
    a = ap.parse_args()

    pdir = os.path.abspath(a.project)
    pj0 = json.load(open(os.path.join(pdir, "project.json")))
    fmt = a.format or pj0.get("format", "shorts")
    set_format(fmt)
    from lib import director
    pj = director.load_project(pdir)
    name = os.path.basename(pdir.rstrip("/"))
    bdir = os.path.join(pdir, "build", fmt)
    os.makedirs(bdir, exist_ok=True)

    if a.sheet:
        from lib.sheets import design_sheet
        print("wrote", design_sheet(pj, os.path.join(pdir, "design_sheet.png")))
        return

    t_start = time.time()
    tl = director.build_timeline(pj, bdir, a.audio)
    scenes, events = director.plan(pj, tl)
    plan_path = os.path.join(bdir, "plan.json")
    json.dump(dict(scenes=scenes, events=events), open(plan_path, "w"), ensure_ascii=False, indent=1)
    tl_path = os.path.join(bdir, "timeline.json")
    print("voice: %s | %.2fs | %d frames @ %d fps | %d scenes | %s" % (
        tl["source"], tl["dur"], tl["frames"], CFG.FPS, len(scenes), fmt))
    for s in scenes:
        print("  %2d %-12s %6.2f-%6.2f" % (s["i"], s["shot"], s["t0"], s["t1"]))
    init = (fmt, pdir, tl_path, plan_path)

    if a.studio:
        from tools.studio import export as studio_export
        studio_export.run(pj, tl, scenes, events, pdir, bdir, fmt, a.port, a.jobs, not a.no_serve)
        return

    if a.frames is not None or a.preview:
        frames = a.frames if a.frames else [int((s["f0"] + s["f1"]) / 2) for s in scenes]
        os.makedirs(os.path.join(bdir, "stills"), exist_ok=True)
        with ProcessPoolExecutor(min(a.jobs, len(frames)), initializer=_init, initargs=init) as ex:
            for f, buf in zip(frames, ex.map(render_frame, frames)):
                im = np.frombuffer(buf, np.uint8).reshape(CFG.H, CFG.W, 3)
                p = os.path.join(bdir, "stills", "%06d.png" % f)
                cv2.imwrite(p, cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
                print("still", p)
        print("%.1fs" % (time.time() - t_start))
        return

    mix = director.soundtrack(pj, tl, scenes, events, bdir)
    ch = code_hash()
    enc = pick_encoder(a.encoder)
    sdir = os.path.join(bdir, "draft") if a.draft else bdir
    os.makedirs(sdir, exist_ok=True)
    init = init + (a.draft, sdir)
    print("encoder: %s%s | jobs %d" % (enc, " (draft)" if a.draft else "", a.jobs), flush=True)
    segs = []
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=init) as ex:
        for s in scenes:
            seg = os.path.join(sdir, "seg_%04d.mp4" % s["i"])
            stamp = hashlib.sha1(json.dumps([ch, tl["key"], s, events, CFG.name, enc, a.draft], sort_keys=True,
                                            ensure_ascii=False).encode()).hexdigest()
            segs.append(seg)
            if not a.force and os.path.exists(seg) and os.path.exists(seg + ".ok") and open(seg + ".ok").read() == stamp:
                continue
            t0 = time.time()
            w = ffmpeg_writer(seg, enc, a.draft)
            frames = range(s["f0"], s["f1"])
            for buf in ex.map(render_frame, frames, chunksize=2):
                w.stdin.write(buf)
            w.stdin.close()
            w.wait()
            open(seg + ".ok", "w").write(stamp)
            print("  scene %d %-12s %3d frames %.1fs (%.2f s/frame)" % (
                s["i"], s["shot"], len(frames), time.time() - t0, (time.time() - t0) / max(1, len(frames))), flush=True)
    for old in glob.glob(os.path.join(sdir, "seg_*.mp4")):
        if old not in segs:
            os.remove(old)
            if os.path.exists(old + ".ok"):
                os.remove(old + ".ok")
    lst = os.path.join(sdir, "concat.txt")
    open(lst, "w").write("".join("file '%s'\n" % p for p in segs))
    final = os.path.join(pdir, "%s_%s%s.mp4" % (name, fmt, "_draft" if a.draft else ""))
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-i", mix,
                    "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
                    "-movflags", "+faststart", "-shortest", final], check=True)
    contact_sheet(os.path.join(sdir, "thumbs"), os.path.join(pdir, "contact_%s%s.png" % (fmt, "_draft" if a.draft else "")))
    print("wrote %s  (%.0fs total)" % (final, time.time() - t_start))


if __name__ == "__main__":
    main()
