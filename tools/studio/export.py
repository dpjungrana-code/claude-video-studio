"""Studio export: the whole timeline as per-frame display lists for the browser player.

    .tools/bin/python3 make.py projects/<slug> --studio [--format youtube] [--port 8765] [--no-serve]

No frame is rasterised: each frame is the shot template's display list (cached sprite id +
affine matrix + alpha, per layer with its blur), which costs ~0.003-0.08 s/frame against
~0.5 s/frame for a real render.  Chrome composites the cached PNGs on the GPU, so the whole
video scrubs and plays in real time with the voice/SFX mix and captions (a Remotion-Studio
style preview with no npm install).  The finish pass is only approximated (warm + vignette).

Also writes QA: frames where a caption box covers a face or a hand (CLAUDE.md gotcha),
using the exact head/hand sprite rectangles and the exact caption patch rectangle.

Output: projects/<slug>/build/<fmt>/studio/{index.json, scene_XXXX.json, qa.json}
Player: tools/studio/player.html (served from the repo root, opened automatically).
"""
import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

W_ = {}             # per-worker state


def _init(fmt, pdir, tl_path, plan_path):
    import make
    make._init(fmt, pdir, tl_path, plan_path)
    W_["G"] = make.G
    W_["meta"] = {}


def _meta(part):
    """Sprite metadata without decoding the PNG (builds the sprite first if it isn't cached)."""
    from kit.sprite import CACHE
    k = (part.key, round(part.density, 3))
    m = W_["meta"].get(k)
    if m is None:
        base = CACHE.path(part)
        if not (os.path.exists(base + ".json") and os.path.exists(base + ".png")):
            CACHE.get(part)
        m = json.load(open(base + ".json"))
        m["url"] = os.path.relpath(base + ".png", ROOT)
        if part.cat in ("head", "hand") and not m.get("empty"):
            m["cells"] = _cells(base + ".png", part.cat == "head")
        W_["meta"][k] = m
    return m


def _cells(png, face, n=16):
    """Opaque cells of a sprite (pixel coords of cell centres) for exact, rotation-proof overlap
    tests.  Heads keep only the inner face area (no hair crown, ears or neck)."""
    import cv2
    a = cv2.imread(png, cv2.IMREAD_UNCHANGED)
    h, w = a.shape[:2]
    m = cv2.resize(a[..., 3], (n, n), interpolation=cv2.INTER_AREA) > 127
    v, u = np.nonzero(m)
    uu, vv = (u + 0.5) / n, (v + 0.5) / n
    if face:
        keep = (uu > 0.15) & (uu < 0.85) & (vv > 0.2) & (vv < 0.9)
        uu, vv = uu[keep], vv[keep]
    return np.stack([uu * w, vv * h], 1)


def frame_list(f):
    """Display list for frame f: (layers, grade, used sprite metas, head/hand screen boxes)."""
    from kit.config import CFG
    from lib.shots import ShotCtx, TEMPLATES
    G = W_["G"]
    scenes = G["scenes"]
    s = next(sc for sc in scenes if sc["f0"] <= f < sc["f1"])
    c = ShotCtx(f, s["t0"], s["t1"], s, G["pj"], G["set"], G["events"], G["tl"]["venv"], G["tl"]["words"])
    r = TEMPLATES[s["shot"]](c)
    used, layers, boxes = {}, [], []
    for items, blur in r["layers"]:
        if not items:
            continue
        out = []
        for it in items:
            m = it.M.m
            if it.svg is not None:
                out.append(["s", it.svg, [round(float(v), 4) for v in (m[0, 0], m[1, 0], m[0, 1], m[1, 1])]
                            + [round(float(m[0, 2]), 2), round(float(m[1, 2]), 2)]])
                continue
            if it.alpha <= 0.003:
                continue
            meta = _meta(it.part)
            if meta.get("empty"):
                continue
            A = m[:2, :2] / meta["d"]
            b = m[:2, :2] @ np.array([meta["ox"], meta["oy"]]) + m[:2, 2]
            used[meta["url"]] = [meta["w"], meta["h"]]
            out.append([meta["url"], round(float(A[0, 0]), 5), round(float(A[1, 0]), 5), round(float(A[0, 1]), 5),
                        round(float(A[1, 1]), 5), round(float(b[0]), 2), round(float(b[1]), 2), round(float(it.alpha), 3)])
            cat = it.part.cat
            if cat in ("head", "hand") and blur * CFG.VIEW ** 0.5 < 2.5 and len(meta.get("cells", ())):
                boxes.append((cat, (meta["cells"] @ A.T + b).astype(np.float32)))
        if out:
            layers.append([round(float(blur * CFG.VIEW ** 0.5), 2), out])
    # cut whips exactly as make.render_frame
    w, d = r.get("whip", 0.0), (1 if s["i"] % 2 == 0 else -1)
    fo, fi = s["f1"] - f, f - s["f0"]
    if s["i"] < len(scenes) - 1 and fo <= 2:
        w = max(w, [0, 0.9, 0.5][fo])
    if s["i"] > 0 and fi < 3:
        w, d = max(w, [1.0, 0.6, 0.25][fi]), (1 if (s["i"] - 1) % 2 == 0 else -1)
    grade = [round(float(r.get(k, 0.0)), 3) for k in ("cool", "desat", "flash")] + [round(float(w), 3), d]
    return f, layers, grade, used, boxes


def _caption_boxes(tl):
    from kit.caption import caption_patch
    out = []
    for cap in tl["captions"]:
        p = caption_patch(cap["text"], 1.0)
        if p is None:
            out.append(None)
            continue
        y0, x0, rgb, a = p
        out.append([int(x0), int(y0), int(x0 + a.shape[1]), int(y0 + a.shape[0])])
    return out


def run(pj, tl, scenes, events, pdir, bdir, fmt, port=8765, jobs=None, serve=True):
    from kit.config import CFG
    from lib import director
    t_start = time.time()
    sdir = os.path.join(bdir, "studio")
    os.makedirs(sdir, exist_ok=True)
    mix = director.soundtrack(pj, tl, scenes, events, bdir)
    caps = _caption_boxes(tl)
    fps = CFG.FPS
    jobs = jobs or 3
    init = (fmt, pdir, os.path.join(bdir, "timeline.json"), os.path.join(bdir, "plan.json"))
    sprites, qa = {}, []
    scene_files = []
    with ProcessPoolExecutor(jobs, initializer=_init, initargs=init) as ex:
        for s in scenes:
            frames = {}
            for f, layers, grade, used, boxes in ex.map(frame_list, range(s["f0"], s["f1"]), chunksize=8):
                sprites.update(used)
                frames[f] = [layers, grade]
                t = f / fps
                ci = next((k for k, cp in enumerate(tl["captions"]) if cp["t0"] <= t < cp["t1"]), None)
                if ci is not None and caps[ci]:
                    cb = caps[ci]
                    for cat, pts in boxes:
                        on = (pts[:, 0] >= cb[0]) & (pts[:, 0] <= cb[2]) & (pts[:, 1] >= cb[1]) & (pts[:, 1] <= cb[3])
                        frac = float(on.mean())
                        if frac > (0.12 if cat == "head" else 0.25):
                            qa.append(dict(f=f, t=round(t, 2), what="caption over " + ("face" if cat == "head" else "hand"),
                                           frac=round(frac, 2), scene=s["i"], shot=s["shot"], caption=tl["captions"][ci]["text"]))
                            break
            name = "scene_%04d.json" % s["i"]
            json.dump(dict(f0=s["f0"], frames=[frames[f] for f in range(s["f0"], s["f1"])]),
                      open(os.path.join(sdir, name), "w"), ensure_ascii=False, separators=(",", ":"))
            scene_files.append(name)
            print("  studio scene %d %-12s %d frames" % (s["i"], s["shot"], s["f1"] - s["f0"]), flush=True)
    rel = lambda p: os.path.relpath(p, ROOT)
    index = dict(title=pj.get("title", ""), slug=os.path.basename(pdir.rstrip("/")), format=fmt, W=CFG.W, H=CFG.H,
                 fps=fps, frames=tl["frames"], dur=tl["dur"], audio="/" + rel(mix), bg=[0.09, 0.05, 0.04],
                 cap=dict(y=CFG.cap["cap_y"], maxw=CFG.cap["cap_maxw"], size=CFG.cap["cap_size"]),
                 scenes=[dict(i=s["i"], shot=s["shot"], f0=s["f0"], f1=s["f1"], t0=s["t0"], t1=s["t1"],
                              file=scene_files[k]) for k, s in enumerate(scenes)],
                 sprites=sprites, captions=tl["captions"], words=tl["words"], events=events, qa=qa,
                 caption_boxes=caps)
    json.dump(index, open(os.path.join(sdir, "index.json"), "w"), ensure_ascii=False, separators=(",", ":"))
    json.dump(qa, open(os.path.join(sdir, "qa.json"), "w"), ensure_ascii=False, indent=1)
    flagged = sorted({q["f"] for q in qa})
    print("studio export: %d frames, %d sprites, %.1fs" % (tl["frames"], len(sprites), time.time() - t_start))
    if qa:
        runs = []
        for f in flagged:
            if runs and f - runs[-1][1] <= 2:
                runs[-1][1] = f
            else:
                runs.append([f, f])
        print("QA: caption covers a face/hand on %d frames: %s" % (
            len(flagged), ", ".join("%d-%d (%.2fs)" % (a, b, a / fps) for a, b in runs[:12])))
    else:
        print("QA: no caption/face or caption/hand overlaps")
    url = "http://127.0.0.1:%d/tools/studio/player.html?d=/%s/" % (port, rel(sdir))
    if not serve:
        print("player:", url, "(serve with: .tools/bin/python3 tools/studio/serve.py)")
        return url
    serve_forever(port, url)


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


def serve_forever(port, url=None):
    httpd = ThreadingHTTPServer(("127.0.0.1", port), partial(_Quiet, directory=ROOT))
    print("Studio: %s   (Ctrl-C to stop)" % (url or "http://127.0.0.1:%d/tools/studio/player.html" % port), flush=True)
    if url:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
