"""v2 shared plumbing: headless Chromium (Playwright) + BT.709 "plate" clips.

A *plate* is a pre-rendered scene background (3D map flyover, HTML motion graphic, GPU 2.5D
warp) stored as an H.264 clip in the work folder's cache (Drive on Colab), keyed by a content
hash, so an unchanged scene is never rendered twice.  The frame workers only decode plates and
add the genre grade, film finish and captions.

  launch_browser(pw)           Chromium with WebGL (MapLibre 3D) -- bundled build, else any cached
                               Playwright Chromium, else the system Chrome; never needs a key
  have_browser()               True when Playwright + a Chromium are usable here
  html_frames(html, n, ...)    yield RGB(A) uint8 frames of a page that defines `seek(t)`
  PlateWriter(path, w, h)      raw RGB -> BT.709 H.264 (tagged), atomic (.tmp -> path, + .ok)
  PlateReader(path)            sequential / seeking decoder -> float RGB at the output size
  plate_ok(path, key)          cached plate exists and matches key

Colour: RGB is converted with an explicit BT.709 matrix both ways (ffmpeg's default is BT.601
and would shift the palette by up to 12 levels; see projects/jlpt_exam/build_doc.py).
"""
import glob
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time

import numpy as np

from .raster import FFMPEG

FPS = 24
BT709_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
SET_709 = "setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
TO_709 = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p," + SET_709
GL_ARGS = ["--no-sandbox", "--ignore-gpu-blocklist", "--enable-webgl", "--use-angle=swiftshader",
           "--enable-unsafe-swiftshader", "--disable-dev-shm-usage", "--hide-scrollbars",
           "--force-color-profile=srgb", "--font-render-hinting=none"]
PLATE_VER = "p2"


def key_of(*parts):
    """Stable short hash of JSON-able parts (scene dicts, file names, versions)."""
    s = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:14]


def file_sig(path):
    """name|size of a media file: cache keys change when the file is replaced."""
    try:
        return "%s|%d" % (os.path.basename(path), os.path.getsize(path))
    except OSError:
        return os.path.basename(str(path))


# ====================================================================== browser
_BROWSER_OK = {}


def _node_fix():
    """macOS 12: Playwright's bundled node needs a newer libc++ -> use the system node."""
    if platform.system() == "Darwin" and not os.environ.get("PLAYWRIGHT_NODEJS_PATH"):
        node = shutil.which("node")
        if node:
            os.environ["PLAYWRIGHT_NODEJS_PATH"] = node


def _chromium_candidates():
    home = os.path.expanduser("~")
    pats = [home + "/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/*",
            home + "/.cache/ms-playwright/chromium-*/chrome-linux*/chrome",
            "/root/.cache/ms-playwright/chromium-*/chrome-linux*/chrome"]
    out = []
    for p in pats:
        out += sorted(glob.glob(p), reverse=True)
    out += ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", shutil.which("google-chrome") or "",
            shutil.which("chromium") or "", shutil.which("chromium-browser") or ""]
    return [p for p in out if p and os.path.exists(p)]


def launch_browser(pw, args=None):
    """Chromium with software WebGL2 (SwiftShader: identical on Colab and the Mac)."""
    args = list(args or GL_ARGS)
    if os.environ.get("STUDIO_GL", "").lower() == "gpu":          # opt-in: real GPU GL
        args = [a for a in args if "swiftshader" not in a] + ["--use-gl=egl"]
    try:
        return pw.chromium.launch(args=args)
    except Exception as first:                                     # noqa: BLE001
        for exe in _chromium_candidates():
            try:
                return pw.chromium.launch(executable_path=exe, args=args)
            except Exception:                                      # noqa: BLE001
                continue
        raise first


def have_browser():
    if "v" not in _BROWSER_OK:
        ok = False
        if not os.environ.get("STUDIO_NO_BROWSER"):
            try:
                _node_fix()
                from playwright.sync_api import sync_playwright
                with sync_playwright() as pw:
                    b = launch_browser(pw)
                    b.close()
                ok = True
            except Exception as e:                                 # noqa: BLE001
                print("  (no headless Chromium: %s) -> drawn fallbacks" % str(e).splitlines()[0][:120])
        _BROWSER_OK["v"] = ok
    return _BROWSER_OK["v"]


class Page:
    """One Chromium page at design size 1920x1080 (device scale = output width / 1920)."""

    def __init__(self, w=1920, h=1080, scale=1.0, transparent=False):
        _node_fix()
        from playwright.sync_api import sync_playwright
        self._pwc = sync_playwright()
        self.pw = self._pwc.__enter__()
        self.browser = launch_browser(self.pw)
        self.page = self.browser.new_page(viewport=dict(width=w, height=h), device_scale_factor=scale)
        self.w, self.h, self.scale, self.transparent = w, h, scale, transparent
        self.log = []
        self.page.on("console", lambda m: self.log.append("%s: %s" % (m.type, m.text)))
        self.page.on("pageerror", lambda e: self.log.append("pageerror: %s" % e))

    def open(self, html_path, ready_timeout=60.0):
        self.page.goto("file://" + os.path.abspath(html_path), wait_until="load", timeout=int(ready_timeout * 1000))
        t0 = time.time()
        while time.time() - t0 < ready_timeout:
            st = self.page.evaluate("() => window.__ready === true ? 'ok' : (window.__failed || '')")
            if st == "ok":
                return True
            if st:
                raise RuntimeError("page failed: %s" % st)
            time.sleep(0.1)
        raise RuntimeError("page not ready after %.0fs (%s)" % (ready_timeout, "; ".join(self.log[-4:])))

    def seek(self, t, timeout_ms=8000):
        """Call the page's seek(t) (may return a promise: maps wait for their tiles)."""
        return self.page.evaluate("([t, ms]) => Promise.race([Promise.resolve(window.seek(t)), "
                                  "new Promise(r => setTimeout(() => r('timeout'), ms))])", [t, timeout_ms])

    def shot(self, clip=None, alpha=False, jpeg=False):
        import base64
        import cv2
        if not alpha and not clip:                     # raw CDP capture: ~30 % faster than page.screenshot
            try:
                if not hasattr(self, "_cdp"):
                    self._cdp = self.page.context.new_cdp_session(self.page)
                fmt = dict(format="jpeg", quality=94) if jpeg else dict(format="png")
                d = self._cdp.send("Page.captureScreenshot", dict(fmt, optimizeForSpeed=True))
                im = cv2.imdecode(np.frombuffer(base64.b64decode(d["data"]), np.uint8), cv2.IMREAD_COLOR)
                if im is not None:
                    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            except Exception:                          # noqa: BLE001
                pass
        kw = dict(type="jpeg", quality=94) if (jpeg and not alpha) else dict(type="png")
        if alpha:
            kw["omit_background"] = True
        if clip:
            kw["clip"] = dict(x=clip[0], y=clip[1], width=clip[2], height=clip[3])
        buf = np.frombuffer(self.page.screenshot(animations="disabled", caret="hide", **kw), np.uint8)
        im = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if im.shape[2] == 4:
            return cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    def close(self):
        for f in (lambda: self.browser.close(), lambda: self._pwc.__exit__(None, None, None)):
            try:
                f()
            except Exception:                                      # noqa: BLE001
                pass


def html_frames(html_path, times, scale=1.0, alpha=False, clip=None, timeout_ms=8000, page=None, jpeg=None):
    """Yield (t, RGB/RGBA uint8) for every t in `times` of an HTML page with window.seek(t)."""
    own = page is None
    pg = page or Page(scale=scale, transparent=alpha)
    try:
        if own:
            pg.open(html_path)
        jp = (scale > 1) if jpeg is None else jpeg
        for t in times:
            pg.seek(float(t), timeout_ms)
            yield t, pg.shot(clip=clip, alpha=alpha, jpeg=jp)
    finally:
        if own:
            pg.close()


# ====================================================================== plates
def plate_ok(path, key):
    try:
        return os.path.exists(path) and open(path + ".ok").read().strip() == key
    except OSError:
        return False


class PlateWriter:
    """RGB uint8 frames -> H.264 plate (CRF 14, BT.709 limited, tagged).  Atomic."""

    def __init__(self, path, w, h, key="", crf=14):
        self.path, self.key, self.w, self.h = path, key, w, h
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.tmp = path + ".tmp.mp4"
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
               "-r", str(FPS), "-i", "-", "-vf", TO_709, "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
               "-pix_fmt", "yuv420p"] + BT709_TAGS + ["-an", self.tmp]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.n = 0

    def write(self, rgb):
        import cv2
        if rgb.dtype != np.uint8:
            rgb = cv2.convertScaleAbs(np.maximum(rgb, 0), alpha=255.0, beta=0.5)
        if rgb.shape[1] != self.w or rgb.shape[0] != self.h:
            up = rgb.shape[1] < self.w
            rgb = cv2.resize(rgb, (self.w, self.h), interpolation=cv2.INTER_LANCZOS4 if up else cv2.INTER_AREA)
        if rgb.shape[2] == 4:
            rgb = rgb[..., :3]
        self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        self.n += 1

    def close(self):
        self.proc.stdin.close()
        err = self.proc.stderr.read().decode(errors="replace")
        if self.proc.wait() != 0 or not self.n:
            raise RuntimeError("plate encode failed (%s): %s" % (os.path.basename(self.path), err[-300:]))
        os.replace(self.tmp, self.path)
        open(self.path + ".ok", "w").write(self.key)
        return self.path

    def abort(self):
        try:
            self.proc.stdin.close()
        except Exception:                                          # noqa: BLE001
            pass
        self.proc.kill()
        try:
            os.remove(self.tmp)
        except OSError:
            pass


class PlateReader:
    """Decode a plate (or any clip) as float RGB (h, w, 3) at the output size.  frame(k) is
    sequential-fast; a backwards / long forward jump restarts ffmpeg at that frame."""

    def __init__(self, path, w, h):
        self.path, self.w, self.h = path, w, h
        self.proc, self.next, self.last = None, 0, None

    def _start(self, k):
        self.stop()
        vf = "scale=%d:%d:flags=lanczos:in_color_matrix=bt709:in_range=tv,fps=%d" % (self.w, self.h, FPS)
        self.proc = subprocess.Popen([FFMPEG, "-v", "error", "-ss", "%.4f" % (k / FPS), "-i", self.path, "-an",
                                      "-vf", vf, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                     stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.next = k

    def frame(self, k):
        k = max(0, int(k))
        if self.proc is None or k < self.next or k > self.next + 48:
            self._start(k)
        sz = self.w * self.h * 3
        while self.next <= k:
            buf = self.proc.stdout.read(sz)
            if len(buf) < sz:                                      # past the end: hold the last frame
                break
            self.last = buf
            self.next += 1
        if self.last is None and k > 0:                            # seek past a short plate: take its last frame
            self._start(0)
            sz = self.w * self.h * 3
            while self.next <= k:
                buf = self.proc.stdout.read(sz)
                if len(buf) < sz:
                    break
                self.last = buf
                self.next += 1
            self.next = 10 ** 9                                    # force a restart on the next request
        if self.last is None:
            return np.zeros((self.h, self.w, 3), np.float32)
        return np.frombuffer(self.last, np.uint8).reshape(self.h, self.w, 3).astype(np.float32) * (1 / 255.0)

    def stop(self):
        if self.proc is not None:
            try:
                self.proc.stdout.close()
                self.proc.kill()
                self.proc.wait()
            except Exception:                                      # noqa: BLE001
                pass
            self.proc = None


_READERS = {}


def plate_frame(path, k, w, h):
    """Frame k of a plate (one open decoder per plate per process, at most 3 open)."""
    r = _READERS.get(path)
    if r is None or (r.w, r.h) != (w, h):
        while len(_READERS) >= 3:
            _READERS.pop(next(iter(_READERS))).stop()
        r = _READERS[path] = PlateReader(path, w, h)
    return r.frame(k)


def font_faces_css():
    """@font-face rules for the page: local Noto Sans Devanagari / JP files when present (Colab:
    fonts-noto-core), system Kohinoor on macOS, Google Fonts as the network fallback."""
    regs = []
    cands = {"Doc Deva": ["/usr/share/fonts/truetype/noto/NotoSansDevanagari-%s.ttf",
                          "/usr/share/fonts/opentype/noto/NotoSansDevanagari-%s.ttf",
                          os.path.expanduser("~/Library/Fonts/NotoSansDevanagari-%s.ttf"),
                          "/Library/Fonts/NotoSansDevanagari-%s.ttf"]}
    for fam, pats in cands.items():
        for wt, nm in ((400, "Regular"), (600, "SemiBold"), (700, "Bold"), (800, "ExtraBold")):
            src = ["local('Noto Sans Devanagari %s')" % nm, "local('NotoSansDevanagari-%s')" % nm]
            for p in pats:
                if os.path.exists(p % nm):
                    src.insert(0, "url('file://%s')" % (p % nm))
                    break
            regs.append("@font-face{font-family:'%s';font-weight:%d;src:%s;}" % (fam, wt, ",".join(src)))
    return "\n".join(regs)


FONT_DIR = os.environ.get("STUDIO_FONT_DIR") or os.path.expanduser("~/.cache/claude_video/fonts")
_GF_CSS = {}


def google_fonts_css():
    """Google Fonts (free, OFL) downloaded ONCE to FONT_DIR and inlined as file:// @font-face rules
    (Devanagari + Latin subsets only), so rendering never waits on the network.  '' when offline:
    pages then use the system fonts (Noto on Colab, Kohinoor on macOS)."""
    if "v" in _GF_CSS:
        return _GF_CSS["v"] + EXTRA_CSS
    import re
    import urllib.request
    os.makedirs(FONT_DIR, exist_ok=True)
    cp = os.path.join(FONT_DIR, "fonts_v1.css")
    if os.path.exists(cp):
        _GF_CSS["v"] = open(cp, encoding="utf-8").read()
        return _GF_CSS["v"] + EXTRA_CSS
    out = ""
    try:
        ua = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36")
        css = urllib.request.urlopen(urllib.request.Request(GOOGLE_FONTS, headers={"User-Agent": ua}), timeout=20).read().decode()
        blocks = re.findall(r"/\*\s*([\w-]+)\s*\*/\s*(@font-face\s*{[^}]*})", css)
        keep = []
        for subset, blk in blocks:
            if subset not in ("devanagari", "latin", "latin-ext"):
                continue
            m = re.search(r"url\((https://[^)]+)\)", blk)
            if not m:
                continue
            fn = os.path.join(FONT_DIR, re.sub(r"[^A-Za-z0-9._-]", "_", m.group(1).split("/s/")[-1])[-90:])
            if not os.path.exists(fn):
                data = urllib.request.urlopen(urllib.request.Request(m.group(1), headers={"User-Agent": ua}), timeout=30).read()
                open(fn, "wb").write(data)
            keep.append(blk.replace(m.group(1), "file://" + fn))
        out = "\n".join(keep)
        if keep:
            open(cp, "w", encoding="utf-8").write(out)
    except Exception as e:                                         # noqa: BLE001
        print("  (Google Fonts not cached: %s) -> system fonts" % str(e)[:80])
    _GF_CSS["v"] = out
    return out + EXTRA_CSS


EXTRA_CSS = ""                     # kit.lang.apply("en"): Latin + Japanese TTF @font-face rules
FONT_STACK = ("'Doc Deva','Noto Sans Devanagari','Kohinoor Devanagari','Inter','Noto Sans JP',"
              "'Hiragino Sans','Helvetica Neue',Arial,sans-serif")
GOOGLE_FONTS = ("https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@400;600;700;800&"
                "family=Inter:wght@400;600;800&family=Noto+Sans+JP:wght@400;700&"
                "family=JetBrains+Mono:wght@400;700&family=Playfair+Display:ital,wght@0,700;1,600&display=block")


def log(*a):
    print(*a, flush=True)
    sys.stdout.flush()
