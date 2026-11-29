"""Free real-media helpers for documentaries (stdlib only, no keys required).

  wikimedia(query, out_dir, n=3)       Commons photo search -> downloaded JPG/PNGs + credits
  pexels_videos(query, out_dir, n=1)   HD stock B-roll, only if PEXELS_API_KEY is set (else [])
  capture_page(url, out_png, find=[])  Playwright screenshot of a web page + boxes of the
                                       phrases to highlight (for doc_kit.news_highlight)
  fetch_plan(plan, out_dir)            run a {key: {"commons": [...], "pexels": "..."}} plan;
                                       cached in <out_dir>/manifest.json, licenses in credits.txt

Only free licenses are kept from Commons (public domain, CC0, CC BY, CC BY-SA); every file
is logged with author, license and source page in credits.txt so the YouTube description
can credit it.  Nothing personal is ever sent: requests carry a generic User-Agent.

    python -m kit.media_fetch "Tokyo commuter train" /tmp/media 3
"""
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

UA = "claude-video-studio-media-fetch/1.0 (open-source documentary tool; python-urllib)"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
FREE = re.compile(r"^(public domain|pd|cc0|cc[- ]by(-sa)?([- ][0-9.]+)?|cc[- ]by[- ]sa[- ][0-9.]+|"
                  r"attribution|no restrictions)", re.I)
BAD_MIME = ("image/svg+xml", "image/gif", "image/tiff", "application/pdf", "image/webp")
THUMB_W = 1920        # Commons' standard thumbnail steps are CDN-cached; originals get rate-limited (429)
THUMB_LADDER = (3840, 2560, 1920)   # 4K exports try the big steps first and step down on 429/5xx
PEOPLE = re.compile(r"\b(portrait|participants?|people|person|selfie|wedding|family|man|woman|men|women|girl|"
                    r"boy|politician|mayor|president|minister|meeting|conference|edit-a-thon|wife|husband|"
                    r"celebrity|actor|actress|singer)\b", re.I)
BOOK_SCAN = re.compile(r"\(\d{4}\) \(\d{8,}\)|\(\d{11,}\)")
STOP = {"with", "from", "and", "the", "for", "on", "of", "in", "at"}


def _relevant(title, desc, query):
    """Commons full-text search is loose: keep a hit only if the title/description mentions
    enough of the query's words (>= 1 of 1-2, >= 2 of 3+)."""
    toks = [t for t in re.findall(r"[a-z]+", query.lower()) if len(t) >= 4 and t not in STOP]
    hay = (title + " " + desc).lower()
    hit = sum(1 for t in toks if t in hay or (t.endswith("s") and t[:-1] in hay))
    return hit >= (1 if len(toks) <= 2 else 2)


def _get(url, timeout=40, headers=None, tries=4):
    h = {"User-Agent": UA}
    h.update(headers or {})
    err = None
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:          # 429/5xx: honour Retry-After, back off
            err = e
            if e.code not in (429, 500, 502, 503, 504):
                raise
            wait = e.headers.get("Retry-After") if e.headers else None
            time.sleep(min(30, float(wait)) if wait and wait.isdigit() else 3.0 * (k + 1) ** 2)
        except Exception as e:                       # noqa: BLE001 - network: retry, then raise
            err = e
            time.sleep(1.5 * (k + 1))
    raise err


def _strip(s):
    return html.unescape(re.sub(r"<[^>]+>", "", s or "")).strip()


def _credit(out_dir, line):
    p = os.path.join(out_dir, "credits.txt")
    have = open(p, encoding="utf-8").read() if os.path.exists(p) else ""
    if line not in have:
        with open(p, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def _slug(s):
    return re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")[:40] or "media"


# ---------------------------------------------------------------- Wikimedia Commons
def wikimedia_search(query, n=6, min_width=1400, avoid_people=True, thumb_w=THUMB_W):
    """-> [{title, url, page, author, license, w, h}] free-licensed photos only.
    `url` is the thumb_w-wide thumbnail (or the original when the file is narrower)."""
    q = dict(action="query", format="json", generator="search", gsrsearch="filetype:bitmap " + query,
             gsrnamespace="6", gsrlimit=str(max(10, n * 4)), prop="imageinfo",
             iiprop="url|size|mime|extmetadata", iiurlwidth=str(thumb_w))
    d = json.loads(_get(COMMONS_API + "?" + urllib.parse.urlencode(q)))
    pages = sorted(d.get("query", {}).get("pages", {}).values(), key=lambda p: p.get("index", 0))
    out = []
    for p in pages:
        ii = (p.get("imageinfo") or [{}])[0]
        if ii.get("mime") in BAD_MIME or ii.get("width", 0) < min_width:
            continue
        md = ii.get("extmetadata", {})
        lic = _strip(md.get("LicenseShortName", {}).get("value", ""))
        if not FREE.match(lic):
            continue
        desc = _strip(md.get("ImageDescription", {}).get("value", ""))[:400]
        if not _relevant(p["title"], desc, query):
            continue
        if avoid_people and PEOPLE.search(p["title"] + " " + desc):
            continue
        if BOOK_SCAN.search(p["title"]):                 # Internet Archive book-page scans
            continue
        out.append(dict(title=p["title"], url=ii.get("thumburl") or ii["url"],
                        page=ii.get("descriptionurl", ""), license=lic,
                        author=_strip(md.get("Artist", {}).get("value", "")) or "unknown",
                        w=ii.get("thumbwidth") or ii["width"], h=ii.get("thumbheight") or ii["height"]))
        if len(out) >= n:
            break
    return out


_THUMB_RE = re.compile(r"/(\d+)px-")


def _ladder(url, thumb_w):
    """Thumbnail URL at thumb_w, then the smaller standard steps (same file)."""
    m = _THUMB_RE.search(url)
    if not m or "/thumb/" not in url:
        return [url]                                 # original (file narrower than thumb_w)
    return [_THUMB_RE.sub("/%dpx-" % w, url, count=1) for w in THUMB_LADDER if w <= thumb_w] or [url]


def _fname(query, url):
    ext = os.path.splitext(urllib.parse.urlparse(url).path)[1].lower() or ".jpg"
    return "wm_%s_%s%s" % (_slug(query), hashlib.sha1(url.encode()).hexdigest()[:8], ext)


def wikimedia(query, out_dir, n=3, min_width=1400, thumb_w=THUMB_W):
    """Download up to n free photos for `query` -> list of local paths (cached by URL).
    thumb_w 3840 (4K) tries 3840 -> 2560 -> 1920 px per file: a 429/5xx on a big step only
    costs one short retry before stepping down, so 4K fetches never stall on rate limits."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    try:
        hits = wikimedia_search(query, n, min_width, thumb_w=thumb_w)
    except Exception as e:                           # noqa: BLE001
        print("  commons search failed (%s): %s" % (query, e))
        return paths
    for h in hits:
        cands = _ladder(h["url"], thumb_w)
        have = [u for u in cands if os.path.exists(os.path.join(out_dir, _fname(query, u)))]
        got = None
        for u in cands:
            p = os.path.join(out_dir, _fname(query, u))
            if os.path.exists(p):
                got = p
                break
            last = u == cands[-1]
            try:
                data = _get(u, timeout=120, tries=4 if last else 2)
            except Exception as e:                   # noqa: BLE001
                if have and not last:
                    continue
                print("  download failed%s: %s %s" % ("" if last else " (stepping down)", u, e))
                continue
            with open(p, "wb") as f:
                f.write(data)
            got = p
            time.sleep(1.5 if thumb_w > THUMB_W else 1.0)    # be polite to Commons
            break
        if got is None:
            continue
        _credit(out_dir, "%s | %s | %s | %s | Wikimedia Commons %s" % (
            os.path.basename(got), h["title"].replace("File:", ""), h["author"], h["license"], h["page"]))
        paths.append(got)
    return paths


# ---------------------------------------------------------------- Pexels (optional)
def pexels_key():
    k = os.environ.get("PEXELS_API_KEY", "").strip()
    if not k:
        try:                                         # Colab Secrets panel, if running in Colab
            from google.colab import userdata        # type: ignore
            k = (userdata.get("PEXELS_API_KEY") or "").strip()
        except Exception:                            # noqa: BLE001
            k = ""
    return k


def pexels_videos(query, out_dir, n=1, min_w=1920, max_dur=40, want_w=None):
    """HD stock clips; returns [] (never raises) when no PEXELS_API_KEY is configured."""
    key = pexels_key()
    if not key:
        return []
    os.makedirs(out_dir, exist_ok=True)
    try:
        d = json.loads(_get("https://api.pexels.com/videos/search?" + urllib.parse.urlencode(
            dict(query=query, per_page=12, orientation="landscape", size="large")),
            headers={"Authorization": key}))
    except Exception as e:                           # noqa: BLE001
        print("  pexels search failed (%s): %s" % (query, e))
        return []
    paths = []
    for v in d.get("videos", []):
        if v.get("duration", 99) > max_dur:
            continue
        files = sorted([f for f in v.get("video_files", []) if (f.get("width") or 0) >= min_w
                        and f.get("file_type") == "video/mp4"], key=lambda f: f["width"])
        if not files:
            continue
        # smallest file that is at least want_w wide (UHD for 4K), else the largest available
        big = [f for f in files if want_w and f["width"] >= want_w]
        f0 = big[0] if big else (files[-1] if want_w else files[0])
        fn = "px_%s_%d%s.mp4" % (_slug(query), v["id"], "_%d" % f0["width"] if want_w else "")
        p = os.path.join(out_dir, fn)
        if not os.path.exists(p):
            try:
                data = _get(f0["link"], timeout=180)
            except Exception as e:                   # noqa: BLE001
                print("  pexels download failed:", e)
                continue
            with open(p, "wb") as fh:
                fh.write(data)
        _credit(out_dir, "%s | %s | %s | Pexels License | %s" % (
            fn, query, (v.get("user") or {}).get("name", "Pexels"), v.get("url", "")))
        paths.append(p)
        if len(paths) >= n:
            break
    return paths


# ---------------------------------------------------------------- Playwright page capture
_CLEAN_CSS = """
  [id*=cookie i],[class*=cookie i],[class*=consent i],[id*=consent i],[class*=banner i][class*=fixed i],
  header[class*=sticky i],[class*=popup i],[class*=modal i]{display:none!important}
  html{scroll-behavior:auto!important}
"""
_FIND_JS = """(needles) => {
  const out = [];
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  let n;
  while ((n = walker.nextNode())) {
    for (const nd of needles) {
      const i = n.textContent.toLowerCase().indexOf(nd.toLowerCase());
      if (i < 0) continue;
      const r = document.createRange();
      r.setStart(n, i); r.setEnd(n, Math.min(n.textContent.length, i + nd.length));
      for (const b of r.getClientRects()) {
        if (b.width > 2) out.push({text: nd, x: b.left + scrollX, y: b.top + scrollY, w: b.width, h: b.height});
      }
    }
  }
  return out;
}"""


def capture_page(url, out_png, find=(), width=1600, height=1000, scale=2, scroll_to=None, wait=1.5):
    """Clean screenshot of `url` (cookie/consent overlays hidden) -> out_png and out_png.json
    with page boxes (CSS px * scale) of each phrase in `find`.  Returns the JSON dict, or
    None when Playwright/Chromium is not installed (callers fall back to a drawn card)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("  playwright not installed: skip capture of", url)
        return None
    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    try:
        with sync_playwright() as pw:
            br = pw.chromium.launch(args=["--no-sandbox"])
            pg = br.new_page(viewport=dict(width=width, height=height), device_scale_factor=scale,
                             user_agent=UA, locale="en-US")
            pg.goto(url, wait_until="networkidle", timeout=60000)
            pg.add_style_tag(content=_CLEAN_CSS)
            time.sleep(wait)
            boxes = pg.evaluate(_FIND_JS, list(find)) if find else []
            y0 = 0
            if scroll_to is not None:
                y0 = scroll_to
            elif boxes:
                y0 = max(0, min(b["y"] for b in boxes) - height * 0.3)
            pg.evaluate("y => window.scrollTo(0, y)", y0)
            time.sleep(0.4)
            y0 = pg.evaluate("() => window.scrollY")
            pg.screenshot(path=out_png, full_page=False)
            br.close()
    except Exception as e:                           # noqa: BLE001
        print("  capture failed (%s): %s" % (url, e))
        return None
    vis = [dict(text=b["text"], x=b["x"] * scale, y=(b["y"] - y0) * scale, w=b["w"] * scale, h=b["h"] * scale)
           for b in boxes if 0 <= b["y"] - y0 <= height - b["h"]]
    meta = dict(url=url, size=[width * scale, height * scale], boxes=vis,
                captured=time.strftime("%Y-%m-%d"))
    json.dump(meta, open(out_png + ".json", "w"), indent=1, ensure_ascii=False)
    _credit(os.path.dirname(os.path.abspath(out_png)),
            "%s | screenshot of %s (captured %s) | for commentary/education" % (
                os.path.basename(out_png), url, meta["captured"]))
    return meta


# ---------------------------------------------------------------- plan runner
def fetch_plan(plan, out_dir, refresh=False, thumb_w=THUMB_W):
    """plan: {key: {"commons": ["query", ...], "n": 2, "pexels": "query", "capture": {...}}}
    -> manifest {key: [paths...]} (written to out_dir/manifest.json, reused unless refresh).
    thumb_w=3840 (4K export) upgrades a 1080p manifest once: bigger photo thumbnails, UHD
    Pexels files and 3x page captures; files already on disk are reused."""
    os.makedirs(out_dir, exist_ok=True)
    mp = os.path.join(out_dir, "manifest.json")
    man = json.load(open(mp)) if os.path.exists(mp) and not refresh else {}
    upgrade = thumb_w > man.get("_thumb_w", THUMB_W)
    four_k = thumb_w > THUMB_W
    for key, spec in plan.items():
        have = [p for p in man.get(key, []) if os.path.exists(os.path.join(out_dir, p))]
        if have and not upgrade:
            man[key] = have
            continue
        got = []
        if spec.get("capture"):
            c = spec["capture"]
            png = os.path.join(out_dir, "cap_%s%s.png" % (key, "_4k" if four_k else ""))
            if os.path.exists(png) or capture_page(c["url"], png, c.get("find", ()), scale=3 if four_k else 2):
                got.append(png)
        for q in spec.get("commons", []):
            got += wikimedia(q, out_dir, spec.get("n", 2), thumb_w=thumb_w)
            if len(got) >= spec.get("n", 2):
                break
        if spec.get("pexels"):
            got = pexels_videos(spec["pexels"], out_dir, 1, want_w=3840 if four_k else None) + got
        if not got and have:                         # upgrade failed: keep the 1080p files
            got = [os.path.join(out_dir, p) for p in have]
        man[key] = [os.path.relpath(p, out_dir) for p in got]
        print("  %-14s %d file(s)" % (key, len(got)))
        json.dump(man, open(mp, "w"), indent=1, ensure_ascii=False)
    man["_thumb_w"] = max(thumb_w, man.get("_thumb_w", THUMB_W))
    json.dump(man, open(mp, "w"), indent=1, ensure_ascii=False)
    return man


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Tokyo commuter train"
    d = sys.argv[2] if len(sys.argv) > 2 else "media_test"
    print(wikimedia(q, d, int(sys.argv[3]) if len(sys.argv) > 3 else 2))
