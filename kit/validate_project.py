#!/usr/bin/env python3
"""Validate a v2 project before any rendering:  python3 kit/validate_project.py projects/<slug>/project.json

Checks: JSON + known keys, genre / studio / aroll_mode values, script.txt present and Nepali, every
beat's type and parameters, beat cues found in script.txt in order, no card type twice in a row,
estimated pacing (4-7 s per visual), map coordinates (ranges, pitch, swapped lat/lng, distance to a
named place in the built-in gazetteer), media keys referenced by scenes, A-roll callouts, cold-open
hooks, and the Devanagari font + Raqm shaping.  Exit code 1 when there are errors.
"""
import json
import math
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

GENRES = ("suspense_thriller", "case_doc", "japan_life", "warm_story")
STUDIOS = ("library_studio", "tech_desk_studio", "noir_case_studio")
AROLL = ("studio", "original", "abstract", "none")
MAP_STYLES = ("satellite_3d", "buildings_3d", "dark_tactical")
MOVES = ("dolly_in", "orbit_left", "orbit_right", "crane_up", "dread_push")
V2 = ("map_3d_flyover", "scene_25d", "evidence_board", "document_highlight", "dossier_card", "timeline_3d", "stat_kinetic",
      "split_compare", "quote_cinema", "chapter_title", "checklist_pro")
try:
    from kit.svg_scenes import TYPES as SVG, MAXLEN as SVG_MAX
except Exception:                                                  # noqa: BLE001
    SVG, SVG_MAX = (), {}
V2 = V2 + tuple(SVG)
V1 = ("photo", "clip", "title", "statement", "numbered", "news_highlight", "keyword_spotlight", "omr_animation",
      "exam_checklist", "calendar_countdown")
TOP = {"title", "slug", "genre", "aroll_mode", "language", "sources", "auto_trim", "trim", "xfade", "cut_lead", "asr_model",
       "asr_prompt", "audio", "captions", "spoken", "sync", "sample", "cold_open", "studio", "aroll", "media", "media_drop",
       "captures", "fill_pool", "beats", "depth", "deva_digits", "output", "local_media", "fill_25d", "notes", "titles",
       "_comment", "format", "media_mode", "caption_style", "overlays", "brand", "theme", "look", "chapter_intro"}
LANGS = ("ne", "en")
CAPTION_STYLES = ("classic", "karaoke")
MEDIA_MODES = ("stock", "digital_only")
OVERLAYS = ("subscribe_popup",)
WPS = 2.4                                    # spoken Nepali narration ~2.2-2.6 words / s
WPS_LANG = {"ne": 2.4, "en": 2.6}            # English narration ~150-160 words / min

# lat, lng of places scripts often name (sanity check for coordinates; not exhaustive)
GAZETTEER = {
    "tokyo": (35.6812, 139.7671), "shinjuku": (35.6896, 139.7006), "shibuya": (35.6580, 139.7016),
    "asakusa": (35.7148, 139.7967), "akihabara": (35.6984, 139.7731), "ikebukuro": (35.7295, 139.7109),
    "yokohama": (35.4437, 139.6380), "osaka": (34.6937, 135.5023), "kyoto": (35.0116, 135.7681),
    "nara": (34.6851, 135.8048), "kobe": (34.6901, 135.1955), "nagoya": (35.1815, 136.9066),
    "fukuoka": (33.5904, 130.4017), "sapporo": (43.0618, 141.3545), "hiroshima": (34.3853, 132.4553),
    "nagasaki": (32.7503, 129.8779), "sendai": (38.2682, 140.8694), "okinawa": (26.2124, 127.6809),
    "mount fuji": (35.3606, 138.7274), "narita": (35.7720, 140.3929), "haneda": (35.5494, 139.7798),
    "kansai airport": (34.4320, 135.2304), "kathmandu": (27.7172, 85.3240), "lalitpur": (27.6588, 85.3247),
    "bhaktapur": (27.6710, 85.4298), "pokhara": (28.2096, 83.9856), "chitwan": (27.5291, 84.3542),
    "lumbini": (27.4840, 83.2760), "biratnagar": (26.4525, 87.2718), "birgunj": (27.0104, 84.8770),
    "janakpur": (26.7288, 85.9266), "dharan": (26.8065, 87.2846), "butwal": (27.7006, 83.4483),
    "everest": (27.9881, 86.9250), "tribhuvan airport": (27.6966, 85.3591), "delhi": (28.6139, 77.2090),
    "mumbai": (19.0760, 72.8777), "doha": (25.2854, 51.5310), "dubai": (25.2048, 55.2708),
    "kuala lumpur": (3.1390, 101.6869), "seoul": (37.5665, 126.9780), "beijing": (39.9042, 116.4074),
    "shanghai": (31.2304, 121.4737), "bangkok": (13.7563, 100.5018), "singapore": (1.3521, 103.8198),
    "sydney": (-33.8688, 151.2093), "london": (51.5072, -0.1276), "paris": (48.8566, 2.3522),
    "new york": (40.7128, -74.0060), "washington": (38.9072, -77.0369), "moscow": (55.7558, 37.6173),
}
GAZ_NE = {"टोकियो": "tokyo", "शिन्जुकु": "shinjuku", "सिबुया": "shibuya", "ओसाका": "osaka", "क्योटो": "kyoto", "नारा": "nara",
          "काठमाडौं": "kathmandu", "काठमाडौँ": "kathmandu", "पोखरा": "pokhara", "लुम्बिनी": "lumbini", "हिरोसिमा": "hiroshima",
          "नागोया": "nagoya", "फुकुओका": "fukuoka", "सगरमाथा": "everest", "दोहा": "doha", "दुबई": "dubai"}


def _nk(w):
    return re.sub(r"[^\wऀ-ॿ]", "", w.lower())


def _hav(a, b):
    (la1, lo1), (la2, lo2) = a, b
    p1, p2 = math.radians(la1), math.radians(la2)
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lo2 - lo1) / 2) ** 2
    return 2 * 6371 * math.asin(min(1, math.sqrt(h)))


class R:
    def __init__(self):
        self.err, self.warn, self.ok = [], [], []

    def e(self, where, msg):
        self.err.append("ERROR   %-18s %s" % (where, msg))

    def w(self, where, msg):
        self.warn.append("warning %-18s %s" % (where, msg))


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_cam(r, where, c, name):
    if not isinstance(c, dict):
        r.e(where, "%s must be an object {lat, lng, zoom, pitch, bearing}" % name)
        return None
    if "lon" in c and "lng" not in c:
        r.e(where, "%s uses 'lon': write 'lng'" % name)
    lat, lng = c.get("lat"), c.get("lng")
    if not (_num(lat) and _num(lng)):
        r.e(where, "%s needs numeric lat and lng" % name)
        return None
    if abs(lat) > 90 and abs(lng) <= 90:
        r.e(where, "%s lat=%s lng=%s look swapped (lat must be -90..90)" % (name, lat, lng))
        return None
    if abs(lat) > 90 or abs(lng) > 180:
        r.e(where, "%s out of range (lat -90..90, lng -180..180)" % name)
        return None
    z = c.get("zoom", 14)
    if not _num(z) or not 0 <= z <= 20:
        r.e(where, "%s zoom %s must be 0..20" % (name, z))
    pt = c.get("pitch", 0)
    if not _num(pt) or pt < 0 or pt > 85:
        r.e(where, "%s pitch %s must be 0..85" % (name, pt))
    elif pt > 65:
        r.w(where, "%s pitch %s > 65: horizon artefacts; 55-65 is the cinematic range" % (name, pt))
    b = c.get("bearing", 0)
    if not _num(b) or abs(b) > 360:
        r.e(where, "%s bearing %s must be -360..360" % (name, b))
    return (lat, lng)


def check_map(r, where, p):
    st = p.get("style", "satellite_3d")
    if st not in MAP_STYLES:
        r.e(where, "style %r not one of %s" % (st, ", ".join(MAP_STYLES)))
    to = check_cam(r, where, p.get("to"), "to") if "to" in p else r.e(where, "needs p.to {lat, lng, zoom, pitch, bearing}")
    if p.get("from") is not None:
        fr = check_cam(r, where, p["from"], "from")
        if fr and to and _hav(fr, to) > 6000 and p.get("route") != "arc":
            r.w(where, "from -> to is %.0f km: use route 'arc' (flight) and a low from.zoom" % _hav(fr, to))
    rt = p.get("route")
    if isinstance(rt, list):
        if len(rt) < 2:
            r.e(where, "route needs >= 2 [lng, lat] points")
        for k, pt in enumerate(rt):
            if not (isinstance(pt, (list, tuple)) and len(pt) == 2 and _num(pt[0]) and _num(pt[1])):
                r.e(where, "route[%d] must be [lng, lat]" % k)
                break
            if abs(pt[1]) > 90 or abs(pt[0]) > 180:
                r.e(where, "route[%d] %s out of range ([lng, lat] order!)" % (k, pt))
                break
            if to and k == len(rt) - 1 and _hav((pt[1], pt[0]), to) > 50:
                if _hav((pt[0], pt[1]), to) < 50:
                    r.e(where, "route points look like [lat, lng]: GeoJSON order is [lng, lat]")
                else:
                    r.w(where, "route ends %.0f km from p.to" % _hav((pt[1], pt[0]), to))
    elif rt not in (None, "arc"):
        r.e(where, "route must be a list of [lng, lat] or \"arc\"")
    if to:
        name = " ".join(str(p.get(k) or "") for k in ("place", "kicker", "label")).lower()
        for ne, en in GAZ_NE.items():
            if ne in name:
                name += " " + en
        pts = [to] + [(c.get("lat"), c.get("lng")) for c in (p.get("from"), p.get("pin")) if isinstance(c, dict)
                      and _num(c.get("lat")) and _num(c.get("lng"))]
        if isinstance(rt, list):
            pts += [(q[1], q[0]) for q in rt if isinstance(q, (list, tuple)) and len(q) == 2 and _num(q[0]) and _num(q[1])]
        for place, ll in GAZETTEER.items():
            if re.search(r"\b%s\b" % re.escape(place), name):
                d = min(_hav(ll, q) for q in pts)
                lim = 25 if place not in ("everest", "mount fuji", "okinawa", "chitwan") else 60
                if d > lim:
                    r.e(where, "no map point within %.0f km of %s (%.4f, %.4f): check the coordinates" % (d, place, ll[0], ll[1]))
                break
    if p.get("terrain") not in (None, "auto", True, False):
        r.e(where, "terrain must be \"auto\", true or false")
    for k, pn in enumerate(p.get("pins") or []):
        check_cam(r, where, dict(pn, zoom=pn.get("zoom", 10)), "pins[%d]" % k)


REQ = {
    "evidence_board": lambda p: "items" in p and isinstance(p["items"], list) and p["items"],
    "document_highlight": lambda p: p.get("highlight") or p.get("box"),
    "dossier_card": lambda p: p.get("title") and isinstance(p.get("fields", []), list),
    "timeline_3d": lambda p: isinstance(p.get("events"), list) and p["events"],
    "stat_kinetic": lambda p: _num(p.get("value")),
    "split_compare": lambda p: isinstance(p.get("left"), dict) and isinstance(p.get("right"), dict),
    "quote_cinema": lambda p: p.get("quote"),
    "chapter_title": lambda p: p.get("title"),
    "checklist_pro": lambda p: isinstance(p.get("items"), list) and p["items"],
    "scene_25d": lambda p: p.get("key") or p.get("img"),
    "kinetic_text": lambda p: isinstance(p.get("lines"), list) and p["lines"],
    "quiz_hud": lambda p: p.get("stage", "passage") in ("passage", "reveal"),
    "dokkai_scanner": lambda p: p.get("mode", "panic") in ("panic", "question_first"),
    "omr_sheet": lambda p: p.get("mode", "stop") in ("stop", "fill"),
}
REQ_MSG = {"evidence_board": "p.items [{label, key?, note?}]", "document_highlight": "p.highlight (a phrase in p.body) or p.box",
           "dossier_card": "p.title + p.fields [[label, value]]", "timeline_3d": "p.events [{date, title, sub?}]",
           "stat_kinetic": "numeric p.value", "split_compare": "p.left {title, lines} + p.right {...}",
           "quote_cinema": "p.quote", "chapter_title": "p.title", "checklist_pro": "p.items [text | {text, state}]",
           "scene_25d": "p.key (a media key with a photo) or p.img", "kinetic_text": "p.lines [1-3 short lines]",
           "quiz_hud": "p.stage passage | reveal", "dokkai_scanner": "p.mode panic | question_first",
           "omr_sheet": "p.mode stop | fill"}


def check_beat(r, k, b, media_keys, digital=False):
    where = "beats[%d]" % k
    ty = b.get("type")
    p = b.get("p") or {}
    if digital and ty in ("photo", "clip", "scene_25d") and (p.get("key") not in media_keys or not p.get("key")):
        r.e(where, "%s needs a photo: media_mode digital_only fetches no stock media (use local_media or an SVG / map scene)" % ty)
    if b.get("cues") is not None and not (isinstance(b["cues"], dict) and all(isinstance(v, str) for v in b["cues"].values())):
        r.e(where, "cues must be {\"name\": \"spoken phrase\"}")
    if ty not in V2 + V1:
        r.e(where, "unknown type %r (v2: %s)" % (ty, ", ".join(V2)))
        return
    if k > 0 and not b.get("cue"):
        r.e(where, "needs a cue (the first words of the sentence where it starts)")
    if ty in REQ and not REQ[ty](p):
        r.e(where, "%s needs %s" % (ty, REQ_MSG[ty]))
    if ty == "map_3d_flyover":
        check_map(r, where, p)
    if ty == "scene_25d":
        if p.get("move") and p["move"] not in MOVES:
            r.e(where, "move %r not one of %s" % (p["move"], ", ".join(MOVES)))
        if p.get("key") and p["key"] not in media_keys:
            r.e(where, "p.key %r is not in project 'media' / 'local_media'" % p["key"])
    if ty == "document_highlight" and p.get("highlight") and p.get("body"):
        body = " ".join([p["body"]] if isinstance(p["body"], str) else p["body"])
        if p["highlight"] not in body:
            r.e(where, "highlight %r is not in p.body (the marker swipes that exact phrase)" % p["highlight"])
    if ty == "evidence_board":
        n = len(p.get("items") or [])
        if n > 8:
            r.w(where, "%d items: max ~8 stay readable" % n)
        for l in p.get("links") or []:
            if not (isinstance(l, list) and len(l) == 2 and all(isinstance(x, int) and 0 <= x < n for x in l)):
                r.e(where, "links must be [[i, j], ...] item indexes < %d" % n)
                break
    if ty in ("timeline_3d", "checklist_pro"):
        n = len(p.get("events") or p.get("items") or [])
        if n > 7:
            r.w(where, "%d entries: > 7 gets crowded, split into two scenes" % n)
    if ty == "stat_kinetic" and p.get("bars"):
        if not all(_num(x.get("value")) for x in p["bars"]):
            r.e(where, "bars need numeric value")
    for side in ("left", "right"):
        if ty == "split_compare" and not (p.get(side) or {}).get("title"):
            r.e(where, "p.%s.title missing" % side)
    for ref in [p.get("key"), p.get("photo")] + [i.get("key") for i in p.get("items") or [] if isinstance(i, dict)] + \
            [(p.get(s) or {}).get("key") for s in ("left", "right")]:
        if ref and ref not in media_keys and not os.path.isfile(str(ref)) and ty != "scene_25d":
            r.w(where, "media key %r not in 'media' (the card shows a placeholder)" % ref)


def validate(path, work=None):
    r = R()
    if os.path.isdir(path):
        path = os.path.join(path, "project.json")
    try:
        cfg = json.load(open(path, encoding="utf-8-sig"))
    except (OSError, ValueError) as e:
        r.e("project.json", "cannot read: %s" % e)
        return r, {}
    pdir = os.path.dirname(os.path.abspath(path))
    for k in cfg:
        if k not in TOP:
            r.w("project.json", "unknown key %r (typo?)" % k)
    if not cfg.get("title"):
        r.w("title", "empty")
    lang = cfg.get("language", "ne")
    if lang not in LANGS:
        r.e("language", "%r not one of %s" % (lang, ", ".join(LANGS)))
    if cfg.get("caption_style", "classic") not in CAPTION_STYLES:
        r.e("caption_style", "%r not one of %s" % (cfg.get("caption_style"), ", ".join(CAPTION_STYLES)))
    mm = cfg.get("media_mode", "stock")
    if mm not in MEDIA_MODES:
        r.e("media_mode", "%r not one of %s" % (mm, ", ".join(MEDIA_MODES)))
    digital = mm == "digital_only"
    wps = WPS_LANG.get(lang, WPS)
    g = cfg.get("genre", "case_doc")
    if g not in GENRES:
        r.e("genre", "%r not one of %s" % (g, ", ".join(GENRES)))
    am = cfg.get("aroll_mode", "studio")
    if am not in AROLL:
        r.e("aroll_mode", "%r not one of %s" % (am, ", ".join(AROLL)))
    st = cfg.get("studio") or {}
    if st.get("preset") and st["preset"] not in STUDIOS:
        r.e("studio.preset", "%r not one of %s" % (st["preset"], ", ".join(STUDIOS)))
    if st.get("bokeh") is not None and not (_num(st["bokeh"]) and 0 <= st["bokeh"] <= 3):
        r.e("studio.bokeh", "must be 0..3")
    # script
    sp = os.path.join(pdir, "script.txt")
    if not os.path.exists(sp) and work:
        sp = os.path.join(work, "script.txt")
    script = ""
    if not os.path.exists(sp):
        r.e("script.txt", "missing next to project.json")
    else:
        script = open(sp, encoding="utf-8-sig").read()
        if not script.strip():
            r.e("script.txt", "empty")
        elif lang == "ne" and not re.search("[ऀ-ॿ]", script):
            r.w("script.txt", "no Devanagari text found (Nepali script expected; set \"language\": \"en\" for English)")
        elif lang == "en" and re.search("[ऀ-ॿ]", script):
            r.w("script.txt", "Devanagari text in an English (language en) script")
        if re.search(r"\[(?:[a-z ]+)\]|\((?:pause|laughs|whisper\w*|excited\w*|sigh\w*)\)", script, re.I) and lang == "en":
            r.w("script.txt", "looks like TTS expression tags ([...] / (pause)) are still in the text: they would show in the captions")
    words = [_nk(w) for w in re.sub(r"^#.*$", " ", script, flags=re.M).split() if _nk(w)]
    media_keys = set((cfg.get("media") or {}).keys()) | set((cfg.get("local_media") or {}).keys())
    for k, m in (cfg.get("media") or {}).items():
        if digital:
            r.e("media.%s" % k, "media_mode digital_only: no Wikimedia / Pexels entries allowed (remove 'media' or use local_media)")
            continue
        if not isinstance(m, dict) or not (m.get("commons") or m.get("pexels") or m.get("capture")):
            r.e("media.%s" % k, "needs commons: [queries] and/or pexels: \"query\"")
    if digital:
        media_keys = set((cfg.get("local_media") or {}).keys())
        if (cfg.get("studio") or {}).get("photo_query"):
            r.e("studio.photo_query", "media_mode digital_only: no Commons studio photo (drop studio_bg.jpg in the media folder)")
    beats = cfg.get("beats") or []
    if not beats:
        r.e("beats", "no beats: the documentary would be one long photo")
    pos, prev_ty, last_i = [], None, -1
    counts = {}
    for k, b in enumerate(beats):
        check_beat(r, k, b, media_keys, digital)
        ty = b.get("type")
        counts[ty] = counts.get(ty, 0) + 1
        if prev_ty and ty == prev_ty:
            (r.w if ty in ("photo", "clip") else r.e)("beats[%d]" % k, "same type %r twice in a row: vary the visuals" % ty)
        prev_ty = ty
        cue = b.get("cue")
        if cue and words:
            toks = [_nk(x) for x in cue.split() if _nk(x)]
            hit = None
            for start in (last_i + 1, 0):
                for i in range(start, len(words) - len(toks) + 1):
                    if all((words[i + j] == t) if j < len(toks) - 1 else words[i + j].startswith(t) for j, t in enumerate(toks)):
                        hit = i
                        break
                if hit is not None:
                    break
            if hit is None:
                r.e("beats[%d]" % k, "cue %r not found in script.txt" % cue)
            else:
                if hit <= last_i:
                    r.e("beats[%d]" % k, "cue %r comes before the previous beat's cue in the script" % cue)
                pos.append((k, hit))
                last_i = max(last_i, hit)
                for name, ph in (b.get("cues") or {}).items():
                    tk = [_nk(x) for x in str(ph).split() if _nk(x)]
                    if tk and not any(all((words[i + j] == q) if j < len(tk) - 1 else words[i + j].startswith(q)
                                          for j, q in enumerate(tk)) for i in range(hit, len(words) - len(tk) + 1)):
                        r.w("beats[%d]" % k, "cues.%s %r not found after the beat cue (the scene uses its default timing)" % (name, ph))
    for (k0, i0), (k1, i1) in zip(pos, pos[1:]):
        sec = (i1 - i0) / wps
        if sec > max(9.5, float(beats[k0].get("max") or 0) + 1) and \
                beats[k0].get("type") not in ("timeline_3d", "keyword_spotlight", "omr_animation"):
            r.w("beats[%d]" % k0, "~%.0f s until the next beat: add a visual (target 4-7 s)" % sec)
        elif sec < 2.2:
            r.w("beats[%d]" % k1, "only ~%.1f s after the previous beat (cuts < 1.2 s are merged)" % sec)
    if pos and words:
        tail = (len(words) - pos[-1][1]) / wps
        if tail > max(10, float(beats[pos[-1][0]].get("max") or 0) + 1):
            r.w("beats", "last beat covers ~%.0f s of narration: the engine fills it with B-roll" % tail)
    if beats and len(words) / wps > 60 and not any(b.get("type") == "map_3d_flyover" for b in beats):
        r.w("beats", "no map_3d_flyover: every place the script names should get a map")
    # A-roll
    co = ((cfg.get("aroll") or {}).get("callouts") or {})
    if am == "none" and any(co.get(x) for x in ("start", "end")):
        r.w("aroll.callouts", "aroll_mode none: callouts are ignored")
    for role in ("start", "end"):
        for k, c in enumerate(co.get(role) or []):
            if not c.get("cue") and "at" not in c:
                r.e("callouts.%s[%d]" % (role, k), "needs cue (words from your transcript) or at (seconds)")
            pp = c.get("p") or {}
            if c.get("kind", "glass") == "glass" and not (pp.get("title") or pp.get("value") is not None):
                r.e("callouts.%s[%d]" % (role, k), "glass callout needs p.title or p.value")
    for k, h in enumerate((cfg.get("cold_open") or {}).get("hooks") or []):
        if h.get("role", "middle") == "middle" and words:
            for key in ("from", "to"):
                toks = [_nk(x) for x in str(h.get(key, "")).split() if _nk(x)]
                if not toks or not any(words[i:i + len(toks)] == toks for i in range(len(words))):
                    r.w("cold_open.hooks[%d]" % k, "%s %r not found verbatim in script.txt" % (key, h.get(key)))
    # overlays / brand (subscribe outro + pop-up)
    for k, o in enumerate(cfg.get("overlays") or []):
        if o.get("type", "subscribe_popup") not in OVERLAYS:
            r.e("overlays[%d]" % k, "type %r not one of %s" % (o.get("type"), ", ".join(OVERLAYS)))
        if not o.get("cue") and "at" not in o:
            r.e("overlays[%d]" % k, "needs cue (spoken phrase) or at (seconds)")
        elif o.get("cue") and words:
            tk = [_nk(x) for x in o["cue"].split() if _nk(x)]
            if not any(words[i:i + len(tk)] == tk for i in range(len(words))):
                r.e("overlays[%d]" % k, "cue %r not found in script.txt" % o["cue"])
    uses_brand = any(b.get("type") in ("subscribe_outro", "jlpt_ladder") for b in beats) or cfg.get("overlays")
    if uses_brand:
        br = cfg.get("brand") or {}
        for key in ("name", "handle", "url"):
            if not br.get(key):
                r.w("brand", "brand.%s is empty (shown on the subscribe outro / pop-up)" % key)
        if work and os.path.isdir(work):
            try:
                from kit.svg_scenes import find_brand
                lg, chn = find_brand(work, br)
                r.ok.append("brand: logo %s, channel screenshot %s" % (os.path.basename(lg) if lg else "MISSING (vector ninja)",
                                                                       os.path.basename(chn) if chn else "MISSING (vector card)"))
            except Exception:                                      # noqa: BLE001
                pass
    if cfg.get("caption_style") == "karaoke" or lang == "en":
        try:
            from kit import lang as LG
            from PIL import ImageFont
            for role in ("latin", "jp"):
                fp, idx = LG.ttf(role)
                ImageFont.truetype(fp, 40, index=idx)
                r.ok.append("caption font (%s): %s" % (role, os.path.basename(fp)))
        except Exception as e:                                     # noqa: BLE001
            r.e("fonts", "no usable Latin / Japanese caption font: %s" % e)
    # fonts / shaping
    try:
        from PIL import features
        from kit.caption import font_path
        fp, _ = font_path()
        if not features.check("raqm"):
            r.e("fonts", "Pillow has no Raqm: Devanagari captions would render broken")
        r.ok.append("font: %s (Raqm %s)" % (fp, features.check("raqm")))
    except Exception as e:                                         # noqa: BLE001
        r.e("fonts", "no Devanagari font: %s" % e)
    r.ok.append("beats: %d (%s)" % (len(beats), ", ".join("%s %d" % kv for kv in sorted(counts.items(), key=lambda x: -x[1]))))
    r.ok.append("script: %d words, ~%.1f min of narration at %.1f words/s" % (len(words), len(words) / wps / 60, wps))
    return r, cfg


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("--work", default=None, help="Drive/media folder (for script.txt kept there)")
    a = ap.parse_args(argv)
    r, _cfg = validate(a.project, a.work)
    for ln in r.ok:
        print("  " + ln)
    for ln in r.err + r.warn:
        print(ln)
    print("%s: %d error(s), %d warning(s)" % ("FAILED" if r.err else "OK", len(r.err), len(r.warn)))
    return 1 if r.err else 0


if __name__ == "__main__":
    sys.exit(main())
