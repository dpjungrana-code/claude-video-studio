# claude_video — Nepali documentary studio (v2 real-media factory + hand-inked cartoon pipeline)

Two pipelines share `kit/`. Never rebuild `kit/` or `.tools/`.
- **v2 Universal Documentary Factory** (real face A-roll + voiceover documentary, any genre): `run_project.py`,
  `colab/render_studio.ipynb`, `/new-video <slug>` → section right below.
- **Cartoon pipeline** (code-drawn caricature shorts / long-form): `make.py` → "Session protocol" further down.
- **v1 archive — never edit:** `projects/jlpt_exam/` + `colab/render_jlpt.ipynb` (and do not change the behaviour of the
  v1 modules they import: `kit/doc_kit.py`, `kit/align_text.py`, `kit/media_fetch.py`). v2 code lives in new modules.

## v2 Universal Documentary Factory
`[cold open 10–14 s] → [starting.MOV in a virtual studio] → [documentary on the voiceover] → [ending.MOV]`, 24 fps,
native 4K, SDR BT.709 (tagged; HDR tone-mapped), h264_nvenc (libx264 fallback), −14 LUFS / −1 dBTP. All free, no API keys.
```sh
python3 run_project.py --project <slug> --stages transcribe,align,check_sync,fetch,preview,render [--sample] [--res 4k] [--work DIR]
python3 kit/validate_project.py projects/<slug>/project.json        # must say 0 errors before any render
python3 run_project.py --selftest /tmp/v2test                        # map + 2.5D + studio + card + genre mix check
```
Stages: `transcribe align check_sync fetch plates matte plan preview render credits`. `--sample` = PREVIEW_TEST (~45 s:
highlights + 8 s studio start + windows on the first 3D map, 2.5D scene and motion card + 7 s end). Locally (Mac) use the
`.tools` python plus a Playwright venv for maps/cards; whisper/RVM/Depth Anything/NVENC are the Colab GPU path.
Media folder (`--work`; Colab `MyDrive/claude_video_media/<slug>/`): `starting.*`, `voiceover.*` (or any m4a/mp3/wav),
`ending.*`, optional `studio_bg.jpg`, `align_pins.json`, user-edited `start_transcript.txt` / `end_transcript.txt`
(created from whisper ONLY if missing, never overwritten). Outputs + caches land there: `cache/{matte,maps,gfx,depth,
callouts}` (content-hash keys → unchanged scenes never re-render), `aligned/sync_audit.txt`, `preview_sheet.png`,
`<slug>_preview_1080p.mp4`, `<slug>_final[_4k].mp4`, `credits.txt` (< 1,500 chars, CC0/PD omitted), `chapters.txt`
(YouTube chapters from the rendered timeline).
Modules: `engine` (pipeline) · `maps_3d` (MapLibre) · `motion_gfx` (HTML cards) · `svg_scenes` (2.5D SVG scenes, outro,
pop-up) · `karaoke` (word captions) · `lang` (English / Japanese fonts + ASR text) · `depth_25d` · `virtual_studio` ·
`audio_genres` · `plates` (Chromium + BT.709 plate clips) · `validate_project` · `selftest`.

### project.json (projects/<slug>/, next to script.txt; reference: `projects/demo_blueprint/`)
| key | meaning |
|---|---|
| `title` | video title (Nepali) |
| `genre` | `suspense_thriller` · `case_doc` · `japan_life` · `warm_story` (grade, transitions, pacing, music, SFX, theme) |
| `aroll_mode` | `studio` (RVM cut-out in the virtual studio) · `original` (own background) · `abstract` (v1 grid backdrop) · `none` (faceless: voiceover only) |
| `studio` | `{"preset": "library_studio"\|"tech_desk_studio"\|"noir_case_studio", "photo": "studio_bg.jpg"\|media key, "photo_query": "commons query", "bokeh": 0–3}` (preset default = genre's) |
| `captions` | `{"words": [2, 5], "size": 70}` · `deva_digits` true → counters in ०-९ |
| `cold_open` | `{"hooks": [{"role": "middle", "from": "…", "to": "…"}], "shots": "auto" \| [{"cue": "…", "t": 2.0}], "min": 10, "max": 14, "badge": ["HIGHLIGHTS", "यो भिडियोमा..."]}` — hooks are exact script phrases, voice-cut on the quietest point |
| `aroll.callouts` | `{"start": [{"cue": "words from start_transcript", "dur": 4.5, "side": "auto", "p": {"kicker", "title" \| "value", "sub", "icon", "count", "unit"}}], "end": [...]}` → frosted 3D glass panels, face-safe third |
| `media` | `{"key": {"commons": ["query", …], "n": 3, "pexels": "query"}}` — real photos (free licences); `local_media` `{"key": "file in Drive"}`; `media_drop` [name fragments] |
| `beats` | `[{"cue": "first words of the sentence", "type": "<scene type>", "p": {…}, "max": s, "cues": {"name": "phrase"}}]` in script order |
| `fill_pool` | `{"default": [media keys]}` B-roll that fills long holds (alternating `scene_25d` / `photo`) |
| `audio` | overrides: `lufs` −14, `true_peak` −1, `music_lufs` −35.5, `music_gap_lufs` −31, `sfx_db` −20 |
| `asr_prompt`, `spoken`, `trim`, `sample`, `sources`, `xfade` | as v1 doc.json |

### Scene types (`beats[].type`) — never the same card twice in a row, a new visual every 4–7 s
| type | p (required **bold**) |
|---|---|
| `map_3d_flyover` | **`to`** `{lat, lng, zoom, pitch ≤65, bearing}`, `from` (else auto pull-back), `style` `satellite_3d`·`buildings_3d`·`dark_tactical`, `place` (English, gazetteer check), `kicker`, `label`, `sub`, `year`, `route` `[[lng, lat], …]` \| `"arc"`, `route_kind` road·rail·flight, `distance`, `pins` `[{lat, lng, label}]`, `pin` (default: route end / `to`), `grade` dark·clean, `theme` slate·navy, `terrain` "auto" (on when `to.zoom` ≤ 13) · true · false, `exaggeration`, `antialias` |
| `scene_25d` | **`key`** (media key with a photo), `move` `dolly_in`·`orbit_left`·`orbit_right`·`crane_up`·`dread_push`, `dof` 0–1, `strength`, `zoom`, `lower_third` `{title, sub}`, `dust`, `light_leak`, `reveal` |
| `evidence_board` | **`items`** `[{label, note \| key}]` (≤ 8), `links` `[[i, j]]`, `focus` [i], `title`, `board` cork·dark |
| `document_highlight` | **`highlight`** (exact phrase inside `body`), `body` [paragraphs], `kind` newspaper·official·letter, `masthead`, `date`, `headline`, `color` yellow·red, `mode` marker·circle, `stamp`; or `key` (scan) + `box` [x, y, w, h] |
| `dossier_card` | **`title`**, `fields` [[label, value]] (typewriter), `photo` (media key), `stamp` CONFIDENTIAL·CASE FILE·FACT, `id`, `kicker`, `timestamp` |
| `timeline_3d` | **`events`** `[{date, title, sub}]` (≤ 7), `title` |
| `stat_kinetic` | **`value`**, `from`, `prefix`, `suffix`, `decimals`, `label`, `kicker`, `bars` [{label, value, hi}], `line` [numbers], `meter` {label, value, max, unit, compare} |
| `split_compare` | **`left`/`right`** `{tag, title, lines, key}`, `mode` compare·before_after·myth_reality, `vs` |
| `quote_cinema` | **`quote`**, `author`, `role`, `year`, `key` (background photo) |
| `chapter_title` | **`title`**, `number`, `kicker`, `sub`, `key` |
| `checklist_pro` | **`items`** [text \| {text, state: cross, strike, dim}], `title` |
| v1 types | `photo` {key, move, label} · `clip` · `title` · `statement` · `numbered` · `news_highlight` · … (kit/doc_kit.py) |
Map cost (software WebGL, measured on the 2-core Mac): ~2.4 s/frame flat; 3D terrain ×5 and MSAA ×2.5 — hence
terrain `auto` and antialias off by default; 4K maps render at 1.5× scale + lanczos (`STUDIO_MAP_SCALE`).
Maps / cards render once in headless Chromium (frame-exact `seek(t)`, cached plates); no Chromium → maps fall back to a
static Esri tile mosaic (or a drawn chart offline) with the same push-in/route/pin/label, cards to v1 drawn cards. 2.5D:
Depth Anything V2 on CUDA (cached 16-bit depth), pseudo-depth multi-layer parallax otherwise. Never crashes on network/GPU.

### v2.1: English · karaoke · 100 % digital (all optional; Nepali projects behave exactly as before)
Reference: `projects/jlpt_tips_en/` (English faceless, `digital_only`, karaoke, `suspense_thriller` + emerald theme).
| key | meaning |
|---|---|
| `language` | `ne` (default) · `en`: Whisper language, ASR digits → words before alignment, `.`/`:`/`;` end sentences, Latin-first page fonts (Montserrat / Inter, Noto Sans JP for kana/kanji: OFL TTFs fetched once to `~/.cache/claude_video/fonts/en`) |
| `caption_style` | `classic` (default) · `karaoke`: 3–5 word frosted pill, spoken word emerald (gold for ALL-CAPS emphasis / `gold_words`); `captions` keys `size y max_w active gold gold_words acronyms` |
| `media_mode` | `stock` (default) · `digital_only`: no Wikimedia / Pexels fetch, validator rejects `media` and photo / `scene_25d` beats without `local_media` |
| `theme` / `look` | colour overrides of the genre theme (`bg0 accent accent2 hl alert gold …`) · grade / finish / grain strengths (1.0 = genre default) |
| `brand` | `{name, handle, url, comment, logo: "logo.png", channel: "channel_subscribe.png", crop_top: "auto", button: "auto"}`: the channel screenshot is auto-detected (any other image in the media folder), the browser / YouTube top bar is cropped (detected edge, 11.5 % fallback), the Subscribe button is found (fallback x 23 % y 80 %); missing files → vector card |
| `overlays` | `[{"type": "subscribe_popup", "cue": "…", "dur": 3.2, "x": 40, "y": 640}]`: 3 s logo + Subscribe → Subscribed + bell lower third (clear of captions) |
| beat `chapter` · `chapter_intro` | extra YouTube chapter labels (`chapter_title` / `chapter_hit` scenes are chapters automatically) |
2.5D SVG scene types (`kit/svg_scenes.py`; beat `cues: {"name": "spoken phrase"}` put the key moment on the voice):
`kinetic_text` (**lines**, kicker, accent, icon, radar) · `marks_spike` (spike) · `jlpt_ladder` (n5…n1) · `red_card_hazard`
(flip; `start: red`) · `phone_alarm` (red) · `power_off_toggle` (off, alarm) · `watch_compare` (ok, ban) · `exam_desk` (ban) ·
`dokkai_scanner` (mode panic|question_first; stop | clue) · `dokkai_shikashi_highlight` (swipe, trap, true) ·
`dokkai_tsumari_funnel` (collapse) · `dokkai_wakedewanai_flip` (flip) · `quiz_hud` (stage passage|reveal; shikashi) ·
`quiz_countdown` (two, one) · `audio_once` (rewind) · `choice_scan` (scan, keys) · `shorthand_notepad` (short, cross) ·
`three_second_rule` (guess, forget) · `panic_domino` (reset) · `omr_sheet` (mode stop|fill; stop) · `countdown_72h` (cram) ·
`sleep_battery` (hours, drink) · `survival_checklist` (i1…i5; `locked` teaser) · `chapter_hit` · `subscribe_outro`
(mock, sub, comment, goukaku, final). Plates cache in `cache/plates/`, keyed by content + template source hash; keep
scene content above y ≈ 850 (design px) so it never meets the caption pill. New SFX: `mouse_click bell_chime
phone_buzz alarm beep radar_ping card_slam glass_crack buzzer power_down denied`.

### Genres (`kit/audio_genres.py`)
| genre | look / cut | sound |
|---|---|---|
| `suspense_thriller` | desaturated teal-black, heavy vignette, glitch cuts, `dread_push`, `dark_tactical` maps, `noir_case_studio` | sub-bass drone + dissonant cluster, heartbeat/clock ticks + stinger on reveals, horror riser, typewriter |
| `case_doc` | slate/crimson, cuts, `buildings_3d` maps, `noir_case_studio` | pulsing Dm underscore, bass drops on evidence, paper flip, shutter, marker swipe |
| `japan_life` | navy/teal/gold, flash cuts, `satellite_3d`, `tech_desk_studio` | light Fmaj7 ambient + pentatonic plucks, crisp whooshes, pops, chimes |
| `warm_story` | amber/charcoal, 10-frame cross-dissolves, `library_studio` | warm pad + felt-piano broken chords, soft swells |
Semantic scene cues (`reveal pin type stamp swipe flip tick slide hit check node string riser chapter count`) map to each
genre's sounds (`CUE_MAP`). Levels: voice −14 LUFS, bed −35.5 LUFS under speech / −31 in pauses (VAD ducking), SFX −20 dB,
master −14 LUFS, true peak ≤ −1 dBTP (4× oversampled limiter, measured + iterated) → `build/audio_levels.txt`.

### Virtual studios (`kit/virtual_studio.py`)
`library_studio` (wood shelves, amber lamp, monitor, fairy-light bokeh) · `tech_desk_studio` (acoustic panels, teal LED
strip, dual monitors) · `noir_case_studio` (dark shelves, spotlight cone + haze, evidence board). Drop `studio_bg.jpg` in
Drive to use your own room. Realism: disc-kernel lens bokeh on HDR practicals, deterministic colour-temperature match,
light wrap, rim light from the set's practical, drop + contact shadow / AO, monitor pulse + floating bokeh dust. Without
CUDA there is no matte → v1 soft-blur background (Colab computes RVM resnet50 mattes once, cached in Drive).

### Map coordinate rules (validator enforces)
- `lat` −90…90, `lng` −180…180, written `lng` (never `lon`); GeoJSON `route` points are **[lng, lat]**.
- Use the place's own coordinates (station building, square, airport terminal) to 4 decimals; set `place` in English
  (e.g. "Shinjuku", "Kathmandu") so the gazetteer check (`kit/validate_project.py GAZETTEER`) catches wrong numbers.
- Cinematic camera: `to.pitch` 55–65, `to.zoom` 15–17 for a building / station, 11–13 for a city, 5–7 for a country;
  `from` 3–5 zoom levels wider; bearing change ≤ 60°. Continents apart → `"route": "arc"` (great-circle flight path).
- One map per place the script names; never two maps back to back (put a card or 2.5D photo between).

## Session protocol (follow exactly, keep it short)
1. Given a topic, script or voiceover file: if the format isn't stated, ask only
   **"shorts (9:16) or youtube (16:9)?"**.
2. Propose the Nepali script (shorts ≈ 18–22 words per 10 s; youtube: outline + script by
   section) and **3 Nepali titles** ("उहाँले [X] गर्नुभयो..." / "कसरी [Y] ले ... बदल्यो").
   Then stop and wait for "yes".
3. On "yes": write `projects/<slug>/project.json` (copy `projects/_template/`), add a
   `library.py` only if new characters/sets are needed, then the fast loop:
   `--studio --no-serve` (seconds; prints caption-over-face/hand QA → fix flagged frames by
   moving the cut or `mood`/`cast`) → `--preview` (look at the stills) → full render.
   Long-form: also `--draft` after the preview if the user wants a playable animatic.
   Report the mp4 path, the contact sheet, the Studio URL (the user can scrub it; you can't),
   and what you could not check (you cannot hear audio or watch the browser).

## Commands (always use the project env)
```sh
P=.tools/bin/python3
$P make.py projects/<slug> --format shorts|youtube      # full render -> projects/<slug>/<slug>_<fmt>.mp4
$P make.py projects/<slug> --preview                     # one still per scene + timings, no encode
$P make.py projects/<slug> --studio [--no-serve]         # browser preview + caption QA (no rendering)
$P make.py projects/<slug> --draft                       # half-res animatic + audio -> <slug>_<fmt>_draft.mp4
$P make.py projects/<slug> --frames 30 90 150            # specific frames to PNG
$P make.py projects/<slug> --audio my_voice.wav          # own recording (alias --voice); aligns to script
$P make.py projects/<slug> --sheet                       # cast design sheet
$P make.py projects/<slug> --encoder x264                # CRF 20 libx264 instead of VideoToolbox
$P tools/studio/serve.py projects/<slug> [--format youtube]   # re-open the Studio without re-exporting
```
Re-runs resume: unchanged scenes are skipped (`build/<fmt>/seg_*.mp4.ok`; draft: `build/<fmt>/draft/`),
TTS sentences are cached (`assets/tts/`), sprites are cached (`assets/sprites/`). `--force` re-renders.

## Environment (`.tools/`, self-contained conda-forge env — do not modify)
python 3.11, numpy, scipy, opencv-python-headless 4.10 (prebuilt; newer wheels compile from
source on this macOS 12 Intel box — never upgrade), Pillow 11.3 PyPI wheel **with Raqm**
(conda's Pillow lacks Raqm → broken Devanagari), edge-tts, librsvg (`rsvg-convert`), ffmpeg 8
(libx264 + **h264_videotoolbox**). No npm/Node/Blender needed (the Studio is plain HTML + Chrome).

## Pipeline
`project.json` → `kit/voice.py` (edge-tts per sentence or `--audio` alignment) → `lib/director.py`
(timeline, scene plan, soundtrack) → `make.py` workers (`ProcessPoolExecutor`, all cores) render
frames → raw RGB piped into ffmpeg per scene (**h264_videotoolbox 30 Mb/s** default, auto-fallback
to libx264 CRF 20; yuv420p, **24 fps**) → concat → mux AAC 192k. Character poses animate **on
twos** (`ShotCtx.tp`/`fp`); camera moves on ones.
Fast paths share the same shot code: `--studio` exports each frame's display list (sprite + affine
matrix + alpha per layer) instead of pixels; `--draft` composites the same sprites at half size.

Formats (`kit/config.py`): `shorts` 1080×1920, captions centred at 80.5 % height, ≤80 % width,
104 px, 1–3 words. `youtube` 1920×1080, captions at 87.5 %, ≤70 % width, 70 px, 2–5 words.
World units: frame is always 1920 tall; 16:9 shows more set sideways (`lib.sets.X()` spreads
layouts ×2). Ink widths are always output pixels (`at_scale`).

## Asset caching (the speed rule)
Every drawable is a `kit.sprite.Part(key, build, density)`: built once → rasterised by rsvg →
`assets/sprites/<cat>/<hash>.png` → afterwards only `cv2.warpAffine`-ed per frame.
- Keys must contain every parameter that changes the look (expression dict via `cast.rkey`,
  quantised 0.1; scales via `cast.qs`). Bump `KIT_VERSION` in `kit/config.py` after changing
  drawing code that keeps the same keys (or delete `assets/sprites/<cat>`).
- In loops, bind lambda variables as defaults (`lambda n=name: ...`) — builds are lazy.
- Flags have 24 cached flutter phases; leaves/smoke puffs are cached sprites moved by matrices.
  Only rare effects (shockwave, flash wedge, banner) are live SVG (`kit.sprite.S`); they are
  rasterised only inside their screen bbox, but still cost an rsvg process per frame — prefer
  cached phases for anything that stays on screen long.

## kit/ (low level — reuse, don't rewrite)
`ink.py` `ink()` point list → filled variable-width polygon (Catmull-Rom, pressure, tapered ends,
wobble) — never SVG stroke; `blob()` jittered flat fill; `shape()` fill + broken pen contour;
`Mat`; `at_scale`; `seed_for(name)` fixed seed per body part. `marks.py` `ticks dots dash_rows cracks`
(short marks, never long hatching). `anatomy.py` `fingers hand teeth mouth eyes_with_lid brow
jaw_drop_warp`. `camera.py` parallax `Camera.layer(depth, extent)` with edge clamping, `spring()`,
`ease`, `glide()` (smootherstep for camera moves), `kick(dt)` (impact shake: sign flips every
frame, gone in 8 f). `motion.py` voice-driven acting: `lip()` dual-lock lip-sync (mouth opens only
inside a word AND while the voice sounds, shuts ≤2 frames after a pause, width from Devanagari
vowel signs), `blink()` (half→shut on twos every 1.6–4 s, 18 % doubles), `nod()` (head dip landing
on word onsets), `vowels()`. `sprite.py` Part/Item cache + compositor (`compose(layers, scale=)`).
`finish.py` old-cartoon pass (`old_cartoon`; `quick` = draft). `caption.py` Nepali captions.
`voice.py` TTS/alignment/caption chunks. `audio.py` procedural SFX. `palette.py`.

## lib/ (library — extend, don't fork)
`cast.py` head specs (`SPECS`), bodies (`BODIES`), expressions (`EXPR`: neutral, blink, speak,
passion, shock, solemn, alarm, grimace), `figure(name, pose, M, scale)` → sprite items,
`register_character()`. Cast now: `abe`, `guard` (broad, earpiece), `elder` (thin, spectacles),
`short`, plus `extra_part()` crowd extras.
`sets.py` set interface (`wide_bg wide_stage wide_fore closeup_bg lowangle_bg topdown ext`),
`StationSquare` (Nara station square), props (`podium_part`, `mic_part`, flags, leaves, smoke,
`banner_across`, `shockwave`, `flash_wedge`), `register_set()`.
`shots.py` 4 templates, cycle **medium_wide → close_up → reaction → wide_drift** (never the same
framing twice in a row). Speaking faces: `talk(c, name)` = `flap()` lip-sync + vowel width +
blinks → `speaker_expr()`; use it in new templates instead of hand-made mouth values.
`director.py` plan + soundtrack. `sheets.py` design sheet.

New story = new characters/sets in `projects/<slug>/library.py` (auto-imported):
```python
from lib.cast import register_character, _abe_spec, BODIES
spec = _abe_spec(); spec.update(brow=..., hair=[...])          # start from an existing spec
register_character("nehru", spec, dict(BODIES["abe"], suit="#f5ead6"))
```

## tools/studio (browser preview — the Remotion-Studio replacement)
`export.py` writes `projects/<slug>/build/<fmt>/studio/{index.json, scene_XXXX.json, qa.json}`
(~0.03 s/frame; banner/live-SVG frames ~0.17 s) and serves the repo root on 127.0.0.1:8765;
`player.html` composites the cached PNGs in Chrome (layer blur, grade, whips, finish
approximation, captions with Chrome's Devanagari shaping) synced to `mix.wav`.
Keys: space play · ←/→ frame · ⇧ 1 s · [ ] scene · L look · Q caption/QA box · S save PNG.
URL params: `&f=<frame>` start frame, `&qa=1` QA boxes on. Red timeline ticks = QA frames.
QA rule: caption box over > 12 % of a face's opaque cells or > 25 % of a hand's (exact, rotated
sprite alpha), skipping heavily blurred layers.

## project.json
```json
{"title": "...", "format": "shorts", "duration": null,
 "script": "नेपाली वाक्य। अर्को वाक्य!",
 "voice": {"engine": "edge", "name": "ne-NP-SagarNeural", "rate": "+30%", "tight": false},
 "set": "station_square",
 "cast": {"lead": "abe", "guards": ["guard"], "reactors": ["guard", "short", "elder"]},
 "events": [{"type": "boom", "word": "धड्का"}],
 "scenes": [{"shot": "medium_wide"}, {"shot": "close_up", "from_word": "सिन्जो"}, ...],
 "titles": ["...", "...", "..."]}
```
- `duration: null` → follows the voice (+0.6 s). Shorts default rate +25…+35 %.
- `scenes` optional: omitted → auto cuts every ~2.4 s (shorts) / ~4.8 s (youtube) on word starts,
  cycling the 4 templates; a `boom` event forces a close-up. Scene keys: `from_word` or `at`
  (seconds), `lead`, `behind`, `cast` (reaction, ≤3), `mood` (`shock|calm`, `somber|day`),
  `props` (wide_drift: podium, mic, banner), `mic`, `action` (`speech|idle`).
- `--audio`: sentences are snapped to the longest pauses in order, words spread over voiced time.
  Script text must match the recording sentence-for-sentence. Lip-sync follows the real waveform.

## Locked style (never change)
- Line: dip-pen polygons 3–5 px, warm sepia-black `#170b08`, finest strokes `#4d140a` ~72 %
  opacity, slight wobble, tapered points. No thick even outlines.
- Palette: cobalt `#23478c`, salmon skin `#e8886b` (shade `#c46449`, light `#f7ad94`), cream
  `#f5ead6`, crimson `#b82924`, gold `#d99b26`; eye whites lilac `#e4dcf0`; sky `#9ec5e8`,
  shadows blue-violet `#35447a`. Other tones only as mixes of these (`palette.mix`).
- Flat fills, two-tone light split by hard diagonal edges; texture = ticks, dots, dash rows.
- Caricature: big lumpy heads, small crowded features, hooded small eyes, open mouths with both
  rows of teeth, shock = lilac discs + pinprick pupils; hands: padded joints, short dark nail.
- Finish (`kit/finish.py`): soften 1 px → unsharp r5/60 % → slow mottling → chroma blur + 2 px
  misregister → bloom → warm tone → blacks lifted to brown → vignette → luma grain (computed on
  luma / half-res chroma since 2026-11-28; same look, PSNR 43–56 dB vs the old RGB pass).
  Captions are burned **after** the finish: bold yellow `#ffe21a`, outline `#170b08`, dim for 3
  frames then full, Kohinoor Devanagari Bold (or NotoSansDevanagari-Bold.ttf), Raqm shaping.
- Real violence is shown only through smoke, light shifts, shockwaves and crowd reaction.
  Historical figures as caricature only; never real private individuals.

## Installed global skills (`~/.claude/skills/`)
`stickman` and `directing-stickman-videos` — use their shot-planning, beat-sheet and
review/audit rules (one-sentence premise, beat sheet, fixed world positions, check stills
at busy moments, report what you couldn't hear). **Do not** use their stick-figure look,
their engines, Kokoro/Gemini voices, or the director skill's Model Engine (A) AI-video
generation: this channel is code-drawn only and uses this repo's style.

## Measured speed (this Mac: i5-6360U, 2 physical cores, 8 GB RAM)
Reference 10 s shorts (240 frames), warm sprite cache, total CPU incl. encode (2026-11-28):
| pipeline | CPU s/frame | wall (3 workers) |
|---|---|---|
| before upgrade (RGB finish, full-frame layers, x264 medium) | 1.70 | 398 s |
| new compositor + finish, `--encoder x264` | 1.39 | 254 s |
| **new, VideoToolbox (default)** | **0.90** | **192 s** |
| `--draft` (half-res, quick finish, VT 8 Mb/s) | ~0.37 | ~0.3–0.7 s/frame |
| `--studio` export (no pixels) | ~0.03–0.17 | ~30 s |
(Wall times were taken while other apps loaded the CPU; CPU s/frame is the reliable number.)
- libx264 medium alone cost ~0.5 CPU-s/frame on grainy 1080×1920 — that is why VT is default.
  VT 30 Mb/s ≈ x264-veryfast CRF 20 (SSIM 0.975); use `--encoder x264` for smallest archival files.
- Long-form estimate: 10 min of 16:9 = 14 400 frames ≈ 1.5–2 h wall (was ~3 h). Always
  `--studio`/`--preview` first; segments resume, so an interrupted long render continues.
- A new cast/format costs a one-off sprite build (10 s test: ~6–11 min cold, ~5–7 min warm).
- Each worker ≈ 0.7 GB (sprite LRU `CV_SPRITE_MB`, default 300); default jobs = physical cores + 1.
- Close Remotion Studio / heavy Chrome tabs before long renders: they compete for the 2 cores.

## Reference repo `~/Downloads/junggo-podcast-3d` (read-only; audited 2026-11-28)
Remotion 4 + three.js/R3F Pixar-style 3D podcast (Japanese) + `reference_kit/ricksclips-style`.
Taken (ported to Python, adapted to Devanagari and this style): dual-lock lip-sync and vowel
mouth shapes (`src/utils/audio.tsx` → `kit/motion.lip`), blink timing (`src/utils/hostGaze.ts`,
ricksclips motion study → `kit/motion.blink`), measured impact shake and symmetric ease-in-out
camera moves (`reference/kit-reports/motion.md` → `kit/camera.kick/glide`), Studio-style
scrub preview idea (→ `tools/studio`). Not taken: the Remotion/Chrome render path (per-frame
headless screenshots + a WebGL port of the finish pass, ~0.9 GB node_modules, ~1 GB RAM per
Chrome tab — slower and heavier than the native path on 2 cores/8 GB), 3D hosts/R3F, Japanese
QA (fugashi/whisper), Blender toon sets (not installed; 3D shading conflicts with the locked
ink style — if ever used, only as pre-rendered background plates wrapped in a `Part`).
Pre-upgrade code is kept in `_backup/pre_upgrade_2026-11-28/` (kit, lib, make.py, docs).

## Files
`projects/abe_nara_2022/` — reference project (shorts + youtube mp4s, contact sheets, design
sheet); `v1_30fps/` holds the original 30 fps test render and its sheets;
`upgrade_2026-11-28/` holds the same story rendered with the upgraded pipeline.
`projects/_template/project.json` — copy for new stories.

## Gotchas
- Captions must stay clear of faces and hands — read the `--studio` QA line, then check the
  `--preview` stills.
- Clamp the camera with `extent=lib.sets.ext()` on every layer.
- edge-tts SagarNeural is slow: ~33 words needs +85 % + `tight` to fit 10 s; prefer shorter scripts.
- Rendering cost is first-run sprite building; later runs/scenes reuse `assets/`.
- New mouth/eye values multiply head sprites: keep them going through `rkey` (0.1 steps).
- `--studio` serves until Ctrl-C; in a Claude session use `--no-serve` (or run it in background).
