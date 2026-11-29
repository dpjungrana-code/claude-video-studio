# claude_video — Nepali hand-inked cel caricature pipeline

Code-drawn 2.5D cartoon documentaries in Nepali. Never rebuild `kit/` or `.tools/`.
Reuse the library, write a `project.json`, run one command.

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
