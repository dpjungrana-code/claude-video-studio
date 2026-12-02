# claude_video

Code-drawn Nepali cartoon documentaries in a hand-inked 1930s cel style: shorts (9:16) and
long-form YouTube (16:9). Python writes SVG, `rsvg-convert` rasterises each drawing **once** into
`assets/`, OpenCV composites and finishes frames on all cores, ffmpeg encodes. No AI image or video
generators.

```sh
.tools/bin/python3 make.py projects/abe_nara_2022                    # shorts (format from project.json)
.tools/bin/python3 make.py projects/abe_nara_2022 --format youtube   # same story, 16:9
.tools/bin/python3 make.py projects/my_doc --audio narration.wav     # your own voiceover
.tools/bin/python3 make.py projects/my_doc --studio                  # instant browser preview + caption QA
.tools/bin/python3 make.py projects/my_doc --draft                   # fast half-res animatic with audio
```
Final renders encode with the Mac's VideoToolbox (`--encoder x264` for libx264 CRF 20).

| folder | what |
|---|---|
| `kit/` | drawing engine (ink, marks, anatomy), sprite cache + compositor, camera, voice-driven acting (lip-sync, blinks, nods), finish pass, captions, voice, SFX |
| `lib/` | reusable cast, sets, 4 shot templates, director (timeline/plan/soundtrack), design sheet |
| `projects/<slug>/` | `project.json` (+ optional `library.py`), outputs `<slug>_<fmt>.mp4`, `contact_<fmt>.png`, `build/` |
| `tools/studio/` | browser preview: display-list export + zero-install HTML player (scrub, play with audio, QA) |
| `assets/` | cached sprites and TTS sentences (safe to delete; rebuilt on demand) |
| `.tools/` | self-contained python/rsvg/ffmpeg env |

Full conventions for working in this repo: see `CLAUDE.md`.

## v2 Universal Documentary Factory (any genre, zero coding)

Nepali script + a 2-line note → `/new-video <slug>` in Claude Code writes `projects/<slug>/{script.txt, project.json,
youtube_meta.md}` and validates it → `colab/render_studio.ipynb` (set `PROJECT`, `EXPORT_RES`, `PREVIEW_TEST`) renders
`[cold open] → [you, in a virtual studio] → [documentary] → [ending]` in native 4K.

| piece | what |
|---|---|
| `run_project.py` | `python3 run_project.py --project <slug> --stages transcribe,align,check_sync,fetch,preview,render [--sample] [--res 4k]` |
| `kit/maps_3d.py` | 3D satellite / extruded-building / tactical map flyovers (MapLibre GL + Esri imagery + AWS terrain + OpenFreeMap, no keys), static fallback |
| `kit/depth_25d.py` | 2.5D depth parallax (Depth Anything V2 on GPU, pseudo-depth on CPU): dolly, orbit, crane, dread push |
| `kit/virtual_studio.py` | 3 studio sets (or your `studio_bg.jpg`) behind the RVM cut-out: lens bokeh, light wrap, rim, shadows, glass callouts |
| `kit/motion_gfx.py` | HTML/SVG motion graphics: evidence board, document highlight, dossier, 3D timeline, kinetic stats, split compare, cinematic quote, chapter title, checklist |
| `kit/audio_genres.py` | 4 genres (suspense_thriller, case_doc, japan_life, warm_story): grade, transitions, music bed, SFX; −14 LUFS / −1 dBTP master |
| `kit/validate_project.py` | schema, cues, pacing, coordinates, media, fonts — 0 errors before any render |
| `kit/selftest.py` | `python3 run_project.py --selftest /tmp/x`: one map frame, one 2.5D frame, studio composites, a card, a genre mix |

Full schema: `CLAUDE.md` → "v2 Universal Documentary Factory"; reference project: `projects/demo_blueprint/`.

## Documentary pipeline v1 + Google Colab Pro (`projects/jlpt_exam`, kept as the working archive)

Real-face intro/outro + a documentary middle on a voiceover: real photos (Wikimedia Commons, free
licenses, credits logged), optional Pexels B-roll, Playwright page callouts, and fresh 2.5D motion
cards (`kit/doc_kit.py`: news_highlight, keyword_spotlight, omr_animation, exam_checklist,
calendar_countdown, statement, numbered, title, photo/clip). Script-exact captions aligned to the
voice (`kit/align_text.py`), 0.3 s crossfades, −14 LUFS mix.

**Colab (GPU):** open `colab/render_jlpt.ipynb` in Colab (File → Open notebook → GitHub), put
`starting.MOV`, `ending.MOV` and the voiceover in `MyDrive/claude_video_media/jlpt_exam/`, run cells 1–4.
No token needed: the repo is public and holds code only (see `.gitignore`); media stays in Drive.

**Mac:** `.tools/bin/python3 projects/jlpt_exam/build_doc.py transcribe|align|fetch|plan|preview|render`
(`--limit 20` for a quick test; whisper.cpp is used when faster-whisper isn't installed).
