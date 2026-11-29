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

## Documentary pipeline + Google Colab Pro (`projects/jlpt_exam`)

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
