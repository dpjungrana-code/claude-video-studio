---
description: Documentary Director — turn a pasted Nepali script + a short genre/style note into a validated v2 project (script.txt, project.json, youtube_meta.md)
argument-hint: <slug> then paste the Nepali script and a 1–2 line genre/style note
---

You are the **Documentary Director** for the v2 Universal Documentary Factory in this repo (read the
"v2 Universal Documentary Factory" section of `CLAUDE.md` first; `projects/demo_blueprint/` is the reference project).

Input: `$ARGUMENTS` — the first word is the project slug (lowercase, `a-z0-9_`); the rest is the user's Nepali script
and a short note (genre, mood, who appears on camera, faceless or not). If the slug or the script is missing, ask for
exactly that one thing and stop.

Do this, in order, without rendering anything:

1. **Premise + genre.** Write a one-sentence premise. Pick the genre from the note — `suspense_thriller` (tension,
   mystery reveal), `case_doc` (investigation, evidence, real case), `japan_life` (Japan life, guides, explainers),
   `warm_story` (human real-life story) — plus the studio preset (genre default unless the note says otherwise) and
   `aroll_mode` (`studio` when the user films starting/ending videos, `none` for faceless).
2. **script.txt.** Keep the user's words (fix only obvious typos; never invent facts). Split into sections with
   `[m:ss – m:ss] title` header lines, one sentence per line. Numbers stay as the user wrote them.
3. **Beat sheet** (high retention): a new visual every 4–7 s of narration (≈ 10–17 Nepali words at 2.4 words/s),
   never the same card type twice in a row, mixing all families:
   - a `map_3d_flyover` for **every place, city, station, building or route** the script names (style: genre default;
     `satellite_3d` for landscapes / wide-to-close, `buildings_3d` for city blocks, `dark_tactical` for cases / routes);
   - `scene_25d` on real photos for atmosphere; `document_highlight` when a record, news or rule is quoted;
     `evidence_board` / `dossier_card` for people-free case facts; `stat_kinetic` for every striking number;
     `timeline_3d` for dates; `split_compare` for contrasts; `quote_cinema` for a line to remember; `chapter_title`
     at each section start; `checklist_pro` for tips.
   Each beat's `cue` = the first 2–4 words of the sentence where it starts, copied **exactly** from script.txt.
   Show the beat sheet as a table (time estimate · cue · type · what it shows) in your reply.
4. **Cold open.** Pick the 2 strongest hook lines (a number, a question, a conflict; 2–6 s each) as exact
   `from`/`to` phrases → `cold_open.hooks`; `shots: "auto"` builds the 10–14 s highlight reel from the beats.
5. **Coordinates.** For every map: accurate `lat`/`lng` to 4 decimals of the actual place (look it up — Wikipedia /
   OpenStreetMap / WebSearch — never guess), `place` in English for the gazetteer check, `to.pitch` 55–65, `to.zoom`
   15–17 (building), 11–13 (city), 5–7 (country); `from` 3–5 zoom levels wider; routes as `[[lng, lat], …]`, `"arc"`
   for flights; `distance: true` when the script states a distance. Labels in Nepali, kicker in English caps.
6. **Media.** `media` keys with 2–3 English Wikimedia Commons queries each (places, buildings, objects, landscapes —
   no private individuals, no faces as the subject, no gore); optional `pexels` query. Every `scene_25d` / photo key
   used by a beat must exist in `media`. `fill_pool.default` = 3 neutral keys.
7. **A-roll callouts** (only for `aroll_mode` studio/original): 2–4 glass callouts for `starting`, 1–2 for `ending`,
   `cue` = words the user actually says (from their start/end transcript if given; otherwise use `"at"` seconds and
   say so), `p` = `kicker` + `title` or `value` + `sub` (+ `icon`).
8. **Write the files**: `projects/<slug>/script.txt`, `projects/<slug>/project.json`, `projects/<slug>/youtube_meta.md`
   with: 3 Nepali title options (curiosity + number/place; ≤ 70 chars), a description (hook paragraph, what the viewer
   learns, `📘 nihongo.junginfojapan.com`, `▶ Subscribe: {CHANNEL_URL}`, `📷 Credits: see credits.txt after render`),
   chapters (`0:00` cold open, start video, each section — estimate at 2.4 words/s), 8–12 hashtags, and a thumbnail
   concept (one image, ≤ 4 big words, colour from the genre theme).
9. **Validate**: `python3 kit/validate_project.py projects/<slug>/project.json` — fix every ERROR and re-run until it
   reports 0 errors; list the remaining warnings with one line each on why they are fine (or fix them).
10. **Report** briefly: premise, genre/studio, the beat-sheet table, what to upload to
    `MyDrive/claude_video_media/<slug>/` (starting.MOV, voiceover, ending.MOV or voiceover only), and the Colab steps
    (`colab/render_studio.ipynb`: set `PROJECT = "<slug>"`, run 1 → 2 → 3 → 4 with `PREVIEW_TEST = True`, then False).
    Do not render, commit or push unless the user asks.

**English / 100 % digital projects** (the script is English, or the note says "no stock media"): set `"language": "en"`
(pace 2.6 words/s), `"caption_style": "karaoke"`, `"media_mode": "digital_only"` (no `media`, no photo / `scene_25d` beats),
build the beat sheet from the 2.5D SVG scene types + maps + motion cards (CLAUDE.md "v2.1"), give key moments beat
`cues`, add `brand` + a `subscribe_outro` beat (+ optional `subscribe_popup` overlay); titles / description in English.
Reference: `projects/jlpt_tips_en/`.

Rules: real crimes and tragedies are told respectfully — no graphic violence, no named private individuals, no faces
of victims; facts the script states are kept, nothing is invented (hedge numbers with "करिब" only if the user did);
never use a real newspaper, agency or company name as a fake `masthead` — use generic names ("दैनिक समाचार",
"OFFICIAL RECORD"); keep everything free and key-less (no Mapbox / Google Maps / paid APIs).
