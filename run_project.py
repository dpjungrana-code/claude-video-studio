#!/usr/bin/env python3
"""Universal Documentary Video Factory (v2) -- one command for any project.

  python3 run_project.py --project <slug> --stages transcribe,align,check_sync,fetch,preview,render

  --project   projects/<slug>/project.json (+ script.txt); validated first (kit/validate_project.py)
  --stages    comma list, in order: transcribe align check_sync fetch plates matte plan preview render credits
              (`all` = transcribe,fetch,preview,render)
  --work      media folder holding starting.* / voiceover.* / ending.* (Colab: MyDrive/claude_video_media/<slug>;
              default: $STUDIO_WORK or projects/<slug>).  Outputs, transcripts and caches land here.
  --build     scratch for segments (default <work>/build; Colab: /content/<slug>_build)
  --res       1080p | 4k (native 3840x2160)     --sample  PREVIEW_TEST: ~45 s check render
  --jobs N    worker processes (default all cores, capped by free RAM)   --encoder auto|nvenc|vt|x264
  --selftest DIR   render one 3D-map frame, one 2.5D frame, one studio composite, one motion card and a
                   suspense_thriller genre mix into DIR (no project needed)

v1 (projects/jlpt_exam/build_doc.py + colab/render_jlpt.ipynb) is untouched and still works.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def resolve_project(slug, work):
    cands = [slug] if slug.endswith(".json") or os.path.isdir(slug) else []
    cands += [os.path.join(ROOT, "projects", slug, "project.json")]
    if work:
        cands.append(os.path.join(work, "project.json"))
    for c in cands:
        c = os.path.join(c, "project.json") if os.path.isdir(c) else c
        if os.path.exists(c):
            return c
    sys.exit("project %r not found (looked in %s)" % (slug, ", ".join(cands)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project")
    ap.add_argument("--stages", default="plan")
    ap.add_argument("--work", default=os.environ.get("STUDIO_WORK"))
    ap.add_argument("--build", default=os.environ.get("STUDIO_BUILD"))
    ap.add_argument("--res", default=os.environ.get("DOC_RES", "1080p"), choices=["1080p", "4k"])
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--encoder", default="auto", choices=["auto", "nvenc", "vt", "x264"])
    ap.add_argument("--engine", default="auto", choices=["auto", "faster-whisper", "whisper.cpp"])
    ap.add_argument("--limit", type=float, default=None, help="test: first SEC seconds of each recorded part")
    ap.add_argument("--sample", action="store_true", help="PREVIEW_TEST ~45 s: highlights + studio start + map + 2.5D + card + end")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--no-capture", action="store_true")
    ap.add_argument("--stills", action="store_true", help="preview: also save full-size JPG stills")
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--selftest", metavar="DIR")
    a = ap.parse_args()
    if a.selftest:
        from kit import selftest
        sys.exit(selftest.run(a.selftest, a.res))
    if not a.project:
        ap.error("--project is required")
    pj = resolve_project(a.project, a.work)
    slug = os.path.basename(os.path.dirname(pj))
    work = a.work or os.path.dirname(pj)
    if not a.no_validate:
        from kit import validate_project as V
        r, _ = V.validate(pj, work)
        for ln in r.err + r.warn:
            print(ln)
        print("validate: %d error(s), %d warning(s)" % (len(r.err), len(r.warn)))
        if r.err:
            sys.exit("fix project.json first (or --no-validate)")
    from kit import engine as E
    E.set_res(a.res)
    E.load_project(pj)
    a.jobs = E.safe_jobs(a.jobs, a.res)
    P = E.Paths(work, a.build)
    stages = [s.strip() for s in a.stages.split(",") if s.strip()]
    if stages == ["all"]:
        stages = ["transcribe", "fetch", "preview", "render"]
    for s in stages:
        if s not in E.STAGES:
            sys.exit("unknown stage %r (stages: %s)" % (s, ", ".join(E.STAGES)))
    print("project %s  (%s, genre %s, aroll %s)  work %s" % (slug, pj, E.CFG["genre"], E.CFG["aroll_mode"], P.work))
    for s in stages:
        print("\n==== %s ====" % s)
        getattr(E, "stage_" + s)(a, P)


if __name__ == "__main__":
    main()
