"""Serve the repo root for the Studio player without re-exporting.
    .tools/bin/python3 tools/studio/serve.py [projects/<slug>] [--format shorts|youtube] [--port 8765]"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from tools.studio.export import serve_forever  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("project", nargs="?")
ap.add_argument("--format", default="shorts")
ap.add_argument("--port", type=int, default=8765)
a = ap.parse_args()
url = None
if a.project:
    d = os.path.relpath(os.path.join(os.path.abspath(a.project), "build", a.format, "studio"), ROOT)
    url = "http://127.0.0.1:%d/tools/studio/player.html?d=/%s/" % (a.port, d)
serve_forever(a.port, url)
