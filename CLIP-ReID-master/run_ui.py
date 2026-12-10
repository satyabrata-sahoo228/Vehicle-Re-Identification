"""
Launcher: serves the glassmorphism website on top of your EXISTING backend.

Put this file and the `ui` folder in the same folder as reid_api.py, then run:
    python run_ui.py
and open http://127.0.0.1:8000

It imports the Flask `app` from reid_api.py (so the model is loaded once, the
existing /health, /predict and /gallery/<index> routes are untouched) and only
adds the pages "/", "/style.css" and "/app.js". It does not modify any file.
"""
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(BASE_DIR, "ui")
sys.path.insert(0, BASE_DIR)

from flask import send_from_directory  # noqa: E402

import reid_api  # noqa: E402  (your existing backend)

app = getattr(reid_api, "app", None)
if app is None:
    sys.exit("Could not find a Flask object named `app` in reid_api.py.")

# Reject oversized uploads early (10 MB) unless the backend already set a limit.
if not app.config.get("MAX_CONTENT_LENGTH"):
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def _page(name):
    def view():
        resp = send_from_directory(UI_DIR, name)
        resp.headers["Cache-Control"] = "no-store"
        return resp
    view.__name__ = "ui_" + name.replace(".", "_")
    return view


existing = {r.rule for r in app.url_map.iter_rules()}
for rule, fname in (("/", "index.html"), ("/style.css", "style.css"), ("/app.js", "app.js")):
    if rule not in existing:
        app.add_url_rule(rule, endpoint="ui_" + fname.replace(".", "_"), view_func=_page(fname))

if __name__ == "__main__":
    print("Vehicle ReID UI -> http://127.0.0.1:8000")
    app.run(host="127.0.0.1", port=8000, debug=False, threaded=True)
