"""
analysis_api.py (v3) - LLM analysis endpoints for the Vehicle ReID web UI.

Routes
  GET /analysis?name=<image filename>  -> Llama / Qwen JSON + PER-IMAGE agreement scores
  GET /analysis/files                  -> JSON and Excel/CSV files that were loaded (debugging)
  GET /analysis/tables                 -> sheet names + header row of every Excel/CSV file (debugging)
  GET /analysis/rescan                 -> reload the folder after you change files

Agreement scores for the selected image
  BLEU          computed here from the image's Llama JSON and Qwen JSON
                (Llama text = reference, Qwen text = hypothesis; BLEU-1 .. BLEU-4, smoothed)
  Cohen's kappa read from your Excel sheet: the row of the selected image (or its column if the
                sheet is turned sideways); every kappa / category column becomes one row on the page.
"""
import csv
import json
import os
import re
from collections import Counter
from math import exp, log

from flask import jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

ANALYSIS_DIRS = [
    r"C:\Users\sahoo\Documents\CLIP-ReID-master\CLIP-ReID-master\Vehicle_Analysis",
    os.path.join(BASE_DIR, "Vehicle_Analysis"),
    os.path.join(os.path.dirname(BASE_DIR), "Vehicle_Analysis"),
]
SKIP_DIRS = {".venv", "venv", "env", "node_modules", ".git", "__pycache__", "site-packages"}
MAX_FILE_BYTES = 300 * 1024 * 1024
MAX_MATCHES = 6
MAX_TABLE_ROWS = 200000

_index = {}        # path -> parsed json
_tables = []       # {"file", "sheet", "rows"}
_warnings = []
_scanned = False


# ---------------------------------------------------------------- loading
def _load_json(p):
    with open(p, "r", encoding="utf-8-sig", errors="ignore") as fh:
        text = fh.read()
    try:
        return json.loads(text)
    except Exception:
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
        return rows


def _load_csv(p):
    with open(p, "r", encoding="utf-8-sig", errors="ignore", newline="") as fh:
        return [row for row in csv.reader(fh)][:MAX_TABLE_ROWS]


def _load_excel(p):
    try:
        import openpyxl
    except ImportError:
        _warnings.append("openpyxl is not installed, so the Excel sheet could not be read. "
                         "Run: pip install openpyxl")
        return {}
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
    sheets = {}
    for ws in wb.worksheets:
        rows = []
        for r in ws.iter_rows(values_only=True):
            rows.append(list(r))
            if len(rows) >= MAX_TABLE_ROWS:
                break
        sheets[ws.title] = rows
    wb.close()
    return sheets


def _scan():
    global _scanned
    _index.clear()
    _tables.clear()
    _warnings.clear()
    folders = [d for d in dict.fromkeys(ANALYSIS_DIRS) if os.path.isdir(d)]
    if not folders:
        folders = [BASE_DIR]
    for folder in folders:
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            for f in files:
                low = f.lower()
                p = os.path.join(root, f)
                if f.startswith("~$"):
                    continue
                try:
                    if os.path.getsize(p) > MAX_FILE_BYTES:
                        continue
                    if low.endswith((".json", ".jsonl")):
                        _index[p] = _load_json(p)
                    elif low.endswith((".xlsx", ".xlsm")):
                        for sheet, rows in _load_excel(p).items():
                            _tables.append({"file": f, "sheet": sheet, "rows": rows})
                    elif low.endswith(".csv"):
                        _tables.append({"file": f, "sheet": "", "rows": _load_csv(p)})
                except Exception as e:
                    _warnings.append("Could not read %s: %s" % (f, e))
    _scanned = True


# ---------------------------------------------------------------- matching
def _norm(s):
    return os.path.splitext(os.path.basename(str(s).replace("\\", "/")))[0].lower()


def _contains(text, stem):
    return stem in str(text).replace("\\", "/").lower()


def _find(obj, stem, path, out):
    if len(out) >= MAX_MATCHES:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _contains(k, stem) and isinstance(v, (dict, list)):
                out.append((path + [str(k)], v))
                if len(out) >= MAX_MATCHES:
                    return
        if any(isinstance(v, str) and _contains(v, stem) for v in obj.values()):
            out.append((path, obj))
            return
        for k, v in obj.items():
            if _contains(k, stem) and isinstance(v, (dict, list)):
                continue
            _find(v, stem, path + [str(k)], out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _find(v, stem, path + [str(i)], out)
            if len(out) >= MAX_MATCHES:
                return


def _num(v):
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        f = float(v)
    elif isinstance(v, str):
        try:
            f = float(v.strip().rstrip("%"))
        except ValueError:
            return None
    else:
        return None
    return None if f != f else f      # drop NaN


# ---------------------------------------------------------------- BLEU (per image)
def _model_of(m):
    d = m["data"] if isinstance(m.get("data"), dict) else {}
    t = (str(d.get("model", "")) + " " + str(m.get("file", ""))).lower()
    if "llama" in t:
        return "llama"
    if "qwen" in t:
        return "qwen"
    return ""


def _flatten(obj, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in ("image", "model", "file", "path"):
                continue
            _flatten(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _flatten(v, out)
    elif obj is not None and not isinstance(obj, bool):
        out.append(str(obj))


def _tokens(rec):
    body = rec.get("analysis", rec) if isinstance(rec, dict) else rec
    parts = []
    _flatten(body, parts)
    return re.findall(r"\w+", " ".join(parts).lower())


def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def _bleu(ref, hyp, max_n):
    """Cumulative BLEU-max_n with brevity penalty and simple smoothing (0.1 for zero matches)."""
    if not hyp or not ref:
        return 0.0
    logs = []
    for n in range(1, max_n + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        total = sum(h.values())
        match = sum(min(c, r[g]) for g, c in h.items())
        if total == 0:
            p = 0.1
        elif match == 0:
            p = 0.1 / total
        else:
            p = match / total
        logs.append(log(p))
    bp = 1.0 if len(hyp) > len(ref) else exp(1 - len(ref) / len(hyp))
    return bp * exp(sum(logs) / max_n)


def _bleu_rows(matches):
    llama = next((m for m in matches if _model_of(m) == "llama"), None)
    qwen = next((m for m in matches if _model_of(m) == "qwen"), None)
    if not (llama and qwen):
        return []
    ref, hyp = _tokens(llama["data"]), _tokens(qwen["data"])
    return [{"label": "BLEU-%d (Llama vs Qwen)" % n, "value": _bleu(ref, hyp, n)} for n in (1, 2, 3, 4)]


# ---------------------------------------------------------------- kappa (from Excel / CSV)
_ID_HEADERS = {"index", "idx", "id", "rank", "no", "sr", "sno", "sl", "slno", "serial", "srno", "camera", "cam"}


def _idlike(h):
    return re.sub(r"[^a-z]", "", str(h).lower()) in _ID_HEADERS


def _cell_match(c, stem):
    if not isinstance(c, str):
        return False
    return _norm(c) == stem or _contains(c, stem)


def _extract_kappa(t, stem, strict):
    rows = t["rows"]
    hi = next((i for i, r in enumerate(rows) if sum(1 for c in r if c not in (None, "")) >= 2), None)
    if hi is None:
        return []
    header = [str(c).strip() if c is not None else "" for c in rows[hi]]
    named = any(w in (t["file"] + " " + t["sheet"]).lower() for w in ("kappa", "cohen"))
    out = []

    def accept(h):
        hl = h.lower()
        if "kappa" in hl or "cohen" in hl:
            return True
        if _idlike(h) or "bleu" in hl:
            return False
        return named if strict else True

    # one row per image, one column per category
    for r in rows[hi + 1:]:
        if any(_cell_match(c, stem) for c in r):
            for j, c in enumerate(r):
                h = header[j] if j < len(header) else ""
                n = _num(c)
                if n is not None and accept(h):
                    out.append({"label": h or "column %d" % (j + 1), "value": n})
    if out:
        return out

    # sheet turned sideways: one column per image, one row per category
    for j, c in enumerate(rows[hi]):
        if _cell_match(c, stem):
            for r in rows[hi + 1:]:
                n = _num(r[j]) if j < len(r) else None
                lab = str(r[0]).strip() if r and r[0] is not None else ""
                if n is not None and accept(lab):
                    out.append({"label": lab or "row", "value": n})
    return out


def _kappa_rows(stem):
    for strict in (True, False):
        got = []
        for t in _tables:
            part = _extract_kappa(t, stem, strict)
            for p in part:
                p["src"] = (t["file"] + (" / " + t["sheet"] if t["sheet"] else ""))
            got.extend(part)
        if got:
            if len({g["src"] for g in got}) > 1:
                for g in got:
                    g["label"] = g["src"] + " / " + g["label"]
            for g in got:
                g.pop("src", None)
            return got[:30]
    return []


def _norm_feat(s):
    return re.sub(r"\s+", " ", str(s).strip().lower())


def _kappa_by_feature(matches):
    """Sheet with one row per feature (feature | cohens_kappa | qwen_present | llama_present):
    take the features Llama / Qwen reported for the selected image and look up their kappa."""
    lookup = {}
    for t in _tables:
        rows = t["rows"]
        hi = next((i for i, r in enumerate(rows) if sum(1 for c in r if c not in (None, "")) >= 2), None)
        if hi is None:
            continue
        header = [str(c).strip().lower() if c is not None else "" for c in rows[hi]]
        fc = next((j for j, h in enumerate(header) if any(w in h for w in ("feature", "category", "attribute"))), None)
        kc = next((j for j, h in enumerate(header) if "kappa" in h or "cohen" in h), None)
        if fc is None or kc is None:
            continue
        for r in rows[hi + 1:]:
            if fc >= len(r) or r[fc] in (None, ""):
                continue
            k = _num(r[kc]) if kc < len(r) else None
            if k is not None:
                lookup.setdefault(_norm_feat(r[fc]), k)
    if not lookup:
        return [], ""
    feats, seen = [], set()
    for m in matches:
        if _model_of(m) not in ("llama", "qwen") or not isinstance(m.get("data"), dict):
            continue
        leaves = []
        _flatten(m["data"].get("analysis", m["data"]), leaves)
        for f in leaves:
            key = _norm_feat(f)
            if key and key not in seen:
                seen.add(key)
                feats.append((f.strip(), key))
    rows = [{"label": f, "value": lookup[k]} for f, k in feats if k in lookup]
    note = "kappa per feature from the Excel sheet (%d of %d features of this image found)" % (len(rows), len(feats))
    return rows, note


# ---------------------------------------------------------------- routes
def register_analysis(app):
    @app.route("/analysis")
    def analysis_lookup():
        if not _scanned or not (_index or _tables):
            _scan()
        name = (request.args.get("name") or "").strip()
        if not name:
            return jsonify(error="Missing ?name=<image filename>"), 400
        stem = _norm(name)
        matches = []

        for p, data in _index.items():
            rel = os.path.basename(p)
            if _contains(rel, stem):
                matches.append({"file": rel, "path": "", "data": data})
                continue
            found = []
            _find(data, stem, [], found)
            for path, rec in found:
                matches.append({"file": rel, "path": " / ".join(path), "data": rec})
            if len(matches) >= MAX_MATCHES:
                break

        exact = bool(matches)

        # image not in any JSON -> still show the files so the page is not empty
        if not matches:
            for p, data in _index.items():
                matches.append({"file": os.path.basename(p),
                                "path": "(image not listed in this file - showing whole file)",
                                "data": data})
                if len(matches) >= MAX_MATCHES:
                    break

        kappa = _kappa_rows(stem)
        notes = {}
        if not kappa and exact:
            kappa, note = _kappa_by_feature(matches)
            if note:
                notes["kappa"] = note
        scores = {"bleu": _bleu_rows(matches) if exact else [], "kappa": kappa}
        return jsonify(found=bool(matches), name=name, scope="image",
                       matches=matches[:MAX_MATCHES], scores=scores, notes=notes,
                       warnings=list(_warnings))

    @app.route("/analysis/files")
    def analysis_files():
        if not _scanned or not (_index or _tables):
            _scan()
        return jsonify(folders=[d for d in ANALYSIS_DIRS if os.path.isdir(d)],
                       json_files=list(_index),
                       tables=sorted({t["file"] + (" / " + t["sheet"] if t["sheet"] else "") for t in _tables}),
                       warnings=list(_warnings))

    @app.route("/analysis/tables")
    def analysis_tables():
        if not _scanned or not (_index or _tables):
            _scan()
        info = []
        for t in _tables:
            rows = t["rows"]
            info.append({"file": t["file"], "sheet": t["sheet"], "rows": len(rows),
                         "first_rows": [[("" if c is None else str(c)) for c in r][:12] for r in rows[:3]]})
        return jsonify(tables=info, warnings=list(_warnings))

    @app.route("/analysis/rescan")
    def analysis_rescan():
        _scan()
        return jsonify(json_files=len(_index), tables=len(_tables), warnings=list(_warnings))