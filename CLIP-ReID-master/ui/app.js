/* Vehicle ReID frontend. Talks to the local Flask backend (same origin on port 8000). */
(() => {
  "use strict";

  const MAX_BYTES = 10 * 1024 * 1024;
  const ALLOWED = ["image/jpeg", "image/png"];
  const FIELD_NAMES = ["image", "file"];
  const MODEL_NAME = "CLIP-ReID ViT-B/16";
  const API = location.port === "8000" ? "" : "http://127.0.0.1:8000";
  const absUrl = (u) => (u.startsWith("/") ? API + u : u);

  const $ = (id) => document.getElementById(id);
  const el = {
    drop: $("drop"), file: $("file"), dropEmpty: $("dropEmpty"), preview: $("preview"),
    previewImg: $("previewImg"), fileMeta: $("fileMeta"), browse: $("browseBtn"),
    replace: $("replaceBtn"), remove: $("removeBtn"), run: $("runBtn"), runText: $("runText"),
    error: $("error"), progress: $("progress"), results: $("results"), matches: $("matches"),
    chips: $("chips"), summary: $("summary"), queryThumb: $("queryThumb"), queryBtn: $("queryBtn"),
    theme: $("themeBtn"), gpuPill: $("gpuPill"), gpuText: $("gpuText"),
    stServer: $("stServer"), stModel: $("stModel"), stDevice: $("stDevice"), stGallery: $("stGallery"),
    statTime: $("statTime"), statStatus: $("statStatus"), statBest: $("statBest"), refresh: $("refreshHealth"),
    analysis: $("analysis"), anImg: $("anImg"), anCaption: $("anCaption"), anChips: $("anChips"),
    jsonView: $("jsonView"), jsonFile: $("jsonFile"), copyJson: $("copyJson"),
    metric: $("metricSelect"), agreeBody: $("agreeBody"),
  };

  let currentFile = null, queryURL = null, lastAnalysis = null;

  // ---- theme (dark smoked glass / light frosted glass) ----------------------
  const savedTheme = (() => { try { return localStorage.getItem("theme"); } catch { return null; } })();
  document.documentElement.dataset.theme = savedTheme || "dark";
  el.theme.addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch {}
  });

  // ---- helpers --------------------------------------------------------------
  const pick = (obj, keys) => { for (const k of keys) if (obj && obj[k] != null) return obj[k]; };
  const fmtBytes = (b) => (b > 1048576 ? (b / 1048576).toFixed(2) + " MB" : Math.round(b / 1024) + " KB");
  const fmtMs = (ms) => (ms >= 1000 ? (ms / 1000).toFixed(2) + " s" : Math.round(ms) + " ms");
  const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  const showError = (m) => { el.error.textContent = m; el.error.hidden = !m; };

  // ---- health ---------------------------------------------------------------
  async function loadHealth() {
    try {
      const r = await fetch(API + "/health", { cache: "no-store" });
      if (!r.ok) throw new Error("HTTP " + r.status);
      const h = await r.json();
      const device = String(pick(h, ["device", "cuda_device"]) ?? "");
      const gpuName = typeof h.gpu === "string" ? h.gpu : "";
      const isGpu = /cuda|gpu|rtx|nvidia/i.test(device + gpuName) || pick(h, ["cuda", "cuda_available"]) === true;
      const gallery = pick(h, ["gallery_images", "gallery_size", "gallery_count", "num_gallery"]);
      const model = pick(h, ["model", "model_name"]);

      el.stServer.textContent = h.ready === false ? "Loading…" : "Online";
      el.stModel.textContent = typeof model === "string" ? model : MODEL_NAME;
      el.stDevice.textContent = gpuName ? gpuName + (device && device !== gpuName ? " (" + device + ")" : "") : (device || (isGpu ? "CUDA GPU" : "CPU"));
      el.stGallery.textContent = gallery != null && typeof gallery !== "object" ? Number(gallery).toLocaleString() + " images" : "—";
      setStatus("ok", isGpu ? (gpuName ? gpuName.replace("NVIDIA GeForce ", "") : "GPU · CUDA") : "CPU mode");
    } catch {
      el.stServer.textContent = "Offline";
      setStatus("bad", "Server offline");
    }
  }
  function setStatus(kind, gpu) {
    el.gpuText.textContent = gpu;
    el.gpuPill.querySelector(".dot").className = "dot " + kind;
  }
  el.refresh.addEventListener("click", loadHealth);

  // ---- file selection -------------------------------------------------------
  function validate(f) {
    if (!f) return "No file selected.";
    if (!(ALLOWED.includes(f.type) || /\.(jpe?g|png)$/i.test(f.name))) return "Unsupported file type. Please upload a JPG, JPEG or PNG image.";
    if (f.size === 0) return "That file is empty.";
    if (f.size > MAX_BYTES) return `File is too large (${fmtBytes(f.size)}). Maximum is 10 MB.`;
    return "";
  }
  function setFile(f) {
    const err = validate(f);
    if (err) { showError(err); return; }
    showError("");
    currentFile = f;
    if (queryURL) URL.revokeObjectURL(queryURL);
    queryURL = URL.createObjectURL(f);
    el.previewImg.src = queryURL;
    el.fileMeta.textContent = `${f.name} · ${fmtBytes(f.size)}`;
    el.dropEmpty.hidden = true; el.preview.hidden = false; el.run.disabled = false;
  }
  function clearFile() {
    currentFile = null;
    if (queryURL) { URL.revokeObjectURL(queryURL); queryURL = null; }
    el.file.value = ""; el.previewImg.removeAttribute("src");
    el.preview.hidden = true; el.dropEmpty.hidden = false; el.run.disabled = true; showError("");
  }
  el.browse.addEventListener("click", (e) => { e.stopPropagation(); el.file.click(); });
  el.replace.addEventListener("click", (e) => { e.stopPropagation(); el.file.click(); });
  el.remove.addEventListener("click", (e) => { e.stopPropagation(); clearFile(); });
  el.drop.addEventListener("click", () => { if (!currentFile) el.file.click(); });
  el.drop.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && !currentFile) { e.preventDefault(); el.file.click(); } });
  el.file.addEventListener("change", () => { if (el.file.files[0]) setFile(el.file.files[0]); });
  ["dragenter", "dragover"].forEach((ev) => el.drop.addEventListener(ev, (e) => { e.preventDefault(); el.drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => el.drop.addEventListener(ev, (e) => { e.preventDefault(); el.drop.classList.remove("drag"); }));
  el.drop.addEventListener("drop", (e) => { const f = e.dataTransfer.files && e.dataTransfer.files[0]; if (f) setFile(f); });
  ["dragover", "drop"].forEach((ev) => window.addEventListener(ev, (e) => e.preventDefault()));

  // ---- prediction -----------------------------------------------------------
  const postImage = (field) => {
    const fd = new FormData();
    fd.append(field, currentFile, currentFile.name);
    return fetch(API + "/predict", { method: "POST", body: fd });
  };
  async function readError(resp) {
    try { const j = await resp.clone().json(); return pick(j, ["error", "message", "detail"]) || JSON.stringify(j); }
    catch { try { return (await resp.text()).slice(0, 200); } catch { return ""; } }
  }
  async function run() {
    if (!currentFile) return;
    showError(""); setLoading(true);
    const t0 = performance.now();
    try {
      let resp = null, lastMsg = "";
      for (const field of FIELD_NAMES) {
        resp = await postImage(field);
        if (resp.ok) break;
        lastMsg = await readError(resp);
        if (!(resp.status === 400 || resp.status === 422) || !/file|image|upload|missing|no /i.test(lastMsg)) break;
      }
      if (!resp.ok) throw new Error(lastMsg || `Server returned HTTP ${resp.status}.`);
      render(await resp.json(), performance.now() - t0);
    } catch (e) {
      showError(e instanceof TypeError ? "Cannot reach the server. Make sure `python reid_api.py` is running." : "Identification failed: " + e.message);
    } finally { setLoading(false); }
  }
  el.run.addEventListener("click", run);
  function setLoading(on) {
    el.run.classList.toggle("loading", on);
    el.run.disabled = on || !currentFile;
    el.runText.textContent = on ? "Identifying…" : "Run Identification";
    el.progress.hidden = !on;
  }

  // ---- response normalisation ------------------------------------------------
  function extractList(data) {
    if (Array.isArray(data)) return data;
    const key = ["results", "matches", "top10", "top_10", "topk", "top_k", "predictions", "neighbors", "ranking", "ranks"].find((k) => Array.isArray(data && data[k]));
    if (key) return data[key];
    for (const k of ["data", "result", "response"]) {
      if (data && typeof data[k] === "object") { const r = extractList(data[k]); if (r.length) return r; }
    }
    const idx = pick(data, ["indices", "indexes", "gallery_indices", "ids"]);
    if (Array.isArray(idx)) {
      const dist = pick(data, ["distances", "scores", "dists"]) || [];
      const names = pick(data, ["filenames", "files", "names", "paths"]) || [];
      return idx.map((index, i) => ({ index, distance: dist[i], filename: names[i], rank: i + 1 }));
    }
    return [];
  }
  function normalise(raw, i) {
    if (typeof raw === "number") raw = { index: raw };
    const idxRaw = pick(raw, ["index", "gallery_index", "gallery_idx", "idx", "id", "gallery_id"]);
    const path = pick(raw, ["filename", "file", "file_name", "name", "path", "image", "image_path", "img_path"]);
    const dist = pick(raw, ["distance", "dist", "score", "similarity", "euclidean", "cosine"]);
    const rank = pick(raw, ["rank", "position"]);
    const url = pick(raw, ["url", "image_url", "gallery_url", "thumbnail"]);
    const index = idxRaw !== undefined ? Number(idxRaw) : undefined;
    return {
      rank: rank !== undefined ? Number(rank) : i + 1,
      index,
      filename: path ? String(path).split(/[\\/]/).pop() : (index !== undefined ? `gallery_${index}` : "unknown"),
      distance: dist !== undefined ? Number(dist) : NaN,
      src: url ? absUrl(String(url)) : (index !== undefined && !Number.isNaN(index) ? `${API}/gallery/${index}` : ""),
    };
  }

  function render(data, wallMs) {
    const list = extractList(data).slice(0, 10).map(normalise);
    if (!list.length) { showError("The server responded, but no matches were found in the response."); return; }
    list.sort((a, b) => a.rank - b.rank);

    const serverMs = pick(data, ["processing_time_ms", "time_ms", "elapsed_ms", "latency_ms", "inference_time_ms"]);
    const serverS = pick(data, ["processing_time", "time", "elapsed", "inference_time", "latency", "time_taken"]);
    let ms = wallMs;
    if (serverMs !== undefined && !isNaN(Number(serverMs))) ms = Number(serverMs);
    else if (serverS !== undefined && !isNaN(Number(serverS))) ms = Number(serverS) * (Number(serverS) < 100 ? 1000 : 1);
    const status = pick(data, ["status", "state"]);
    const model = pick(data, ["model", "model_name"]);

    el.statTime.textContent = fmtMs(ms);
    el.statStatus.textContent = typeof status === "string" ? "Status: " + status : "Completed";
    el.queryThumb.src = queryURL;
    el.queryBtn.classList.remove("selected");
    el.analysis.hidden = true;

    el.chips.innerHTML = "";
    [["Matches", list.length], ["Model", typeof model === "string" ? model : MODEL_NAME], ["Time", fmtMs(ms)]].forEach(([k, v]) => {
      const c = document.createElement("span"); c.className = "chip"; c.append(k + ":");
      const b = document.createElement("b"); b.textContent = v; c.append(b); el.chips.append(c);
    });

    const best = list.find((m) => !Number.isNaN(m.distance));
    el.statBest.textContent = best ? best.distance.toFixed(4) : "—";
    el.summary.innerHTML = `Found <b>${list.length}</b> ranked matches.` +
      (best ? `<br>Best match: <b>#${best.rank} ${esc(best.filename)}</b> · distance <b>${best.distance.toFixed(4)}</b>` : "");

    const ds = list.map((m) => m.distance).filter((d) => !Number.isNaN(d));
    const lo = Math.min(...ds), hi = Math.max(...ds);

    el.matches.innerHTML = "";
    list.forEach((m, i) => {
      const card = document.createElement("article");
      card.className = "match"; card.style.animationDelay = i * 60 + "ms";
      const thumb = document.createElement("div"); thumb.className = "thumb";
      const img = document.createElement("img"); img.loading = "lazy"; img.alt = m.filename; img.src = m.src;
      img.onerror = () => { img.removeAttribute("src"); thumb.style.display = "grid"; thumb.style.placeItems = "center"; thumb.append(Object.assign(document.createElement("small"), { textContent: "Image unavailable" })); };
      const rk = document.createElement("div"); rk.className = "rank"; rk.textContent = "#" + m.rank;
      thumb.append(img, rk);
      const info = document.createElement("div"); info.className = "info";
      const fn = document.createElement("div"); fn.className = "fname"; fn.textContent = m.filename; fn.title = m.filename;
      const meta = document.createElement("div"); meta.className = "meta";
      const d = document.createElement("span"); d.textContent = Number.isNaN(m.distance) ? "dist —" : "dist " + m.distance.toFixed(4);
      const ix = document.createElement("span"); ix.textContent = m.index !== undefined ? "idx " + m.index : "";
      meta.append(d, ix);
      const bar = document.createElement("div"); bar.className = "bar";
      const fill = document.createElement("i");
      fill.style.width = (Number.isNaN(m.distance) ? 0 : (hi === lo ? 100 : 25 + 75 * (1 - (m.distance - lo) / (hi - lo)))) + "%";
      bar.append(fill); info.append(fn, meta, bar);
      card.append(thumb, info);
      card.addEventListener("click", () => selectImage(m.filename, m.src, `Rank #${m.rank}`, card));
      el.matches.append(card);
    });

    el.results.hidden = false;
    el.results.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  // ---- LLM analysis (Llama left, Qwen right + agreement score) ----------------
  el.queryBtn.addEventListener("click", () => {
    if (currentFile) selectImage(currentFile.name, queryURL, "Query image", el.queryBtn);
  });

  async function selectImage(name, src, tag, node) {
    document.querySelectorAll(".match.selected, .query-thumb.selected").forEach((n) => n.classList.remove("selected"));
    node.classList.add("selected");
    el.anImg.src = src; el.anCaption.textContent = name;
    el.anChips.innerHTML = ""; chip(tag);
    el.jsonFile.textContent = "Loading…";
    el.jsonView.className = "json-view";
    el.jsonView.innerHTML = '<span class="empty-note">Loading analysis…</span>';
    el.agreeBody.className = "agree-body empty"; el.agreeBody.textContent = "";
    el.analysis.hidden = false;
    el.analysis.scrollIntoView({ behavior: "smooth", block: "nearest" });

    try {
      const r = await fetch(`${API}/analysis?name=${encodeURIComponent(name)}`, { cache: "no-store" });
      if (r.status === 404) throw new Error("NOROUTE");
      if (!r.ok) throw new Error("HTTP " + r.status);
      lastAnalysis = await r.json();
      showAnalysis(lastAnalysis);
    } catch (e) {
      lastAnalysis = null;
      el.jsonFile.textContent = "no analysis";
      el.jsonView.className = "json-view";
      el.jsonView.innerHTML = '<span class="empty-note">' + (e.message === "NOROUTE"
        ? "The analysis route is not installed in the backend yet. Add the two lines for <b>analysis_api.py</b> to reid_api.py and restart."
        : "Could not load the analysis: " + esc(e.message)) + "</span>";
      el.agreeBody.textContent = "No agreement score available.";
    }
  }
  function chip(text) {
    const c = document.createElement("span"); c.className = "chip"; c.textContent = text; el.anChips.append(c);
  }

  function highlight(obj) {
    let s = JSON.stringify(obj, null, 2);
    let note = "";
    if (s.length > 60000) { s = s.slice(0, 60000); note = "\n… (truncated for display)"; }
    return esc(s).replace(
      /("(?:\\.|[^"\\])*")(\s*:)?|\b(true|false|null)\b|-?\d+\.?\d*(?:[eE][+-]?\d+)?/g,
      (m, str, colon, bool) => str ? (colon ? `<span class="k">${str}</span>${colon}` : `<span class="s">${str}</span>`)
        : bool ? `<span class="b">${m}</span>` : `<span class="n">${m}</span>`
    ) + note;
  }

  // which LLM produced this record?
  function modelOf(m) {
    const d = (m && m.data) || {};
    const text = String((d && d.model) || "") + " " + String((m && m.file) || "");
    const t = text.toLowerCase();
    if (t.includes("llama")) return "llama";
    if (t.includes("qwen")) return "qwen";
    return "";
  }

  function showAnalysis(a) {
    if (!a.found) {
      el.jsonFile.textContent = "no match";
      el.jsonView.className = "json-view";
      el.jsonView.innerHTML = `<span class="empty-note">No analysis JSON was found for <b>${esc(a.name)}</b>.<br>
        Check <a href="${API}/analysis/files" target="_blank" style="color:var(--blue)">/analysis/files</a> to see which files were found.</span>`;
      el.agreeBody.className = "agree-body empty";
      el.agreeBody.textContent = "No agreement score available for this image.";
      return;
    }

    // Llama on the left, Qwen on the right. Only the JSON record itself is shown.
    const llama = a.matches.find((m) => modelOf(m) === "llama");
    const qwen = a.matches.find((m) => modelOf(m) === "qwen");
    const others = a.matches.filter((m) => !modelOf(m));
    const left = llama || others[0];
    const right = qwen || (llama ? others[0] : others[1]);

    const pane = (title, m, emptyText) =>
      `<div class="pane-box"><div class="pane-title">${esc(title)}</div>` +
      (m ? `<pre class="pane-json">${highlight(m.data)}</pre>` : `<div class="empty-note pane-empty">${esc(emptyText)}</div>`) +
      `</div>`;

    el.jsonFile.textContent = "Llama (left) · Qwen (right)";
    el.jsonView.className = "json-view split";
    el.jsonView.innerHTML =
      pane("Llama 3.2 Vision", left, "No Llama JSON found for this image.") +
      pane("Qwen 2.5 VL", right, "No Qwen JSON found for this image.");

    const payload = { llama: left ? left.data : null, qwen: right ? right.data : null };
    el.copyJson.onclick = async () => {
      try { await navigator.clipboard.writeText(JSON.stringify(payload, null, 2)); el.copyJson.textContent = "Copied"; }
      catch { el.copyJson.textContent = "Copy failed"; }
      setTimeout(() => (el.copyJson.textContent = "Copy JSON"), 1400);
    };
    renderAgreement();
  }

  function interpret(metric, v) {
    if (metric === "kappa") {
      if (v < 0) return "Worse than chance";
      if (v < 0.2) return "Slight agreement";
      if (v < 0.4) return "Fair agreement";
      if (v < 0.6) return "Moderate agreement";
      if (v < 0.8) return "Substantial agreement";
      return "Almost perfect agreement";
    }
    const p = v <= 1 ? v : v / 100;
    return p < 0.3 ? "Low text overlap" : p < 0.6 ? "Moderate text overlap" : "High text overlap";
  }

  function renderAgreement() {
    const a = lastAnalysis;
    if (!a) return;
    const metric = el.metric.value;
    const label = metric === "kappa" ? "Cohen's kappa" : "BLEU score";
    const rows = (a.scores && a.scores[metric]) || [];
    if (!rows.length) {
      el.agreeBody.className = "agree-body empty";
      el.agreeBody.textContent = `No ${label} value was found for this image.` + (a.warnings && a.warnings.length ? " " + a.warnings.join(" ") : "");
      return;
    }
    const mean = rows.reduce((s, r) => s + r.value, 0) / rows.length;
    const pct = (v) => Math.max(0, Math.min(100, metric === "kappa" || v <= 1 ? v * 100 : v));
    el.agreeBody.className = "agree-body";
    el.agreeBody.innerHTML = "";
    const big = document.createElement("div"); big.className = "big-score";
    big.innerHTML = `<b>${mean.toFixed(3)}</b><span>${rows.length > 1 ? "average " : ""}${esc(label)}</span>`;
    const list = document.createElement("div"); list.className = "rows";
    rows.slice(0, 40).forEach((r) => {
      const row = document.createElement("div"); row.className = "row";
      row.innerHTML = `<span class="lbl" title="${esc(r.label)}">${esc(r.label)}</span><div class="track"><i style="width:${pct(r.value)}%"></i></div><span class="val">${r.value.toFixed(3)}</span>`;
      list.append(row);
    });
    const note = document.createElement("div"); note.className = "interp";
    note.textContent = interpret(metric, mean) + (a.scope === "file" ? " · score is for the whole dataset file, not this single image" : "") + (a.notes && a.notes[metric] ? " · " + a.notes[metric] : "");
    el.agreeBody.append(big, list, note);
  }
  el.metric.addEventListener("change", renderAgreement);

  // ---- init -----------------------------------------------------------------
  loadHealth();
  setInterval(loadHealth, 30000);
})();