// FlowCut demo UI: talks to the local API, polls job progress, renders the cut list.
const $ = (id) => document.getElementById(id);

const STAGES = [
  "extracting audio",
  "transcribing speech",
  "listening for laughter, gasps, cheers",
  "reading faces",
  "fusing signals",
  "director is choosing moments",
  "cutting and rendering",
  "done",
];

const MOOD_COLORS = {
  funny: "#f5b942",
  hype: "#ff6b5a",
  suspense: "#7c8cff",
  tense: "#b07cff",
  chill: "#4ecdc4",
  motivational: "#56d364",
  horror: "#e05555",
};

let selectedId = null;
let pollTimer = null;
let busy = false;
let pollFails = 0;
let lastOptions = null;

const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const fmt = (sec) => {
  const s = Math.max(0, Math.round(sec || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
};

async function api(path, init) {
  const res = await fetch(path, init);
  if (!res.ok) {
    let detail = `${res.status}`;
    try {
      const body = await res.json();
      detail = body.detail || JSON.stringify(body);
    } catch (_) { /* keep status */ }
    throw new Error(detail);
  }
  return res.json();
}

// ---------------------------------------------------------------- bootstrap
async function boot() {
  try {
    const [health, opts] = await Promise.all([api("/api/health"), api("/api/options")]);
    lastOptions = opts;
    renderBadges(health);
    fillProviders(opts);
  } catch (err) {
    $("hint").textContent = `API unreachable: ${err.message}`;
  }
  bind();
  loadJobs();
}

function renderBadges(h) {
  const pill = (text, cls = "") => {
    const el = document.createElement("span");
    el.className = `pill ${cls}`.trim();
    el.innerHTML = text;
    return el;
  };
  const badges = $("badges");
  badges.innerHTML = "";
  badges.append(pill(`director <b>${esc(h.director)}</b>`, h.director === "offline" ? "bad" : "live"));
  badges.append(pill(`whisper <b>${esc(h.whisper_model)}</b>`));
  badges.append(pill(`compute <b>${esc(h.torch_device)}</b>`));
  badges.append(pill(`${h.music_tracks} music tracks`));
}

function fillProviders(opts) {
  const sel = $("provider");
  sel.innerHTML = "";
  for (const name of opts.providers) {
    const o = document.createElement("option");
    o.value = name;
    o.textContent = name === "auto" ? `auto (${opts.detected_provider})` : name;
    sel.append(o);
  }
  sel.value = "auto";
}

function bind() {
  const drop = $("dropzone");
  const file = $("file");

  drop.addEventListener("click", () => file.click());
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); }
  });
  file.addEventListener("change", () => describeFile(file.files[0]));

  ["dragenter", "dragover"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) =>
    drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("drag"); }));
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (!f) return;
    const dt = new DataTransfer();
    dt.items.add(f);
    file.files = dt.files;
    describeFile(f);
  });

  const target = $("target");
  const syncRange = () => {
    $("target-out").textContent = `${target.value}s`;
    const pct = ((target.value - target.min) / (target.max - target.min)) * 100;
    target.style.setProperty("--fill", `${pct}%`);
  };
  target.addEventListener("input", syncRange);
  syncRange();

  $("job-form").addEventListener("submit", submit);
  $("again").addEventListener("click", repeat);
  $("delete").addEventListener("click", removeJob);
  $("stop-delete").addEventListener("click", removeJob);
  $("cancel").addEventListener("click", cancelJob);
}

// ------------------------------------------------------------- job actions
async function repeat() {
  if (!selectedId || busy) return;
  setBusy(true);
  hint("Queuing the same settings…");
  try {
    // server-side: reuses the stored source path and the cached analysis
    const job = await api(`/api/jobs/${selectedId}/repeat`, { method: "POST" });
    await loadJobs();
    select(job.id);
  } catch (err) {
    hint(err.message, true);
  } finally {
    setBusy(false);
  }
}

async function cancelJob() {
  if (!selectedId) return;
  try {
    await api(`/api/jobs/${selectedId}/cancel`, { method: "POST" });
    hint("Cancelling — stopping after the current step…");
  } catch (err) {
    hint(err.message, true);
  }
}

async function removeJob() {
  if (!selectedId) return;
  try {
    await api(`/api/jobs/${selectedId}`, { method: "DELETE" });
    selectedId = null;
    clearTimeout(pollTimer);
    await loadJobs();
    if (!document.querySelector("#jobs button")) resetStage();
  } catch (err) {
    hint(err.message, true);
  }
}

function resetStage() {
  $("empty").hidden = false;
  $("run").hidden = true;
  $("result").hidden = true;
  $("stopped").hidden = true;
  $("failed").hidden = true;
  $("video").removeAttribute("src");
  $("res-cuts").innerHTML = "";
  $("res-meta").innerHTML = "";
}

function describeFile(f) {
  if (!f) return;
  $("dz-title").textContent = f.name;
  $("dz-sub").textContent = `${(f.size / 1e6).toFixed(0)} MB · ready`;
  $("source").value = "";
}

// ------------------------------------------------------------------- submit
async function submit(event) {
  if (event) event.preventDefault();
  if (busy) return;

  const file = $("file").files[0];
  const source = $("source").value.trim();
  if (!file && !source) {
    hint("Drop a video or paste a path first.", true);
    return;
  }

  const form = new FormData();
  if (file) form.append("file", file);
  else form.append("source", source);
  form.append("target", $("target").value);
  form.append("format", $("format").value);
  form.append("provider", $("provider").value);
  form.append("reroll", $("reroll").checked ? "true" : "false");

  setBusy(true);
  hint(file ? "Uploading…" : "Queued — analysing the video…");
  try {
    const job = file ? await upload(form) : await api("/api/jobs", { method: "POST", body: form });
    select(job.id);
    await loadJobs();
  } catch (err) {
    hint(err.message, true);
  } finally {
    setBusy(false);
  }
}

function upload(form) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/jobs");
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded / e.total) * 100);
        hint(`Uploading… ${pct}%`);
      }
    };
    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText));
      } else {
        let msg = `upload failed (${xhr.status})`;
        try { msg = JSON.parse(xhr.responseText).detail || msg; } catch (_) { /* noop */ }
        reject(new Error(msg));
      }
    };
    xhr.onerror = () => reject(new Error("upload failed"));
    xhr.send(form);
  });
}

function setBusy(state) {
  busy = state;
  $("submit").disabled = state;
  $("submit").textContent = state ? "Working…" : "Cut the short";
}

function hint(text, bad = false) {
  const el = $("hint");
  el.textContent = text || "";
  el.classList.toggle("bad", !!bad);
}

// ------------------------------------------------------------------- polling
function select(id) {
  selectedId = id;
  pollFails = 0;
  clearTimeout(pollTimer);
  markActiveRow();
  poll(id);
}

async function poll(id) {
  try {
    const job = await api(`/api/jobs/${id}?logs=1`);
    pollFails = 0;
    if (selectedId === id) render(job);
    const running = job.status === "queued" || job.status === "running";
    if (running) {
      pollTimer = setTimeout(() => poll(id), 1200);
    } else {
      setBusy(false);
      if (job.status === "done") hint(`Done in ${job.elapsed}s — ${job.cuts.length} cuts.`);
      if (job.status === "error") hint(job.error || "run failed", true);
      if (job.status === "cancelled") hint("Cancelled.");
      await loadJobs();
    }
  } catch (err) {
    if (selectedId !== id) return;
    // a single failed poll used to freeze the UI on a running job: retry, then give up
    pollFails += 1;
    if (pollFails <= 5) {
      hint(`Connection hiccup (${err.message}) — retrying…`, true);
      pollTimer = setTimeout(() => poll(id), 1200 * pollFails);
      return;
    }
    hint(err.message, true);
  }
}

// -------------------------------------------------------------- render jobs
function render(job) {
  $("empty").hidden = true;
  $("run").hidden = true;
  $("result").hidden = true;
  $("failed").hidden = true;
  $("stopped").hidden = true;

  if (job.status === "cancelled") {
    $("stopped").hidden = false;
    $("stop-name").textContent = job.name;
    return;
  }

  if (job.status === "error") {
    $("failed").hidden = false;
    $("error").textContent = job.error || "unknown error";
    $("fail-log").textContent = (job.logs || []).join("\n") || "(no log)";
    return;
  }

  if (job.status === "done") {
    $("result").hidden = false;
    renderResult(job);
    return;
  }

  $("run").hidden = false;
  $("run-name").textContent = job.name;
  const pill = $("run-status");
  pill.textContent = job.status;
  pill.className = `pill ${job.status === "running" ? "live" : ""}`.trim();
  $("bar").style.width = `${Math.max(2, job.pct)}%`;
  $("stage-label").textContent = job.stage === "queued" ? "waiting for a free worker…" : job.stage;

  const idx = STAGES.indexOf(job.stage);
  $("steps").innerHTML = STAGES.filter((s) => s !== "done")
    .map((s, i) => {
      const state = i < idx ? "done" : i === idx ? "active" : "";
      return `<li class="${state}">${esc(s)}</li>`;
    })
    .join("");

  $("log").textContent = (job.logs || []).slice(-160).join("\n");
  const logBox = $("log");
  logBox.scrollTop = logBox.scrollHeight;
}

function renderResult(job) {
  $("res-title").textContent = job.name;
  const src = `/api/jobs/${job.id}/video?v=${job.finished || 0}`;
  $("video").src = src;
  $("download").href = src;

  const render = (job.summary && job.summary.render) || {};
  const chips = [
    `${(job.summary && job.summary.duration) || render.duration || 0}s long`,
    `${job.cuts.length} cuts`,
    render.resolution || "",
    `director ${(job.summary && job.summary.provider) || "?"}`,
    render.music ? "music bed" : "no music",
    `rendered in ${job.elapsed}s`,
  ].filter(Boolean);
  $("res-meta").innerHTML = chips.map((c) => `<span class="pill">${esc(c)}</span>`).join("");

  $("res-cuts").innerHTML = job.cuts
    .map((c, i) => {
      const color = MOOD_COLORS[c.mood] || "#8b90a3";
      const dur = c.duration != null ? `${c.duration.toFixed(1)}s` : "";
      return `<li>
        <div class="times">#${i + 1} ${fmt(c.start)} → ${fmt(c.end)}<br><span class="muted">${dur}</span></div>
        <div>
          <div class="cut-head">
            <span class="tag" style="background:${color}22;color:${color}">${esc(c.mood)}</span>
            <span class="role">${esc(c.role)}</span>
          </div>
          <div class="why">${esc(c.why)}</div>
          <div class="line">${esc(c.text)}</div>
        </div>
      </li>`;
    })
    .join("");

  $("res-log").textContent = (job.logs || []).join("\n") || "(cached run — no log lines)";
}

// ------------------------------------------------------------------- history
async function loadJobs() {
  let jobs = [];
  try {
    jobs = await api("/api/jobs");
  } catch (_) {
    return;
  }
  $("count").textContent = jobs.length ? `(${jobs.length})` : "";
  const list = $("jobs");
  list.innerHTML = "";
  for (const job of jobs) {
    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.dataset.id = job.id;
    btn.className = job.id === selectedId ? "active" : "";
    const thumb = job.has_thumb
      ? `<img class="thumb" src="/api/jobs/${job.id}/thumb" alt="">`
      : `<div class="thumb empty">▦</div>`;
    const sub = job.status === "done"
      ? `${job.cuts.length} cuts · ${job.summary ? job.summary.duration : ""}s · ${job.elapsed}s`
      : `${job.status} · ${job.stage}`;
    btn.innerHTML = `${thumb}
      <div>
        <div class="job-title">${esc(job.name)}</div>
        <div class="job-sub">${esc(sub)}</div>
      </div>
      <span class="dot ${job.status}"></span>`;
    btn.addEventListener("click", () => select(job.id));
    li.append(btn);
    list.append(li);
  }
  markActiveRow();
  if (!jobs.length) {
    selectedId = null;
    resetStage();
  } else if (!selectedId) {
    select(jobs[0].id);  // open on the latest result
  }
}

function markActiveRow() {
  document.querySelectorAll("#jobs button").forEach((b) => {
    b.classList.toggle("active", b.dataset.id === selectedId);
  });
}

boot();
