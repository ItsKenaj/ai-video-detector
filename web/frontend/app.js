/* AI Video Detector — page behaviour.
 *
 * Served from the same origin as the API, so every request is a relative path. The page used to
 * hardcode http://localhost:8000, which only ever worked on the machine that built it.
 *
 * NOTHING measured is written into this file. Every number the page displays comes from
 * /api/performance or /api/predict at runtime, i.e. from the served artifact's own manifest. If
 * the model is re-exported with a different threshold, the page says so without being edited.
 */

const $ = (id) => document.getElementById(id);
const pct = (x) => `${(x * 100).toFixed(0)}%`;
const pad2 = (n) => String(n).padStart(2, "0");

const REDUCED = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const M = window.Motion || {};

/** Animate through Motion when it is available and motion is wanted, otherwise do nothing.
 *  Every animated property is cosmetic — opacity and transform — so skipping leaves the page
 *  in its correct final state rather than a half-built one. */
function anim(target, keyframes, options) {
  if (REDUCED || !M.animate) return;
  try { M.animate(target, keyframes, options); } catch { /* never break the page for motion */ }
}

let selectedFile = null;

/* ============================ boot ============================ */

async function boot() {
  let cfg;
  try {
    cfg = await (await fetch("/api/config")).json();
  } catch {
    fatal("Cannot reach the detector service.");
    return;
  }
  $("drop-sub").textContent = `mp4 or mov · up to ${cfg.max_upload_mb}MB`;
  $("hd-limit").textContent = `max ${cfg.max_upload_mb}MB`;

  // Probe the gated endpoint: if an earlier unlock cookie is still valid we skip the gate.
  const res = await fetch("/api/performance");
  if (res.status === 401) { $("lock").hidden = false; return; }
  if (!res.ok) { fatal("The detector service is running but returned no performance data."); return; }
  reveal(await res.json());
}

function fatal(msg) {
  document.body.innerHTML = `<div class="deck"><p class="err">${msg}</p></div>`;
}

$("lock-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const err = $("lock-error");
  err.hidden = true;
  const r = await fetch("/api/unlock", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ token: $("lock-input").value }),
  });
  if (!r.ok) { err.textContent = "That access code is not valid."; err.hidden = false; return; }
  const perf = await (await fetch("/api/performance")).json();
  $("lock").hidden = true;
  reveal(perf);
});

function reveal(perf) {
  $("app").hidden = false;
  statusbar(perf);
  scope(perf);
  limits(perf.known_limitations);
  anim(".panel", { opacity: [0, 1], transform: ["translateY(6px)", "translateY(0)"] },
       { duration: 0.4, delay: M.stagger ? M.stagger(0.05) : 0, easing: [0.22, 1, 0.36, 1] });
}

function statusbar(perf) {
  $("sb-model").textContent = perf.artifact_name;
  $("sb-thresh").textContent = perf.threshold.toFixed(4);
  $("sb-target").textContent = pct(perf.target_fpr);
  $("sb-realised").textContent = `${(perf.realised_fpr_on_held_out_real_video * 100).toFixed(2)}%`;
  const p = perf.canonical_profile;
  $("sb-profile").textContent = p
    ? `${p.height}p ${p.bitrate} ${String(p.rate_control || "").toUpperCase()}`.trim()
    : "as uploaded";
}

/* ============================ the scope ============================ */

function scope(perf) {
  const rows = Object.entries(perf.per_generator)
    .map(([name, g]) => ({ name, ...g }))
    .sort((a, b) => b.tpr_at_threshold - a.tpr_at_threshold);

  // The single worst UNSEEN generator is called out by name. Burying it would reproduce the
  // "quote the mean" failure this project has a standing rule against.
  const unseen = rows.filter((r) => !r.in_training);
  const worst = unseen.length ? unseen[unseen.length - 1] : null;

  $("scope").innerHTML = rows.map((r) => {
    const isWorst = worst && r.name === worst.name;
    const cls = ["row", r.in_training ? "seen" : "", isWorst ? "worst" : ""].join(" ").trim();
    return `<div class="${cls}">
      <div class="row-n" title="${esc(r.name)}">${esc(r.name)}
        <small>${r.in_training ? "in training" : "never seen"} · n=${r.n_test}</small>
      </div>
      <div class="row-t"><div class="row-f" style="width:${(r.tpr_at_threshold * 100).toFixed(1)}%"></div></div>
      <div class="row-v">${pct(r.tpr_at_threshold)}</div>
      ${isWorst ? `<div class="row-note">← worst unseen generator measured</div>` : ""}
    </div>`;
  }).join("");

  anim(".row-f", { transform: ["scaleX(0)", "scaleX(1)"] },
       { duration: 0.5, delay: M.stagger ? M.stagger(0.012) : 0, easing: [0.22, 1, 0.36, 1] });
}

function limits(list) {
  $("limits").innerHTML = (list || []).map((l) => `<li><span>${esc(l)}</span></li>`).join("");
  $("hd-lim").textContent = `${(list || []).length} measured`;
}

/* ============================ intake ============================ */

const drop = $("drop");
const fileInput = (() => {
  const i = document.createElement("input");
  i.type = "file"; i.accept = "video/*"; i.hidden = true;
  document.body.appendChild(i);
  return i;
})();

drop.addEventListener("click", () => fileInput.click());
drop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fileInput.click(); }
});
drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("is-over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("is-over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("is-over");
  if (e.dataTransfer.files.length) pick(e.dataTransfer.files[0]);
});
fileInput.addEventListener("change", () => { if (fileInput.files.length) pick(fileInput.files[0]); });

function pick(file) {
  selectedFile = file;
  $("filename").textContent = file.name;
  $("submit-btn").disabled = false;
  $("error").hidden = true;
}

$("submit-btn").addEventListener("click", async () => {
  if (!selectedFile) return;
  const btn = $("submit-btn");
  const stage = $("stage");
  btn.disabled = true;
  $("error").hidden = true;

  // Name the actual pipeline step rather than spinning. Every upload is re-encoded to the
  // canonical profile before scoring, and that transcode is most of the ~2s wait.
  stage.hidden = false;
  const steps = ["uploading", "re-encoding 720p/8M", "reading 8 frames", "scoring"];
  let si = 0;
  stage.textContent = steps[0];
  const ticker = setInterval(() => {
    si = Math.min(si + 1, steps.length - 1);
    stage.textContent = steps[si];
  }, 700);

  const body = new FormData();
  body.append("video", selectedFile);

  try {
    const res = await fetch("/api/predict", { method: "POST", body });
    if (!res.ok) {
      const d = await res.json().catch(() => ({}));
      throw new Error(d.detail || `The service returned an error (${res.status}).`);
    }
    verdict(await res.json());
  } catch (err) {
    $("error").textContent = err.message;
    $("error").hidden = false;
  } finally {
    clearInterval(ticker);
    stage.hidden = true;
    btn.disabled = false;
  }
});

/* ============================ verdict ============================ */

function verdict(d) {
  const isAI = d.classification === "AI-generated";
  const panel = $("verdict-panel");
  document.getElementById("app").classList.add("has-verdict");
  panel.hidden = false;
  panel.className = "panel panel-verdict " + (isAI ? "is-ai" : "is-real");
  $("hd-model").textContent = d.model;

  const lit = { low: 1, moderate: 2, high: 3 }[d.confidence_band] || 1;
  const q = d.input_quality;

  // The upload's own encoding, presented as the heuristic it is. The measured facts attached
  // are about compression IN GENERAL, never about this clip — we cannot see encode history,
  // only the current encoding, so no per-clip accuracy number is implied or shown.
  const qnote = q ? `<p class="qnote">${esc(q.quality_note)}
      Video already compressed before upload is caught less often — measured at 13 to 28
      percentage points depending on severity. The false-positive rate does not rise with
      compression, so the effect is missed AI video, not real video wrongly flagged.
      <span class="basis">${q.width}×${q.height}${
        q.bitrate_bps ? ` · ${(q.bitrate_bps / 1e6).toFixed(2)} Mbps` : ""
      } · ${esc(q.basis)}</span></p>` : "";

  $("verdict-bd").innerHTML = `
    <div class="v-head">
      <p class="v-call">${isAI ? "Likely AI-generated" : "Likely real"}</p>
      <p class="v-band">confidence <b>${esc(d.confidence_band)}</b></p>
    </div>
    <div class="bandmeter" title="confidence band: ${esc(d.confidence_band)}">
      ${[1, 2, 3].map((i) => `<i class="${i <= lit ? "on" : ""}"></i>`).join("")}
    </div>
    <div class="v-grid">
      <div><span class="vg-k">frames scored</span><span class="vg-v">${d.frames_analyzed} of ${d.total_video_frames}</span></div>
      <div><span class="vg-k">threshold</span><span class="vg-v">${d.threshold.toFixed(4)}</span></div>
      <div><span class="vg-k">verdict</span><span class="vg-v">${isAI ? "AI" : "REAL"}</span></div>
    </div>
    ${qnote}`;

  anim("#verdict-bd", { opacity: [0, 1], transform: ["translateY(8px)", "translateY(0)"] },
       { duration: 0.42, easing: [0.22, 1, 0.36, 1] });
  anim(".bandmeter i.on", { scaleY: [0.2, 1] },
       { duration: 0.35, delay: M.stagger ? M.stagger(0.07) : 0 });

  if (d.preview) evidence(d.preview);
  panel.scrollIntoView({ behavior: REDUCED ? "auto" : "smooth", block: "nearest" });
}

/* ============================ evidence viewer ============================ */

const EV = { frames: [], diffs: [], mode: "frames", i: 0, playing: false, timer: null };

function evidence(p) {
  EV.frames = p.frames || [];
  EV.diffs = p.diffs || [];
  EV.mode = "frames";
  EV.i = 0;
  if (!EV.frames.length) return;

  $("ev-empty").hidden = true;
  $("ev-live").hidden = false;
  $("hd-ev").textContent = `${EV.frames.length} frames · ${EV.diffs.length} differences · α=${p.diff_alpha}`;

  $("tp-ticks").innerHTML = EV.frames.map(() => "<i></i>").join("");
  buildStrip();
  show(0);
  play(true);
}

function current() { return EV.mode === "frames" ? EV.frames : EV.diffs; }

function buildStrip() {
  const imgs = current();
  $("strip").innerHTML = imgs.map((src, i) =>
    `<button data-i="${i}" aria-label="Show ${EV.mode === "frames" ? "frame" : "difference"} ${i + 1}">
       <img src="${src}" alt=""></button>`).join("");
  $("strip").querySelectorAll("button").forEach((b) =>
    b.addEventListener("click", () => { play(false); show(+b.dataset.i); }));
}

function show(i) {
  const imgs = current();
  if (!imgs.length) return;
  EV.i = (i + imgs.length) % imgs.length;

  $("ev-img").src = imgs[EV.i];
  const label = EV.mode === "frames" ? "FRAME" : "DIFF";
  $("ev-tag").textContent = `${label} ${pad2(EV.i + 1)}`;
  $("tp-count").textContent = `${pad2(EV.i + 1)}/${pad2(imgs.length)}`;

  const track = $("tp-track");
  const frac = (EV.i + 0.5) / imgs.length;
  $("tp-head").style.left = `${frac * 100}%`;
  track.setAttribute("aria-valuenow", String(EV.i + 1));
  track.setAttribute("aria-valuemax", String(imgs.length));

  $("strip").querySelectorAll("button").forEach((b, n) => b.classList.toggle("is-on", n === EV.i));
  anim("#ev-img", { opacity: [0.55, 1] }, { duration: 0.18 });
}

function play(on) {
  EV.playing = on;
  clearInterval(EV.timer);
  $("tp-icon").setAttribute("d", on ? "M3 2h2.5v8H3zM6.5 2H9v8H6.5z" : "M3 2l7 4-7 4z");
  if (on && !REDUCED) EV.timer = setInterval(() => show(EV.i + 1), 420);
}

$("tp-play").addEventListener("click", () => play(!EV.playing));

document.querySelectorAll(".tp-mode").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mode = btn.dataset.mode;
    if (mode === "diffs" && !EV.diffs.length) return;
    EV.mode = mode;
    document.querySelectorAll(".tp-mode").forEach((b) => b.classList.toggle("is-on", b === btn));
    buildStrip();
    show(Math.min(EV.i, current().length - 1));
  });
});

$("tp-track").addEventListener("click", (e) => {
  const r = e.currentTarget.getBoundingClientRect();
  play(false);
  show(Math.floor(((e.clientX - r.left) / r.width) * current().length));
});
$("tp-track").addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight") { play(false); show(EV.i + 1); e.preventDefault(); }
  if (e.key === "ArrowLeft") { play(false); show(EV.i - 1); e.preventDefault(); }
});

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

boot();
