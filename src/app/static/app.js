/* Brain MRI Intelligence - front end (plain JavaScript, no build step). */
(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const STEPS = ["upload", "details", "work", "result"];
  const MAX_BYTES = 15 * 1024 * 1024;
  const state = { file: null, previewUrl: null, jobId: null, timer: null, rendered: false, textShown: false, job: null };

  /* ---------- small helpers ---------- */
  const store = {
    get(k) { try { return localStorage.getItem(k); } catch { return null; } },
    set(k, v) { try { localStorage.setItem(k, v); } catch { /* storage unavailable: ignore */ } },
  };
  const live = (text) => { $("live").textContent = text; };
  const tone = (level) => (level === "very high" || level === "high" || level === "good" ? "ok" : level === "moderate" ? "mid" : "bad");
  const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : s);

  function show(step) {
    STEPS.forEach((s) => { $("s-" + s).hidden = s !== step; });
    const at = STEPS.indexOf(step);
    document.querySelectorAll(".steps li").forEach((li) => {
      const i = STEPS.indexOf(li.dataset.step);
      li.classList.toggle("on", i === at);
      li.classList.toggle("past", i < at);
      if (i === at) li.setAttribute("aria-current", "step"); else li.removeAttribute("aria-current");
    });
    const heading = step === "result" ? $("h-result") : $("h-" + step);
    window.scrollTo({ top: 0 });
    if (heading) heading.focus({ preventScroll: true });
    live({ upload: "Step 1 of 4: upload a scan", details: "Step 2 of 4: patient details", work: "Step 3 of 4: analysing the scan", result: "Step 4 of 4: report" }[step]);
  }

  /* ---------- theme ---------- */
  (function theme() {
    const saved = store.get("bmi-theme");
    if (saved === "light" || saved === "dark") document.documentElement.dataset.theme = saved;
    $("theme").addEventListener("click", () => {
      const dark = document.documentElement.dataset.theme === "dark" || (!document.documentElement.dataset.theme && matchMedia("(prefers-color-scheme: dark)").matches);
      const next = dark ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      store.set("bmi-theme", next);
    });
  })();

  /* ---------- server status ---------- */
  async function refreshStatus() {
    let s;
    try { s = await (await fetch("/api/status", { cache: "no-store" })).json(); }
    catch { $("pill-models").textContent = "Server not reachable"; $("pill-models").className = "pill bad"; setTimeout(refreshStatus, 3000); return; }
    const m = $("pill-models");
    if (s.error) { m.textContent = "Models failed to load"; m.className = "pill bad"; m.title = s.error; }
    else if (s.ready) { m.textContent = "Models ready"; m.className = "pill ok"; }
    else { m.textContent = "Loading models…"; m.className = "pill warn"; setTimeout(refreshStatus, 1500); }
    state.ready = !!s.ready;
  }

  /* ---------- step 1: upload ---------- */
  function takeFile(file) {
    const err = $("upload-err");
    err.hidden = true;
    if (!file) return;
    if (!/^image\//.test(file.type) && !/\.(jpe?g|png|bmp|tiff?)$/i.test(file.name)) {
      err.textContent = "That file is not a supported image. Please upload a JPG, PNG, BMP or TIFF image (DICOM files are not supported yet).";
      err.hidden = false; return;
    }
    if (file.size > MAX_BYTES) { err.textContent = "The image is larger than 15 MB."; err.hidden = false; return; }
    if (state.previewUrl) URL.revokeObjectURL(state.previewUrl);
    state.file = file;
    state.previewUrl = URL.createObjectURL(file);
    $("preview").src = state.previewUrl;
    $("file-name").textContent = file.name;
    show("details");
    $("f-name").focus();
  }
  $("file").addEventListener("change", (e) => { takeFile(e.target.files[0]); e.target.value = ""; });
  const drop = $("drop");
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => takeFile(e.dataTransfer.files[0]));
  $("change-file").addEventListener("click", () => show("upload"));
  $("back-upload").addEventListener("click", () => show("upload"));

  /* ---------- step 2: details ---------- */
  ["f-name", "f-age", "f-gender", "f-consent"].forEach((id) => { $(id).addEventListener("input", () => $(id).removeAttribute("aria-invalid")); $(id).addEventListener("change", () => $(id).removeAttribute("aria-invalid")); });
  $("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const errors = [], bad = [];
    const name = $("f-name").value.trim().replace(/\s+/g, " "), age = $("f-age").value.trim(), gender = $("f-gender").value;
    if (!/^[A-Za-zÀ-ɏऀ-ॿ][A-Za-zÀ-ɏऀ-ॿ .'\-]{1,79}$/.test(name)) { errors.push("Enter the patient's full name (letters only)."); bad.push("f-name"); }
    if (!/^\d{1,3}$/.test(age) || +age > 120) { errors.push("Enter an age between 0 and 120."); bad.push("f-age"); }
    if (!gender) { errors.push("Select a gender."); bad.push("f-gender"); }
    if (!$("f-consent").checked) { errors.push("Please tick the acknowledgement."); bad.push("f-consent"); }
    ["f-name", "f-age", "f-gender", "f-consent"].forEach((id) => $(id).setAttribute("aria-invalid", bad.includes(id)));
    const box = $("form-err");
    if (errors.length) { box.innerHTML = errors.map((t) => `<li>${esc(t)}</li>`).join(""); box.hidden = false; $(bad[0]).focus(); return; }
    box.hidden = true;
    if (!state.ready) { box.innerHTML = "<li>The models are still loading. Please wait a moment and try again.</li>"; box.hidden = false; return; }

    const body = new FormData();
    body.append("scan", state.file); body.append("name", name); body.append("age", age); body.append("gender", gender); body.append("consent", "true");
    const submit = e.submitter; if (submit) submit.disabled = true;
    try {
      const response = await fetch("/api/jobs", { method: "POST", body });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) { box.innerHTML = (data.errors || [data.detail || "The scan could not be submitted."]).map((t) => `<li>${esc(t)}</li>`).join(""); box.hidden = false; return; }
      startJob(data.id);
    } catch { box.innerHTML = "<li>Could not reach the server. Is the app still running?</li>"; box.hidden = false; }
    finally { if (submit) submit.disabled = false; }
  });

  /* ---------- step 3: analysis ---------- */
  function startJob(id) {
    state.jobId = id; state.rendered = false; state.textShown = false; state.job = null;
    $("work-err").hidden = true;
    setProgress("queued");
    show("work");
    poll();
  }
  function setProgress(stage) {
    const order = { queued: 0, analysing: 1, writing: 2, done: 3 };
    const at = order[stage] ?? 0;
    document.querySelectorAll("#progress li").forEach((li) => {
      const mine = order[li.dataset.s];
      li.classList.toggle("done", mine < at || (stage === "done"));
      li.classList.toggle("active", mine === at && stage !== "done");
    });
  }
  async function poll() {
    clearTimeout(state.timer);
    if (!state.jobId) return;
    try {
      const response = await fetch(`/api/jobs/${state.jobId}`, { cache: "no-store" });
      if (!response.ok) throw new Error((await response.json().catch(() => ({}))).detail || "Case not found");
      const job = await response.json();
      state.job = job;
      setProgress(job.stage);
      $("elapsed").textContent = job.stage === "writing" ? `Elapsed ${Math.round(job.elapsed)} s` : "";
      if (job.stage === "error") { fail(job.error); return; }
      if (job.result && !state.rendered) { renderResult(job); show("result"); state.rendered = true; }
      if (state.rendered) updateResult(job);
      if (job.stage === "done") { live("The report is ready to download."); return; }
    } catch (err) { fail(String(err.message || err)); return; }
    state.timer = setTimeout(poll, 800);
  }
  function fail(message) {
    show("work");
    $("work-err-text").textContent = message;
    $("work-err").hidden = false;
    document.querySelectorAll("#progress li").forEach((li) => li.classList.remove("active"));
  }
  $("work-retry").addEventListener("click", resetAll);

  /* ---------- step 4: result ---------- */
  const section = (title, body) => `<div class="sec"><h3>${esc(title)}</h3>${body}</div>`;
  const paras = (list) => list.map((t) => `<p>${esc(t)}</p>`).join("");
  const skeleton = `<div class="skeleton" aria-hidden="true"><span></span><span></span><span></span></div>`;

  function expander(summary, info) {
    const tech = info.technical && info.technical.length
      ? `<div class="tech"><h4>Technical details</h4>${info.technical.map((t) => `<p>${esc(t)}</p>`).join("")}</div>` : "";
    return `<details><summary>${esc(summary)}</summary><div class="body">${paras(info.plain)}${tech}</div></details>`;
  }

  function renderResult(job) {
    const r = job.result, p = job.patient, L = r.learn, img = job.images;
    const locValue = { marked: "Marked", no_region: "No distinct region", na: "Not applicable" }[r.seg_state];
    const clsChip = `<span class="chip ${tone(r.class_level)}">${esc(r.confidence)} <small>${esc(cap(r.class_level))}</small></span>`;
    const locChip = r.seg_state === "marked" ? `<span class="chip ${tone(r.seg_level)}">${esc(r.seg_pct)} <small>${esc(cap(r.seg_level))}</small></span>`
      : r.seg_state === "no_region" ? `<span class="chip none">Peak ${esc(r.peak_pct)}</span>` : `<span class="chip none">-</span>`;
    const alerts = r.alerts.map((a) => `<div class="alert" role="alert"><span class="bang" aria-hidden="true">!</span><div><b>${esc(a.title)}</b> ${esc(a.text)}</div></div>`).join("");
    const warnings = r.warnings.length ? `<div class="notice" style="margin-top:12px;background:var(--mid-bg);color:var(--mid)">${r.warnings.map(esc).join(" ")}</div>` : "";
    const fig = (n, title, extra) => `<figure class="fig"><img src="${img["fig" + n]}" alt="${esc(title)}" data-zoom><figcaption>Figure ${n}. ${esc(title)}</figcaption><div id="fig-text-${n}">${skeleton}</div>${extra || ""}</figure>`;

    const layers = [["heat", "Classification heatmap"], ["outline", "Tumour outline"], ["shade", "Tumour shading"], ["likelihood", "Likelihood map"]].filter(([k]) => img[k]);
    const on = r.seg_state === "marked" ? ["outline", "shade"] : r.seg_state === "no_region" ? ["likelihood"] : ["heat"];
    const explorer = `
      <details id="explorer"><summary>Explore the scan interactively</summary><div class="body">
        <div class="explorer">
          <div class="stack" id="stack" role="img" aria-label="Scan with optional overlays">
            <img src="${img.base}" alt="">${layers.map(([k]) => `<img data-layer="${k}" src="${img[k]}" alt="" ${on.includes(k) ? "" : "hidden"}>`).join("")}
          </div>
          <div class="controls">
            <fieldset style="border:0;padding:0;margin:0;display:grid;gap:8px"><legend class="sr">Overlays</legend>
              ${layers.map(([k, t]) => `<label><input type="checkbox" data-toggle="${k}" ${on.includes(k) ? "checked" : ""}> ${esc(t)}</label>`).join("")}
            </fieldset>
            <label for="opacity" style="display:block">Overlay strength</label>
            <input id="opacity" type="range" min="10" max="100" value="55">
            <button class="btn" type="button" id="compare">Hold to see the original scan</button>
            <p class="muted">Overlays use the same colours as the report figures. The heatmap shows what influenced the classification; the outline and shading show the marked tumour region.</p>
          </div>
        </div>
      </div></details>`;

    $("result").innerHTML = `
      <div class="case-bar">
        <div class="case-meta">
          <div><span>Patient</span><b>${esc(p.name)}</b></div><div><span>Patient ID</span><b>${esc(p.patient_id)}</b></div>
          <div><span>Age</span><b>${esc(p.age)}</b></div><div><span>Gender</span><b>${esc(p.gender)}</b></div><div><span>Date of report</span><b>${esc(p.date)}</b></div>
        </div>
        <div class="case-actions">
          <a class="btn primary" id="pdf" href="#" aria-disabled="true" download>Download PDF report</a>
          <button class="btn" type="button" id="copy" disabled>Copy summary</button>
          <button class="btn" type="button" id="new">New scan</button>
        </div>
      </div>

      <div class="tiles">
        <article class="tile"><h2>Tumour classification</h2><div class="big">${esc(r.name)}</div>
          <div class="chip-row"><span class="chip-label">Confidence</span>${clsChip}</div>
          ${expander("More about this result", L.classification)}</article>
        <article class="tile"><h2>Tumour localisation</h2><div class="big">${esc(locValue)}</div>
          <div class="chip-row"><span class="chip-label">${r.seg_state === "no_region" ? "Peak probability" : "Mean localisation probability"}</span>${locChip}</div>
          ${expander("More about the localisation", L.localisation)}</article>
      </div>
      ${alerts ? `<div class="alerts">${alerts}</div>` : ""}${warnings}

      <section class="card sec" aria-labelledby="h-report"><h2 id="h-report">Report</h2>
        <h3>Findings</h3><div id="txt-findings">${skeleton}</div>
        <h3>Impression</h3><div id="txt-impression">${skeleton}</div>
        <h3>Conclusion</h3><div id="txt-conclusion">${skeleton}</div>
        <p class="writing-note" id="writing-note">Writing the report text… <span id="wn-time"></span></p>
      </section>

      <section class="card" aria-labelledby="h-img"><h2 id="h-img">Image analysis</h2>
        <div class="figs">
          ${fig(1, "Input MRI slice", expander("About the input image", L.input))}
          ${fig(2, "Classification heatmap", expander("How to read the heatmap", L.heatmap))}
          ${fig(3, "Tumour localisation")}
        </div>
        ${explorer}
      </section>

      <section class="card" aria-labelledby="h-help"><h2 id="h-help">Understand this report</h2>
        <details class="plain-details" style="border-top:0;margin-top:0"><summary>How to read the report</summary><div class="body"><ul class="qlist">${L.reading.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></div></details>
        <details><summary>Questions you may want to ask your doctor</summary><div class="body"><ul class="qlist">${L.questions.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></div></details>
        <details><summary>What this analysis cannot do</summary><div class="body"><ul class="qlist">${L.limits.map((t) => `<li>${esc(t)}</li>`).join("")}</ul></div></details>
        <p class="muted" style="margin-top:14px">The explanations in these expandable sections appear on this page only. They are not part of the PDF report.</p>
        <div class="expand-all"><button class="btn" type="button" id="toggle-all">Expand all sections</button></div>
      </section>`;
    wireResult();
  }

  function wireResult() {
    const stack = $("stack"), opacity = $("opacity");
    const apply = () => {
      const strength = opacity.value / 100;
      stack.querySelectorAll("[data-layer]").forEach((el) => { el.style.opacity = el.dataset.layer === "outline" ? 1 : strength; });
    };
    document.querySelectorAll("[data-toggle]").forEach((box) => box.addEventListener("change", () => { stack.querySelector(`[data-layer="${box.dataset.toggle}"]`).hidden = !box.checked; }));
    opacity.addEventListener("input", apply); apply();
    const compare = $("compare"), overlays = () => stack.querySelectorAll("[data-layer]");
    const hide = (flag) => overlays().forEach((el) => { el.style.visibility = flag ? "hidden" : "visible"; });
    ["pointerdown", "keydown"].forEach((ev) => compare.addEventListener(ev, (e) => { if (ev === "pointerdown" || e.key === " " || e.key === "Enter") hide(true); }));
    ["pointerup", "pointerleave", "keyup", "blur"].forEach((ev) => compare.addEventListener(ev, () => hide(false)));

    document.querySelectorAll("[data-zoom]").forEach((image) => image.addEventListener("click", () => {
      let dialog = $("zoom");
      if (!dialog) { dialog = document.createElement("dialog"); dialog.id = "zoom"; dialog.innerHTML = '<img alt="">'; dialog.addEventListener("click", () => dialog.close()); document.body.appendChild(dialog); }
      dialog.querySelector("img").src = image.src; dialog.querySelector("img").alt = image.alt; dialog.showModal();
    }));
    $("new").addEventListener("click", resetAll);
    const toggle = $("toggle-all");
    toggle.addEventListener("click", () => {
      const open = toggle.dataset.open !== "1";
      document.querySelectorAll("#result details").forEach((d) => { d.open = open; });
      toggle.dataset.open = open ? "1" : "0";
      toggle.textContent = open ? "Collapse all sections" : "Expand all sections";
    });
  }

  function updateResult(job) {
    const n = job.narrative;
    if (n && !state.textShown) {
      state.textShown = true;
      $("txt-findings").innerHTML = paras(n.findings);
      $("txt-impression").innerHTML = `<ol>${n.impression.map((t) => `<li>${esc(t)}</li>`).join("")}</ol>`;
      $("txt-conclusion").innerHTML = paras(n.conclusion);
      n.analysis.forEach((t, i) => { $("fig-text-" + (i + 1)).innerHTML = `<p>${esc(t)}</p>`; });
      $("writing-note").hidden = true;
    }
    if (!n) $("wn-time").textContent = `(${Math.round(job.elapsed)} s)`;
    if (job.stage === "done") {
      const pdf = $("pdf");
      pdf.href = `/api/jobs/${job.id}/report.pdf`; pdf.setAttribute("aria-disabled", "false");
      const copy = $("copy"); copy.disabled = false; copy.onclick = () => copySummary(job);
    }
  }

  async function copySummary(job) {
    const r = job.result, n = job.narrative, p = job.patient;
    const lines = ["Brain MRI Intelligence - AI-generated research report", `Patient: ${p.name} | ID: ${p.patient_id} | Age: ${p.age} | Gender: ${p.gender} | Date: ${p.date}`, "",
      `Classification: ${r.name} - confidence ${r.confidence} (${cap(r.class_level)})`,
      `Localisation: ${{ marked: "Marked", no_region: "No distinct region", na: "Not applicable" }[r.seg_state]}${r.seg_pct ? ` - mean localisation probability ${r.seg_pct} (${cap(r.seg_level)})` : ""}`,
      ...r.alerts.map((a) => `! ${a.title} ${a.text}`), "", "FINDINGS", ...n.findings, "", "IMPRESSION", ...n.impression.map((t, i) => `${i + 1}. ${t}`), "", "CONCLUSION", ...n.conclusion, "",
      "Not a diagnosis or a medical device. Results must be reviewed by a qualified doctor."];
    const text = lines.join("\n");
    try { await navigator.clipboard.writeText(text); }
    catch { const t = document.createElement("textarea"); t.value = text; document.body.appendChild(t); t.select(); document.execCommand("copy"); t.remove(); }
    const b = $("copy"); b.textContent = "Copied"; live("Summary copied to the clipboard"); setTimeout(() => { b.textContent = "Copy summary"; }, 1800);
  }

  /* ---------- reset ---------- */
  function resetAll() {
    clearTimeout(state.timer);
    if (state.jobId) fetch(`/api/jobs/${state.jobId}`, { method: "DELETE" }).catch(() => {});
    Object.assign(state, { file: null, jobId: null, rendered: false, textShown: false, job: null });
    if (state.previewUrl) { URL.revokeObjectURL(state.previewUrl); state.previewUrl = null; }
    $("preview").removeAttribute("src"); $("form").reset(); $("result").innerHTML = ""; $("form-err").hidden = true;
    ["f-name", "f-age", "f-gender", "f-consent"].forEach((id) => $(id).removeAttribute("aria-invalid"));
    show("upload");
  }
  window.addEventListener("pagehide", () => { if (state.jobId) fetch(`/api/jobs/${state.jobId}`, { method: "DELETE", keepalive: true }).catch(() => {}); });

  refreshStatus();
  show("upload");
})();
