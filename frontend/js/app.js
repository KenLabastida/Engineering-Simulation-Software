import { Viewport3D } from "./viewport3d.js";
import { MaterialsUI } from "./materials_ui.js";
import { RamPumpUI } from "./rampump_ui.js";

const state = {
  project: null,
  selectedPartId: null,
  currentJob: null,
  pollTimer: null,
  lastSliceData: null,
};

const vp = new Viewport3D(document.getElementById("three-container"), {
  onHover: (pid) => handleHoverPart(pid),
  onSelect: (pid) => selectPart(pid),
  onProbe: (x, y, z) => handleProbePoint(x, y, z),
});

const matUI = new MaterialsUI(
  async (savedMat) => {
    if (state.project && state.selectedPartId) {
      await patchPart(state.selectedPartId, { material_key: savedMat.key });
    } else {
      renderPartsList();
    }
  },
  () => renderPartsList()
);

const ramUI = new RamPumpUI();

function getPart(pid) {
  return state.project?.parts?.find((p) => p.part_id === pid) || null;
}

function getSimPartResult(pid) {
  return state.currentJob?.computations?.part_results?.find((r) => r.part_id === pid) || null;
}

// =============================================================================
// INIT & BACKEND DISCOVERY
// =============================================================================
async function init() {
  bindUI();
  try {
    const [hRes, mRes, fRes, sRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/materials"),
      fetch("/api/fluids"),
      fetch("/api/samples"),
    ]);
    const health = await hRes.json();
    const mats = await mRes.json();
    const fluids = await fRes.json();
    const samples = await sRes.json();

    const ofStr = health.openfoam.available ? `OpenFOAM ${health.openfoam.version} Ready` : "OpenFOAM Unavailable";
    document.getElementById("backend-status").textContent = `Python + Numba JIT + ${ofStr} · ${health.materials_count} Materials`;

    matUI.setMaterials(mats.materials);

    const fluidSel = document.getElementById("sim-fluid");
    fluidSel.innerHTML = "";
    for (const f of fluids.fluids) {
      const o = document.createElement("option");
      o.value = f.key;
      o.textContent = f.name;
      fluidSel.appendChild(o);
    }
    updateFluidPreview();

    const sampSel = document.getElementById("sample-select");
    sampSel.innerHTML = "";
    for (const s of samples.samples) {
      const o = document.createElement("option");
      o.value = s.id;
      o.textContent = `${s.name} (${s.category})`;
      sampSel.appendChild(o);
    }
    sampSel.value = "tropical_house";
    await loadSample("tropical_house");
  } catch (err) {
    document.getElementById("backend-status").textContent = `Backend connection error: ${err.message}`;
  }
}

// =============================================================================
// PROJECTS, SAMPLES & UPLOAD
// =============================================================================
async function loadSample(sampleId) {
  const res = await fetch(`/api/projects/from-sample/${encodeURIComponent(sampleId)}`, { method: "POST" });
  if (!res.ok) return;
  const data = await res.json();
  await applyLoadedProject(data.project, data.model_url, true);
}

async function applyLoadedProject(proj, modelUrl, fitCam = true) {
  state.project = proj;
  state.currentJob = null;
  vp.clearOverlays();
  document.getElementById("colorbar-hud").classList.add("hidden");
  document.getElementById("btn-dl-report").disabled = true;
  document.getElementById("btn-dl-of").classList.add("hidden");

  // Apply model defaults to solver inputs
  if (proj.default_flow_mode) document.getElementById("sim-mode").value = proj.default_flow_mode;
  if (proj.default_fluid) document.getElementById("sim-fluid").value = proj.default_fluid;
  if (proj.default_wind_ms) document.getElementById("sim-speed").value = proj.default_wind_ms;
  document.getElementById("sim-solar").checked = proj.default_flow_mode === "external" && proj.default_fluid === "air";
  document.getElementById("solar-fields").classList.toggle("hidden", !document.getElementById("sim-solar").checked);
  updateFluidPreview();

  const [sx, sy, sz] = proj.size_m || [0, 0, 0];
  document.getElementById("met-dims").textContent = `${sx.toFixed(2)}×${sy.toFixed(2)}×${sz.toFixed(2)}m`;
  document.getElementById("met-parts").textContent = `${proj.parts.length} parts (${proj.unit})`;
  document.getElementById("met-solver").textContent = "Ready to run";

  await vp.loadModel(modelUrl, fitCam);
  state.selectedPartId = proj.parts.length > 0 ? proj.parts[0].part_id : null;
  if (state.selectedPartId) vp.selectPart(state.selectedPartId);
  renderPartsList();
  renderSelectedPartEditor();
}

async function patchPart(partId, patch) {
  if (!state.project) return;
  const res = await fetch(`/api/projects/${state.project.project_id}/parts/${partId}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!res.ok) return;
  const data = await res.json();
  state.project = data.project;
  await vp.loadModel(data.model_url, false);
  vp.selectPart(partId);
  renderPartsList();
  renderSelectedPartEditor();
}

// =============================================================================
// PARTS & MATERIAL IDENTIFIER
// =============================================================================
function renderPartsList() {
  const list = document.getElementById("parts-list");
  const parts = state.project?.parts || [];
  document.getElementById("parts-count").textContent = String(parts.length);
  list.innerHTML = "";
  for (const p of parts) {
    const m = matUI.get(p.material_key);
    const btn = document.createElement("button");
    btn.className = "part-item" + (p.part_id === state.selectedPartId ? " active" : "");
    btn.innerHTML =
      `<span class="part-item-left"><span class="swatch" style="background:${m.hex}"></span><span>${p.name}</span></span>` +
      `<span class="badge">${p.role === "solid" ? m.category : p.role}</span>`;
    btn.addEventListener("click", () => selectPart(p.part_id));
    list.appendChild(btn);
  }
}

function selectPart(pid) {
  state.selectedPartId = pid;
  vp.selectPart(pid);
  renderPartsList();
  renderSelectedPartEditor();
}

function renderSelectedPartEditor() {
  const p = getPart(state.selectedPartId);
  const ed = document.getElementById("selected-part-editor");
  if (!p) {
    ed.classList.add("hidden");
    return;
  }
  ed.classList.remove("hidden");
  document.getElementById("pe-name").value = p.name;
  document.getElementById("pe-role").value = p.role;
  document.getElementById("pe-cadmat").value = p.auto_classified ? "Auto-Detected" : "User Assigned";
  document.getElementById("pe-mat").value = p.material_key;

  const bcBox = document.getElementById("pe-bc-box");
  const isPort = ["inlet", "fan", "heater"].includes(p.role);
  bcBox.classList.toggle("hidden", !isPort);
  if (isPort) {
    document.getElementById("pe-bc-vel-wrap").classList.toggle("hidden", p.role === "heater");
    document.getElementById("pe-bc-dir-wrap").classList.toggle("hidden", p.role === "heater");
    document.getElementById("pe-bc-temp-wrap").classList.toggle("hidden", p.role !== "heater");
    document.getElementById("pe-bc-vel").value = p.bc?.velocity_ms ?? 2.5;
    document.getElementById("pe-bc-temp").value = p.bc?.temp_c ?? 75;
    const dStr = (p.bc?.direction || [1, 0, 0]).join(",");
    const dSel = document.getElementById("pe-bc-dir");
    if (Array.from(dSel.options).some((o) => o.value === dStr)) dSel.value = dStr;
  }

  const primBox = document.getElementById("pe-prim-box");
  if (p.primitive) {
    primBox.classList.remove("hidden");
    document.getElementById("pp-x").value = p.primitive.x;
    document.getElementById("pp-y").value = p.primitive.y;
    document.getElementById("pp-z").value = p.primitive.z;
    document.getElementById("pp-tilt").value = p.primitive.tilt_deg || 0;
    document.getElementById("pp-w").value = p.primitive.w;
    document.getElementById("pp-h").value = p.primitive.h;
    document.getElementById("pp-d").value = p.primitive.d;
  } else {
    primBox.classList.add("hidden");
  }

  matUI.renderCard(p.material_key, p, getSimPartResult(p.part_id));
}

function handleHoverPart(pid) {
  const hud = document.getElementById("hover-hud");
  if (!pid) {
    hud.classList.add("hidden");
    return;
  }
  const p = getPart(pid);
  if (!p) return;
  const m = matUI.get(p.material_key);
  const sr = getSimPartResult(pid);
  document.getElementById("hud-swatch").style.background = m.hex;
  document.getElementById("hud-name").textContent = p.name;
  document.getElementById("hud-role").textContent = p.role;
  document.getElementById("hud-mat").textContent = `${m.name} (${m.category})`;
  document.getElementById("hud-props").textContent =
    `k=${m.k} W/m·K · α=${Number(m.absorb).toFixed(2)} · ρ=${m.rho} kg/m³ · ${p.dims.map((d) => d.toFixed(2)).join("×")}m`;
  document.getElementById("hud-sim").textContent = sr
    ? `Simulated T_pk=${sr.t_peak_c.toFixed(1)} °C · P_avg=${sr.p_avg_pa.toFixed(1)} Pa`
    : "Click part to assign/edit material or port role";
  hud.classList.remove("hidden");
}

// =============================================================================
// FLUID PREVIEW & SIMULATION RUNNER
// =============================================================================
async function updateFluidPreview() {
  const key = document.getElementById("sim-fluid").value || "air";
  const temp = parseFloat(document.getElementById("sim-temp").value) || 25;
  document.getElementById("custom-fluid-box").classList.toggle("hidden", key !== "custom");
  if (key === "custom") {
    document.getElementById("fluid-preview").textContent = "Using custom fluid inputs above.";
    return;
  }
  const res = await fetch(`/api/fluids/props?key=${encodeURIComponent(key)}&temp_c=${temp}`);
  const fp = await res.json();
  document.getElementById("fluid-preview").textContent =
    `${fp.name} @ ${fp.temp_c}°C  |  ρ=${fp.rho} kg/m³  ·  μ=${fp.mu.toExponential(2)} Pa·s  ·  c_p=${fp.cp} J/kg·K  ·  P_vap=${(fp.p_vap / 1000).toFixed(2)} kPa`;
}

async function runSimulation() {
  if (!state.project) return;
  const engine = document.querySelector('input[name="engine"]:checked')?.value || "cfd3d";
  const errNote = document.getElementById("sim-error-note");
  errNote.classList.add("hidden");

  const payload = {
    engine,
    flow_mode: document.getElementById("sim-mode").value,
    resolution: document.getElementById("sim-res").value,
    flow_axis: document.getElementById("sim-axis").value,
    fluid_key: document.getElementById("sim-fluid").value,
    flow_speed_ms: parseFloat(document.getElementById("sim-speed").value) || 2.5,
    temp_c: parseFloat(document.getElementById("sim-temp").value) || 27,
    gravity: parseFloat(document.getElementById("sim-grav").value) || 9.81,
    thermal_enabled: document.getElementById("sim-thermal").checked,
    solar_enabled: document.getElementById("sim-solar").checked,
    time_of_day: parseFloat(document.getElementById("sim-tod").value) || 12.5,
    peak_irradiance_wm2: parseFloat(document.getElementById("sim-irr").value) || 950,
    latitude_deg: parseFloat(document.getElementById("sim-lat").value) || 14.6,
  };
  if (payload.fluid_key === "custom") {
    payload.custom_fluid = {
      rho: parseFloat(document.getElementById("cf-rho").value) || 998,
      mu: parseFloat(document.getElementById("cf-mu").value) || 0.001,
      cp: parseFloat(document.getElementById("cf-cp").value) || 4180,
      p_vap: parseFloat(document.getElementById("cf-pv").value) || 0,
    };
  }

  document.getElementById("btn-run-sim").disabled = true;
  document.getElementById("sim-progress-banner").classList.remove("hidden");
  document.getElementById("sim-prog-msg").textContent = `Launching ${engine === "openfoam" ? "OpenFOAM 1912" : "3D CHT Solver"}...`;
  document.getElementById("sim-prog-pct").textContent = "2%";
  document.getElementById("sim-prog-fill").style.width = "2%";

  const res = await fetch(`/api/projects/${state.project.project_id}/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    errNote.textContent = await res.text();
    errNote.classList.remove("hidden");
    document.getElementById("btn-run-sim").disabled = false;
    document.getElementById("sim-progress-banner").classList.add("hidden");
    return;
  }
  const { job_id } = await res.json();
  pollJob(job_id);
}

function pollJob(jobId) {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    const res = await fetch(`/api/jobs/${jobId}`);
    if (!res.ok) return;
    const job = await res.json();

    document.getElementById("sim-prog-msg").textContent = job.message || "Running...";
    document.getElementById("sim-prog-pct").textContent = `${Math.round(job.progress || 0)}%`;
    document.getElementById("sim-prog-fill").style.width = `${Math.round(job.progress || 0)}%`;
    document.getElementById("res-meta").textContent = `${job.engine} · ${job.status} · iter ${job.iteration || 0}`;
    drawResiduals(job.residuals || []);

    if (job.status === "completed") {
      clearInterval(state.pollTimer);
      state.currentJob = job;
      document.getElementById("btn-run-sim").disabled = false;
      document.getElementById("sim-progress-banner").classList.add("hidden");
      document.getElementById("solver-log").textContent = (job.logs || []).join("\n") || job.message;
      await onSimulationCompleted(job);
    } else if (job.status === "failed") {
      clearInterval(state.pollTimer);
      document.getElementById("btn-run-sim").disabled = false;
      document.getElementById("sim-progress-banner").classList.add("hidden");
      const errNote = document.getElementById("sim-error-note");
      errNote.textContent = job.error || "Simulation failed.";
      errNote.classList.remove("hidden");
      document.getElementById("solver-log").textContent = job.error || "Solver error";
      document.getElementById("met-solver").textContent = "Failed";
    }
  }, 500);
}

async function onSimulationCompleted(job) {
  const [nx, ny, nz] = job.grid_shape;
  const axSel = document.getElementById("slice-axis").value;
  const maxIdx = (axSel === "x" ? nx : axSel === "y" ? ny : nz) - 1;
  const slider = document.getElementById("slice-index");
  slider.max = String(maxIdx);
  slider.value = String(Math.floor(maxIdx / 2));
  document.getElementById("slice-idx-lbl").textContent = `${slider.value}/${maxIdx}`;

  await refreshSlice();
  vp.setStreamlines(
    job.streamlines,
    job.ranges,
    document.getElementById("slice-field").value,
    document.getElementById("chk-streamlines").checked
  );
  renderComputations(job);
  renderSelectedPartEditor();

  document.getElementById("btn-dl-report").disabled = false;
  document.getElementById("btn-dl-of").classList.toggle("hidden", !job.has_openfoam_zip);
  switchInspectorTab("comp");
}

async function refreshSlice() {
  const job = state.currentJob;
  if (!job) return;
  const axis = document.getElementById("slice-axis").value;
  const field = document.getElementById("slice-field").value;
  const [nx, ny, nz] = job.grid_shape;
  const maxIdx = (axis === "x" ? nx : axis === "y" ? ny : nz) - 1;
  const slider = document.getElementById("slice-index");
  if (parseInt(slider.max, 10) !== maxIdx) {
    slider.max = String(maxIdx);
    slider.value = String(Math.floor(maxIdx / 2));
  }
  const idx = parseInt(slider.value, 10);
  document.getElementById("slice-idx-lbl").textContent = `${idx}/${maxIdx}`;

  const res = await fetch(`/api/jobs/${job.job_id}/slice?axis=${axis}&index=${idx}&field=${field}`);
  if (!res.ok) return;
  const sl = await res.json();
  state.lastSliceData = sl;

  vp.setSlicePlane(sl, job.dmin, job.dmax, job.grid_shape, document.getElementById("chk-slice").checked);
  vp.setStreamlines(job.streamlines, job.ranges, field, document.getElementById("chk-streamlines").checked);

  const cb = document.getElementById("colorbar-hud");
  cb.classList.remove("hidden");
  const titles = { speed: "Velocity (m/s)", pressure: "Pressure (Pa)", temp: "Temp (°C)" };
  document.getElementById("cb-title").textContent = titles[field] || field;
  document.getElementById("cb-min").textContent = sl.vmin.toFixed(1);
  document.getElementById("cb-max").textContent = sl.vmax.toFixed(1);
  document.getElementById("cb-bar").style.background = field === "pressure"
    ? "linear-gradient(90deg, #1d4ed8, #38bdf8, #a0aec0, #f97316, #dc2626)"
    : "linear-gradient(90deg, #1e40af, #06b6d4, #22c55e, #eab308, #ef4444)";
}

async function handleProbePoint(x, y, z) {
  if (!state.currentJob) return;
  const res = await fetch(`/api/jobs/${state.currentJob.job_id}/probe?x=${x}&y=${y}&z=${z}`);
  if (!res.ok) return;
  const p = await res.json();
  document.getElementById("probe-body").textContent =
    `(${p.x}, ${p.y}, ${p.z}) m · ${p.part_name} (${p.material_name})\nV=${p.speed_ms} m/s [u=${p.u}, v=${p.v}, w=${p.w}] · P=${p.p_pa} Pa · T=${p.temp_c}°C`;
  document.getElementById("probe-hud").classList.remove("hidden");
}

function renderComputations(job) {
  const c = job.computations.cards;
  const f = c.fluid, pf = c.pressure_forces, th = c.thermal;

  document.getElementById("met-vmax").textContent = `${f.v_max_ms.toFixed(2)} m/s`;
  document.getElementById("met-vmean").textContent = `Mean ${f.v_mean_ms.toFixed(2)} m/s`;
  document.getElementById("met-dp").textContent = `${pf.delta_p_pa.toFixed(1)} Pa`;
  document.getElementById("met-re").textContent = `Re ${Math.round(f.reynolds).toLocaleString()} (${f.regime})`;
  document.getElementById("met-fx").textContent = `${pf.fx_n.toFixed(1)} N`;
  document.getElementById("met-cd").textContent = job.flow_mode === "external" ? `Cd ≈ ${pf.cd.toFixed(2)}` : `Power ${pf.power_w.toFixed(1)} W`;
  document.getElementById("met-tpeak").textContent = `${th.t_solid_peak_c.toFixed(1)} °C`;
  document.getElementById("met-tfluid").textContent = `Fluid ${th.t_fluid_avg_c.toFixed(1)} °C`;
  document.getElementById("met-qload").textContent = `${(th.solar_absorbed_w / 1000).toFixed(2)} kW`;
  document.getElementById("met-solver").textContent = `${job.engine === "openfoam" ? "OpenFOAM" : "3D CHT"} (${job.elapsed_s}s)`;

  document.getElementById("comp-cards").innerHTML = `
    <div class="comp-box"><h4>1. Fluid &amp; Flow Regime</h4>
      <div class="mono">${f.name} · ρ=${f.rho} kg/m³ · Re=${Math.round(f.reynolds).toLocaleString()} (${f.regime})</div>
      <div class="mono muted">v_mean=${f.v_mean_ms} m/s · v_max=${f.v_max_ms} m/s · P_dyn=${f.p_dyn_pa} Pa${f.cav_margin_kpa !== null ? ` · Cav mrg=${f.cav_margin_kpa} kPa` : ""}</div>
    </div>
    <div class="comp-box"><h4>2. Mass Balance, ΔP &amp; Forces</h4>
      <div class="mono">ΔP=${pf.delta_p_pa} Pa · Q=${pf.q_in_lpm} L/min · ṁ=${pf.m_dot_kgs} kg/s (err ${pf.mass_err_pct}%)</div>
      <div class="mono muted">Fx=${pf.fx_n} N · Fy=${pf.fy_n} N · Fz=${pf.fz_n} N · Power=${pf.power_w} W</div>
    </div>
    <div class="comp-box"><h4>3. Heat Transfer &amp; Solar Load</h4>
      <div class="mono">I_DNI=${th.i_dni_wm2} W/m² · Absorbed=${th.solar_absorbed_w} W · Cond=${th.conductive_load_w} W</div>
      <div class="mono muted">T_solid,pk=${th.t_solid_peak_c}°C · T_fluid=${th.t_fluid_avg_c}°C · Q_vent=${th.q_vent_w} W</div>
    </div>`;

  const tbody = document.getElementById("comp-part-tbody");
  tbody.innerHTML = "";
  for (const pr of job.computations.part_results) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td>${pr.name}</td><td>${pr.material_name}</td><td class="mono">${pr.t_peak_c.toFixed(1)}°C</td><td class="mono">${pr.p_avg_pa.toFixed(1)}</td><td class="mono">${pr.k}/${pr.absorb.toFixed(2)}</td>`;
    tbody.appendChild(tr);
  }
  document.getElementById("comp-report-pre").textContent = job.computations.report_text;
}

function drawResiduals(resArr) {
  const canvas = document.getElementById("res-chart");
  const rect = canvas.getBoundingClientRect();
  if (rect.width < 10) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(rect.width * dpr);
  canvas.height = Math.round(rect.height * dpr);
  const ctx = canvas.getContext("2d");
  ctx.save();
  ctx.scale(dpr, dpr);
  const W = rect.width, H = rect.height;
  ctx.clearRect(0, 0, W, H);
  if (resArr.length < 2) {
    ctx.fillStyle = "#94a3b8"; ctx.font = "11px monospace";
    ctx.fillText("Residuals plot appears during solve", 12, H / 2);
    ctx.restore(); return;
  }
  const pad = 20;
  const seriesKeys = Object.keys(resArr[0]).filter((k) => k !== "iter" && k !== "dT");
  const palette = ["#0ea5e9", "#f97316", "#22c55e", "#eab308", "#ec4899"];
  const allVals = [];
  for (const r of resArr) for (const k of seriesKeys) if (r[k] > 0) allVals.push(Math.log10(r[k]));
  const mn = Math.min(-5, ...allVals);
  const mx = Math.max(0, ...allVals);

  seriesKeys.slice(0, 5).forEach((k, si) => {
    ctx.strokeStyle = palette[si % palette.length];
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    resArr.forEach((r, i) => {
      const val = Math.log10(Math.max(1e-7, r[k] || 1e-7));
      const x = pad + (i / Math.max(1, resArr.length - 1)) * (W - pad - 8);
      const y = 8 + (1 - (val - mn) / Math.max(0.5, mx - mn)) * (H - 22);
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
  ctx.fillStyle = "#94a3b8"; ctx.font = "10.5px monospace";
  ctx.fillText(`log10 residual (${seriesKeys.slice(0, 4).join(", ")})`, 8, H - 5);
  ctx.restore();
}

// =============================================================================
// UI WIRING
// =============================================================================
function switchInspectorTab(tab) {
  for (const k of ["parts", "solver", "comp"]) {
    document.getElementById(`it-${k}`).classList.toggle("active", k === tab);
    document.getElementById(`pane-${k}`).classList.toggle("hidden", k !== tab);
  }
}

function bindUI() {
  // Top nav modes
  document.getElementById("nav-cfd").addEventListener("click", () => {
    document.getElementById("nav-cfd").classList.add("active");
    document.getElementById("nav-ram").classList.remove("active");
    document.getElementById("view-cfd").classList.remove("hidden");
    document.getElementById("view-ram").classList.add("hidden");
    ramUI.setActive(false);
    vp.setActive(true);
    if (state.currentJob && state.lastSliceData && document.getElementById("chk-slice").checked) {
      vp.setSlicePlane(state.lastSliceData, state.currentJob.dmin, state.currentJob.dmax, state.currentJob.grid_shape, true);
    }
  });
  document.getElementById("nav-ram").addEventListener("click", () => {
    document.getElementById("nav-ram").classList.add("active");
    document.getElementById("nav-cfd").classList.remove("active");
    document.getElementById("view-ram").classList.remove("hidden");
    document.getElementById("view-cfd").classList.add("hidden");
    vp.setActive(false);
    ramUI.setActive(true);
  });

  // Theme toggle
  document.getElementById("btn-theme").addEventListener("click", (e) => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    e.target.textContent = next === "dark" ? "Light Mode" : "Dark Mode";
    vp.applyTheme(next);
  });

  // Inspector tabs
  ["parts", "solver", "comp"].forEach((k) => {
    document.getElementById(`it-${k}`).addEventListener("click", () => switchInspectorTab(k));
  });

  // Sample & Blank
  document.getElementById("btn-load-sample").addEventListener("click", () => loadSample(document.getElementById("sample-select").value));
  document.getElementById("btn-blank-model").addEventListener("click", async () => {
    const res = await fetch("/api/projects/blank", { method: "POST" });
    const data = await res.json();
    await applyLoadedProject(data.project, data.model_url, true);
  });

  // Upload CAD modal
  const upModal = document.getElementById("modal-upload");
  document.getElementById("btn-open-upload").addEventListener("click", () => upModal.classList.remove("hidden"));
  document.getElementById("btn-close-upload").addEventListener("click", () => upModal.classList.add("hidden"));
  document.getElementById("btn-cancel-upload").addEventListener("click", () => upModal.classList.add("hidden"));
  document.getElementById("btn-submit-upload").addEventListener("click", async () => {
    const fileIn = document.getElementById("up-file");
    const errEl = document.getElementById("up-error");
    errEl.classList.add("hidden");
    if (!fileIn.files.length) {
      errEl.textContent = "Please choose a 3D mesh file (.glb, .gltf, .obj, .stl, or .ply).";
      errEl.classList.remove("hidden");
      return;
    }
    const fd = new FormData();
    fd.append("file", fileIn.files[0]);
    const mtlIn = document.getElementById("up-mtl");
    if (mtlIn.files.length) fd.append("mtl_file", mtlIn.files[0]);
    fd.append("unit", document.getElementById("up-unit").value);
    fd.append("up_axis", document.getElementById("up-axis").value);
    const res = await fetch("/api/projects/upload", { method: "POST", body: fd });
    if (!res.ok) {
      errEl.textContent = await res.text();
      errEl.classList.remove("hidden");
      return;
    }
    const data = await res.json();
    upModal.classList.add("hidden");
    await applyLoadedProject(data.project, data.model_url, true);
  });

  // Add 3D Part modal
  const apModal = document.getElementById("modal-addpart");
  document.getElementById("btn-open-addpart").addEventListener("click", () => apModal.classList.remove("hidden"));
  document.getElementById("btn-close-addpart").addEventListener("click", () => apModal.classList.add("hidden"));
  document.getElementById("btn-cancel-addpart").addEventListener("click", () => apModal.classList.add("hidden"));
  document.getElementById("btn-submit-addpart").addEventListener("click", async () => {
    if (!state.project) return;
    const spec = {
      name: document.getElementById("ap-name").value.trim() || "New 3D Part",
      kind: document.getElementById("ap-kind").value,
      role: document.getElementById("ap-role").value,
      material_key: document.getElementById("ap-mat").value,
      x: parseFloat(document.getElementById("ap-x").value) || 0,
      y: parseFloat(document.getElementById("ap-y").value) || 1.5,
      z: parseFloat(document.getElementById("ap-z").value) || 0,
      tilt_deg: parseFloat(document.getElementById("ap-tilt").value) || 0,
      w: parseFloat(document.getElementById("ap-w").value) || 2.0,
      h: parseFloat(document.getElementById("ap-h").value) || 2.0,
      d: parseFloat(document.getElementById("ap-d").value) || 0.4,
    };
    const res = await fetch(`/api/projects/${state.project.project_id}/parts`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    });
    if (!res.ok) return;
    const data = await res.json();
    apModal.classList.add("hidden");
    state.project = data.project;
    await vp.loadModel(data.model_url, false);
    const lastPart = data.project.parts[data.project.parts.length - 1];
    if (lastPart) selectPart(lastPart.part_id);
  });

  // Part editor controls
  document.getElementById("pe-name").addEventListener("change", (e) => patchPart(state.selectedPartId, { name: e.target.value }));
  document.getElementById("pe-role").addEventListener("change", (e) => patchPart(state.selectedPartId, { role: e.target.value }));
  document.getElementById("pe-mat").addEventListener("change", (e) => patchPart(state.selectedPartId, { material_key: e.target.value }));
  document.getElementById("btn-mat-edit").addEventListener("click", () => {
    const p = getPart(state.selectedPartId);
    matUI.openForm("edit", p?.material_key);
  });
  document.getElementById("btn-mat-new").addEventListener("click", () => matUI.openForm("new", null));
  document.getElementById("btn-del-part").addEventListener("click", async () => {
    if (!state.project || !state.selectedPartId) return;
    const res = await fetch(`/api/projects/${state.project.project_id}/parts/${state.selectedPartId}`, { method: "DELETE" });
    if (!res.ok) return;
    const data = await res.json();
    state.project = data.project;
    await vp.loadModel(data.model_url, false);
    state.selectedPartId = data.project.parts[0]?.part_id || null;
    if (state.selectedPartId) vp.selectPart(state.selectedPartId);
    renderPartsList();
    renderSelectedPartEditor();
  });

  const updateBC = () => {
    const p = getPart(state.selectedPartId);
    if (!p) return;
    const dir = document.getElementById("pe-bc-dir").value.split(",").map(Number);
    patchPart(p.part_id, {
      bc: {
        velocity_ms: parseFloat(document.getElementById("pe-bc-vel").value) || 0,
        temp_c: parseFloat(document.getElementById("pe-bc-temp").value) || 75,
        direction: dir,
      },
    });
  };
  document.getElementById("pe-bc-vel").addEventListener("change", updateBC);
  document.getElementById("pe-bc-temp").addEventListener("change", updateBC);
  document.getElementById("pe-bc-dir").addEventListener("change", updateBC);

  document.getElementById("btn-pp-apply").addEventListener("click", () => {
    const p = getPart(state.selectedPartId);
    if (!p?.primitive) return;
    patchPart(p.part_id, {
      primitive: {
        x: parseFloat(document.getElementById("pp-x").value) || 0,
        y: parseFloat(document.getElementById("pp-y").value) || 1,
        z: parseFloat(document.getElementById("pp-z").value) || 0,
        tilt_deg: parseFloat(document.getElementById("pp-tilt").value) || 0,
        w: parseFloat(document.getElementById("pp-w").value) || 1,
        h: parseFloat(document.getElementById("pp-h").value) || 1,
        d: parseFloat(document.getElementById("pp-d").value) || 0.4,
      },
    });
  });

  // Slice & overlay controls
  document.getElementById("chk-slice").addEventListener("change", () => refreshSlice());
  document.getElementById("slice-axis").addEventListener("change", () => refreshSlice());
  document.getElementById("slice-index").addEventListener("input", () => refreshSlice());
  document.getElementById("slice-field").addEventListener("change", () => refreshSlice());
  document.getElementById("chk-streamlines").addEventListener("change", () => {
    if (state.currentJob) {
      vp.setStreamlines(state.currentJob.streamlines, state.currentJob.ranges, document.getElementById("slice-field").value, document.getElementById("chk-streamlines").checked);
    }
  });
  document.getElementById("chk-xray").addEventListener("change", (e) => vp.setXRay(e.target.checked));
  document.getElementById("chk-probe-mode").addEventListener("change", (e) => { vp.probeMode = e.target.checked; });
  document.getElementById("btn-close-probe").addEventListener("click", () => document.getElementById("probe-hud").classList.add("hidden"));

  // Solver controls
  document.getElementById("sim-fluid").addEventListener("change", updateFluidPreview);
  document.getElementById("sim-temp").addEventListener("change", updateFluidPreview);
  document.getElementById("sim-solar").addEventListener("change", (e) => {
    document.getElementById("solar-fields").classList.toggle("hidden", !e.target.checked);
  });
  document.getElementById("btn-run-sim").addEventListener("click", runSimulation);

  // Reports & Exports
  document.getElementById("btn-copy-report").addEventListener("click", (e) => {
    const txt = state.currentJob?.computations?.report_text || "";
    if (!txt) return;
    navigator.clipboard?.writeText(txt).catch(() => {});
    const orig = e.target.textContent;
    e.target.textContent = "Copied!";
    setTimeout(() => { e.target.textContent = orig; }, 1200);
  });
  document.getElementById("btn-dl-report").addEventListener("click", () => {
    if (state.currentJob) window.location.href = `/api/jobs/${state.currentJob.job_id}/report`;
  });
  document.getElementById("btn-dl-of").addEventListener("click", () => {
    if (state.currentJob) window.location.href = `/api/jobs/${state.currentJob.job_id}/openfoam.zip`;
  });
}

init();
