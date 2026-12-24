export class RamPumpUI {
  constructor() {
    this.data = null;
    this.animIdx = 0;
    this.active = false;
    this._bind();
    this._startLoop();
  }

  _bind() {
    document.getElementById("btn-ram-run").addEventListener("click", () => this.run());
    document.getElementById("btn-ram-copy").addEventListener("click", (e) => {
      if (!this.data) return;
      navigator.clipboard?.writeText(this.data.report).catch(() => {});
      const orig = e.target.textContent;
      e.target.textContent = "Copied!";
      setTimeout(() => { e.target.textContent = orig; }, 1200);
    });
  }

  setActive(flag) {
    this.active = flag;
    if (flag && !this.data) this.run();
  }

  async run() {
    const btn = document.getElementById("btn-ram-run");
    btn.disabled = true;
    btn.textContent = "Solving 1D MOC...";
    try {
      const payload = {
        hs_m: parseFloat(document.getElementById("rp-hs").value) || 2.5,
        hd_m: parseFloat(document.getElementById("rp-hd").value) || 12.0,
        ld_m: parseFloat(document.getElementById("rp-ld").value) || 12.0,
        dd_mm: parseFloat(document.getElementById("rp-dd").value) || 50,
        material_key: document.getElementById("rp-mat").value || "steel_pipe",
        temp_c: parseFloat(document.getElementById("rp-tw").value) || 24,
        g: parseFloat(document.getElementById("rp-g").value) || 9.81,
        v_crit: parseFloat(document.getElementById("rp-vcrit").value) || 1.2,
        air_vol_l: parseFloat(document.getElementById("rp-air").value) || 6.0,
        duration_s: parseFloat(document.getElementById("rp-dur").value) || 10.0,
        unprimed: document.getElementById("rp-unprimed").checked,
      };
      const res = await fetch("/api/rampump/simulate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(await res.text());
      this.data = await res.json();
      this.animIdx = 0;
      this._updateSummary();
      this._drawScope();
    } catch (err) {
      document.getElementById("ram-report").textContent = `Error: ${err.message}`;
    } finally {
      btn.disabled = false;
      btn.textContent = "Solve Ram Pump Transient";
    }
  }

  _updateSummary() {
    const s = this.data.summary;
    document.getElementById("rm-peak").textContent = `${s.peak_pressure_kpa.toFixed(1)} kPa`;
    document.getElementById("rm-jouk").textContent = `Joukowsky ${s.dp_joukowsky_kpa.toFixed(0)} kPa`;
    document.getElementById("rm-airp").textContent = `${s.final_air_kpa.toFixed(1)} kPa`;
    document.getElementById("rm-airv").textContent = `Air pocket ${s.final_air_pct.toFixed(0)}%`;
    document.getElementById("rm-qdel").textContent = `${s.avg_q_del_lpm.toFixed(1)} L/min`;
    document.getElementById("rm-yield").textContent = `${Math.round(s.daily_yield_l).toLocaleString()} L/day`;
    document.getElementById("rm-qw").textContent = `${s.avg_q_waste_lpm.toFixed(1)} L/min`;
    document.getElementById("rm-bpm").textContent = `${s.beats_per_min.toFixed(0)} beats/min`;
    document.getElementById("rm-eff").textContent = `${s.eff_daubuisson_pct.toFixed(1)}%`;
    document.getElementById("rm-effr").textContent = `Rankine ${s.eff_rankine_pct.toFixed(1)}%`;
    document.getElementById("rm-wave").textContent = `${s.wave_speed_ms.toFixed(0)} m/s`;
    document.getElementById("rm-re").textContent = `Re ${Math.round(s.reynolds).toLocaleString()} · Err ${s.mass_error_pct.toFixed(2)}%`;
    document.getElementById("ram-report").textContent = this.data.report;
    document.getElementById("ram-cav-pill").classList.toggle("hidden", !s.cavitation_detected);
  }

  _startLoop() {
    const step = () => {
      requestAnimationFrame(step);
      if (!this.active || !this.data) return;
      this.animIdx = (this.animIdx + 1) % Math.max(1, this.data.series.t.length);
      this._drawSchematic();
    };
    requestAnimationFrame(step);
  }

  _drawSchematic() {
    const canvas = document.getElementById("ram-canvas");
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    if (canvas.width !== Math.round(rect.width * dpr) || canvas.height !== Math.round(rect.height * dpr)) {
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    const isLight = document.documentElement.dataset.theme === "light";
    const fg = isLight ? "#0f172a" : "#e2e8f0";
    const muted = isLight ? "#475569" : "#94a3b8";

    ctx.clearRect(0, 0, W, H);
    const ser = this.data.series;
    const s = this.data.summary;
    const idx = this.animIdx;
    const pNow = ser.p_body_kpa[idx] ?? 0;
    const pAir = ser.p_air_kpa[idx] ?? 0;
    const wOpen = ser.waste_open[idx] ?? 0;
    const cOpen = ser.check_open[idx] ?? 0;
    const profs = this.data.profiles || [];
    const prof = profs.length ? profs[Math.floor((idx / ser.t.length) * profs.length)] : null;

    const srcX = W * 0.06, srcY = H * 0.34, srcW = W * 0.13, srcH = H * 0.25;
    const pumpX = W * 0.56, pumpY = H * 0.72;
    const delX = W * 0.81, delY = H * 0.14, delW = W * 0.13, delH = H * 0.22;

    // Source tank
    ctx.fillStyle = "rgba(14, 165, 233, 0.72)";
    ctx.fillRect(srcX + 2, srcY + 18, srcW - 4, srcH - 20);
    ctx.strokeStyle = fg; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(srcX, srcY); ctx.lineTo(srcX, srcY + srcH); ctx.lineTo(srcX + srcW, srcY + srcH); ctx.lineTo(srcX + srcW, srcY); ctx.stroke();
    ctx.fillStyle = fg; ctx.font = "600 12px sans-serif";
    ctx.fillText(`Source (Hs=${s.params.hs_m}m)`, srcX, srcY - 8);

    // Sloped drive pipe colored by real MOC pressure profile
    const px0 = srcX + srcW, py0 = srcY + srcH - 16;
    const px1 = pumpX - 36, py1 = pumpY;
    const pScale = Math.max(120, s.peak_pressure_kpa);
    ctx.lineCap = "butt";
    ctx.strokeStyle = "#64748b"; ctx.lineWidth = 26;
    ctx.beginPath(); ctx.moveTo(px0, py0); ctx.lineTo(px1, py1); ctx.stroke();

    const nSeg = prof ? prof.length - 1 : 20;
    for (let i = 0; i < nSeg; i++) {
      const f0 = i / nSeg, f1 = (i + 1) / nSeg;
      const pv = prof ? prof[i] : pNow;
      const t = Math.max(0, Math.min(1, pv / pScale));
      ctx.strokeStyle = pv < 0
        ? "#2563eb"
        : `rgb(${Math.round(14 + t * 226)}, ${Math.round(165 - t * 95)}, ${Math.round(233 - t * 195)})`;
      ctx.lineWidth = 18;
      ctx.beginPath();
      ctx.moveTo(px0 + (px1 - px0) * f0, py0 + (py1 - py0) * f0);
      ctx.lineTo(px0 + (px1 - px0) * f1, py0 + (py1 - py0) * f1);
      ctx.stroke();
    }

    // Pump body
    const bT = Math.max(0, Math.min(1, pNow / pScale));
    ctx.fillStyle = pNow < 0 ? "#2563eb" : `rgb(${Math.round(14 + bT * 226)}, ${Math.round(165 - bT * 95)}, ${Math.round(233 - bT * 195)})`;
    ctx.fillRect(pumpX - 36, pumpY - 20, 120, 40);
    ctx.strokeStyle = fg; ctx.lineWidth = 2.5;
    ctx.strokeRect(pumpX - 36, pumpY - 20, 120, 40);

    // Waste valve
    const wvX = pumpX + 62;
    ctx.fillStyle = wOpen > 0.25 ? "#22d3ee" : "#f97316";
    ctx.fillRect(wvX - 15, pumpY - 20 + wOpen * 15, 30, 7);
    ctx.fillStyle = fg; ctx.font = "600 11.5px sans-serif";
    ctx.fillText(wOpen > 0.25 ? "Waste: OPEN" : "Waste: SHUT", wvX - 32, pumpY + 38);

    // Air chamber
    const acX = pumpX + 4, acW = 64, acH = 115, acBot = pumpY - 22, acTop = acBot - acH;
    const airFrac = Math.max(0.15, Math.min(0.9, s.final_air_pct / 100));
    const wl = acTop + acH * airFrac;
    ctx.save();
    ctx.beginPath(); ctx.roundRect(acX - acW / 2, acTop, acW, acH, [24, 24, 4, 4]); ctx.clip();
    ctx.fillStyle = "rgba(250, 204, 21, 0.35)"; ctx.fillRect(acX - acW / 2, acTop, acW, wl - acTop);
    ctx.fillStyle = "rgba(14, 165, 233, 0.85)"; ctx.fillRect(acX - acW / 2, wl, acW, acBot - wl);
    ctx.restore();
    ctx.strokeStyle = fg; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.roundRect(acX - acW / 2, acTop, acW, acH, [24, 24, 4, 4]); ctx.stroke();

    // Check valve bar
    ctx.fillStyle = cOpen > 0.08 ? "#10b981" : "#94a3b8";
    ctx.fillRect(acX - 14, acBot - 4 - cOpen * 10, 28, 6);

    // Delivery pipe & tank
    ctx.strokeStyle = "#64748b"; ctx.lineWidth = 10; ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(acX + acW / 2, acBot - 16); ctx.lineTo(delX - 18, acBot - 16); ctx.lineTo(delX - 18, delY + 24); ctx.lineTo(delX + 10, delY + 24); ctx.stroke();
    ctx.strokeStyle = "#0ea5e9"; ctx.lineWidth = 5; ctx.stroke();

    ctx.fillStyle = "rgba(14, 165, 233, 0.78)";
    ctx.fillRect(delX + 2, delY + delH * 0.4, delW - 4, delH * 0.6 - 2);
    ctx.strokeStyle = fg; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.moveTo(delX, delY); ctx.lineTo(delX, delY + delH); ctx.lineTo(delX + delW, delY + delH); ctx.lineTo(delX + delW, delY); ctx.stroke();
    ctx.fillStyle = fg; ctx.font = "600 12px sans-serif";
    ctx.fillText(`Elevated Tank (Hd=${s.params.hd_m}m)`, delX - 24, delY - 8);

    // Live readout text
    ctx.fillStyle = muted; ctx.font = "12px ui-monospace, monospace";
    ctx.fillText(`t = ${ser.t[idx].toFixed(2)}s | P_body = ${pNow.toFixed(1)} kPa | P_air = ${pAir.toFixed(1)} kPa | v = ${ser.v_drive[idx].toFixed(2)} m/s`, 16, H - 14);
    ctx.restore();
  }

  _drawScope() {
    const canvas = document.getElementById("ram-scope");
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);
    const W = rect.width, H = rect.height;
    const ser = this.data.series;
    const padL = 44, padR = 36, padT = 10, padB = 20;
    const pw = W - padL - padR, ph = H - padT - padB;
    const pMax = Math.max(150, ...ser.p_body_kpa) * 1.08;
    const pMin = Math.min(-30, ...ser.p_body_kpa) - 10;
    const vMax = Math.max(2.0, ...ser.v_drive) * 1.15;
    const vMin = Math.min(-0.5, ...ser.v_drive);

    const isLight = document.documentElement.dataset.theme === "light";
    ctx.strokeStyle = isLight ? "#cbd5e1" : "#263449";
    ctx.fillStyle = isLight ? "#475569" : "#94a3b8";
    ctx.font = "11px ui-monospace, monospace";
    for (let k = 0; k <= 4; k++) {
      const f = k / 4;
      const y = padT + ph * (1 - f);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
      ctx.fillText(`${Math.round(pMin + (pMax - pMin) * f)}`, 4, y + 3.5);
      ctx.fillText(`${(vMin + (vMax - vMin) * f).toFixed(1)}`, W - padR + 4, y + 3.5);
    }

    const plot = (arr, mn, mx, col, lw) => {
      ctx.strokeStyle = col; ctx.lineWidth = lw;
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = padL + (i / Math.max(1, arr.length - 1)) * pw;
        const y = padT + ph * (1 - (arr[i] - mn) / Math.max(1e-5, mx - mn));
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      }
      ctx.stroke();
    };
    plot(ser.v_drive, vMin, vMax, "#22c55e", 1.5);
    plot(ser.p_air_kpa, pMin, pMax, "#38bdf8", 1.8);
    plot(ser.p_body_kpa, pMin, pMax, "#f97316", 1.8);
    ctx.restore();
  }
}
