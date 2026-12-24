"""1D Method-of-Characteristics (MOC) Hydraulic Ram Pump transient water-hammer solver."""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

from backend.fluids import get_fluid_properties
from backend.materials import MaterialRegistry


def _darcy_friction(rho: float, mu: float, diam: float, roughness_m: float, v_abs: float) -> tuple[float, float]:
    re = (rho * max(v_abs, 1e-3) * diam) / max(mu, 1e-7)
    if re < 2300.0:
        return min(0.2, 64.0 / max(re, 50.0)), re
    term = (roughness_m / (3.7 * diam)) + (5.74 / math.pow(re, 0.9))
    f = 0.25 / (math.log10(term) ** 2)
    return f, re


def simulate_ram_pump(params: Dict[str, Any], registry: MaterialRegistry) -> Dict[str, Any]:
    """Run high-resolution 1D MOC water-hammer simulation and return waveforms & computations."""
    hs = max(0.5, float(params.get("hs_m", 2.5)))
    hd = max(hs + 1.0, float(params.get("hd_m", 12.0)))
    ld = max(2.0, float(params.get("ld_m", 12.0)))
    dd_mm = max(15.0, float(params.get("dd_mm", 50.0)))
    dd = dd_mm / 1000.0
    g = max(0.5, float(params.get("g", 9.81)))
    temp_c = float(params.get("temp_c", 24.0))
    mat_key = str(params.get("material_key", "steel_pipe"))
    v_crit = max(0.3, float(params.get("v_crit", 1.20)))
    air_vol_l = max(0.5, float(params.get("air_vol_l", 6.0)))
    duration_s = max(2.0, min(20.0, float(params.get("duration_s", 10.0))))
    unprimed = bool(params.get("unprimed", False))
    fluid_key = str(params.get("fluid_key", "water"))

    fluid = get_fluid_properties(fluid_key, temp_c)
    mat = registry.get(mat_key)
    rho = float(fluid["rho"])
    mu = float(fluid["mu"])
    p_vap = float(fluid["p_vap"])
    kw = float(fluid["bulk_mod"])
    e_mod = max(1.0e8, float(mat["youngs_gpa"]) * 1.0e9)
    rough_m = max(1e-6, float(mat["roughness_mm"]) / 1000.0)
    # Standard wall ratio D/e for steel vs copper vs PVC
    ratio_de = 10.0 if mat_key == "pvc" else (20.0 if mat_key == "copper" else 14.0)
    c = math.sqrt((kw / rho) / (1.0 + (kw / e_mod) * ratio_de))

    n_seg = 24
    dx = ld / n_seg
    dt_moc = dx / c  # Exact Courant = 1
    area = 0.25 * math.pi * dd * dd
    b_imp = c / (g * area)
    p_atm = 101325.0
    gamma = 1.30
    min_head_cav = (p_vap - p_atm) / (rho * g)

    aw_max = 1.05 * area
    ac_max = 0.45 * area
    k_waste_base = 0.78 * aw_max * math.sqrt(2.0 * g)
    k_check = 0.60 * ac_max * math.sqrt(2.0 * g)

    d_del = max(0.015, dd * 0.5)
    a_del = 0.25 * math.pi * d_del * d_del
    l_del = max(hd * 1.4, 8.0)
    r_del = (0.028 * l_del) / (2.0 * g * d_del * a_del * a_del)

    h_arr = np.full(n_seg + 1, hs, dtype=np.float64)
    q_arr = np.zeros(n_seg + 1, dtype=np.float64)
    h_new = np.empty_like(h_arr)
    q_new = np.empty_like(q_arr)

    air_vol0 = air_vol_l / 1000.0
    init_head = hs if unprimed else max(hs, hd * 0.94)
    p_init_abs = p_atm + rho * g * init_head
    air_vol = air_vol0 * math.pow(p_atm / p_init_abs, 1.0 / gamma)
    air_head = init_head

    waste_open = 1.0
    waste_vel = 0.0
    prev_waste_open = 1.0
    q_del = 0.0
    q_waste = 0.0
    q_chk = 0.0
    total_del_l = 0.0
    total_waste_l = 0.0
    cav_events = 0
    beat_times: List[float] = []

    steps = int(min(45000, max(500, math.ceil(duration_s / dt_moc))))
    sample_every = max(1, steps // 360)

    ts: List[float] = []
    p_body_series: List[float] = []
    p_air_series: List[float] = []
    v_drive_series: List[float] = []
    waste_series: List[float] = []
    check_series: List[float] = []
    q_del_series: List[float] = []
    q_waste_series: List[float] = []
    profiles: List[List[float]] = []

    bin_max_p = -1e9
    bin_min_p = 1e9
    peak_p_kpa = rho * g * hs / 1000.0
    min_p_kpa = peak_p_kpa
    last_f = 0.026
    last_re = 50000.0
    mass_in = 0.0
    mass_out = 0.0

    for s in range(steps):
        t_now = (s + 1) * dt_moc
        v_mid = abs(q_arr[n_seg // 2]) / area
        f_darcy, re_now = _darcy_friction(rho, mu, dd, rough_m, v_mid)
        last_f, last_re = f_darcy, re_now
        r_seg = (f_darcy * dx * 1.25) / (2.0 * g * dd * area * area)

        for i in range(1, n_seg):
            cp = h_arr[i - 1] + b_imp * q_arr[i - 1] - r_seg * q_arr[i - 1] * abs(q_arr[i - 1])
            cm = h_arr[i + 1] - b_imp * q_arr[i + 1] + r_seg * q_arr[i + 1] * abs(q_arr[i + 1])
            hi = 0.5 * (cp + cm)
            if hi - hs * (1.0 - i / n_seg) <= min_head_cav:
                cav_events += 1
            h_new[i] = hi
            q_new[i] = 0.5 * (cp - cm) / b_imp

        # Source reservoir BC
        cm0 = h_arr[1] - b_imp * q_arr[1] + r_seg * q_arr[1] * abs(q_arr[1])
        q_est = (hs - cm0) / b_imp
        v0 = q_est / area
        h_loss = 1.5 * v0 * v0 / (2.0 * g) if v0 > 0 else 0.0
        h_new[0] = hs - h_loss
        q_new[0] = (h_new[0] - cm0) / b_imp

        # Downstream pump body junction
        cp_n = h_arr[n_seg - 1] + b_imp * q_arr[n_seg - 1] - r_seg * q_arr[n_seg - 1] * abs(q_arr[n_seg - 1])
        v_drive = q_arr[n_seg] / area
        h_prev = h_arr[n_seg]

        if waste_open > 0.001:
            gap_boost = 1.0 + 2.4 * (1.0 - waste_open)
            drag_ratio = (v_drive / v_crit if v_drive > 0 else 0.0) * gap_boost
            accel = 220.0 * (1.0 - drag_ratio * drag_ratio)
            waste_vel = max(-110.0, min(65.0, waste_vel + accel * dt_moc))
            waste_open = max(0.0, min(1.0, waste_open + waste_vel * dt_moc))
            if waste_open <= 0.001:
                waste_open = 0.0
                waste_vel = 0.0
        else:
            reopen_head = min(hs * 0.72, 1.8)
            if h_prev < reopen_head:
                waste_vel += 480.0 * dt_moc
                waste_open = max(0.0, min(1.0, waste_open + waste_vel * dt_moc))
            else:
                waste_vel = 0.0

        kw_open = k_waste_base * waste_open
        h_crack = air_head + 0.35

        lo = min(min_head_cav - 15.0, cp_n - 5.0)
        hi = max(cp_n, air_head + 10.0) + 5.0
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            qp = (cp_n - mid) / b_imp
            qw = kw_open * math.sqrt(mid) if mid > 0.0 else 0.0
            qc = k_check * math.sqrt(mid - h_crack) if mid > h_crack else 0.0
            if qp - qw - qc > 0.0:
                lo = mid
            else:
                hi = mid
        hn = 0.5 * (lo + hi)
        h_new[n_seg] = hn
        if hn <= min_head_cav:
            cav_events += 1

        q_waste = kw_open * math.sqrt(hn) if hn > 0.0 else 0.0
        q_chk = k_check * math.sqrt(hn - h_crack) if hn > h_crack else 0.0
        q_new[n_seg] = q_waste + q_chk

        dq_del = ((air_head - hd - r_del * q_del * abs(q_del)) * g * a_del) / l_del
        q_del = max(0.0, q_del + dq_del * dt_moc)
        air_vol = max(air_vol0 * 0.08, min(air_vol0 * 0.96, air_vol + (q_del - q_chk) * dt_moc))
        p_air_abs = p_atm * math.pow(air_vol0 / air_vol, gamma)
        air_head = max(0.0, (p_air_abs - p_atm) / (rho * g))

        h_arr[:] = h_new
        q_arr[:] = q_new

        if t_now >= duration_s * 0.25:
            mass_in += q_arr[0] * dt_moc
            mass_out += (q_waste + q_chk) * dt_moc
            total_del_l += q_del * dt_moc * 1000.0
            total_waste_l += q_waste * dt_moc * 1000.0

        p_body_kpa = (rho * g * hn) / 1000.0
        bin_max_p = max(bin_max_p, p_body_kpa)
        bin_min_p = min(bin_min_p, p_body_kpa)
        peak_p_kpa = max(peak_p_kpa, p_body_kpa)
        min_p_kpa = min(min_p_kpa, p_body_kpa)

        if prev_waste_open > 0.25 and waste_open <= 0.25:
            beat_times.append(t_now)
        prev_waste_open = waste_open

        if (s + 1) % sample_every == 0 or s == steps - 1:
            ts.append(round(t_now, 4))
            p_plot = bin_max_p if abs(bin_max_p) > abs(bin_min_p) else bin_min_p
            p_body_series.append(round(p_plot, 2))
            p_air_series.append(round((rho * g * air_head) / 1000.0, 2))
            v_drive_series.append(round(q_arr[n_seg] / area, 3))
            waste_series.append(round(waste_open, 3))
            check_series.append(round(min(1.0, q_chk / max(1e-6, area * 1.2)), 3))
            q_del_series.append(round(q_del * 60000.0, 2))
            q_waste_series.append(round(q_waste * 60000.0, 2))
            if len(profiles) < 120 and (s + 1) % (sample_every * 3) == 0:
                profiles.append([round((rho * g * float(hv)) / 1000.0, 1) for hv in h_arr])
            bin_max_p = -1e9
            bin_min_p = 1e9

    eff_window_s = max(0.5, duration_s * 0.75)
    avg_q_del_lpm = (total_del_l / eff_window_s) * 60.0
    avg_q_waste_lpm = (total_waste_l / eff_window_s) * 60.0
    q_tot_m3s = (avg_q_del_lpm + avg_q_waste_lpm) / 60000.0
    q_del_m3s = avg_q_del_lpm / 60000.0
    q_waste_m3s = avg_q_waste_lpm / 60000.0

    p_in_w = rho * g * q_tot_m3s * hs
    p_out_w = rho * g * q_del_m3s * hd
    eff_d = min(95.0, (q_del_m3s * hd) / (q_tot_m3s * hs) * 100.0) if q_tot_m3s > 1e-7 else 0.0
    eff_r = min(95.0, (q_del_m3s * max(0.0, hd - hs)) / (q_waste_m3s * hs) * 100.0) if q_waste_m3s > 1e-7 else 0.0
    bpm = 0.0
    if len(beat_times) >= 2:
        bpm = 60.0 / max(0.05, (beat_times[-1] - beat_times[0]) / (len(beat_times) - 1))

    dp_joukowsky_kpa = (rho * c * v_crit) / 1000.0
    f_crit, re_crit = _darcy_friction(rho, mu, dd, rough_m, v_crit)
    hf_m = f_crit * (ld / dd) * (v_crit * v_crit) / (2.0 * g)
    mass_err_pct = abs(mass_in - mass_out) / max(1e-9, mass_in) * 100.0
    p_min_abs_kpa = max(p_vap / 1000.0, p_atm / 1000.0 + min_p_kpa)
    cav_margin_kpa = p_min_abs_kpa - p_vap / 1000.0

    summary = {
        "wave_speed_ms": round(c, 1),
        "wave_period_ms": round((2.0 * ld / c) * 1000.0, 2),
        "dp_joukowsky_kpa": round(dp_joukowsky_kpa, 1),
        "peak_pressure_kpa": round(peak_p_kpa, 1),
        "min_pressure_kpa": round(min_p_kpa, 1),
        "final_air_head_m": round(air_head, 2),
        "final_air_kpa": round((rho * g * air_head) / 1000.0, 1),
        "final_air_pct": round((air_vol / air_vol0) * 100.0, 1),
        "avg_q_del_lpm": round(avg_q_del_lpm, 2),
        "avg_q_waste_lpm": round(avg_q_waste_lpm, 2),
        "daily_yield_l": round(avg_q_del_lpm * 1440.0, 0),
        "beats_per_min": round(bpm, 1),
        "power_in_w": round(p_in_w, 2),
        "power_out_w": round(p_out_w, 2),
        "eff_daubuisson_pct": round(eff_d, 1),
        "eff_rankine_pct": round(eff_r, 1),
        "reynolds": round(re_crit, 0),
        "darcy_f": round(f_crit, 4),
        "head_loss_m": round(hf_m, 3),
        "static_supply_kpa": round((rho * g * hs) / 1000.0, 2),
        "static_delivery_kpa": round((rho * g * hd) / 1000.0, 2),
        "cavitation_detected": cav_events > 0,
        "cavitation_events": int(cav_events),
        "cav_margin_kpa": round(cav_margin_kpa, 2),
        "mass_error_pct": round(mass_err_pct, 4),
        "fluid": fluid,
        "material": {"key": mat["key"], "name": mat["name"], "youngs_gpa": mat["youngs_gpa"], "roughness_mm": mat["roughness_mm"]},
        "params": {"hs_m": hs, "hd_m": hd, "ld_m": ld, "dd_mm": dd_mm, "g": g, "v_crit": v_crit, "air_vol_l": air_vol_l},
    }

    report = "\n".join([
        "=== AEROHYDRO ENGINEERING REPORT: 1D MOC HYDRAULIC RAM PUMP ===",
        f"Fluid: {fluid['name']} @ {temp_c:.1f} °C (ρ={rho:.2f} kg/m³, μ={mu*1000:.3f} mPa·s, P_vap={p_vap/1000:.2f} kPa)",
        f"Drive Pipe: {mat['name']} (E={mat['youngs_gpa']} GPa, ε={mat['roughness_mm']} mm) | L={ld:.1f} m | D={dd_mm:.0f} mm",
        f"Heads: H_s={hs:.2f} m -> H_d={hd:.2f} m (Lift Ratio {hd/hs:.2f}×) | g={g:.2f} m/s²",
        "",
        "1. HYDROSTATICS & PIPE FRICTION",
        f"   P_supply = ρ·g·H_s = {summary['static_supply_kpa']:.2f} kPa | P_delivery = {summary['static_delivery_kpa']:.2f} kPa",
        f"   Re_crit  = {summary['reynolds']:,.0f} | Darcy f = {summary['darcy_f']:.4f} | Head loss h_f = {summary['head_loss_m']:.3f} m",
        "",
        "2. WATER-HAMMER PHYSICS (KORTEWEG & JOUKOWSKY)",
        f"   Wave speed c = {summary['wave_speed_ms']:.1f} m/s | Period 2L/c = {summary['wave_period_ms']:.2f} ms",
        f"   Joukowsky ΔP = ρ·c·v_crit = {summary['dp_joukowsky_kpa']:.1f} kPa | Simulated Peak = {summary['peak_pressure_kpa']:.1f} kPa",
        f"   Cavitation margin = {summary['cav_margin_kpa']:.2f} kPa | Events = {summary['cavitation_events']} | Mass Error = {summary['mass_error_pct']:.4f}%",
        "",
        "3. POWER, EFFICIENCY & DAILY YIELD",
        f"   Cadence = {summary['beats_per_min']:.1f} beats/min | Q_del = {summary['avg_q_del_lpm']:.2f} L/min | Q_waste = {summary['avg_q_waste_lpm']:.2f} L/min",
        f"   P_in = {summary['power_in_w']:.2f} W | P_out = {summary['power_out_w']:.2f} W",
        f"   η_D'Aubuisson = {summary['eff_daubuisson_pct']:.1f}% | η_Rankine = {summary['eff_rankine_pct']:.1f}%",
        f"   Estimated 24h Yield = {summary['daily_yield_l']:,.0f} L/day ({summary['daily_yield_l']/1000:.2f} m³/day)",
    ])

    return {
        "summary": summary,
        "report": report,
        "series": {
            "t": ts,
            "p_body_kpa": p_body_series,
            "p_air_kpa": p_air_series,
            "v_drive": v_drive_series,
            "waste_open": waste_series,
            "check_open": check_series,
            "q_del_lpm": q_del_series,
            "q_waste_lpm": q_waste_series,
        },
        "profiles": profiles,
    }
