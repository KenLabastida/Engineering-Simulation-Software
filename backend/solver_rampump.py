"""1D Method-of-Characteristics (MOC) Hydraulic Ram Pump transient water-hammer solver."""

from __future__ import annotations

import math
from typing import Any, Dict

import numpy as np

from numba import njit

from backend.fluids import get_fluid_properties
from backend.materials import MaterialRegistry


@njit(cache=True)
def _darcy_friction(rho: float, mu: float, diam: float, roughness_m: float, v_abs: float):
    re = (rho * max(v_abs, 1e-3) * diam) / max(mu, 1e-7)
    if re < 2300.0:
        return min(0.2, 64.0 / max(re, 50.0)), re
    term = (roughness_m / (3.7 * diam)) + (5.74 / math.pow(re, 0.9))
    f = 0.25 / (math.log10(term) ** 2)
    return f, re


@njit(cache=True)
def _march(steps, sample_every, n, dt, dx, area, dd, rough, rho, mu, g, B, hs, hd, h_vap,
           k_waste, k_check, v_crit, a_del, l_del, r_del, air0, init_head, gamma, t_skip):
    """Method of characteristics with vapour pockets (discrete vapour cavity model).

    Pressure cannot fall below the vapour pressure: a pocket opens instead, and water hammer
    follows when it closes.
    """
    p_atm = 101325.0
    h = np.full(n + 1, hs); qu = np.zeros(n + 1); qd = np.zeros(n + 1)
    h2 = h.copy(); qu2 = qu.copy(); qd2 = qd.copy()
    cav = np.zeros(n + 1); z = hs * (1.0 - np.arange(n + 1) / n)
    air = air0 * (p_atm / (p_atm + rho * g * init_head)) ** (1.0 / gamma)
    air_head = init_head
    opening = 1.0; vel = 0.0; prev = 1.0; q_del = 0.0; q_w = 0.0; q_c = 0.0
    peak = rho * g * hs / 1000.0; low = peak
    m_in = m_out = d_l = w_l = window = cav_max = cav0 = 0.0
    events = 0; nb = 0; ns = 0; started = False
    beats = np.zeros(20000); cap = steps // sample_every + 2
    ser = np.zeros((cap, 8)); prof = np.zeros((cap, n + 1))
    bmax = -1e9; bmin = 1e9
    for s in range(steps):
        t = (s + 1) * dt
        # 25% allowance on pipe friction for fittings, as in the first version
        f, _ = _darcy_friction(rho, mu, dd, rough, abs(qu[n // 2]) / area)
        R = 1.25 * f * dx / (2.0 * g * dd * area * area)
        for i in range(1, n):
            cp = h[i - 1] + B * qd[i - 1] - R * qd[i - 1] * abs(qd[i - 1])
            cm = h[i + 1] - B * qu[i + 1] + R * qu[i + 1] * abs(qu[i + 1])
            hv = h_vap + z[i]
            hi = 0.5 * (cp + cm)
            if cav[i] > 0.0 or hi < hv:
                a = (cp - hv) / B; b = (hv - cm) / B
                cav[i] += (b - a) * dt
                if cav[i] > 0.0:
                    h2[i] = hv; qu2[i] = a; qd2[i] = b; events += 1
                    continue
                cav[i] = 0.0
            h2[i] = hi; qu2[i] = qd2[i] = (cp - cm) / (2.0 * B)
        cm = h[1] - B * qu[1] + R * qu[1] * abs(qu[1])
        v0 = (hs - cm) / B / area
        h2[0] = hs - (1.5 * v0 * v0 / (2.0 * g) if v0 > 0 else 0.0)
        qu2[0] = qd2[0] = (h2[0] - cm) / B

        cp = h[n - 1] + B * qd[n - 1] - R * qd[n - 1] * abs(qd[n - 1])
        v_drive = qu[n] / area
        if opening > 0.001:
            drag = max(v_drive, 0.0) / v_crit * (1.0 + 2.4 * (1.0 - opening))
            vel = max(-110.0, min(65.0, vel + 220.0 * (1.0 - drag * drag) * dt))
            opening = max(0.0, min(1.0, opening + vel * dt))
            if opening <= 0.001:
                opening = 0.0; vel = 0.0
        elif h[n] < min(hs * 0.72, 1.8):
            vel += 480.0 * dt
            opening = max(0.0, min(1.0, opening + vel * dt))
        else:
            vel = 0.0
        kw = k_waste * opening; crack = air_head + 0.35
        lo = min(h_vap - 15.0, cp - 5.0); hi = max(cp, air_head + 10.0) + 5.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            q = (cp - mid) / B
            if mid > 0.0: q -= kw * math.sqrt(mid)
            if mid > crack: q -= k_check * math.sqrt(mid - crack)
            if q > 0.0: lo = mid
            else: hi = mid
        hn = 0.5 * (lo + hi)
        if cav[n] > 0.0 or hn < h_vap:
            cav[n] -= (cp - h_vap) / B * dt
            if cav[n] > 0.0:
                hn = h_vap; events += 1
            else:
                cav[n] = 0.0
        h2[n] = hn
        q_w = kw * math.sqrt(hn) if hn > 0.0 else 0.0
        q_c = k_check * math.sqrt(hn - crack) if hn > crack else 0.0
        qu2[n] = (cp - hn) / B; qd2[n] = q_w + q_c

        q_del = max(0.0, q_del + (air_head - hd - r_del * q_del * abs(q_del)) * g * a_del / l_del * dt)
        air = max(air0 * 0.02, min(air0 * 0.999, air + (q_del - q_c) * dt))
        air_head = max(0.0, (p_atm * (air0 / air) ** gamma - p_atm) / (rho * g))
        h, h2 = h2, h; qu, qu2 = qu2, qu; qd, qd2 = qd2, qd
        tot = cav.sum()
        cav_max = max(cav_max, tot)
        if t >= t_skip:
            if not started:
                started = True; cav0 = tot
            m_in += qd[0] * dt; m_out += (q_w + q_c) * dt
            d_l += q_del * dt * 1000.0; w_l += q_w * dt * 1000.0; window += dt
        pk = rho * g * hn / 1000.0
        bmax = max(bmax, pk); bmin = min(bmin, pk); peak = max(peak, pk); low = min(low, pk)
        if prev > 0.25 and opening <= 0.25 and nb < beats.size:
            beats[nb] = t; nb += 1
        prev = opening
        if (s + 1) % sample_every == 0 or s == steps - 1:
            ser[ns, 0] = t; ser[ns, 1] = bmax if abs(bmax) > abs(bmin) else bmin
            ser[ns, 2] = rho * g * air_head / 1000.0; ser[ns, 3] = qu[n] / area; ser[ns, 4] = opening
            ser[ns, 5] = min(1.0, q_c / (area * 1.2)); ser[ns, 6] = q_del * 60000.0; ser[ns, 7] = q_w * 60000.0
            for i in range(n + 1): prof[ns, i] = rho * g * h[i] / 1000.0
            ns += 1; bmax = -1e9; bmin = 1e9
    m_out += cav0 - cav.sum()  # water displaced by vapour pockets
    head = np.array([ns, peak, low, m_in, m_out, d_l, w_l, air_head, air, events, cav_max * 1e6, window, nb], dtype=np.float64)
    return head, beats, ser, prof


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

    air_vol0 = air_vol_l / 1000.0
    init_head = hs if unprimed else max(hs, hd * 0.94)
    steps = int(max(500, math.ceil(duration_s / dt_moc)))
    sample_every = max(1, steps // 360)
    r = _march(steps, sample_every, n_seg, dt_moc, dx, area, dd, rough_m, rho, mu, g, b_imp, hs, hd, min_head_cav,
               k_waste_base, k_check, v_crit, a_del, l_del, r_del, air_vol0, init_head, gamma, duration_s * 0.25)
    n_s = int(r[0][0])
    peak_p_kpa, min_p_kpa, mass_in, mass_out, total_del_l, total_waste_l, air_head, air_vol, cav_events, cav_max_ml, window = r[0][1:12].tolist()
    beat_times = r[1][: int(r[0][12])].tolist()
    t_s, p_body, p_air, v_dr, w_o, c_o, q_d, q_w = (col for col in r[2][:n_s].T)
    ts = [round(float(x), 4) for x in t_s]
    p_body_series = [round(float(x), 2) for x in p_body]
    p_air_series = [round(float(x), 2) for x in p_air]
    v_drive_series = [round(float(x), 3) for x in v_dr]
    waste_series = [round(float(x), 3) for x in w_o]
    check_series = [round(float(x), 3) for x in c_o]
    q_del_series = [round(float(x), 2) for x in q_d]
    q_waste_series = [round(float(x), 2) for x in q_w]
    profiles = [[round(float(x), 1) for x in row] for row in r[3][2:n_s:3]]

    eff_window_s = max(1e-6, window)  # the time actually simulated after start-up
    avg_q_del_lpm = (total_del_l / eff_window_s) * 60.0
    avg_q_waste_lpm = (total_waste_l / eff_window_s) * 60.0
    q_tot_m3s = (avg_q_del_lpm + avg_q_waste_lpm) / 60000.0
    q_del_m3s = avg_q_del_lpm / 60000.0
    q_waste_m3s = avg_q_waste_lpm / 60000.0

    p_in_w = rho * g * q_tot_m3s * hs
    p_out_w = rho * g * q_del_m3s * hd
    eff_d = (q_del_m3s * hd) / (q_tot_m3s * hs) * 100.0 if q_tot_m3s > 1e-7 else 0.0
    eff_r = (q_del_m3s * max(0.0, hd - hs)) / (q_waste_m3s * hs) * 100.0 if q_waste_m3s > 1e-7 else 0.0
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
        "vapour_pocket_ml": round(float(cav_max_ml), 2),
        "simulated_s": round(steps * dt_moc, 2),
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
