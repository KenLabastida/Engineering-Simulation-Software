"""Unified engineering computation sheets, metrics, and report formatters for 3D CFD/CHT & OpenFOAM."""

from __future__ import annotations

import math
from typing import Any, Dict, List


def build_engineering_computations(
    proj: Dict[str, Any],
    engine: str,
    flow_mode: str,
    fluid: Dict[str, Any],
    env: Dict[str, Any],
    grid_shape: tuple[int, int, int],
    field_stats: Dict[str, Any],
    part_results: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble structured computation cards and plain-text engineering report."""
    rho = float(fluid["rho"])
    mu = float(fluid["mu"])
    nu = float(fluid["nu"])
    cp = float(fluid["cp"])
    p_vap = float(fluid["p_vap"])
    beta = float(fluid["beta"])
    g = float(env.get("gravity", 9.81))
    t_amb = float(env.get("temp_c", 27.0))
    inlet_speed = float(env.get("flow_speed_ms", 2.5))
    solar_on = bool(env.get("solar_enabled", False))
    i_dni = float(field_stats.get("solar_irradiance_wm2", 0.0))

    sx, sy, sz = proj.get("size_m", [1.0, 1.0, 1.0])
    lc = max(0.05, float(field_stats.get("char_length_m", max(sx, sy, sz))))
    v_max = float(field_stats.get("v_max", 0.0))
    v_mean = float(field_stats.get("v_mean", 0.0))
    v_ref = max(v_mean, inlet_speed, 0.01)

    reynolds = (rho * v_ref * lc) / max(mu, 1e-8)
    regime = "Laminar" if reynolds < 2300 else ("Transitional" if reynolds < 4000 else "Turbulent")
    p_dyn = 0.5 * rho * v_ref * v_ref
    p_min = float(field_stats.get("p_min", 0.0))
    p_max = float(field_stats.get("p_max", 0.0))
    dp_pa = float(field_stats.get("delta_p_pa", max(0.0, p_max - p_min)))
    p_abs_min = max(0.0, 101325.0 + p_min)
    cav_margin_kpa = (p_abs_min - p_vap) / 1000.0 if fluid["key"] in ("water", "oil", "custom") else None

    q_in = float(field_stats.get("q_in_m3s", 0.0))
    q_out = float(field_stats.get("q_out_m3s", q_in))
    m_dot = rho * max(q_in, q_out)
    mass_err_pct = abs(q_in - q_out) / max(1e-9, q_in) * 100.0 if q_in > 1e-8 else 0.0
    hyd_power_w = abs(dp_pa * max(q_in, q_out))

    fx = float(field_stats.get("force_x_n", 0.0))
    fy = float(field_stats.get("force_y_n", 0.0))
    fz = float(field_stats.get("force_z_n", 0.0))
    a_front = max(0.01, float(field_stats.get("frontal_area_m2", sy * sz)))
    cd = abs(fx) / max(1e-6, 0.5 * rho * max(inlet_speed, 0.1) ** 2 * a_front) if flow_mode == "external" else 0.0

    t_fluid_avg = float(field_stats.get("t_fluid_avg", t_amb))
    t_solid_peak = float(field_stats.get("t_solid_peak", t_amb))
    t_solid_avg = float(field_stats.get("t_solid_avg", t_amb))
    solar_absorbed_w = float(field_stats.get("solar_absorbed_w", 0.0))
    cond_load_w = float(field_stats.get("conductive_load_w", 0.0))
    dt_fluid = t_fluid_avg - t_amb
    buoy_accel = g * beta * dt_fluid
    q_vent_w = m_dot * cp * dt_fluid

    nx, ny, nz = grid_shape
    engine_label = "OpenFOAM 1912 (FVM RANS k-ω SST)" if engine == "openfoam" else "Built-in 3D Coupled NS + CHT (Numba JIT)"

    cards = {
        "engine_label": engine_label,
        "grid_cells": int(nx * ny * nz),
        "grid_shape": [nx, ny, nz],
        "fluid": {
            "name": fluid["name"],
            "rho": round(rho, 3),
            "mu": mu,
            "nu": nu,
            "cp": round(cp, 1),
            "p_vap_kpa": round(p_vap / 1000.0, 2),
            "reynolds": round(reynolds, 0),
            "regime": regime,
            "char_length_m": round(lc, 3),
            "v_mean_ms": round(v_mean, 3),
            "v_max_ms": round(v_max, 3),
            "p_dyn_pa": round(p_dyn, 2),
            "cav_margin_kpa": round(cav_margin_kpa, 1) if cav_margin_kpa is not None else None,
        },
        "pressure_forces": {
            "p_min_pa": round(p_min, 2),
            "p_max_pa": round(p_max, 2),
            "delta_p_pa": round(dp_pa, 2),
            "q_in_m3s": round(q_in, 5),
            "q_in_lpm": round(q_in * 60000.0, 2),
            "q_out_m3s": round(q_out, 5),
            "m_dot_kgs": round(m_dot, 4),
            "mass_err_pct": round(mass_err_pct, 2),
            "power_w": round(hyd_power_w, 2),
            "fx_n": round(fx, 3),
            "fy_n": round(fy, 3),
            "fz_n": round(fz, 3),
            "cd": round(cd, 3),
            "frontal_area_m2": round(a_front, 3),
        },
        "thermal": {
            "enabled": bool(env.get("thermal_enabled", True)) and engine != "openfoam",
            "solar_enabled": solar_on and engine != "openfoam",
            "i_dni_wm2": round(i_dni, 1),
            "t_amb_c": round(t_amb, 2),
            "t_fluid_avg_c": round(t_fluid_avg, 2),
            "t_solid_avg_c": round(t_solid_avg, 2),
            "t_solid_peak_c": round(t_solid_peak, 2),
            "solar_absorbed_w": round(solar_absorbed_w, 1),
            "conductive_load_w": round(cond_load_w, 1),
            "buoy_accel_ms2": round(buoy_accel, 5),
            "q_vent_w": round(q_vent_w, 1),
        },
    }

    part_lines = []
    for pr in part_results:
        part_lines.append(
            f"   - {pr['name'][:24].ljust(24)} | {pr['material_name'][:20].ljust(20)} | "
            f"{pr['role'].ljust(6)} | k={pr['k']:<6} | α={pr['absorb']:.2f} | "
            f"T_pk={pr['t_peak_c']:>5.1f}°C | P_avg={pr['p_avg_pa']:>7.1f} Pa | Vol={pr['volume_m3']:.3f} m³"
        )

    report_lines = [
        "================================================================================",
        "AEROHYDRO 3D ENGINEERING COMPUTATION SHEET",
        "================================================================================",
        f"Project: {proj['name']} ({proj['source_filename']})",
        f"Solver : {engine_label} | Mode: {flow_mode.upper()} | Grid: {nx}×{ny}×{nz} ({nx*ny*nz:,} cells)",
        f"Model  : {sx:.2f} m × {sy:.2f} m × {sz:.2f} m | Parts: {len(proj['parts'])}",
        "",
        "1. FLUID PROPERTIES & FLOW REGIME",
        f"   Fluid          : {fluid['name']} @ {t_amb:.1f} °C",
        f"   Density ρ      : {rho:.3f} kg/m³ | Viscosity μ : {mu:.4e} Pa·s | ν : {nu:.4e} m²/s",
        f"   Velocity       : v_mean = {v_mean:.3f} m/s | v_peak = {v_max:.3f} m/s (inlet = {inlet_speed:.2f} m/s)",
        f"   Reynolds Re    : ρ·v·L_c/μ = {reynolds:,.0f} ({regime}, L_c = {lc:.2f} m)",
        f"   Dynamic Press  : ½·ρ·v² = {p_dyn:.2f} Pa",
    ]
    if cav_margin_kpa is not None:
        report_lines.append(f"   Cavitation Mrg : P_abs,min − P_vap = {cav_margin_kpa:.1f} kPa (P_vap = {p_vap/1000:.2f} kPa)")
    report_lines.extend([
        "",
        "2. MASS BALANCE, PRESSURE DROP & FORCES",
        f"   Pressure Range : {p_min:.1f} Pa .. {p_max:.1f} Pa (ΔP = {dp_pa:.1f} Pa = {dp_pa/1000:.3f} kPa)",
        f"   Volume Flow V̇  : Q_in = {q_in:.5f} m³/s ({q_in*60000:.1f} L/min) | Mass Flow ṁ = {m_dot:.4f} kg/s",
        f"   Mass Error     : {mass_err_pct:.2f}% | Fluid Power (ΔP·V̇) = {hyd_power_w:.2f} W",
        f"   Net Force (N)  : Fx = {fx:.2f} N | Fy = {fy:.2f} N | Fz = {fz:.2f} N" + (f" | C_d ≈ {cd:.3f}" if flow_mode == "external" else ""),
        "",
        "3. HEAT TRANSFER & SOLAR RADIATION",
        f"   Solar DNI      : {i_dni:.1f} W/m² | Absorbed Solar = {solar_absorbed_w:.0f} W",
        f"   Temperatures   : T_amb = {t_amb:.1f} °C | T_fluid,avg = {t_fluid_avg:.1f} °C | T_solid,avg = {t_solid_avg:.1f} °C | T_solid,peak = {t_solid_peak:.1f} °C",
        f"   Boussinesq a_b : g·β·ΔT = {buoy_accel:.5f} m/s² (g = {g:.2f} m/s²)",
        f"   Heat Load      : Conductive Envelope ≈ {cond_load_w:.0f} W | Vent Removal Q̇ = {q_vent_w:.0f} W",
        "",
        "4. 3D PER-PART MATERIAL & SURFACE TELEMETRY SCHEDULE",
        *part_lines,
    ])

    return {
        "cards": cards,
        "part_results": part_results,
        "report_text": "\n".join(report_lines),
    }
