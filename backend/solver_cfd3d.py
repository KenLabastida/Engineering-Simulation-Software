"""Built-in 3D solver: incompressible flow, buoyancy, fans/pumps/resistances, sunlight and
steady conjugate heat transfer on a staggered grid.

Pressures are gauge pressures relative to the outlet (or the open surroundings) and leave out the
static weight of the fluid. See docs/VALIDATION.md for how results compare with known answers.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend import solver_core3d as K
from backend.computations import build_engineering_computations
from backend.framework.checks import check_flow
from backend.framework.components import resolve_component
from backend.framework.curves import eval_curve
from backend.framework.drivers import resolve_driver
from backend.geometry import compute_domain_bounds, grid_shape, port_axis, voxelize_project
from backend.materials import MaterialRegistry

STEPS = {"draft": 160, "standard": 220, "fine": 280}


def compute_sun_vector(time_of_day: float, latitude_deg: float = 14.6, day_of_year: int = 80) -> Tuple[float, float, float, float]:
    """Unit vector toward the sun (x east, y up, z south) and sin(elevation), in solar time."""
    decl = math.radians(23.45) * math.sin(2 * math.pi * (284 + day_of_year) / 365.0)
    lat = math.radians(max(-89.0, min(89.0, latitude_deg)))
    ha = math.radians(15.0 * (float(time_of_day) - 12.0))
    up = math.sin(lat) * math.sin(decl) + math.cos(lat) * math.cos(decl) * math.cos(ha)
    if up <= 0.0:
        return (0.0, -1.0, 0.0, 0.0)
    east = -math.cos(decl) * math.sin(ha)
    south = math.sin(lat) * math.cos(decl) * math.cos(ha) - math.cos(lat) * math.sin(decl)
    return (east, up, south, up)


def beam_irradiance(peak: float, sin_elev: float) -> float:
    """Clear-sky direct beam; `peak` is its value with the sun overhead (Meinel air-mass model)."""
    if sin_elev <= 0.02:
        return 0.0
    return peak * 0.7 ** ((1.0 / sin_elev) ** 0.678 - 1.0)


def trace_3d_streamlines(
    u: np.ndarray, v: np.ndarray, w: np.ndarray, T: np.ndarray,
    active: np.ndarray, bc_mask: np.ndarray,
    dmin: np.ndarray, dx: float, dy: float, dz: float,
    flow_mode: str, flow_axis: str,
    n_lines: int = 84, max_steps: int = 90,
) -> List[List[List[float]]]:
    """Integrate RK2 streamlines through cell-centred fields: [[x, y, z, speed, temp], ...]."""
    n = np.array(active.shape)
    rng = np.random.default_rng(42)
    src = np.argwhere(np.isin(bc_mask, (1, 3)) & (active == 1))
    seeds: List[np.ndarray] = []
    if len(src):
        k = n_lines if flow_mode == "internal" else n_lines // 2
        seeds += list(src[rng.choice(len(src), min(k, len(src)), replace=False)] + 0.5)
    if flow_mode != "internal":
        ax = 0 if flow_axis.endswith("x") else 2
        for _ in range(int(n_lines * 0.65)):
            s = np.array([rng.uniform(0.2, 0.8) * n[0], rng.uniform(1, 0.7 * n[1]), rng.uniform(0.2, 0.8) * n[2]])
            s[ax] = 1.5 if flow_axis[0] == "+" else n[ax] - 1.5
            seeds.append(s)
        fl = np.argwhere(active == 1)
        lo, hi = n * [0.2, 0.0, 0.2], n * [0.7, 0.6, 0.8]
        mid = fl[np.all((fl > lo) & (fl < hi), axis=1)]
        pool = mid if len(mid) > 10 else fl
        if len(pool):
            seeds += list(pool[rng.choice(len(pool), min(int(n_lines * 0.35), len(pool)), replace=False)] + 0.5)
    d = np.array([dx, dy, dz])
    F = [np.ascontiguousarray(a, dtype=np.float64) for a in (u, v, w, T)]
    lines = []
    for g in seeds[: int(n_lines * 1.5)]:
        g = np.array(g, float)
        line = []
        for _ in range(max_steps * 2):
            c = np.floor(g).astype(int)
            if np.any(c < 0) or np.any(c >= n) or active[tuple(c)] != 1:
                break
            q = np.array([K._samp(f, *(g - 0.5)) for f in F[:3]])
            sp = float(np.linalg.norm(q))
            if sp < 1e-4:
                break
            line.append([*(round(float(x), 3) for x in dmin + g * d), round(sp, 3), round(float(K._samp(F[3], *(g - 0.5))), 2)])
            dt = 0.6 * d.min() / sp
            gm = g + 0.5 * q * dt / d
            g = g + np.array([K._samp(f, *(gm - 0.5)) for f in F[:3]]) * dt / d
        if len(line) >= 4:
            lines.append(line)
    return lines


def frontal_area(solid: np.ndarray, h: Tuple[float, float, float], flow_axis: str) -> float:
    ax = 0 if flow_axis.endswith("x") else 2
    return float(solid.any(axis=ax).sum() * h[1] * h[2 if ax == 0 else 0])


def _faces(ct: np.ndarray, axis: int) -> np.ndarray:
    """Face flags along one axis: solved between two cells unless both are ports or one is blocked."""
    c = np.moveaxis(ct, axis, 0)
    f = np.zeros((c.shape[0] + 1,) + c.shape[1:], np.int8)
    a, b = c[:-1], c[1:]
    f[1:-1] = ((a == 1) & (b > 0) & (b < 3)) | ((b == 1) & (a > 0) & (a < 3))
    return np.ascontiguousarray(np.moveaxis(f, 0, axis))


class _Ports:
    """Applies drivers and components to the face velocities and port pressures."""

    def __init__(self, proj, vox, ct, F, flags, h, rho, gravity, flow_speed):
        self.items: List[Dict[str, Any]] = []
        self.h, self.rho = h, rho
        bpg, solid = vox["bc_part_grid"], vox["solid_mask"] > 0
        vol = h[0] * h[1] * h[2]
        for idx, p in enumerate(proj["parts"]):
            role = p["role"]
            if role not in ("inlet", "outlet", "fan", "resistance"):
                continue
            cells = (bpg == idx) & ~solid
            if not cells.any():
                raise ValueError(f"{p['name']} does not overlap any open space on this grid. Check its position, or use a finer mesh.")
            ax, sg = port_axis(p)
            c = np.moveaxis(cells, ax, 0)
            up = np.zeros((c.shape[0] + 1,) + c.shape[1:], bool)  # faces on the downstream side of port cells
            (up[1:] if sg > 0 else up[:-1])[...] = c
            both = np.zeros_like(up)
            both[1:-1] = c[:-1] & c[1:]
            flag = np.moveaxis(flags[ax], ax, 0)
            vel = np.moveaxis(F[ax], ax, 0)
            ar = vol / h[ax]
            layers = c.any(axis=(1, 2)).sum()
            a_vox = c.any(axis=0).sum() * ar
            dims = [p["dims"][k] for k in range(3) if k != ax]
            a_real = dims[0] * dims[1]
            if p.get("is_watertight") and p["volume_m3"] > 0 and p["dims"][ax] > 0:
                a_real = min(a_real, p["volume_m3"] / p["dims"][ax])
            if role in ("fan", "resistance"):
                a_real *= vox["port_clip"].get(idx, 1.0)
            elif role == "inlet":
                a_real = min(a_real, a_vox)
            across = min(np.ptp(np.flatnonzero(c.any(axis=0).any(axis=k))) + 1 for k in (0, 1))
            it = {"name": p["name"], "part_id": p["part_id"], "role": role, "ax": ax, "sg": sg, "area": a_real, "a_vox": a_vox,
                  "ar": ar, "q": 0.0, "dp": 0.0, "cells": cells, "layers": int(layers), "across": int(across)}
            if role in ("inlet", "outlet"):
                drv = resolve_driver(p, flow_speed, rho, gravity)
                if role == "inlet":
                    ctm = np.moveaxis(ct, ax, 0)
                    openf = np.zeros_like(up)
                    if sg > 0:
                        openf[1:-1] = c[:-1] & (ctm[1:] == 1)
                    else:
                        openf[1:-1] = c[1:] & (ctm[:-1] == 1)
                    n_open = int(openf.sum())
                    if n_open == 0:
                        raise ValueError(f"{p['name']} points into a wall. Change its flow direction.")
                    a_open = n_open * ar
                    if drv["kind"] == "flux":
                        q = drv["flow"] if "flow" in drv else drv["velocity"] * min(a_open, max(a_real, 0.6 * a_open))
                        it.update(kind="flux", q=q, open=openf)
                        # other faces of the port are closed; inner faces carry the same speed
                        flag[openf] = 0
                        vel[openf | (both & up)] = sg * q / a_open
                    else:
                        it.update(kind="pressure", drv=drv, open=openf, a_open=a_open, p=drv["p0"])
                        ct[cells] = 2
                else:
                    if drv["kind"] != "pressure":
                        raise ValueError(f"{p['name']}: an outlet needs a pressure.")
                    it.update(kind="outlet", p=drv["p0"])
                    ct[cells] = 2
            else:
                comp = resolve_component(p)
                it.update(kind=role, type=comp["type"], inputs=comp["inputs"], up=up, open=up)
                if comp["type"].fixed_speed:
                    q = comp["inputs"]["speed_ms"] * a_real
                    flag[up & (flag == 1)] = 0
                    vel[up] = sg * q / a_vox
                    it["q"] = q
            self.items.append(it)

    def set_outlet_faces(self, ct):
        """Collect every solved face of the pressure ports, for flow accounting."""
        for it in self.items:
            if it["kind"] not in ("outlet", "pressure"):
                continue
            c = it["cells"]
            it["io"] = []
            for ax in range(3):
                cm, tm = np.moveaxis(c, ax, 0), np.moveaxis(ct, ax, 0)
                f = np.zeros((cm.shape[0] + 1,) + cm.shape[1:], np.int8)
                f[1:-1] += (cm[:-1] & (tm[1:] == 1)).astype(np.int8)
                f[1:-1] -= (cm[1:] & (tm[:-1] == 1)).astype(np.int8)
                it["io"].append((ax, f, self.h[0] * self.h[1] * self.h[2] / self.h[ax]))

    def flow(self, it, F) -> float:
        """Net flow through the part, m3/s. Positive: in the set direction, or into the domain for ports."""
        if it["kind"] == "flux":
            return it["q"]
        if "io" in it:
            return float(sum((np.moveaxis(F[ax], ax, 0) * f).sum() * ar for ax, f, ar in it["io"]))
        v = np.moveaxis(F[it["ax"]], it["ax"], 0)
        return float(it["sg"] * v[it["up"]].sum() * it["ar"] / it["layers"])

    def push(self, F, flags, dt):
        """Half of the fan push. Applied before and after transport so that fluid passing through
        a thin fan receives the full pressure rise whatever the time step."""
        for it in self.items:
            if it["kind"] == "fan" and not it["type"].fixed_speed:
                v = np.moveaxis(F[it["ax"]], it["ax"], 0)
                m = it["up"] & (np.moveaxis(flags[it["ax"]], it["ax"], 0) == 1)
                v[m] += 0.5 * it["sg"] * dt * it["dp"] / (self.rho * it["layers"] * self.h[it["ax"]])

    def force(self, F, flags, mob, dt):
        for it in self.items:
            if it["kind"] not in ("fan", "resistance") or it["type"].fixed_speed:
                continue
            q = self.flow(it, F)
            v = np.moveaxis(F[it["ax"]], it["ax"], 0)
            m = it["up"] & (np.moveaxis(flags[it["ax"]], it["ax"], 0) == 1)
            length = it["layers"] * self.h[it["ax"]]
            if it["kind"] == "fan":
                it["q"] += 0.3 * (q - it["q"])
                dp = it["type"].pressure(it["inputs"], max(it["q"], 0.0), it["area"], self.rho)
                # grid opening differs from the true opening: restore the true outlet velocity pressure
                dp -= 0.5 * self.rho * it["q"] * abs(it["q"]) * (1 / it["area"] ** 2 - 1 / it["a_vox"] ** 2)
                it["dp"] += 0.3 * (dp - it["dp"])
                v[m] += 0.5 * it["sg"] * dt * it["dp"] / (self.rho * length)
            else:
                k = it["type"].loss_k(it["inputs"]) * (it["a_vox"] / it["area"]) ** 2  # K refers to the true area
                # implicit: the same factor scales the pressure gradient inside the projection
                mb = np.moveaxis(mob[it["ax"]], it["ax"], 0)
                was = it.setdefault("speed", np.abs(v[m]))
                it["speed"] = was = was + 0.5 * (np.abs(v[m]) - was)
                mb[m] = 1.0 / (1.0 + dt * k * was / (2.0 * length))
                v[m] *= mb[m]
                it["q"] = q

    def pressures(self, F, P, dt):
        for it in self.items:
            if it["kind"] == "pressure":
                q = max(self.flow(it, F), 0.0)
                it["q"] += 0.3 * (q - it["q"])
                p0 = eval_curve(it["drv"]["curve"], it["q"]) if "curve" in it["drv"] else it["drv"]["p0"]
                it["p0"] = p0
                target = p0 - 0.5 * self.rho * (it["q"] / it["a_open"]) ** 2
                it["p"] += 0.3 * (target - it["p"])
            if it["kind"] in ("pressure", "outlet"):
                P[it["cells"]] = it["p"] * dt / self.rho


def run_cfd3d(
    proj: Dict[str, Any],
    registry: MaterialRegistry,
    fluid: Dict[str, Any],
    env: Dict[str, Any],
    flow_mode: str = "external",
    resolution: str = "standard",
    flow_axis: str = "+x",
    progress_cb: Optional[Callable[[float, int, Dict[str, float], str], None]] = None,
) -> Dict[str, Any]:
    """Solve the project and return fields, computations, checks and streamlines."""
    say = progress_cb or (lambda *a: None)
    dmin, dmax = compute_domain_bounds(proj, flow_mode=flow_mode, flow_axis=flow_axis, calm=float(env.get("flow_speed_ms", 2.5)) < 0.05)
    nx, ny, nz = grid_shape(dmin, dmax, resolution, flow_mode)
    say(4.0, 0, {}, f"Converting the 3D model to a {nx}×{ny}×{nz} grid...")
    vox = voxelize_project(proj, nx, ny, nz, dmin, dmax, registry, flow_mode=flow_mode)
    solid, active, part_grid = vox["solid_mask"], vox["active"], vox["part_grid"]
    blocked = active != 1
    h = np.array([vox["dx"], vox["dy"], vox["dz"]], float)

    speed_in = max(0.0, float(env.get("flow_speed_ms", 2.5)))
    t_amb = float(env.get("temp_c", 27.0))
    gravity = float(env.get("gravity", 9.81))
    thermal = bool(env.get("thermal_enabled", True))
    solar = thermal and bool(env.get("solar_enabled", False))
    rho, nu, beta = float(fluid["rho"]), float(fluid["nu"]), float(fluid["beta"])
    kf, rhocp = float(fluid["k_f"]), rho * float(fluid["cp"])
    pr = max(float(fluid["prandtl"]), 1e-3)

    # ---- cell types, face flags and boundary values
    ct = (active == 1).astype(np.int8)
    bpg = vox["bc_part_grid"]
    for idx, p in enumerate(proj["parts"]):
        if p["role"] in ("inlet", "outlet"):
            is_flux = p["role"] == "inlet" and resolve_driver(p, speed_in, rho, gravity)["kind"] == "flux"
            ct[(bpg == idx) & ~blocked] = 3 if is_flux else 2
    flags = [_faces(ct, a) for a in range(3)]
    F = [np.zeros(f.shape) for f in flags]
    ax_ext, sg_ext = (0 if flow_axis.endswith("x") else 2), (1 if flow_axis[0] == "+" else -1)
    if flow_mode == "external":
        fluid1 = ct == 1
        f, v = np.moveaxis(flags[ax_ext], ax_ext, 0), np.moveaxis(F[ax_ext], ax_ext, 0)
        c = np.moveaxis(fluid1, ax_ext, 0)
        inn, out = (0, -1) if sg_ext > 0 else (-1, 0)
        v[inn][c[inn]] = sg_ext * speed_in
        f[out][c[out]] = 2
        flags[1][:, -1, :][fluid1[:, -1, :]] = 2
        if speed_in < 0.05:  # still air: every side is open
            f[inn][c[inn]] = 2
            v[inn] = 0.0
        F[ax_ext][flags[ax_ext] == 1] = sg_ext * speed_in
    ports = _Ports(proj, vox, ct, F, flags, h, rho, gravity, speed_in)
    ports.set_outlet_faces(ct)
    has_open = (ct == 2).any() or any((f == 2).any() for f in flags)
    if not has_open and any(i["kind"] == "flux" for i in ports.items):
        raise ValueError("Fluid enters but has nowhere to leave. Add an outlet.")

    mob = [np.ones(f.shape) for f in flags]
    system = K.build_matrix(ct, *flags, *mob, h)
    resists = any(i["kind"] == "resistance" for i in ports.items)
    wall = np.ascontiguousarray((ct == 0))
    known = [flg != 0 for flg in flags]
    for a in range(3):  # prescribed non-zero faces are known too
        known[a] |= F[a] != 0
    P = np.zeros(ct.shape)
    T = np.full(ct.shape, t_amb)
    tport = np.full(ct.shape, t_amb)
    rough = float(np.mean(vox["mat_rough"][solid > 0])) if (solid > 0).any() else 0.0

    # ---- heat set-up
    is_solid = (solid > 0).astype(np.int8)
    heat = thermal and is_solid.any()
    dni, p_drive = 0.0, 0.0
    qf = np.zeros(ct.shape + (6,))
    sel_part = part_grid.astype(np.int64)
    if heat:
        kmat = np.maximum(vox["mat_k"].astype(float), 1e-3)
        thick, afac = np.full(ct.shape, 1e9), np.ones(ct.shape)
        for idx, p in enumerate(proj["parts"]):
            m = sel_part == idx
            if not m.any():
                continue
            if p["area_m2"] > 0:
                thick[m] = max(2.0 * p["volume_m3"] / p["area_m2"], 2e-4)
                stair = 0.0
                for a in range(3):
                    mm = np.moveaxis(m, a, 0)
                    pad = np.pad(mm, ((1, 1), (0, 0), (0, 0)))
                    stair += (pad[1:] != pad[:-1]).sum() * h.prod() / h[a]
                afac[m] = np.clip(p["area_m2"] / stair, 0.4, 1.2)
        fixed = np.zeros(ct.shape, bool)
        watts = np.zeros(ct.shape)
        for idx, p in enumerate(proj["parts"]):
            m = sel_part == idx
            if p["role"] == "heater" and m.any():
                drv = resolve_driver(p, speed_in, rho, gravity)
                if drv["kind"] == "heat":
                    watts[m] = drv["watts"] / m.sum()
                else:
                    fixed[m] = True
                    T[m] = drv["temp_c"]
        if solar:
            sun = compute_sun_vector(env.get("time_of_day", 12.0), float(env.get("latitude_deg", 14.6)), int(env.get("day_of_year", 80)))
            dni = beam_irradiance(float(env.get("peak_irradiance_wm2", 950.0)), sun[3])
            glass = np.where(solid == 2, 2, is_solid).astype(np.int8)
            K.solar_faces(glass, vox["mat_trans"].astype(float), sun[:3], dni, h, qf)
        Tn = T.copy()
        G, S = np.zeros(ct.shape), np.zeros(ct.shape)
        HC, TS = np.zeros(ct.shape + (6,)), np.full(ct.shape + (6,), t_amb)
        alpha, eps, rgh = (vox[k].astype(float) for k in ("mat_alpha", "mat_eps", "mat_rough"))
        open_cell = ct > 0

        def solids(cc, its):
            K.surface_state(is_solid, open_cell, Tn, T, *cc, qf, alpha, eps, kmat, thick, afac, rgh, h, nu, pr, kf, rhocp,
                            gravity * beta, t_amb, G, S, HC, TS)
            K.solve_solids(is_solid, kmat, fixed, G, S + watts, Tn, h, its)

    def centres(FF):
        out = [0.5 * (FF[0][1:] + FF[0][:-1]), 0.5 * (FF[1][:, 1:] + FF[1][:, :-1]), 0.5 * (FF[2][:, :, 1:] + FF[2][:, :, :-1])]
        port = ct == 2
        if port.any():  # pressure-port cells take the velocity of their neighbours (display only)
            for a in range(3):
                out[a][port] = 0.0
            kn = ct == 1
            for _ in range(8):
                todo = port & ~kn
                if not todo.any():
                    break
                num, s = np.zeros(ct.shape), [np.zeros(ct.shape) for _ in range(3)]
                for ax in range(3):
                    for sh in (1, -1):
                        k2 = np.roll(kn, sh, ax)
                        num += k2
                        for a in range(3):
                            s[a] += np.roll(out[a], sh, ax) * k2
                m = todo & (num > 0)
                for a in range(3):
                    out[a][m] = s[a][m] / num[m]
                kn = kn | m
        for a in range(3):
            out[a][blocked] = 0.0
            out[a] = np.ascontiguousarray(out[a])
        return out

    def project(FF, dt, tol, its=600):
        nonlocal system
        if resists:
            system = K.build_matrix(ct, *flags, *mob, h)
        ports.pressures(FF, P, dt)
        b = -K.divergence(ct, *FF, h)
        K.port_rhs(ct, P, *flags, *mob, h, b)
        hold = P[ct == 2]
        P[ct != 1] = 0.0
        K.pcg(*system, b, P, tol, its)
        P[ct == 2] = hold
        for a in range(3):
            K.correct(FF[a], flags[a], mob[a], P, a, h[a])

    # ---- march to a steady (or statistically steady) flow
    steps = STEPS.get(resolution, STEPS["standard"])
    drive = [math.sqrt(2 * abs(i.get("p", 0.0)) / rho) for i in ports.items if i["kind"] == "pressure"]
    p_drive = max([abs(i.get("p", 0.0)) for i in ports.items if i["kind"] in ("pressure", "outlet")] + [0.0])
    fans = [(i["type"].pressure(i["inputs"], 0.0, i["area"], rho)) for i in ports.items if i["kind"] == "fan" and not i["type"].fixed_speed]
    p_drive = max([p_drive] + fans)
    drive += [math.sqrt(2 * max(x, 0.0) / rho) for x in fans]
    v_ref = max([speed_in if flow_mode == "external" else 0.0] + [float(np.abs(f).max()) for f in F] + drive + [0.05])
    size = float(max(dmax - dmin))
    cfl = float(env.get("cfl", 1.8))
    avg = [np.zeros_like(f) for f in F]
    p_avg, t_sum = np.zeros(ct.shape), 0.0
    halves = [[np.zeros(ct.shape), 0.0, {}], [np.zeros(ct.shape), 0.0, {}]]  # pressure, time, port flows
    residuals: List[Dict[str, float]] = []
    offs = ((0.0, 0.5, 0.5), (0.5, 0.0, 0.5), (0.5, 0.5, 0.0))
    # first projection gives a potential-flow start
    if any(i["kind"] == "flux" for i in ports.items) or flow_mode == "external":
        project(F, 1.0, 1e-3 * v_ref / h.min())
    dt = 0.3 * h.min() / v_ref
    start_avg = int(steps * 0.6)
    for it in range(1, steps + 1):
        vmax = max(max(float(np.abs(f).max()) for f in F), 0.15 * v_ref)
        dt = min(1.5 * dt, cfl * h.min() / vmax, 0.05 * size / v_ref)
        old = [f.copy() for f in F]
        E = [K.extrapolate(F[a], known[a], 2) for a in range(3)]
        Q = E
        if fans:
            kicked = [f.copy() for f in F]
            ports.push(kicked, flags, dt)
            Q = [K.extrapolate(kicked[a], known[a], 2) for a in range(3)]
        new = [np.empty_like(f) for f in F]
        for a in range(3):
            K.advect(Q[a], flags[a], *E, *offs[a], h, dt, new[a])
            new[a][flags[a] == 0] = F[a][flags[a] == 0]
        E = [K.extrapolate(new[a], known[a], 1) for a in range(3)]
        for a in range(3):
            K.wall_and_viscous(new[a], E[a], flags[a], wall, *E, a, h, dt, nu, rough)
        F = new
        if heat:
            tc = 0.5 * (T[:, 1:] + T[:, :-1]) - t_amb
            m = flags[1][:, 1:-1] == 1
            F[1][:, 1:-1][m] += np.clip(gravity * beta * tc[m] * dt, -0.5 * v_ref - 0.5, 0.5 * v_ref + 0.5)
        ports.force(F, flags, mob, dt)
        project(F, dt, (2e-3 if it < start_avg else 4e-4) * v_ref / h.min())
        if heat and (it % 10 == 0 or it == 1):
            cc = centres(F)
            solids(cc, 300)
            K.solve_fluid_heat(ct, is_solid, *F, HC, TS, T, h, rhocp, kf, t_amb, tport, 12)
        if it > start_avg:
            for a in range(3):
                avg[a] += dt * F[a]
            p_avg += P * rho
            t_sum += dt
            hv = halves[0 if it <= start_avg + (steps - start_avg) // 2 else 1]
            hv[0] += P * rho
            hv[1] += dt
            for n, i in enumerate(ports.items):
                hv[2][n] = hv[2].get(n, 0.0) + dt * ports.flow(i, F)
        if it == 1 or it % 5 == 0 or it == steps:
            du = math.sqrt(sum(float(np.mean((F[a] - old[a]) ** 2)) for a in range(3)))
            div = float(np.abs(K.divergence(ct, *F, h)).max()) * h.min() / v_ref
            r = {"iter": float(it), "div": float(f"{div:.3e}"), "du": float(f"{du / v_ref:.3e}")}
            residuals.append(r)
            say(6.0 + 80.0 * it / steps, it, r, f"Step {it}/{steps}")
        if not math.isfinite(vmax) or vmax > 1e4:
            raise RuntimeError("The flow solution diverged. Try a finer mesh or a lower speed.")

    # ---- averaged fields, cleaned to tight mass balance
    p_out = p_avg / t_sum
    F = [a / t_sum for a in avg]
    change = _output_change(halves, ports.items, solid > 0, ct == 1, h, ax_ext,
                            0.5 * rho * speed_in**2 * frontal_area(solid > 0, tuple(h), flow_axis) if flow_mode == "external" else 0.0)
    Pkeep = P.copy()
    P[:] = 0.0
    b = -K.divergence(ct, *F, h)
    K.pcg(*system, b, P, 1e-7 * v_ref / h.min(), 2000)
    for a in range(3):
        K.correct(F[a], flags[a], mob[a], P, a, h[a])
    P[:] = Pkeep

    cc = centres(F)
    say(89.0, steps, residuals[-1], "Balancing heat..." if heat else "Preparing results...")
    heat_stats = {"sol": 0.0, "to_fluid": 0.0, "rad": 0.0, "out": 0.0, "src": 0.0, "err": None}
    if heat:
        for _ in range(12):
            solids(cc, 600)
            chg = K.solve_fluid_heat(ct, is_solid, *F, HC, TS, T, h, rhocp, kf, t_amb, tport, 60)
            if chg < 1e-3:
                break
        solids(cc, 1500)
        area = np.array([h[1] * h[2]] * 2 + [h[0] * h[2]] * 2 + [h[0] * h[1]] * 2)
        heat_stats["sol"] = float((alpha[..., None] * qf * area).sum())
        tf_n = np.stack([np.roll(T, 1, 0), np.roll(T, -1, 0), np.roll(T, 1, 1), np.roll(T, -1, 1), np.roll(T, 1, 2), np.roll(T, -1, 2)], -1)
        heat_stats["to_fluid"] = float((HC * area * (TS - tf_n))[HC > 0].sum())
        T = np.where(is_solid > 0, Tn, T)
        expo = HC > 0
        tm = 0.5 * (TS + t_amb) + 273.15
        rad = 4 * eps[..., None] * K.SIGMA * tm ** 3 * afac[..., None] * (TS - t_amb) * area
        heat_stats["rad"] = float(rad[expo].sum())
        heat_stats["src"] = float(watts.sum())
        if not fixed.any():
            tot = heat_stats["sol"] + heat_stats["src"]
            if tot > 1.0:
                heat_stats["err"] = 100.0 * abs(tot - heat_stats["to_fluid"] - heat_stats["rad"]) / tot
    u, v, w = cc
    speed = np.sqrt(u * u + v * v + w * w)

    # ---- flow accounting from face fluxes
    q_in = q_out = 0.0
    port_rows = []
    for i in ports.items:
        q = ports.flow(i, F)
        i["q_avg"] = q
        if i["kind"] in ("flux", "pressure", "outlet"):
            q_in += max(q, 0.0)
            q_out += max(-q, 0.0)
        row = {"part_id": i["part_id"], "name": i["name"], "role": i["role"], "q_m3s": round(abs(q), 6), "q_lpm": round(abs(q) * 60000, 2),
               "area_m2": round(i["area"], 5)}
        if i["kind"] in ("fan", "resistance"):
            if i["type"].fixed_speed:
                dp = _region_rise(p_out, i, rho, q)
            elif i["kind"] == "fan":
                dp = i["type"].pressure(i["inputs"], max(q, 0.0), i["area"], rho)
            else:
                dp = -0.5 * rho * i["type"].loss_k(i["inputs"]) * q * abs(q) / i["area"] ** 2
            row.update(component=i["type"].name, dp_pa=round(dp, 2), air_power_w=round(dp * q, 3))
            if q < 0:
                row["note"] = "Flow is backwards through this part."
        else:
            row["p_pa"] = round(float(p_out[i["cells"]].mean()) if i["kind"] != "flux" else float(_inlet_pressure(p_out, i)), 2)
        port_rows.append(row)
    for a in range(3):  # open domain sides
        fl, fv = np.moveaxis(flags[a], a, 0), np.moveaxis(F[a], a, 0)
        ar = h.prod() / h[a]
        for end, sg in ((0, 1), (-1, -1)):
            m = fl[end] == 2
            q_in += float(np.maximum(sg * fv[end][m], 0).sum() * ar)
            q_out += float(np.maximum(-sg * fv[end][m], 0).sum() * ar)
            if flow_mode == "external" and a == ax_ext:
                q_in += float(np.maximum(sg * fv[end][fl[end] == 0], 0).sum() * ar)
    mass_err = 100.0 * abs(q_in - q_out) / q_in if q_in > 1e-12 else None

    act = active == 1
    inner = ct == 1
    p_show = np.where(act, p_out, 0.0)
    for i in ports.items:
        if i["kind"] == "flux":
            p_show[i["cells"]] = _inlet_pressure(p_out, i)
    v_max, v_mean = float(speed[act].max()), float(speed[act].mean())
    p_min, p_max = float(p_show[act].min()), float(p_show[act].max())
    if flow_mode == "internal":
        pin = [r["p_pa"] for r in port_rows if r["role"] == "inlet"]
        pout = [r["p_pa"] for r in port_rows if r["role"] == "outlet"]
        dp = (np.mean(pin) - np.mean(pout)) if pin and pout else p_max - p_min
    else:
        dp = p_max - p_min

    fx, fy, fz = _pressure_force(solid > 0, inner, p_show, h)
    say(94.0, steps, residuals[-1], "Tracing streamlines and writing the report...")
    fields32 = {k: a.astype(np.float32) for k, a in (("u", u), ("v", v), ("w", w), ("p", p_show), ("T", T), ("speed", speed))}
    streamlines = trace_3d_streamlines(u, v, w, T, active, vox["bc_mask"], dmin, *h, flow_mode=flow_mode, flow_axis=flow_axis)
    parts = _part_results(proj, registry, part_grid, bpg, T, TS if heat else None, HC if heat else None, p_show, inner, qf, vox, h, t_amb, flow_mode, solid)

    sol_vox = solid > 0
    pipe_d = None
    if flow_mode == "internal":
        a_in = [i["a_vox"] for i in ports.items if i["role"] in ("inlet", "fan")]
        pipe_d = 2.0 * math.sqrt(max(a_in) / math.pi) if a_in else None
    stats = {
        "solar_irradiance_wm2": dni,
        "char_length_m": pipe_d or max(proj["size_m"]),
        "v_ref": q_in / max(a_in) if flow_mode == "internal" and a_in and q_in > 0 else None,
        "v_max": v_max, "v_mean": v_mean, "p_min": p_min, "p_max": p_max, "delta_p_pa": float(dp),
        "q_in_m3s": q_in, "q_out_m3s": q_out, "mass_err_pct": mass_err, "change_pct": change, "p_drive": p_drive,
        "force_x_n": fx, "force_y_n": fy, "force_z_n": fz,
        "frontal_area_m2": frontal_area(sol_vox, tuple(h), flow_axis),
        "t_fluid_avg": float(T[inner].mean()) if inner.any() else t_amb,
        "t_solid_avg": float(T[sol_vox].mean()) if sol_vox.any() else t_amb,
        "t_solid_peak": max([r["t_peak_c"] for r in parts if r["role"] in ("solid", "heater")] + [t_amb]) if heat else t_amb,
        "solar_absorbed_w": heat_stats["sol"], "heat_to_fluid_w": heat_stats["to_fluid"], "heat_radiated_w": heat_stats["rad"],
        "heat_err_pct": heat_stats["err"],
    }
    checks = check_flow(stats, rho, v_ref)
    if heat_stats["err"] is not None and heat_stats["err"] > 3.0:
        checks.append({"level": "warning", "message": f"Heat in and heat out differ by {heat_stats['err']:.1f}%."})
    for i in ports.items:
        if i["across"] < 4:
            checks.append({"level": "warning", "message": f"{i['name']} is only {i['across']} cell(s) wide on this grid. Use a finer mesh for reliable flow through it."})
    if flow_mode == "internal":
        edge = np.zeros(ct.shape, bool)
        edge[0] = edge[-1] = edge[:, 0] = edge[:, -1] = True
        edge[:, :, 0] = edge[:, :, -1] = True
        if (inner & edge).any():
            checks.append({"level": "warning", "message": "The fluid region reaches the outside. The pipe or cavity may have a gap, or a port may be missing."})
    if fluid["key"] == "water" and 101325.0 + p_min < float(fluid["p_vap"]):
        checks.append({"level": "warning", "message": "Pressure falls below the vapour pressure: the water would boil (cavitate) there, which this solver does not model."})
    comps = build_engineering_computations(
        proj, engine="cfd3d", flow_mode=flow_mode, fluid=fluid, env=env, grid_shape=(nx, ny, nz),
        field_stats=stats, part_results=parts, port_results=port_rows, checks=checks, flow_axis=flow_axis,
    )
    return {
        "fields": {**fields32, "active": active, "solid_mask": solid, "part_grid": part_grid,
                   "dmin": dmin, "dmax": dmax, "dx": h[0], "dy": h[1], "dz": h[2]},
        "ranges": {
            "speed": [0.0, round(max(0.1, v_max), 3)],
            "pressure": [round(p_min, 2), round(max(p_min + 0.1, p_max), 2)],
            "temperature": [round(float(T[active >= 0].min()), 2), round(max(float(T[active >= 0].min()) + 0.5, float(T.max())), 2)],
        },
        "streamlines": streamlines, "residuals": residuals, "computations": comps, "checks": checks,
        "logs": [
            f"Built-in 3D solver: {steps} steps on a {nx}×{ny}×{nz} grid ({int(inner.sum()):,} fluid cells).",
            f"Mass balance error: {mass_err:.4f}%" if mass_err is not None else "No through-flow to balance.",
            f"Peak speed {v_max:.3f} m/s | Pressure {p_min:.1f} to {p_max:.1f} Pa",
        ] + [f"[{c['level']}] {c['message']}" for c in checks],
    }


def _output_change(halves, items, solid, fluid, h, ax, drag_scale) -> float:
    """Largest change in port flow, inlet pressure or drag between two averaging periods, %."""
    out = [0.0]
    if drag_scale > 0:
        d = [_pressure_force(solid, fluid, x[0] / x[1], h)[ax] for x in halves]
        out.append(abs(d[1] - d[0]) / max(abs(d[0] + d[1]) / 2, 0.1 * drag_scale))
    for n, i in enumerate(items):
        q = [x[2][n] / x[1] for x in halves]
        out.append(abs(q[1] - q[0]) / max(abs(q[0] + q[1]) / 2, 1e-9))
        if i["kind"] == "flux":
            pr = [_inlet_pressure(x[0] / x[1], i) for x in halves]
            out.append(abs(pr[1] - pr[0]) / max(abs(pr[0] + pr[1]) / 2, 1e-6))
    return 100.0 * max(out)


def _inlet_pressure(p: np.ndarray, it: Dict[str, Any]) -> float:
    m = np.moveaxis(p, it["ax"], 0)
    o = it["open"][1:-1]
    return float((m[1:] if it["sg"] > 0 else m[:-1])[o].mean())


def _region_rise(p: np.ndarray, it: Dict[str, Any], rho: float, q: float) -> float:
    """Static pressure just downstream minus just upstream of a fixed-speed fan."""
    c, m = np.moveaxis(it["cells"], it["ax"], 0), np.moveaxis(p, it["ax"], 0)
    ls = np.flatnonzero(c.any(axis=(1, 2)))
    lo, hi = max(ls[0] - 1, 0), min(ls[-1] + 1, c.shape[0] - 1)
    return float(it["sg"] * (m[hi][c[ls[-1]]].mean() - m[lo][c[ls[0]]].mean()))


def _pressure_force(solid: np.ndarray, fluid: np.ndarray, p: np.ndarray, h: np.ndarray) -> Tuple[float, float, float]:
    out = []
    for a in range(3):
        s, f, q = (np.moveaxis(x, a, 0) for x in (solid, fluid, p))
        tot = (q[:-1] * (f[:-1] & s[1:])).sum() - (q[1:] * (s[:-1] & f[1:])).sum()
        out.append(float(tot * h.prod() / h[a]))
    return out[0], out[1], out[2]


def _part_results(proj, registry, part_grid, bpg, T, TS, HC, p, fluid, qf, vox, h, t_amb, flow_mode, solid) -> List[Dict[str, Any]]:
    mats = registry.get_by_id_map()
    area = np.array([h[1] * h[2]] * 2 + [h[0] * h[2]] * 2 + [h[0] * h[1]] * 2)
    near_n, near_p = np.zeros(p.shape), np.zeros(p.shape)
    for a in range(3):
        for sh in (1, -1):
            f = np.roll(fluid, sh, a)
            near_n += f
            near_p += np.where(f, np.roll(p, sh, a), 0.0)
    rows = []
    for idx, part in enumerate(proj["parts"]):
        mat = mats.get(part["material_key"]) or registry.get("concrete")
        s = part_grid == idx
        port = bpg == idx
        t_avg = t_peak = t_amb
        p_avg = q_w = q_flux = 0.0
        if s.any():
            t_avg = float(T[s].mean())
            t_peak = float(T[s].max())
            if TS is not None and (HC[s] > 0).any():
                t_peak = max(t_peak, float(TS[s][HC[s] > 0].max()))
            n = near_n[s].sum()
            p_avg = float(near_p[s].sum() / n) if n else 0.0
            q_w = float((qf[s] * area).sum() * mat["absorb"])
            q_flux = q_w / part["area_m2"] if part["area_m2"] else 0.0
        elif port.any():
            t_avg = float(T[port].mean())
            t_peak = float(T[port].max())
            p_avg = float(p[port].mean())
        rows.append({
            "part_id": part["part_id"], "name": part["name"], "role": part["role"],
            "material_key": mat["key"], "material_name": mat["name"], "category": mat["category"],
            "k": mat["k"], "absorb": mat["absorb"], "u_val": mat["u_val"], "rho": mat["rho"], "volume_m3": part["volume_m3"],
            "t_avg_c": round(t_avg, 2), "t_peak_c": round(t_peak, 2), "p_avg_pa": round(p_avg, 2),
            "solar_w": round(q_w, 1), "solar_flux_wm2": round(q_flux, 1),
        })
    return rows


def warmup_numba_jit() -> None:
    """Compile the kernels once at start-up (cached on disk afterwards)."""
    n = 6
    h = np.array([0.1, 0.1, 0.1])
    ct = np.ones((n, n, n), np.int8)
    ct[2, 2, 2] = 0
    fl = [_faces(ct, a) for a in range(3)]
    fl[0][-1] = 2
    F = [np.zeros(f.shape) for f in fl]
    P = np.zeros(ct.shape)
    mob = [np.ones(f.shape) for f in fl]
    system = K.build_matrix(ct, *fl, *mob, h)
    K.pcg(*system, P + 1.0, P, 1e-3, 5)
    K.port_rhs(ct, P, *fl, *mob, h, P.copy())
    K.divergence(ct, *F, h)
    out = np.zeros_like(F[0])
    E = K.extrapolate(F[0], fl[0] != 0, 1)
    K.advect(E, fl[0], *F, 0.0, 0.5, 0.5, h, 0.01, out)
    K.wall_and_viscous(out, E, fl[0], ct == 0, *F, 0, h, 0.01, 1e-5, 1e-4)
    K.correct(out, fl[0], mob[0], P, 0, 0.1)
