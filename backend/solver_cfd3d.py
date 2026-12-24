"""Numba-JIT 3D Coupled Navier-Stokes + Multi-Material Conjugate Heat Transfer + Solar Raycasting Solver."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from numba import njit, prange

from backend.computations import build_engineering_computations
from backend.geometry import compute_domain_bounds, voxelize_project
from backend.materials import MaterialRegistry

RESOLUTIONS: Dict[str, Tuple[int, int, int]] = {
    "draft": (44, 32, 32),
    "standard": (60, 40, 40),
    "fine": (76, 48, 48),
}


def compute_sun_vector(time_of_day: float, latitude_deg: float = 14.6) -> Tuple[float, float, float, float]:
    """Return unit vector pointing TOWARD the sun (sx, sy, sz) and sin(elevation)."""
    t = float(time_of_day)
    if t <= 6.0 or t >= 18.0:
        return (0.0, -1.0, 0.0, 0.0)
    hour_frac = (t - 6.0) / 12.0
    ang = hour_frac * math.pi  # 0 sunrise (+X east), pi/2 noon, pi sunset (-X west)
    lat_rad = math.radians(max(-60.0, min(60.0, latitude_deg)))
    sin_elev = math.sin(ang) * max(0.35, math.cos(lat_rad * 0.6))
    sx = -math.cos(ang)
    sy = max(0.05, sin_elev)
    sz = 0.25 * math.sin(lat_rad) + 0.12
    mag = math.sqrt(sx * sx + sy * sy + sz * sz)
    return (sx / mag, sy / mag, sz / mag, max(0.0, min(1.0, sin_elev)))


@njit
def _compute_3d_solar_flux(
    solid_mask: np.ndarray,
    mat_alpha: np.ndarray,
    mat_trans: np.ndarray,
    sx: float, sy: float, sz: float,
    irradiance: float,
    dx: float, dy: float, dz: float,
    q_sol: np.ndarray,
) -> None:
    """3D DDA raycast solar flux from top (+Y) and sunward side boundary through glazing."""
    nx, ny, nz = solid_mask.shape
    q_sol[:] = 0.0
    if irradiance <= 1.0 or sy <= 0.02:
        return
    # Travel direction from sun INTO scene
    rx_dir = -sx
    ry_dir = -sy
    rz_dir = -sz
    step = 0.48
    max_steps = int((nx + ny + nz) * 2.5)

    # Launch rays from top plane (+Y) with extended margins to cover tilted sun
    pad_x = int(abs(rx_dir / max(0.15, abs(ry_dir))) * ny) + 2
    pad_z = int(abs(rz_dir / max(0.15, abs(ry_dir))) * ny) + 2

    for ox_i in range(-pad_x, nx + pad_x):
        for oz_i in range(-pad_z, nz + pad_z):
            fx = ox_i + 0.5
            fy = ny - 0.05
            fz = oz_i + 0.5
            energy = irradiance
            last_x = -1; last_y = -1; last_z = -1
            for _ in range(max_steps):
                ix = int(math.floor(fx))
                iy = int(math.floor(fy))
                iz = int(math.floor(fz))
                if iy < 0:
                    break
                if ix >= 0 and ix < nx and iy >= 0 and iy < ny and iz >= 0 and iz < nz:
                    if ix != last_x or iy != last_y or iz != last_z:
                        last_x = ix; last_y = iy; last_z = iz
                        sm = solid_mask[ix, iy, iz]
                        if sm == 2:  # glazing: partially absorbs, mostly transmits
                            val = energy * mat_alpha[ix, iy, iz]
                            if val > q_sol[ix, iy, iz]:
                                q_sol[ix, iy, iz] = val
                            energy *= mat_trans[ix, iy, iz]
                            if energy < 5.0:
                                break
                        elif sm == 1:  # opaque solid/roof
                            val = energy * mat_alpha[ix, iy, iz]
                            if val > q_sol[ix, iy, iz]:
                                q_sol[ix, iy, iz] = val
                            break
                elif fx < -pad_x - 2 or fx > nx + pad_x + 2 or fz < -pad_z - 2 or fz > nz + pad_z + 2:
                    break
                fx += rx_dir * step
                fy += ry_dir * step
                fz += rz_dir * step


@njit(parallel=True)
def _advect_3d(
    u: np.ndarray, v: np.ndarray, w: np.ndarray,
    u0: np.ndarray, v0: np.ndarray, w0: np.ndarray,
    T: np.ndarray, T0: np.ndarray,
    active: np.ndarray, bc_mask: np.ndarray,
    dt: float, dx: float, dy: float, dz: float,
    nu: float, thermal_on: int, damp: float,
) -> None:
    nx, ny, nz = active.shape
    inv_dx = dt / dx
    inv_dy = dt / dy
    inv_dz = dt / dz
    # Simple viscous damping factor scaled by kinematic viscosity
    visc_damp = math.exp(-nu * dt * 2.0 / max(1e-4, min(dx, min(dy, dz)) ** 2))
    if visc_damp < 0.85:
        visc_damp = 0.85
    keep = damp * visc_damp

    for ix in prange(1, nx - 1):
        for iy in range(1, ny - 1):
            for iz in range(1, nz - 1):
                if active[ix, iy, iz] != 1:
                    u[ix, iy, iz] = 0.0
                    v[ix, iy, iz] = 0.0
                    w[ix, iy, iz] = 0.0
                    continue
                if bc_mask[ix, iy, iz] == 1:
                    continue

                bx = ix - u0[ix, iy, iz] * inv_dx
                by = iy - v0[ix, iy, iz] * inv_dy
                bz = iz - w0[ix, iy, iz] * inv_dz

                if bx < 0.5: bx = 0.5
                elif bx > nx - 1.5: bx = nx - 1.5
                if by < 0.5: by = 0.5
                elif by > ny - 1.5: by = ny - 1.5
                if bz < 0.5: bz = 0.5
                elif bz > nz - 1.5: bz = nz - 1.5

                i0 = int(math.floor(bx)); fx = bx - i0
                j0 = int(math.floor(by)); fy = by - j0
                k0 = int(math.floor(bz)); fz = bz - k0
                i1 = i0 + 1; j1 = j0 + 1; k1 = k0 + 1

                w000 = (1.0 - fx) * (1.0 - fy) * (1.0 - fz)
                w100 = fx * (1.0 - fy) * (1.0 - fz)
                w010 = (1.0 - fx) * fy * (1.0 - fz)
                w110 = fx * fy * (1.0 - fz)
                w001 = (1.0 - fx) * (1.0 - fy) * fz
                w101 = fx * (1.0 - fy) * fz
                w011 = (1.0 - fx) * fy * fz
                w111 = fx * fy * fz

                su = (
                    w000 * u0[i0, j0, k0] + w100 * u0[i1, j0, k0] + w010 * u0[i0, j1, k0] + w110 * u0[i1, j1, k0]
                    + w001 * u0[i0, j0, k1] + w101 * u0[i1, j0, k1] + w011 * u0[i0, j1, k1] + w111 * u0[i1, j1, k1]
                )
                sv = (
                    w000 * v0[i0, j0, k0] + w100 * v0[i1, j0, k0] + w010 * v0[i0, j1, k0] + w110 * v0[i1, j1, k0]
                    + w001 * v0[i0, j0, k1] + w101 * v0[i1, j0, k1] + w011 * v0[i0, j1, k1] + w111 * v0[i1, j1, k1]
                )
                sw = (
                    w000 * w0[i0, j0, k0] + w100 * w0[i1, j0, k0] + w010 * w0[i0, j1, k0] + w110 * w0[i1, j1, k0]
                    + w001 * w0[i0, j0, k1] + w101 * w0[i1, j0, k1] + w011 * w0[i0, j1, k1] + w111 * w0[i1, j1, k1]
                )
                u[ix, iy, iz] = max(-60.0, min(60.0, su * keep))
                v[ix, iy, iz] = max(-60.0, min(60.0, sv * keep))
                w[ix, iy, iz] = max(-60.0, min(60.0, sw * keep))

                if thermal_on == 1:
                    t_sum = 0.0
                    wt = 0.0
                    if active[i0, j0, k0] == 1: t_sum += w000 * T0[i0, j0, k0]; wt += w000
                    if active[i1, j0, k0] == 1: t_sum += w100 * T0[i1, j0, k0]; wt += w100
                    if active[i0, j1, k0] == 1: t_sum += w010 * T0[i0, j1, k0]; wt += w010
                    if active[i1, j1, k0] == 1: t_sum += w110 * T0[i1, j1, k0]; wt += w110
                    if active[i0, j0, k1] == 1: t_sum += w001 * T0[i0, j0, k1]; wt += w001
                    if active[i1, j0, k1] == 1: t_sum += w101 * T0[i1, j0, k1]; wt += w101
                    if active[i0, j1, k1] == 1: t_sum += w011 * T0[i0, j1, k1]; wt += w011
                    if active[i1, j1, k1] == 1: t_sum += w111 * T0[i1, j1, k1]; wt += w111
                    if wt > 0.01:
                        T[ix, iy, iz] = t_sum / wt


@njit
def _compute_div_3d(
    u: np.ndarray, v: np.ndarray, w: np.ndarray,
    active: np.ndarray, bc_mask: np.ndarray,
    dx: float, dy: float, dz: float,
    rho: float, dt: float,
    div: np.ndarray,
) -> float:
    nx, ny, nz = active.shape
    scale = rho / max(1e-6, dt)
    max_div = 0.0
    for ix in range(1, nx - 1):
        for iy in range(1, ny - 1):
            for iz in range(1, nz - 1):
                if active[ix, iy, iz] != 1:
                    div[ix, iy, iz] = 0.0
                    continue
                if bc_mask[ix, iy, iz] == 2:
                    div[ix, iy, iz] = 0.0
                    continue
                ux_p = u[ix + 1, iy, iz] if active[ix + 1, iy, iz] == 1 else 0.0
                ux_m = u[ix - 1, iy, iz] if active[ix - 1, iy, iz] == 1 else 0.0
                vy_p = v[ix, iy + 1, iz] if active[ix, iy + 1, iz] == 1 else 0.0
                vy_m = v[ix, iy - 1, iz] if active[ix, iy - 1, iz] == 1 else 0.0
                wz_p = w[ix, iy, iz + 1] if active[ix, iy, iz + 1] == 1 else 0.0
                wz_m = w[ix, iy, iz - 1] if active[ix, iy, iz - 1] == 1 else 0.0
                d_val = 0.5 * ((ux_p - ux_m) / dx + (vy_p - vy_m) / dy + (wz_p - wz_m) / dz)
                ad = abs(d_val)
                if ad > max_div:
                    max_div = ad
                div[ix, iy, iz] = -d_val * scale
    return max_div


@njit(parallel=True)
def _sor_color_3d(
    p: np.ndarray, div: np.ndarray,
    active: np.ndarray, bc_mask: np.ndarray,
    idx2: float, idy2: float, idz2: float,
    omega: float, color: int,
) -> None:
    nx, ny, nz = active.shape
    for ix in prange(1, nx - 1):
        for iy in range(1, ny - 1):
            start_z = 1 + ((ix + iy + color) & 1)
            for iz in range(start_z, nz - 1, 2):
                if active[ix, iy, iz] != 1:
                    continue
                if bc_mask[ix, iy, iz] == 2:
                    p[ix, iy, iz] = 0.0
                    continue
                denom = 0.0
                rhs = div[ix, iy, iz]
                if active[ix - 1, iy, iz] == 1: rhs += p[ix - 1, iy, iz] * idx2; denom += idx2
                if active[ix + 1, iy, iz] == 1: rhs += p[ix + 1, iy, iz] * idx2; denom += idx2
                if active[ix, iy - 1, iz] == 1: rhs += p[ix, iy - 1, iz] * idy2; denom += idy2
                if active[ix, iy + 1, iz] == 1: rhs += p[ix, iy + 1, iz] * idy2; denom += idy2
                if active[ix, iy, iz - 1] == 1: rhs += p[ix, iy, iz - 1] * idz2; denom += idz2
                if active[ix, iy, iz + 1] == 1: rhs += p[ix, iy, iz + 1] * idz2; denom += idz2
                if denom > 1e-12:
                    p_new = rhs / denom
                    p[ix, iy, iz] = p[ix, iy, iz] + omega * (p_new - p[ix, iy, iz])


@njit(parallel=True)
def _project_vel_3d(
    u: np.ndarray, v: np.ndarray, w: np.ndarray,
    p: np.ndarray, active: np.ndarray, bc_mask: np.ndarray,
    dt_over_rho: float, dx: float, dy: float, dz: float,
) -> None:
    nx, ny, nz = active.shape
    sx = 0.5 * dt_over_rho / dx
    sy = 0.5 * dt_over_rho / dy
    sz = 0.5 * dt_over_rho / dz
    for ix in prange(1, nx - 1):
        for iy in range(1, ny - 1):
            for iz in range(1, nz - 1):
                if active[ix, iy, iz] != 1 or bc_mask[ix, iy, iz] == 1:
                    continue
                pc = p[ix, iy, iz]
                px_m = p[ix - 1, iy, iz] if active[ix - 1, iy, iz] == 1 else pc
                px_p = p[ix + 1, iy, iz] if active[ix + 1, iy, iz] == 1 else pc
                py_m = p[ix, iy - 1, iz] if active[ix, iy - 1, iz] == 1 else pc
                py_p = p[ix, iy + 1, iz] if active[ix, iy + 1, iz] == 1 else pc
                pz_m = p[ix, iy, iz - 1] if active[ix, iy, iz - 1] == 1 else pc
                pz_p = p[ix, iy, iz + 1] if active[ix, iy, iz + 1] == 1 else pc
                u[ix, iy, iz] = max(-60.0, min(60.0, u[ix, iy, iz] - (px_p - px_m) * sx))
                v[ix, iy, iz] = max(-60.0, min(60.0, v[ix, iy, iz] - (py_p - py_m) * sy))
                w[ix, iy, iz] = max(-60.0, min(60.0, w[ix, iy, iz] - (pz_p - pz_m) * sz))


@njit(parallel=True)
def _step_thermal_3d(
    T: np.ndarray, T0: np.ndarray,
    u: np.ndarray, v: np.ndarray, w: np.ndarray,
    solid_mask: np.ndarray, active: np.ndarray, bc_mask: np.ndarray,
    mat_k: np.ndarray, mat_uval: np.ndarray, mat_rho_cp: np.ndarray,
    q_sol: np.ndarray,
    t_amb: float, kf_fluid: float,
    heater_temp: float,
    dt_th: float,
) -> float:
    """Multi-material conjugate heat transfer (solar + harmonic-mean conduction + fluid convection)."""
    nx, ny, nz = solid_mask.shape
    max_dt = 0.0
    for ix in prange(1, nx - 1):
        for iy in range(1, ny - 1):
            for iz in range(1, nz - 1):
                if bc_mask[ix, iy, iz] == 4:
                    T[ix, iy, iz] = heater_temp
                    continue
                if active[ix, iy, iz] == -1:
                    T[ix, iy, iz] = t_amb
                    continue

                sm = solid_mask[ix, iy, iz]
                tc = T0[ix, iy, iz]

                if sm == 1 or sm == 2:
                    # Solid / glazing voxel: solar gain + sky cooling + harmonic-mean conduction
                    qs = q_sol[ix, iy, iz]
                    u_c = mat_uval[ix, iy, iz]
                    k_c = mat_k[ix, iy, iz]
                    # Pseudo-accelerated thermal equilibrium scaling preserving true material alpha/U/k differentiation!
                    rc_scale = 1.0 / max(0.45, math.sqrt(mat_rho_cp[ix, iy, iz] / 1.4e6))
                    # Solar equilibrium peak ~= t_amb + 0.042 * q_sol / h_loss (e.g. GI sheet ~58C, cool roof ~34C!)
                    d_solar = qs * 0.0115 * rc_scale
                    # Convective/radiative loss to ambient air on exposed faces
                    d_loss = -0.22 * rc_scale * (tc - t_amb) if (qs > 1.0 or u_c > 0.0) else 0.0
                    d_cond = 0.0

                    # 6 neighbors
                    for d_idx in range(6):
                        ni = ix; nj = iy; nk = iz
                        if d_idx == 0: ni -= 1
                        elif d_idx == 1: ni += 1
                        elif d_idx == 2: nj -= 1
                        elif d_idx == 3: nj += 1
                        elif d_idx == 4: nk -= 1
                        else: nk += 1
                        if bc_mask[ni, nj, nk] == 4:
                            d_cond += 0.35 * (heater_temp - tc)
                        elif solid_mask[ni, nj, nk] > 0:
                            k_n = mat_k[ni, nj, nk]
                            k_harm = (2.0 * k_c * k_n) / max(1e-5, k_c + k_n)
                            # Normalize conduction cleanly so foam (0.032) blocks vs copper (385) spreads rapidly
                            alpha_ij = min(0.18, 0.012 * math.log1p(k_harm * 4.0) + 0.008 * min(k_harm, 3.0))
                            d_cond += alpha_ij * (T0[ni, nj, nk] - tc)
                        elif active[ni, nj, nk] == 1:
                            spd = math.sqrt(u[ni, nj, nk] ** 2 + v[ni, nj, nk] ** 2 + w[ni, nj, nk] ** 2)
                            h_conv = (0.03 + 0.035 * min(spd, 6.0)) * min(1.5, max(0.15, u_c / 3.0))
                            d_cond += h_conv * (T0[ni, nj, nk] - tc)

                    t_new = max(-30.0, min(260.0, tc + (d_solar + d_loss + d_cond) * dt_th))
                    T[ix, iy, iz] = t_new
                else:
                    # Active fluid voxel: diffusion + convective pickup from touching solids/heaters
                    d_sum = 0.0
                    spd = math.sqrt(u[ix, iy, iz] ** 2 + v[ix, iy, iz] ** 2 + w[ix, iy, iz] ** 2)
                    k_diff = min(0.06, 0.018 + 0.012 * kf_fluid)
                    for d_idx in range(6):
                        ni = ix; nj = iy; nk = iz
                        if d_idx == 0: ni -= 1
                        elif d_idx == 1: ni += 1
                        elif d_idx == 2: nj -= 1
                        elif d_idx == 3: nj += 1
                        elif d_idx == 4: nk -= 1
                        else: nk += 1
                        if bc_mask[ni, nj, nk] == 4:
                            d_sum += (0.28 + 0.06 * min(spd, 6.0)) * (heater_temp - tc)
                        elif solid_mask[ni, nj, nk] > 0:
                            u_n = mat_uval[ni, nj, nk]
                            h_pick = (0.04 + 0.03 * min(spd, 6.0)) * min(1.6, max(0.20, u_n / 2.2))
                            d_sum += h_pick * (T0[ni, nj, nk] - tc)
                        elif active[ni, nj, nk] == 1:
                            d_sum += k_diff * (T0[ni, nj, nk] - tc)
                    t_new = max(-30.0, min(220.0, tc + d_sum * dt_th))
                    T[ix, iy, iz] = t_new

                diff = abs(T[ix, iy, iz] - tc)
                if diff > max_dt:
                    max_dt = diff
    return max_dt


def _apply_outer_bcs(
    u: np.ndarray, v: np.ndarray, w: np.ndarray, p: np.ndarray, T: np.ndarray,
    active: np.ndarray, bc_mask: np.ndarray,
    flow_mode: str, flow_axis: str, flow_speed: float, t_amb: float,
    bc_dir_grid: Optional[np.ndarray], bc_vel_grid: Optional[np.ndarray],
) -> None:
    nx, ny, nz = active.shape
    if flow_mode == "external":
        vx, vy, vz = (flow_speed, 0.0, 0.0)
        if flow_axis == "-x": vx = -flow_speed
        elif flow_axis == "+z": vx, vz = 0.0, flow_speed
        elif flow_axis == "-z": vx, vz = 0.0, -flow_speed

        # Inlet / outlet tunnel faces
        if flow_axis == "+x":
            u[0, :, :] = vx; v[0, :, :] = 0.0; w[0, :, :] = 0.0; T[0, :, :] = t_amb
            u[-1, :, :] = np.maximum(0.0, u[-2, :, :]); v[-1, :, :] = v[-2, :, :]; w[-1, :, :] = w[-2, :, :]; p[-1, :, :] = 0.0; T[-1, :, :] = T[-2, :, :]
        elif flow_axis == "-x":
            u[-1, :, :] = vx; v[-1, :, :] = 0.0; w[-1, :, :] = 0.0; T[-1, :, :] = t_amb
            u[0, :, :] = np.minimum(0.0, u[1, :, :]); v[0, :, :] = v[1, :, :]; w[0, :, :] = w[1, :, :]; p[0, :, :] = 0.0; T[0, :, :] = T[1, :, :]
        elif flow_axis == "+z":
            u[:, :, 0] = 0.0; v[:, :, 0] = 0.0; w[:, :, 0] = vz; T[:, :, 0] = t_amb
            u[:, :, -1] = u[:, :, -2]; v[:, :, -1] = v[:, :, -2]; w[:, :, -1] = np.maximum(0.0, w[:, :, -2]); p[:, :, -1] = 0.0; T[:, :, -1] = T[:, :, -2]
        else:
            u[:, :, -1] = 0.0; v[:, :, -1] = 0.0; w[:, :, -1] = vz; T[:, :, -1] = t_amb
            u[:, :, 0] = u[:, :, 1]; v[:, :, 0] = v[:, :, 1]; w[:, :, 0] = np.minimum(0.0, w[:, :, 1]); p[:, :, 0] = 0.0; T[:, :, 0] = T[:, :, 1]

        # Side & top open slip boundaries
        if flow_axis in ("+x", "-x"):
            u[:, :, 0] = u[:, :, 1]; v[:, :, 0] = v[:, :, 1]; w[:, :, 0] = 0.0; T[:, :, 0] = t_amb
            u[:, :, -1] = u[:, :, -2]; v[:, :, -1] = v[:, :, -2]; w[:, :, -1] = 0.0; T[:, :, -1] = t_amb
        else:
            u[0, :, :] = 0.0; v[0, :, :] = v[1, :, :]; w[0, :, :] = w[1, :, :]; T[0, :, :] = t_amb
            u[-1, :, :] = 0.0; v[-1, :, :] = v[-2, :, :]; w[-1, :, :] = w[-2, :, :]; T[-1, :, :] = t_amb

        # Sky top (+Y): free outflow for rising thermal plumes; Ground (-Y): no-slip
        u[:, -1, :] = u[:, -2, :]; v[:, -1, :] = np.maximum(0.0, v[:, -2, :]); w[:, -1, :] = w[:, -2, :]; p[:, -1, :] = 0.0; T[:, -1, :] = t_amb
        u[:, 0, :] = 0.0; v[:, 0, :] = 0.0; w[:, 0, :] = 0.0; T[:, 0, :] = T[:, 1, :]

    # Tagged 3D boundary zones (Inlet=1, Outlet=2, Fan=3)
    in_mask = (bc_mask == 1) & (active == 1)
    if np.any(in_mask):
        if bc_dir_grid is not None and bc_vel_grid is not None:
            u[in_mask] = bc_dir_grid[in_mask, 0] * bc_vel_grid[in_mask]
            v[in_mask] = bc_dir_grid[in_mask, 1] * bc_vel_grid[in_mask]
            w[in_mask] = bc_dir_grid[in_mask, 2] * bc_vel_grid[in_mask]
        else:
            u[in_mask] = flow_speed
            v[in_mask] = 0.0
            w[in_mask] = 0.0
        T[in_mask] = t_amb

    fan_mask = (bc_mask == 3) & (active == 1)
    if np.any(fan_mask) and bc_dir_grid is not None and bc_vel_grid is not None:
        u[fan_mask] = 0.5 * u[fan_mask] + 0.5 * bc_dir_grid[fan_mask, 0] * bc_vel_grid[fan_mask]
        v[fan_mask] = 0.5 * v[fan_mask] + 0.5 * bc_dir_grid[fan_mask, 1] * bc_vel_grid[fan_mask]
        w[fan_mask] = 0.5 * w[fan_mask] + 0.5 * bc_dir_grid[fan_mask, 2] * bc_vel_grid[fan_mask]

    out_mask = (bc_mask == 2) & (active == 1)
    if np.any(out_mask):
        p[out_mask] = 0.0

    # Zero inside blocked/inactive cells
    blocked = active != 1
    u[blocked] = 0.0
    v[blocked] = 0.0
    w[blocked] = 0.0


def _sample_trilinear(arr: np.ndarray, gx: float, gy: float, gz: float) -> float:
    nx, ny, nz = arr.shape
    cx = max(0.0, min(nx - 1.001, gx))
    cy = max(0.0, min(ny - 1.001, gy))
    cz = max(0.0, min(nz - 1.001, gz))
    i0 = int(cx); fx = cx - i0
    j0 = int(cy); fy = cy - j0
    k0 = int(cz); fz = cz - k0
    i1 = i0 + 1; j1 = j0 + 1; k1 = k0 + 1
    return float(
        (1 - fx) * (1 - fy) * (1 - fz) * arr[i0, j0, k0]
        + fx * (1 - fy) * (1 - fz) * arr[i1, j0, k0]
        + (1 - fx) * fy * (1 - fz) * arr[i0, j1, k0]
        + fx * fy * (1 - fz) * arr[i1, j1, k0]
        + (1 - fx) * (1 - fy) * fz * arr[i0, j0, k1]
        + fx * (1 - fy) * fz * arr[i1, j0, k1]
        + (1 - fx) * fy * fz * arr[i0, j1, k1]
        + fx * fy * fz * arr[i1, j1, k1]
    )


def trace_3d_streamlines(
    u: np.ndarray, v: np.ndarray, w: np.ndarray, T: np.ndarray,
    active: np.ndarray, bc_mask: np.ndarray,
    dmin: np.ndarray, dx: float, dy: float, dz: float,
    flow_mode: str, flow_axis: str,
    n_lines: int = 84, max_steps: int = 90,
) -> List[List[List[float]]]:
    """Integrate RK2 3D streamlines in world coordinates [[x,y,z,speed,temp], ...]."""
    nx, ny, nz = active.shape
    seeds: List[Tuple[float, float, float]] = []

    if flow_mode == "internal":
        in_pts = np.argwhere((bc_mask == 1) & (active == 1))
        if len(in_pts) > 0:
            step = max(1, len(in_pts) // max(1, n_lines))
            for idx in range(0, len(in_pts), step):
                p = in_pts[idx]
                seeds.append((float(p[0]) + 0.5, float(p[1]) + 0.5, float(p[2]) + 0.5))
    else:
        rng = np.random.default_rng(42)
        # Seed upstream sheet + core near model center so both wake & indoor circulation appear
        for _ in range(int(n_lines * 0.65)):
            if flow_axis == "+x":
                seeds.append((2.0, float(rng.uniform(2, ny * 0.75)), float(rng.uniform(nz * 0.2, nz * 0.8))))
            elif flow_axis == "-x":
                seeds.append((nx - 2.5, float(rng.uniform(2, ny * 0.75)), float(rng.uniform(nz * 0.2, nz * 0.8))))
            elif flow_axis == "+z":
                seeds.append((float(rng.uniform(nx * 0.2, nx * 0.8)), float(rng.uniform(2, ny * 0.75)), 2.0))
            else:
                seeds.append((float(rng.uniform(nx * 0.2, nx * 0.8)), float(rng.uniform(2, ny * 0.75)), nz - 2.5))
        fluid_pts = np.argwhere(active == 1)
        if len(fluid_pts) > 0:
            # Focus some seeds around central model box
            mid = fluid_pts[
                (fluid_pts[:, 0] > nx * 0.22) & (fluid_pts[:, 0] < nx * 0.68)
                & (fluid_pts[:, 1] > 1) & (fluid_pts[:, 1] < ny * 0.65)
                & (fluid_pts[:, 2] > nz * 0.25) & (fluid_pts[:, 2] < nz * 0.75)
            ]
            pool = mid if len(mid) > 10 else fluid_pts
            picks = rng.choice(len(pool), size=min(int(n_lines * 0.35), len(pool)), replace=False)
            for idx in picks:
                p = pool[idx]
                seeds.append((float(p[0]) + 0.5, float(p[1]) + 0.5, float(p[2]) + 0.5))

    lines: List[List[List[float]]] = []
    min_cell = min(dx, dy, dz)
    for sx, sy, sz in seeds[:n_lines]:
        gx, gy, gz = sx, sy, sz
        line: List[List[float]] = []
        for _ in range(max_steps):
            ix, iy, iz = int(gx), int(gy), int(gz)
            if ix < 0 or ix >= nx or iy < 0 or iy >= ny or iz < 0 or iz >= nz:
                break
            if active[ix, iy, iz] != 1:
                break
            u1 = _sample_trilinear(u, gx, gy, gz)
            v1 = _sample_trilinear(v, gx, gy, gz)
            w1 = _sample_trilinear(w, gx, gy, gz)
            spd = math.sqrt(u1 * u1 + v1 * v1 + w1 * w1)
            if spd < 1e-3:
                break
            temp = _sample_trilinear(T, gx, gy, gz)
            wx = float(dmin[0] + gx * dx)
            wy = float(dmin[1] + gy * dy)
            wz = float(dmin[2] + gz * dz)
            line.append([round(wx, 3), round(wy, 3), round(wz, 3), round(spd, 3), round(temp, 2)])

            # Step ~0.6 cell length along local velocity
            dt_l = (0.65 * min_cell) / spd
            mx = gx + 0.5 * u1 * dt_l / dx
            my = gy + 0.5 * v1 * dt_l / dy
            mz = gz + 0.5 * w1 * dt_l / dz
            u2 = _sample_trilinear(u, mx, my, mz)
            v2 = _sample_trilinear(v, mx, my, mz)
            w2 = _sample_trilinear(w, mx, my, mz)
            gx += u2 * dt_l / dx
            gy += v2 * dt_l / dy
            gz += w2 * dt_l / dz
        if len(line) >= 4:
            lines.append(line)
    return lines


def _compute_part_telemetry(
    proj: Dict[str, Any],
    registry: MaterialRegistry,
    part_grid: np.ndarray,
    bc_part_grid: np.ndarray,
    T: np.ndarray,
    p: np.ndarray,
    q_sol: np.ndarray,
    dx: float, dy: float, dz: float,
    t_amb: float,
) -> Tuple[List[Dict[str, Any]], float, float, float, float, float]:
    nx, ny, nz = part_grid.shape
    all_mats = registry.get_by_id_map()
    part_results: List[Dict[str, Any]] = []
    tot_solar_w = 0.0
    tot_cond_w = 0.0
    fx = 0.0; fy = 0.0; fz = 0.0
    cell_area_xy = dx * dy; cell_area_yz = dy * dz; cell_area_xz = dx * dz

    # Precompute net pressure force on solid boundary faces
    solid_b = part_grid >= 0
    for ix in range(1, nx - 1):
        for iy in range(1, ny - 1):
            for iz in range(1, nz - 1):
                if not solid_b[ix, iy, iz]:
                    continue
                if not solid_b[ix - 1, iy, iz]: fx += p[ix - 1, iy, iz] * cell_area_yz
                if not solid_b[ix + 1, iy, iz]: fx -= p[ix + 1, iy, iz] * cell_area_yz
                if not solid_b[ix, iy - 1, iz]: fy += p[ix, iy - 1, iz] * cell_area_xz
                if not solid_b[ix, iy + 1, iz]: fy -= p[ix, iy + 1, iz] * cell_area_xz
                if not solid_b[ix, iy, iz - 1]: fz += p[ix, iy, iz - 1] * cell_area_xy
                if not solid_b[ix, iy, iz + 1]: fz -= p[ix, iy, iz + 1] * cell_area_xy

    for idx, part in enumerate(proj["parts"]):
        mat = all_mats.get(part["material_key"]) or registry.get("concrete")
        mask = (part_grid == idx) | (bc_part_grid == idx)
        if np.any(mask):
            t_avg = float(np.mean(T[mask]))
            t_peak = float(np.max(T[mask]))
            # Pressure on adjacent fluid cells
            p_avg = float(np.mean(p[mask]))
            q_s_avg = float(np.mean(q_sol[mask]))
            sol_w = float(np.sum(q_sol[mask]) * (dx * dz))
            tot_solar_w += sol_w
            if mat["behavior"] in ("roof", "solid", "glazing") and t_avg > t_amb:
                tot_cond_w += mat["u_val"] * part["area_m2"] * 0.5 * (t_avg - t_amb)
        else:
            t_avg = t_amb; t_peak = t_amb; p_avg = 0.0; q_s_avg = 0.0; sol_w = 0.0

        part_results.append({
            "part_id": part["part_id"],
            "name": part["name"],
            "role": part["role"],
            "material_key": mat["key"],
            "material_name": mat["name"],
            "category": mat["category"],
            "k": mat["k"],
            "absorb": mat["absorb"],
            "u_val": mat["u_val"],
            "rho": mat["rho"],
            "volume_m3": part["volume_m3"],
            "t_avg_c": round(t_avg, 2),
            "t_peak_c": round(t_peak, 2),
            "p_avg_pa": round(p_avg, 2),
            "solar_w": round(sol_w, 1),
            "solar_flux_wm2": round(q_s_avg, 1),
        })

    return part_results, tot_solar_w, tot_cond_w, float(fx), float(fy), float(fz)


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
    """Run full 3D coupled Navier-Stokes + CHT + solar solver and return fields & computations."""
    nx, ny, nz = RESOLUTIONS.get(resolution, RESOLUTIONS["standard"])
    dmin, dmax = compute_domain_bounds(proj, flow_mode=flow_mode, flow_axis=flow_axis)
    if progress_cb:
        progress_cb(5.0, 0, {}, f"Voxelizing 3D model onto {nx}×{ny}×{nz} grid...")

    vox = voxelize_project(proj, nx, ny, nz, dmin, dmax, registry, flow_mode=flow_mode)
    solid_mask = vox["solid_mask"]
    active = vox["active"]
    bc_mask = vox["bc_mask"]
    part_grid = vox["part_grid"]
    bc_part_grid = vox["bc_part_grid"]
    dx = float(vox["dx"]); dy = float(vox["dy"]); dz = float(vox["dz"])

    flow_speed = max(0.05, float(env.get("flow_speed_ms", 2.5)))
    t_amb = float(env.get("temp_c", 27.0))
    gravity = float(env.get("gravity", 9.81))
    thermal_on = bool(env.get("thermal_enabled", True))
    solar_on = bool(env.get("solar_enabled", False)) and thermal_on
    time_of_day = float(env.get("time_of_day", 12.5))
    peak_irr = float(env.get("peak_irradiance_wm2", 950.0))
    latitude = float(env.get("latitude_deg", 14.6))

    rho = float(fluid["rho"])
    nu = float(fluid["nu"])
    beta = float(fluid["beta"])
    kf = float(fluid["k_f"])

    # Per-voxel BC direction & velocity overrides from tagged inlet/fan parts
    bc_dir_grid = np.zeros((nx, ny, nz, 3), dtype=np.float32)
    bc_vel_grid = np.zeros((nx, ny, nz), dtype=np.float32)
    heater_temp = 75.0
    for idx, p_meta in enumerate(proj["parts"]):
        role = p_meta["role"]
        if role not in ("inlet", "fan", "heater"):
            continue
        pbc = p_meta.get("bc", {})
        if role == "heater":
            heater_temp = max(heater_temp, float(pbc.get("temp_c", 80.0)))
            continue
        sel = bc_part_grid == idx
        if not np.any(sel):
            continue
        dvec = pbc.get("direction", [1.0, 0.0, 0.0])
        mag = max(1e-6, math.sqrt(sum(float(x) ** 2 for x in dvec)))
        bc_dir_grid[sel, 0] = float(dvec[0]) / mag
        bc_dir_grid[sel, 1] = float(dvec[1]) / mag
        bc_dir_grid[sel, 2] = float(dvec[2]) / mag
        # Use flow_speed if user hasn't explicitly customized inlet speed or keep higher of part speed / env speed
        part_v = float(pbc.get("velocity_ms", 0.0))
        bc_vel_grid[sel] = part_v if part_v > 0.05 else flow_speed

    # Allocate 3D fields
    u = np.zeros((nx, ny, nz), dtype=np.float32)
    v = np.zeros((nx, ny, nz), dtype=np.float32)
    w = np.zeros((nx, ny, nz), dtype=np.float32)
    u0 = np.zeros_like(u); v0 = np.zeros_like(v); w0 = np.zeros_like(w)
    p = np.zeros((nx, ny, nz), dtype=np.float32)
    div = np.zeros((nx, ny, nz), dtype=np.float32)
    T = np.full((nx, ny, nz), t_amb, dtype=np.float32)
    T0 = np.full((nx, ny, nz), t_amb, dtype=np.float32)
    q_sol = np.zeros((nx, ny, nz), dtype=np.float32)

    # Compute 3D Solar Raycasting once (or if solar enabled)
    i_dni = 0.0
    if solar_on:
        sx, sy, sz, sin_elev = compute_sun_vector(time_of_day, latitude)
        i_dni = peak_irr * math.pow(sin_elev, 0.78) if sin_elev > 0.01 else 0.0
        if progress_cb:
            progress_cb(10.0, 0, {}, f"Raycasting 3D solar flux ({i_dni:.0f} W/m²)...")
        _compute_3d_solar_flux(solid_mask, vox["mat_alpha"], vox["mat_trans"], sx, sy, sz, i_dni, dx, dy, dz, q_sol)

    # Pre-seed gentle uniform flow for faster external convergence
    if flow_mode == "external":
        vx, vz = (flow_speed, 0.0)
        if flow_axis == "-x": vx = -flow_speed
        elif flow_axis == "+z": vx, vz = 0.0, flow_speed
        elif flow_axis == "-z": vx, vz = 0.0, -flow_speed
        act_mask = active == 1
        u[act_mask] = vx
        w[act_mask] = vz

    # Pre-seed heater temp
    T[bc_mask == 4] = heater_temp

    n_iters = {"draft": 65, "standard": 95, "fine": 120}.get(resolution, 95)
    min_h = min(dx, dy, dz)
    # Stable CFL-bounded timestep
    dt = min(0.25, 0.45 * min_h / max(0.5, flow_speed))
    idx2 = 1.0 / (dx * dx); idy2 = 1.0 / (dy * dy); idz2 = 1.0 / (dz * dz)
    sor_iters = 26 if flow_mode == "internal" else 18
    omega = 1.55

    residuals: List[Dict[str, float]] = []
    _apply_outer_bcs(u, v, w, p, T, active, bc_mask, flow_mode, flow_axis, flow_speed, t_amb, bc_dir_grid, bc_vel_grid)

    for it in range(1, n_iters + 1):
        # Buoyancy body force in fluid when thermal enabled
        if thermal_on:
            buoy_mask = active == 1
            v[buoy_mask] += np.clip(gravity * beta * (T[buoy_mask] - t_amb) * dt * 2.0, -1.5, 1.5)

        u0[:] = u; v0[:] = v; w0[:] = w; T0[:] = T
        _advect_3d(u, v, w, u0, v0, w0, T, T0, active, bc_mask, dt, dx, dy, dz, nu, 1 if thermal_on else 0, 0.992)
        _apply_outer_bcs(u, v, w, p, T, active, bc_mask, flow_mode, flow_axis, flow_speed, t_amb, bc_dir_grid, bc_vel_grid)

        max_div = _compute_div_3d(u, v, w, active, bc_mask, dx, dy, dz, rho, dt, div)
        for _ in range(sor_iters):
            _sor_color_3d(p, div, active, bc_mask, idx2, idy2, idz2, omega, 0)
            _sor_color_3d(p, div, active, bc_mask, idx2, idy2, idz2, omega, 1)

        _project_vel_3d(u, v, w, p, active, bc_mask, dt / rho, dx, dy, dz)
        _apply_outer_bcs(u, v, w, p, T, active, bc_mask, flow_mode, flow_axis, flow_speed, t_amb, bc_dir_grid, bc_vel_grid)

        max_dt = 0.0
        if thermal_on:
            T0[:] = T
            max_dt = _step_thermal_3d(
                T, T0, u, v, w, solid_mask, active, bc_mask,
                vox["mat_k"], vox["mat_uval"], vox["mat_rho_cp"], q_sol,
                t_amb, kf, heater_temp, 0.65,
            )

        if it == 1 or it % 5 == 0 or it == n_iters:
            du = float(np.sqrt(np.mean((u - u0) ** 2 + (v - v0) ** 2 + (w - w0) ** 2)))
            res_item = {"iter": float(it), "div": round(max_div, 5), "du": round(du, 5), "dT": round(max_dt, 4)}
            residuals.append(res_item)
            if progress_cb:
                pct = 12.0 + 78.0 * (it / n_iters)
                progress_cb(pct, it, res_item, f"Iter {it}/{n_iters} · div={max_div:.4f} · ΔU={du:.4f}")

    # Shift pressure gauge so outlet/farfield reference = 0 Pa
    act_fluid = active == 1
    if np.any(act_fluid):
        out_sel = (bc_mask == 2) & act_fluid
        p_ref = float(np.mean(p[out_sel])) if np.any(out_sel) else float(np.median(p[act_fluid]))
        p[act_fluid] -= p_ref
    p[~act_fluid] = 0.0

    # Replace NaNs defensively
    for arr in (u, v, w, p, T):
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    if progress_cb:
        progress_cb(93.0, n_iters, residuals[-1] if residuals else {}, "Tracing 3D streamlines & computing report...")

    speed = np.sqrt(u * u + v * v + w * w)
    v_max = float(np.max(speed[act_fluid])) if np.any(act_fluid) else 0.0
    v_mean = float(np.mean(speed[act_fluid])) if np.any(act_fluid) else 0.0
    p_min = float(np.min(p[act_fluid])) if np.any(act_fluid) else 0.0
    p_max = float(np.max(p[act_fluid])) if np.any(act_fluid) else 0.0
    t_fluid_avg = float(np.mean(T[act_fluid])) if np.any(act_fluid) else t_amb
    sol_vox = solid_mask > 0
    t_solid_avg = float(np.mean(T[sol_vox])) if np.any(sol_vox) else t_amb
    t_solid_peak = float(np.max(T[sol_vox])) if np.any(sol_vox) else t_amb

    # Inlet/outlet flow integration
    in_sel = (bc_mask == 1) & act_fluid
    if flow_mode == "internal" and np.any(in_sel):
        q_in = float(np.sum(speed[in_sel]) * dy * dz)
        out_sel = (bc_mask == 2) & act_fluid
        q_out = float(np.sum(speed[out_sel]) * dy * dz) if np.any(out_sel) else q_in
        dp_pa = float(np.mean(p[in_sel]) - (np.mean(p[out_sel]) if np.any(out_sel) else 0.0))
    else:
        a_cross = (dmax[1] - dmin[1]) * (dmax[2] - dmin[2]) if flow_axis in ("+x", "-x") else (dmax[0] - dmin[0]) * (dmax[1] - dmin[1])
        q_in = float(flow_speed * a_cross)
        q_out = q_in
        dp_pa = max(0.0, p_max - p_min)

    streamlines = trace_3d_streamlines(
        u, v, w, T, active, bc_mask, dmin, dx, dy, dz,
        flow_mode=flow_mode, flow_axis=flow_axis,
        n_lines=84, max_steps=95,
    )

    part_results, solar_w, cond_w, fx, fy, fz = _compute_part_telemetry(
        proj, registry, part_grid, bc_part_grid, T, p, q_sol, dx, dy, dz, t_amb,
    )

    field_stats = {
        "solar_irradiance_wm2": i_dni,
        "char_length_m": max(proj["size_m"]) if flow_mode == "external" else min(proj["size_m"][1], proj["size_m"][2]),
        "v_max": v_max,
        "v_mean": v_mean,
        "p_min": p_min,
        "p_max": p_max,
        "delta_p_pa": dp_pa,
        "q_in_m3s": q_in,
        "q_out_m3s": q_out,
        "force_x_n": fx,
        "force_y_n": fy,
        "force_z_n": fz,
        "frontal_area_m2": proj["size_m"][1] * proj["size_m"][2],
        "t_fluid_avg": t_fluid_avg,
        "t_solid_avg": t_solid_avg,
        "t_solid_peak": t_solid_peak,
        "solar_absorbed_w": solar_w,
        "conductive_load_w": cond_w,
    }

    comps = build_engineering_computations(
        proj, engine="cfd3d", flow_mode=flow_mode, fluid=fluid, env=env,
        grid_shape=(nx, ny, nz), field_stats=field_stats, part_results=part_results,
    )

    return {
        "fields": {
            "u": u, "v": v, "w": w, "p": p, "T": T, "speed": speed,
            "active": active, "solid_mask": solid_mask, "part_grid": part_grid,
            "dmin": dmin, "dmax": dmax, "dx": dx, "dy": dy, "dz": dz,
        },
        "ranges": {
            "speed": [0.0, round(max(0.1, v_max), 3)],
            "pressure": [round(p_min, 2), round(max(p_min + 0.1, p_max), 2)],
            "temperature": [round(float(np.min(T)), 2), round(max(float(np.min(T)) + 0.5, float(np.max(T))), 2)],
        },
        "streamlines": streamlines,
        "residuals": residuals,
        "computations": comps,
        "logs": [
            f"Built-in 3D Coupled NS + CHT finished in {n_iters} iterations on {nx}×{ny}×{nz} grid.",
            f"Active fluid cells: {int(np.sum(act_fluid)):,} | Solid cells: {int(np.sum(sol_vox)):,}",
            f"Peak speed: {v_max:.3f} m/s | Pressure span: {p_min:.1f} .. {p_max:.1f} Pa",
            f"Peak solid temp: {t_solid_peak:.1f} °C | Solar DNI: {i_dni:.0f} W/m²",
        ],
    }


def warmup_numba_jit() -> None:
    """Trigger tiny JIT compilation on server startup so the first user run starts instantaneously."""
    n = 6
    s = np.zeros((n, n, n), dtype=np.int8); s[2, 2, 2] = 1
    a = np.ones((n, n, n), dtype=np.int8); a[2, 2, 2] = 0
    bc = np.zeros((n, n, n), dtype=np.int8)
    f = np.zeros((n, n, n), dtype=np.float32)
    f1 = np.ones((n, n, n), dtype=np.float32)
    _compute_3d_solar_flux(s, f1, f1, -0.2, 0.9, 0.1, 500.0, 0.5, 0.5, 0.5, f)
    _advect_3d(f, f, f, f, f, f, f, f, a, bc, 0.05, 0.5, 0.5, 0.5, 1e-5, 1, 0.99)
    _compute_div_3d(f, f, f, a, bc, 0.5, 0.5, 0.5, 1.2, 0.05, f)
    _sor_color_3d(f, f, a, bc, 4.0, 4.0, 4.0, 1.4, 0)
    _project_vel_3d(f, f, f, f, a, bc, 0.04, 0.5, 0.5, 0.5)
    _step_thermal_3d(f, f, f, f, f, s, a, bc, f1, f1, f1 * 1e6, f, 25.0, 0.026, 70.0, 0.2)
