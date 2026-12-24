"""Numba kernels for the 3D flow and heat solver.

Staggered (MAC) grid: pressure and temperature live at cell centres, velocities on
cell faces. Pressure projection is solved with a preconditioned conjugate gradient,
so every fluid cell conserves mass to solver tolerance.

Cell types: 0 solid/blocked, 1 fluid, 2 fixed-pressure port, 3 fixed-flow port.
Face flags: 0 fixed value, 1 solved, 2 solved against an open domain boundary (p = 0).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

SIGMA = 5.670374e-8


# ----------------------------------------------------------------------------- voxelizer
@njit(cache=True)
def _line_hits(verts, faces, a, b, c, o, h, n, counts, hits):
    """Record where grid lines along axis `a` cross each triangle."""
    cap = hits.shape[2]
    for f in range(faces.shape[0]):
        p0 = verts[faces[f, 0]]; p1 = verts[faces[f, 1]]; p2 = verts[faces[f, 2]]
        det = (p1[b] - p0[b]) * (p2[c] - p0[c]) - (p2[b] - p0[b]) * (p1[c] - p0[c])
        if abs(det) < 1e-14:
            continue
        j0 = max(0, int(math.floor((min(p0[b], p1[b], p2[b]) - o[b]) / h[b] - 0.5)))
        j1 = min(n[b] - 1, int(math.ceil((max(p0[b], p1[b], p2[b]) - o[b]) / h[b] - 0.5)))
        k0 = max(0, int(math.floor((min(p0[c], p1[c], p2[c]) - o[c]) / h[c] - 0.5)))
        k1 = min(n[c] - 1, int(math.ceil((max(p0[c], p1[c], p2[c]) - o[c]) / h[c] - 0.5)))
        for j in range(j0, j1 + 1):
            y = o[b] + (j + 0.50037) * h[b]
            for k in range(k0, k1 + 1):
                z = o[c] + (k + 0.50071) * h[c]
                s = ((y - p0[b]) * (p2[c] - p0[c]) - (p2[b] - p0[b]) * (z - p0[c])) / det
                t = ((p1[b] - p0[b]) * (z - p0[c]) - (y - p0[b]) * (p1[c] - p0[c])) / det
                if s < 0.0 or t < 0.0 or s + t > 1.0:
                    continue
                m = counts[j, k]
                if m < cap:
                    hits[j, k, m] = (p0[a] + s * (p1[a] - p0[a]) + t * (p2[a] - p0[a]) - o[a]) / h[a]
                    counts[j, k] = m + 1


@njit(cache=True)
def _mark_lines(a, counts, hits, watertight, fill, out):
    """Mark cells whose centre is inside; keep thinner-than-a-cell walls one cell thick."""
    n = out.shape[a]
    for j in range(counts.shape[0]):
        for k in range(counts.shape[1]):
            m = counts[j, k]
            if m == 0:
                continue
            xs = np.sort(hits[j, k, :m])
            pairs = watertight and m % 2 == 0
            step = 2 if pairs else 1
            for q in range(0, m, step):
                lo = xs[q]
                hi = xs[q + 1] if pairs else xs[q]
                i0 = int(math.ceil(lo - 0.5)); i1 = int(math.ceil(hi - 0.5)) - 1
                if i1 < i0:
                    i0 = i1 = int(math.floor(0.5 * (lo + hi)))
                elif not fill:
                    continue
                for i in range(max(0, i0), min(n - 1, i1) + 1):
                    if a == 0: out[i, j, k] = True
                    elif a == 1: out[j, i, k] = True
                    else: out[j, k, i] = True


def voxelize_mesh(verts, faces, watertight, origin, h, shape):
    """Boolean occupancy of one mesh. Lines along all three axes keep thin walls sealed."""
    out = np.zeros(shape, dtype=np.bool_)
    v = np.asarray(verts, np.float64); f = np.asarray(faces, np.int64)
    o = np.asarray(origin, np.float64); hh = np.asarray(h, np.float64)
    n = np.asarray(shape, np.int64)
    for a, b, c in ((0, 1, 2), (1, 0, 2), (2, 0, 1)):
        counts = np.zeros((shape[b], shape[c]), np.int64)
        hits = np.zeros((shape[b], shape[c], 48), np.float64)
        _line_hits(v, f, a, b, c, o, hh, n, counts, hits)
        _mark_lines(a, counts, hits, bool(watertight), a == 0, out)
    return out


# ----------------------------------------------------------------------------- transport
@njit(inline="always")
def _samp(F, x, y, z):
    nx, ny, nz = F.shape
    x = min(max(x, 0.0), nx - 1.0); y = min(max(y, 0.0), ny - 1.0); z = min(max(z, 0.0), nz - 1.0)
    i = min(int(x), nx - 2); j = min(int(y), ny - 2); k = min(int(z), nz - 2)
    a = x - i; b = y - j; c = z - k
    return ((1 - a) * ((1 - b) * ((1 - c) * F[i, j, k] + c * F[i, j, k + 1]) + b * ((1 - c) * F[i, j + 1, k] + c * F[i, j + 1, k + 1]))
            + a * ((1 - b) * ((1 - c) * F[i + 1, j, k] + c * F[i + 1, j, k + 1]) + b * ((1 - c) * F[i + 1, j + 1, k] + c * F[i + 1, j + 1, k + 1])))


@njit(inline="always")
def _range(F, x, y, z):
    nx, ny, nz = F.shape
    x = min(max(x, 0.0), nx - 1.0); y = min(max(y, 0.0), ny - 1.0); z = min(max(z, 0.0), nz - 1.0)
    i = min(int(x), nx - 2); j = min(int(y), ny - 2); k = min(int(z), nz - 2)
    lo = 1e30; hi = -1e30
    for a in range(2):
        for b in range(2):
            for c in range(2):
                q = F[i + a, j + b, k + c]
                lo = min(lo, q); hi = max(hi, q)
    return lo, hi


@njit(parallel=True, cache=True)
def advect(F, flag, U, V, W, ox, oy, oz, h, dt, out):
    """Second-order (MacCormack) semi-Lagrangian transport of a staggered field.

    (ox, oy, oz) is the position of F[0,0,0] in cell units; e.g. (0, .5, .5) for U.
    """
    nx, ny, nz = F.shape
    cx = dt / h[0]; cy = dt / h[1]; cz = dt / h[2]
    fwd = np.empty_like(F)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if flag[i, j, k] == 0:
                    fwd[i, j, k] = F[i, j, k]
                    continue
                x = i + ox; y = j + oy; z = k + oz
                u = _samp(U, x, y - .5, z - .5); v = _samp(V, x - .5, y, z - .5); w = _samp(W, x - .5, y - .5, z)
                mx = x - .5 * cx * u; my = y - .5 * cy * v; mz = z - .5 * cz * w
                u = _samp(U, mx, my - .5, mz - .5); v = _samp(V, mx - .5, my, mz - .5); w = _samp(W, mx - .5, my - .5, mz)
                fwd[i, j, k] = _samp(F, x - cx * u - ox, y - cy * v - oy, z - cz * w - oz)
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if flag[i, j, k] == 0:
                    out[i, j, k] = F[i, j, k]
                    continue
                x = i + ox; y = j + oy; z = k + oz
                u = _samp(U, x, y - .5, z - .5); v = _samp(V, x - .5, y, z - .5); w = _samp(W, x - .5, y - .5, z)
                mx = x - .5 * cx * u; my = y - .5 * cy * v; mz = z - .5 * cz * w
                u = _samp(U, mx, my - .5, mz - .5); v = _samp(V, mx - .5, my, mz - .5); w = _samp(W, mx - .5, my - .5, mz)
                back = _samp(fwd, x + cx * u - ox, y + cy * v - oy, z + cz * w - oz)
                q = fwd[i, j, k] + .5 * (F[i, j, k] - back)
                lo, hi = _range(F, x - cx * u - ox, y - cy * v - oy, z - cz * w - oz)
                out[i, j, k] = min(max(q, lo), hi)


@njit(parallel=True, cache=True)
def extrapolate(F, known, passes):
    """Extend face velocities into walls so transport near a wall is not falsely braked."""
    nx, ny, nz = F.shape
    G = F.copy(); kn = known.copy()
    for _ in range(passes):
        k2 = kn.copy(); G2 = G.copy()
        for i in prange(nx):
            for j in range(ny):
                for k in range(nz):
                    if kn[i, j, k]:
                        continue
                    s = 0.0; c = 0
                    if i > 0 and kn[i - 1, j, k]: s += G[i - 1, j, k]; c += 1
                    if i < nx - 1 and kn[i + 1, j, k]: s += G[i + 1, j, k]; c += 1
                    if j > 0 and kn[i, j - 1, k]: s += G[i, j - 1, k]; c += 1
                    if j < ny - 1 and kn[i, j + 1, k]: s += G[i, j + 1, k]; c += 1
                    if k > 0 and kn[i, j, k - 1]: s += G[i, j, k - 1]; c += 1
                    if k < nz - 1 and kn[i, j, k + 1]: s += G[i, j, k + 1]; c += 1
                    if c:
                        G2[i, j, k] = s / c; k2[i, j, k] = True
        G = G2; kn = k2
    return G


@njit(inline="always")
def friction_half_cf(speed, y, nu, rough):
    """u_tau^2 / U^2 from the log law of the wall (laminar sublayer included)."""
    if speed < 1e-9:
        return 0.0
    lam = nu / (y * speed)
    ut = 0.05 * speed
    for _ in range(4):
        arg = 1.0 / (0.111 * nu / (y * ut) + rough / (30.0 * y))
        ut = 0.41 * speed / math.log(max(arg, 3.0))
    turb = (ut / speed) ** 2
    return max(lam, turb) if y * ut / nu > 11.0 else lam


@njit(parallel=True, cache=True)
def wall_and_viscous(F, G, flag, solid, U, V, W, axis, h, dt, nu, rough):
    """Viscous diffusion plus wall shear for one velocity component."""
    nx, ny, nz = F.shape
    cx, cy, cz = solid.shape
    off = np.zeros(3, np.int64); off[axis] = 1
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if flag[i, j, k] != 1:
                    continue
                lap = 0.0; drag = 0.0
                x = i + (0.0 if axis == 0 else .5); y = j + (0.0 if axis == 1 else .5); z = k + (0.0 if axis == 2 else .5)
                sp = math.sqrt(_samp(U, x, y - .5, z - .5) ** 2 + _samp(V, x - .5, y, z - .5) ** 2 + _samp(W, x - .5, y - .5, z) ** 2)
                for d in range(3):
                    for s in (-1, 1):
                        a = i + (s if d == 0 else 0); b = j + (s if d == 1 else 0); c = k + (s if d == 2 else 0)
                        if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                            continue
                        wall = 0.0
                        if d != axis:
                            if a < cx and b < cy and c < cz and solid[a, b, c]: wall += .5
                            a2 = a - off[0]; b2 = b - off[1]; c2 = c - off[2]
                            if a2 >= 0 and b2 >= 0 and c2 >= 0 and solid[a2, b2, c2]: wall += .5
                        if wall > 0.0:
                            drag += wall * friction_half_cf(sp, .5 * h[d], nu, rough) * sp / h[d]
                        lap += (1.0 - wall) * (G[a, b, c] - G[i, j, k]) / (h[d] * h[d])
                lim = min(nu, 0.12 * min(h[0], min(h[1], h[2])) ** 2 / dt)
                F[i, j, k] = (F[i, j, k] + dt * lim * lap) / (1.0 + dt * drag)


# ----------------------------------------------------------------------------- pressure
@njit(cache=True)
def build_matrix(ct, fu, fv, fw, bu, bv, bw, h):
    """bu, bv, bw: face mobility, 1 in open fluid and below 1 inside a filter, valve or screen."""
    nx, ny, nz = ct.shape
    D = np.zeros((nx, ny, nz)); X = np.zeros((nx, ny, nz)); Y = np.zeros((nx, ny, nz)); Z = np.zeros((nx, ny, nz))
    cx = 1 / h[0] ** 2; cy = 1 / h[1] ** 2; cz = 1 / h[2] ** 2
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if ct[i, j, k] != 1:
                    continue
                d = 0.0
                for f, c in ((fu[i, j, k], cx * bu[i, j, k]), (fu[i + 1, j, k], cx * bu[i + 1, j, k]), (fv[i, j, k], cy * bv[i, j, k]),
                             (fv[i, j + 1, k], cy * bv[i, j + 1, k]), (fw[i, j, k], cz * bw[i, j, k]), (fw[i, j, k + 1], cz * bw[i, j, k + 1])):
                    if f == 1: d += c
                    elif f == 2: d += 2 * c
                D[i, j, k] = d
                if i < nx - 1 and fu[i + 1, j, k] == 1 and ct[i + 1, j, k] == 1: X[i, j, k] = -cx * bu[i + 1, j, k]
                if j < ny - 1 and fv[i, j + 1, k] == 1 and ct[i, j + 1, k] == 1: Y[i, j, k] = -cy * bv[i, j + 1, k]
                if k < nz - 1 and fw[i, j, k + 1] == 1 and ct[i, j, k + 1] == 1: Z[i, j, k] = -cz * bw[i, j, k + 1]
    M = np.zeros((nx, ny, nz))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if D[i, j, k] <= 0:
                    continue
                e = D[i, j, k]
                if i > 0:
                    m = M[i - 1, j, k]; q = X[i - 1, j, k]
                    e -= (q * m) ** 2 + .97 * q * (Y[i - 1, j, k] + Z[i - 1, j, k]) * m * m
                if j > 0:
                    m = M[i, j - 1, k]; q = Y[i, j - 1, k]
                    e -= (q * m) ** 2 + .97 * q * (X[i, j - 1, k] + Z[i, j - 1, k]) * m * m
                if k > 0:
                    m = M[i, j, k - 1]; q = Z[i, j, k - 1]
                    e -= (q * m) ** 2 + .97 * q * (X[i, j, k - 1] + Y[i, j, k - 1]) * m * m
                if e < .25 * D[i, j, k]:
                    e = D[i, j, k]
                M[i, j, k] = 1 / math.sqrt(e)
    return D, X, Y, Z, M


@njit(cache=True)
def _precond(D, X, Y, Z, M, r, z):
    nx, ny, nz = D.shape
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                m = M[i, j, k]
                if m == 0.0:
                    z[i, j, k] = 0.0; continue
                t = r[i, j, k]
                if i > 0: t -= X[i - 1, j, k] * M[i - 1, j, k] * z[i - 1, j, k]
                if j > 0: t -= Y[i, j - 1, k] * M[i, j - 1, k] * z[i, j - 1, k]
                if k > 0: t -= Z[i, j, k - 1] * M[i, j, k - 1] * z[i, j, k - 1]
                z[i, j, k] = t * m
    for i in range(nx - 1, -1, -1):
        for j in range(ny - 1, -1, -1):
            for k in range(nz - 1, -1, -1):
                m = M[i, j, k]
                if m == 0.0: continue
                t = z[i, j, k]
                if i < nx - 1: t -= X[i, j, k] * m * z[i + 1, j, k]
                if j < ny - 1: t -= Y[i, j, k] * m * z[i, j + 1, k]
                if k < nz - 1: t -= Z[i, j, k] * m * z[i, j, k + 1]
                z[i, j, k] = t * m


@njit(parallel=True, cache=True)
def _matvec(D, X, Y, Z, s, q):
    nx, ny, nz = D.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                d = D[i, j, k]
                if d == 0.0:
                    q[i, j, k] = 0.0; continue
                t = d * s[i, j, k] + X[i, j, k] * s[min(i + 1, nx - 1), j, k] + Y[i, j, k] * s[i, min(j + 1, ny - 1), k] + Z[i, j, k] * s[i, j, min(k + 1, nz - 1)]
                if i > 0: t += X[i - 1, j, k] * s[i - 1, j, k]
                if j > 0: t += Y[i, j - 1, k] * s[i, j - 1, k]
                if k > 0: t += Z[i, j, k - 1] * s[i, j, k - 1]
                q[i, j, k] = t


@njit(cache=True)
def pcg(D, X, Y, Z, M, b, x, tol_abs, max_it):
    q = np.empty_like(x); z = np.empty_like(x)
    _matvec(D, X, Y, Z, x, q)
    r = b - q
    _precond(D, X, Y, Z, M, r, z)
    s = z.copy(); rz = np.sum(r * z)
    for it in range(max_it):
        if np.max(np.abs(r)) <= tol_abs:
            return it
        _matvec(D, X, Y, Z, s, q)
        den = np.sum(s * q)
        if den <= 0.0:
            return it
        al = rz / den
        x += al * s; r -= al * q
        _precond(D, X, Y, Z, M, r, z)
        rn = np.sum(r * z)
        s = z + (rn / rz) * s
        rz = rn
    return max_it


@njit(parallel=True, cache=True)
def divergence(ct, U, V, W, h):
    nx, ny, nz = ct.shape
    d = np.zeros((nx, ny, nz))
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if ct[i, j, k] == 1:
                    d[i, j, k] = (U[i + 1, j, k] - U[i, j, k]) / h[0] + (V[i, j + 1, k] - V[i, j, k]) / h[1] + (W[i, j, k + 1] - W[i, j, k]) / h[2]
    return d


@njit(cache=True)
def port_rhs(ct, P, fu, fv, fw, bu, bv, bw, h, b):
    """Move known port pressures (P at type-2 cells, in p*dt/rho) to the right-hand side."""
    nx, ny, nz = ct.shape
    c = (1 / h[0] ** 2, 1 / h[1] ** 2, 1 / h[2] ** 2)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if ct[i, j, k] != 2: continue
                if i > 0 and ct[i - 1, j, k] == 1 and fu[i, j, k] == 1: b[i - 1, j, k] += c[0] * bu[i, j, k] * P[i, j, k]
                if i < nx - 1 and ct[i + 1, j, k] == 1 and fu[i + 1, j, k] == 1: b[i + 1, j, k] += c[0] * bu[i + 1, j, k] * P[i, j, k]
                if j > 0 and ct[i, j - 1, k] == 1 and fv[i, j, k] == 1: b[i, j - 1, k] += c[1] * bv[i, j, k] * P[i, j, k]
                if j < ny - 1 and ct[i, j + 1, k] == 1 and fv[i, j + 1, k] == 1: b[i, j + 1, k] += c[1] * bv[i, j + 1, k] * P[i, j, k]
                if k > 0 and ct[i, j, k - 1] == 1 and fw[i, j, k] == 1: b[i, j, k - 1] += c[2] * bw[i, j, k] * P[i, j, k]
                if k < nz - 1 and ct[i, j, k + 1] == 1 and fw[i, j, k + 1] == 1: b[i, j, k + 1] += c[2] * bw[i, j, k + 1] * P[i, j, k]


@njit(parallel=True, cache=True)
def correct(F, flag, mob, P, axis, hd):
    """Subtract the pressure gradient from one velocity component."""
    nx, ny, nz = F.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                f = flag[i, j, k]
                if f == 0: continue
                m = i if axis == 0 else (j if axis == 1 else k)
                if f == 1:
                    lo = P[i - 1, j, k] if axis == 0 else (P[i, j - 1, k] if axis == 1 else P[i, j, k - 1])
                    F[i, j, k] -= mob[i, j, k] * (P[i, j, k] - lo) / hd
                elif m == 0:
                    F[i, j, k] -= 2 * P[i, j, k] / hd
                else:
                    lo = P[i - 1, j, k] if axis == 0 else (P[i, j - 1, k] if axis == 1 else P[i, j, k - 1])
                    F[i, j, k] += 2 * lo / hd


# ----------------------------------------------------------------------------- heat
@njit(cache=True)
def solar_faces(solid, trans, s, irr, h, qf):
    """Beam sunlight reaching each solid face: irradiance * cos(angle) * glazing transmission.

    qf[..., d] with d = 0..5 for -x, +x, -y, +y, -z, +z faces, W/m2 of face.
    """
    nx, ny, nz = solid.shape
    qf[:] = 0.0
    if irr <= 0.0 or s[1] <= 0.0:
        return
    st = (1 if s[0] > 0 else -1, 1, 1 if s[2] > 0 else -1)
    inv = (h[0] / max(abs(s[0]), 1e-12), h[1] / max(abs(s[1]), 1e-12), h[2] / max(abs(s[2]), 1e-12))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k] == 0: continue
                for ax in range(3):
                    if abs(s[ax]) < 1e-6: continue
                    a = i; b = j; c = k
                    if ax == 0: a += st[0]
                    elif ax == 1: b += st[1]
                    else: c += st[2]
                    t = [inv[0] * .5, inv[1] * .5, inv[2] * .5]
                    t[ax] = inv[ax]
                    e = irr * abs(s[ax])
                    while 0 <= a < nx and 0 <= b < ny and 0 <= c < nz:
                        q = solid[a, b, c]
                        if q == 2: e *= trans[a, b, c]
                        elif q != 0: e = 0.0
                        if e < .5: e = 0.0; break
                        if t[0] <= t[1] and t[0] <= t[2]: a += st[0]; t[0] += inv[0]
                        elif t[1] <= t[2]: b += st[1]; t[1] += inv[1]
                        else: c += st[2]; t[2] += inv[2]
                    qf[i, j, k, 2 * ax + (1 if st[ax] > 0 else 0)] = e


@njit(cache=True)
def surface_state(solid, fluid, Tn, Tf, UC, VC, WC, qf, alpha, eps, kmat, thick, afac, rough, h, nu, pr, kf, rhocp, gbeta, tamb, G, S, HC, TS):
    """Per-face surface balance: sun in = convection + radiation out + conduction to the cell node.

    Eliminates the surface temperature and returns, per solid cell, the node conductance G,
    source S and per-face convective coefficient HC and surface temperature TS.
    """
    nx, ny, nz = solid.shape
    off = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
    alf = nu / pr
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                G[i, j, k] = 0.0; S[i, j, k] = 0.0
                if solid[i, j, k] == 0: continue
                for d in range(6):
                    HC[i, j, k, d] = 0.0; TS[i, j, k, d] = Tn[i, j, k]
                    a = i + off[d][0]; b = j + off[d][1]; c = k + off[d][2]
                    if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz: continue
                    if solid[a, b, c] != 0 or not fluid[a, b, c]: continue
                    hd = h[d // 2]
                    ar = h[0] * h[1] * h[2] / hd
                    # tangential speed next to the wall
                    vx = UC[a, b, c]; vy = VC[a, b, c]; vz = WC[a, b, c]
                    if d < 2: vx = 0.0
                    elif d < 4: vy = 0.0
                    else: vz = 0.0
                    sp = math.sqrt(vx * vx + vy * vy + vz * vz)
                    tf = Tf[a, b, c]; ts = Tn[i, j, k]
                    Gi = 2 * kmat[i, j, k] / min(hd, thick[i, j, k])
                    hf = rhocp * sp * friction_half_cf(sp, .5 * hd, nu, rough[i, j, k]) / pr ** (2.0 / 3.0)
                    for _ in range(3):
                        hn = .13 * kf * (gbeta * abs(ts - tf) / (nu * alf)) ** (1.0 / 3.0)
                        hc = max((hf ** 3 + hn ** 3) ** (1.0 / 3.0), kf / hd)
                        tm = .5 * (ts + tamb) + 273.15
                        hr = 4 * eps[i, j, k] * SIGMA * tm ** 3
                        fa = afac[i, j, k]
                        q = alpha[i, j, k] * qf[i, j, k, d]
                        den = fa * (hc + hr) + Gi
                        ts = (q + fa * (hc * tf + hr * tamb) + Gi * Tn[i, j, k]) / den
                    # node equation: Gi*(Ts - Tn) with Ts eliminated
                    g = Gi * fa * (hc + hr) / den
                    G[i, j, k] += g * ar
                    S[i, j, k] += Gi * (q + fa * (hc * tf + hr * tamb)) / den * ar
                    HC[i, j, k, d] = hc * fa; TS[i, j, k, d] = ts


@njit(cache=True)
def solve_solids(solid, kmat, fixed, G, S, Tn, h, max_it):
    """Steady conduction through all solids (Jacobi-preconditioned CG)."""
    nx, ny, nz = solid.shape
    vol = h[0] * h[1] * h[2]
    D = np.zeros((nx, ny, nz)); X = np.zeros((nx, ny, nz)); Y = np.zeros((nx, ny, nz)); Z = np.zeros((nx, ny, nz)); B = S.copy()
    off = ((1, 0, 0), (0, 1, 0), (0, 0, 1))
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if solid[i, j, k] == 0: continue
                D[i, j, k] += G[i, j, k]
                for d in range(3):
                    a = i + off[d][0]; b = j + off[d][1]; c = k + off[d][2]
                    if a >= nx or b >= ny or c >= nz or solid[a, b, c] == 0: continue
                    k1 = kmat[i, j, k]; k2 = kmat[a, b, c]
                    g = 2 * k1 * k2 / (k1 + k2) * vol / h[d] ** 2
                    D[i, j, k] += g; D[a, b, c] += g
                    f1 = fixed[i, j, k]; f2 = fixed[a, b, c]
                    if not f1 and not f2:
                        if d == 0: X[i, j, k] = -g
                        elif d == 1: Y[i, j, k] = -g
                        else: Z[i, j, k] = -g
                    elif f1 and not f2: B[a, b, c] += g * Tn[i, j, k]
                    elif f2 and not f1: B[i, j, k] += g * Tn[a, b, c]
    M = np.zeros((nx, ny, nz)); tol = 0.0
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if fixed[i, j, k] or D[i, j, k] <= 0.0:
                    D[i, j, k] = 0.0; B[i, j, k] = 0.0
                else:
                    M[i, j, k] = 1 / D[i, j, k]
    x = Tn.copy()
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if D[i, j, k] == 0.0: x[i, j, k] = 0.0
    q = np.empty_like(x)
    _matvec(D, X, Y, Z, x, q)
    r = B - q; z = r * M; s = z.copy(); rz = np.sum(r * z)
    tol = 1e-3 * 1e-3 * max(rz, 1e-30)
    for it in range(max_it):
        if rz <= tol or rz < 1e-14: break
        _matvec(D, X, Y, Z, s, q)
        den = np.sum(s * q)
        if den <= 0: break
        al = rz / den
        x += al * s; r -= al * q
        z = r * M; rn = np.sum(r * z)
        s = z + (rn / rz) * s; rz = rn
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                if D[i, j, k] > 0.0: Tn[i, j, k] = x[i, j, k]


@njit(cache=True)
def solve_fluid_heat(ct, solid, U, V, W, HC, TS, T, h, rhocp, kf, tamb, tport, sweeps):
    """Steady upwind energy transport on the frozen flow (Gauss-Seidel, conservative)."""
    nx, ny, nz = ct.shape
    A = (h[1] * h[2], h[0] * h[2], h[0] * h[1])
    chg = 0.0
    for sw in range(sweeps):
        chg = 0.0
        rev = sw % 2 == 1
        for ii in range(nx):
            i = nx - 1 - ii if rev else ii
            for jj in range(ny):
                j = ny - 1 - jj if rev else jj
                for kk in range(nz):
                    k = nz - 1 - kk if rev else kk
                    if ct[i, j, k] != 1: continue
                    num = 0.0; den = 0.0
                    for d in range(6):
                        ax = d // 2; s = d % 2
                        a = i; b = j; c = k
                        if ax == 0:
                            fl = U[i + s, j, k]; a += 2 * s - 1
                        elif ax == 1:
                            fl = V[i, j + s, k]; b += 2 * s - 1
                        else:
                            fl = W[i, j, k + s]; c += 2 * s - 1
                        infl = max(0.0, -fl if s else fl) * A[ax] * rhocp
                        if a < 0 or b < 0 or c < 0 or a >= nx or b >= ny or c >= nz:
                            num += infl * tamb; den += infl
                        elif solid[a, b, c] != 0:
                            g = HC[a, b, c, d ^ 1] * A[ax]
                            num += g * TS[a, b, c, d ^ 1]; den += g
                        elif ct[a, b, c] != 0:
                            g = infl + kf * A[ax] / h[ax]
                            tn = T[a, b, c] if ct[a, b, c] == 1 else tport[a, b, c]
                            if ct[a, b, c] == 2: g = infl
                            num += g * tn; den += g
                    if den > 0:
                        t = num / den
                        chg = max(chg, abs(t - T[i, j, k])); T[i, j, k] = t
        if chg < 2e-4: break
    return chg
