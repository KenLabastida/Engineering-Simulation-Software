"""Universal 3D CAD importer (.glb/.gltf/.obj+.mtl/.stl/.ply), primitive builder, sample generator, and Numba 3D voxelizer."""

from __future__ import annotations

import json
import math
import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from numba import njit
from trimesh.transformations import rotation_matrix

from backend.materials import MaterialRegistry

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAMPLES_DIR = DATA_DIR / "samples"
RUNS_DIR = DATA_DIR / "runs"

UNIT_SCALES: Dict[str, float] = {
    "m": 1.0,
    "cm": 0.01,
    "mm": 0.001,
    "ft": 0.3048,
    "in": 0.0254,
}

VALID_ROLES = ("solid", "cutout", "inlet", "outlet", "fan", "heater")


# =============================================================================
# NUMBA-JIT 3D TRIANGLE-TO-VOXEL & PARITY-FILL ENGINE
# =============================================================================
@njit
def _point_triangle_dist_sq(
    px: float, py: float, pz: float,
    ax: float, ay: float, az: float,
    bx: float, by: float, bz: float,
    cx: float, cy: float, cz: float,
) -> float:
    """Exact squared Euclidean distance from point P to triangle ABC (Ericson, RTCD)."""
    abx = bx - ax; aby = by - ay; abz = bz - az
    acx = cx - ax; acy = cy - ay; acz = cz - az
    apx = px - ax; apy = py - ay; apz = pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return apx * apx + apy * apy + apz * apz

    bpx = px - bx; bpy = py - by; bpz = pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bpx * bpx + bpy * bpy + bpz * bpz

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3 + 1e-30)
        dx = apx - v * abx; dy = apy - v * aby; dz = apz - v * abz
        return dx * dx + dy * dy + dz * dz

    cpx = px - cx; cpy = py - cy; cpz = pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cpx * cpx + cpy * cpy + cpz * cpz

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6 + 1e-30)
        dx = apx - w * acx; dy = apy - w * acy; dz = apz - w * acz
        return dx * dx + dy * dy + dz * dz

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6) + 1e-30)
        dx = (px - bx) - w * (cx - bx)
        dy = (py - by) - w * (cy - by)
        dz = (pz - bz) - w * (cz - bz)
        return dx * dx + dy * dy + dz * dz

    denom = 1.0 / (va + vb + vc + 1e-30)
    v = vb * denom
    w = vc * denom
    dx = px - (ax + abx * v + acx * w)
    dy = py - (ay + aby * v + acy * w)
    dz = pz - (az + abz * v + acz * w)
    return dx * dx + dy * dy + dz * dz


@njit
def _rasterize_triangles_surface(
    verts: np.ndarray,
    faces: np.ndarray,
    dom_min_x: float, dom_min_y: float, dom_min_z: float,
    dx: float, dy: float, dz: float,
    nx: int, ny: int, nz: int,
    shell_radius: float,
    part_idx: int,
    out_part: np.ndarray,
) -> None:
    """Rasterize triangle surface shell onto 3D grid (watertight for thin roofs & pipe walls)."""
    r_sq = shell_radius * shell_radius
    n_f = faces.shape[0]
    for fi in range(n_f):
        i0 = faces[fi, 0]
        i1 = faces[fi, 1]
        i2 = faces[fi, 2]
        ax = verts[i0, 0]; ay = verts[i0, 1]; az = verts[i0, 2]
        bx = verts[i1, 0]; by = verts[i1, 1]; bz = verts[i1, 2]
        cx = verts[i2, 0]; cy = verts[i2, 1]; cz = verts[i2, 2]

        min_x = min(ax, min(bx, cx)) - shell_radius
        max_x = max(ax, max(bx, cx)) + shell_radius
        min_y = min(ay, min(by, cy)) - shell_radius
        max_y = max(ay, max(by, cy)) + shell_radius
        min_z = min(az, min(bz, cz)) - shell_radius
        max_z = max(az, max(bz, cz)) + shell_radius

        ix0 = max(0, int(math.floor((min_x - dom_min_x) / dx)))
        ix1 = min(nx - 1, int(math.ceil((max_x - dom_min_x) / dx)))
        iy0 = max(0, int(math.floor((min_y - dom_min_y) / dy)))
        iy1 = min(ny - 1, int(math.ceil((max_y - dom_min_y) / dy)))
        iz0 = max(0, int(math.floor((min_z - dom_min_z) / dz)))
        iz1 = min(nz - 1, int(math.ceil((max_z - dom_min_z) / dz)))

        for ix in range(ix0, ix1 + 1):
            px = dom_min_x + (ix + 0.5) * dx
            for iy in range(iy0, iy1 + 1):
                py = dom_min_y + (iy + 0.5) * dy
                for iz in range(iz0, iz1 + 1):
                    pz = dom_min_z + (iz + 0.5) * dz
                    d2 = _point_triangle_dist_sq(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz)
                    if d2 <= r_sq:
                        out_part[ix, iy, iz] = part_idx


@njit
def _fill_watertight_parity_x(
    verts: np.ndarray,
    faces: np.ndarray,
    dom_min_x: float, dom_min_y: float, dom_min_z: float,
    dx: float, dy: float, dz: float,
    nx: int, ny: int, nz: int,
    part_idx: int,
    out_part: np.ndarray,
) -> None:
    """Fill interior voxels of a closed watertight mesh using +X ray odd-even parity."""
    n_f = faces.shape[0]
    # Allocate crossing parity array on (ny, nz) -> flip counts along X
    # Using a simple fixed-bucket approach per triangle projection in YZ
    # For reliability and speed on arbitrary grids, store parity toggle array (nx+1, ny, nz)
    diff = np.zeros((nx + 1, ny, nz), dtype=np.int8)
    for fi in range(n_f):
        i0 = faces[fi, 0]
        i1 = faces[fi, 1]
        i2 = faces[fi, 2]
        ay = verts[i0, 1]; az = verts[i0, 2]; ax = verts[i0, 0]
        by = verts[i1, 1]; bz = verts[i1, 2]; bx = verts[i1, 0]
        cy = verts[i2, 1]; cz = verts[i2, 2]; cx = verts[i2, 0]

        det = (by - cy) * (az - cz) + (cz - bz) * (ay - cy)
        if abs(det) < 1e-12:
            continue
        inv_det = 1.0 / det

        min_y = min(ay, min(by, cy))
        max_y = max(ay, max(by, cy))
        min_z = min(az, min(bz, cz))
        max_z = max(az, max(bz, cz))
        iy0 = max(0, int(math.floor((min_y - dom_min_y) / dy)))
        iy1 = min(ny - 1, int(math.ceil((max_y - dom_min_y) / dy)))
        iz0 = max(0, int(math.floor((min_z - dom_min_z) / dz)))
        iz1 = min(nz - 1, int(math.ceil((max_z - dom_min_z) / dz)))

        for iy in range(iy0, iy1 + 1):
            # Slight deterministic jitter prevents edge/vertex double-counting
            py = dom_min_y + (iy + 0.50037) * dy
            for iz in range(iz0, iz1 + 1):
                pz = dom_min_z + (iz + 0.50071) * dz
                u = ((by - cy) * (pz - cz) + (cz - bz) * (py - cy)) * inv_det
                v = ((cy - ay) * (pz - cz) + (az - cz) * (py - cy)) * inv_det
                w = 1.0 - u - v
                if u >= 0.0 and v >= 0.0 and w >= 0.0:
                    xhit = u * ax + v * bx + w * cx
                    ix = int(math.ceil((xhit - dom_min_x) / dx - 0.5))
                    if ix < 0:
                        ix = 0
                    if ix <= nx:
                        diff[ix, iy, iz] ^= 1

    for iy in range(ny):
        for iz in range(nz):
            inside = 0
            for ix in range(nx):
                inside ^= diff[ix, iy, iz]
                if inside != 0:
                    out_part[ix, iy, iz] = part_idx


@njit
def _fill_box_mask(
    dom_min_x: float, dom_min_y: float, dom_min_z: float,
    dx: float, dy: float, dz: float,
    nx: int, ny: int, nz: int,
    bmin_x: float, bmin_y: float, bmin_z: float,
    bmax_x: float, bmax_y: float, bmax_z: float,
    val: int,
    arr: np.ndarray,
) -> None:
    ix0 = max(0, int(math.floor((bmin_x - dom_min_x) / dx)))
    ix1 = min(nx - 1, int(math.ceil((bmax_x - dom_min_x) / dx)))
    iy0 = max(0, int(math.floor((bmin_y - dom_min_y) / dy)))
    iy1 = min(ny - 1, int(math.ceil((bmax_y - dom_min_y) / dy)))
    iz0 = max(0, int(math.floor((bmin_z - dom_min_z) / dz)))
    iz1 = min(nz - 1, int(math.ceil((bmax_z - dom_min_z) / dz)))
    for ix in range(ix0, ix1 + 1):
        px = dom_min_x + (ix + 0.5) * dx
        if px < bmin_x - 0.5 * dx or px > bmax_x + 0.5 * dx:
            continue
        for iy in range(iy0, iy1 + 1):
            py = dom_min_y + (iy + 0.5) * dy
            if py < bmin_y - 0.5 * dy or py > bmax_y + 0.5 * dy:
                continue
            for iz in range(iz0, iz1 + 1):
                pz = dom_min_z + (iz + 0.5) * dz
                if pz < bmin_z - 0.5 * dz or pz > bmax_z + 0.5 * dz:
                    continue
                arr[ix, iy, iz] = val


@njit
def _flood_fill_internal(solid_mask: np.ndarray, bc_mask: np.ndarray) -> np.ndarray:
    """BFS from inlet/outlet fluid voxels to isolate internal pipe/room cavity."""
    nx, ny, nz = solid_mask.shape
    reachable = np.zeros((nx, ny, nz), dtype=np.int8)
    cap = nx * ny * nz
    qx = np.empty(cap, dtype=np.int32)
    qy = np.empty(cap, dtype=np.int32)
    qz = np.empty(cap, dtype=np.int32)
    head = 0
    tail = 0

    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                if solid_mask[ix, iy, iz] == 0 and (bc_mask[ix, iy, iz] == 1 or bc_mask[ix, iy, iz] == 2):
                    reachable[ix, iy, iz] = 1
                    qx[tail] = ix; qy[tail] = iy; qz[tail] = iz
                    tail += 1

    if tail == 0:
        # Fallback: mark everything reachable so simulation doesn't freeze empty
        reachable[:] = 1
        return reachable

    while head < tail:
        cx = qx[head]; cy = qy[head]; cz = qz[head]
        head += 1
        # 6-connected neighbors
        if cx > 0 and solid_mask[cx - 1, cy, cz] == 0 and reachable[cx - 1, cy, cz] == 0:
            reachable[cx - 1, cy, cz] = 1; qx[tail] = cx - 1; qy[tail] = cy; qz[tail] = cz; tail += 1
        if cx + 1 < nx and solid_mask[cx + 1, cy, cz] == 0 and reachable[cx + 1, cy, cz] == 0:
            reachable[cx + 1, cy, cz] = 1; qx[tail] = cx + 1; qy[tail] = cy; qz[tail] = cz; tail += 1
        if cy > 0 and solid_mask[cx, cy - 1, cz] == 0 and reachable[cx, cy - 1, cz] == 0:
            reachable[cx, cy - 1, cz] = 1; qx[tail] = cx; qy[tail] = cy - 1; qz[tail] = cz; tail += 1
        if cy + 1 < ny and solid_mask[cx, cy + 1, cz] == 0 and reachable[cx, cy + 1, cz] == 0:
            reachable[cx, cy + 1, cz] = 1; qx[tail] = cx; qy[tail] = cy + 1; qz[tail] = cz; tail += 1
        if cz > 0 and solid_mask[cx, cy, cz - 1] == 0 and reachable[cx, cy, cz - 1] == 0:
            reachable[cx, cy, cz - 1] = 1; qx[tail] = cx; qy[tail] = cy; qz[tail] = cz - 1; tail += 1
        if cz + 1 < nz and solid_mask[cx, cy, cz + 1] == 0 and reachable[cx, cy, cz + 1] == 0:
            reachable[cx, cy, cz + 1] = 1; qx[tail] = cx; qy[tail] = cy; qz[tail] = cz + 1; tail += 1

    return reachable


# =============================================================================
# PROJECT STORAGE & CAD HELPERS
# =============================================================================
def project_dir(project_id: str) -> Path:
    return RUNS_DIR / project_id


def load_project(project_id: str) -> Dict[str, Any]:
    pfile = project_dir(project_id) / "project.json"
    if not pfile.exists():
        raise FileNotFoundError(f"Project {project_id} not found")
    return json.loads(pfile.read_text(encoding="utf-8"))


def save_project(proj: Dict[str, Any]) -> None:
    pdir = project_dir(proj["project_id"])
    pdir.mkdir(parents=True, exist_ok=True)
    (pdir / "project.json").write_text(json.dumps(proj, indent=2), encoding="utf-8")


def _extract_material_name(mesh: trimesh.Trimesh) -> str:
    vis = getattr(mesh, "visual", None)
    if vis is None:
        return ""
    mat = getattr(vis, "material", None)
    if mat is not None:
        name = getattr(mat, "name", "")
        if name:
            return str(name)
    return ""


def _hex_to_rgba(hex_str: str, alpha: int = 255) -> List[int]:
    h = (hex_str or "#858f9c").lstrip("#")
    if len(h) != 6:
        return [133, 143, 156, alpha]
    return [int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha]


def _compute_part_metadata(
    part_idx: int,
    name: str,
    mesh: trimesh.Trimesh,
    cad_mat_name: str,
    registry: MaterialRegistry,
    override_mat: Optional[str] = None,
    override_role: Optional[str] = None,
    primitive_spec: Optional[Dict[str, Any]] = None,
    bc_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    bounds = mesh.bounds
    bmin = [round(float(v), 4) for v in bounds[0]]
    bmax = [round(float(v), 4) for v in bounds[1]]
    dims = [round(float(bmax[k] - bmin[k]), 4) for k in range(3)]
    bbox_dict = {"x": dims[0], "y": dims[1], "z": dims[2], "min_y": bmin[1]}
    mat_key = override_mat or registry.auto_classify(name, cad_mat_name, bbox_dict)
    role = override_role or registry.auto_detect_role(name)
    area = float(mesh.area) if len(mesh.faces) > 0 else 0.0
    is_wt = bool(mesh.is_watertight)
    if is_wt:
        vol = abs(float(mesh.volume))
    else:
        # Fallback estimate for thin open sheets (assume 2 cm wall thickness)
        vol = area * 0.02

    default_bc: Dict[str, Any] = {
        "velocity_ms": 2.5 if role in ("inlet", "fan") else 0.0,
        "pressure_pa": 0.0,
        "temp_c": 75.0 if role == "heater" else 28.0,
        "heat_w": 500.0 if role == "heater" else 0.0,
        "direction": [1.0, 0.0, 0.0],
    }
    if bc_params:
        default_bc.update(bc_params)

    return {
        "part_id": f"part_{part_idx}",
        "index": part_idx,
        "name": name,
        "cad_material_name": cad_mat_name,
        "material_key": mat_key,
        "auto_classified": override_mat is None,
        "role": role,
        "bbox_min": bmin,
        "bbox_max": bmax,
        "dims": dims,
        "area_m2": round(area, 4),
        "volume_m3": round(vol, 5),
        "triangles": int(len(mesh.faces)),
        "is_watertight": is_wt,
        "primitive": primitive_spec,
        "bc": default_bc,
    }


def _rebuild_scene_and_cache(
    pdir: Path,
    parts_meta: List[Dict[str, Any]],
    meshes: List[trimesh.Trimesh],
    registry: MaterialRegistry,
) -> Tuple[List[float], List[float], List[float]]:
    """Save deterministic model_normalized.glb + parts_mesh.npz cache and return global bbox."""
    scene = trimesh.Scene()
    npz_data: Dict[str, np.ndarray] = {}
    all_mins = []
    all_maxs = []

    for meta, m in zip(parts_meta, meshes):
        pid = meta["part_id"]
        mat = registry.get(meta["material_key"])
        role = meta["role"]
        if role == "cutout":
            rgba = [34, 211, 238, 65]
        elif role == "inlet":
            rgba = [14, 165, 233, 150]
        elif role == "outlet":
            rgba = [239, 68, 68, 150]
        elif role == "fan":
            rgba = [16, 185, 129, 190]
        elif role == "heater":
            rgba = [249, 115, 22, 230]
        elif mat["behavior"] == "glazing":
            rgba = _hex_to_rgba(mat["hex"], 110)
        else:
            rgba = _hex_to_rgba(mat["hex"], 255)

        mc = m.copy()
        pbr_mat = trimesh.visual.material.PBRMaterial(
            name=pid,
            baseColorFactor=rgba,
            metallicFactor=0.45 if mat["category"] == "Metal" else 0.08,
            roughnessFactor=0.38 if mat["category"] == "Metal" else 0.78,
            alphaMode="BLEND" if rgba[3] < 250 else "OPAQUE",
        )
        mc.visual = trimesh.visual.TextureVisuals(material=pbr_mat)
        scene.add_geometry(mc, node_name=pid, geom_name=pid)

        npz_data[f"{pid}_v"] = np.asarray(m.vertices, dtype=np.float32)
        npz_data[f"{pid}_f"] = np.asarray(m.faces, dtype=np.int32)
        all_mins.append(m.bounds[0])
        all_maxs.append(m.bounds[1])

    pdir.mkdir(parents=True, exist_ok=True)
    if len(meshes) > 0:
        gmin = [round(float(v), 4) for v in np.min(np.vstack(all_mins), axis=0)]
        gmax = [round(float(v), 4) for v in np.max(np.vstack(all_maxs), axis=0)]
        gsize = [round(gmax[k] - gmin[k], 4) for k in range(3)]
    else:
        gmin, gmax, gsize = [-1.0, 0.0, -1.0], [1.0, 1.0, 1.0], [2.0, 1.0, 2.0]

    scene.export(str(pdir / "model_normalized.glb"))
    np.savez(str(pdir / "parts_mesh.npz"), **npz_data)
    return gmin, gmax, gsize


def load_part_meshes(project_id: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    npz_path = project_dir(project_id) / "parts_mesh.npz"
    if not npz_path.exists():
        return {}
    raw = np.load(str(npz_path))
    out: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for k in raw.files:
        if k.endswith("_v"):
            pid = k[:-2]
            out[pid] = (raw[f"{pid}_v"], raw[f"{pid}_f"])
    return out


def import_cad_file(
    file_path: Path,
    source_filename: str,
    unit: str = "m",
    up_axis: str = "y",
    registry: Optional[MaterialRegistry] = None,
    project_name: Optional[str] = None,
    preset_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    default_flow_mode: str = "external",
    default_fluid: str = "air",
    default_wind_ms: float = 2.5,
) -> Dict[str, Any]:
    """Load any .glb/.gltf/.obj/.stl/.ply into a normalized, auto-classified ModelProject."""
    reg = registry or MaterialRegistry()
    scale = UNIT_SCALES.get(unit.lower(), 1.0)
    raw = trimesh.load(str(file_path), force="scene", process=True)

    extracted: List[Tuple[str, str, trimesh.Trimesh]] = []
    if isinstance(raw, trimesh.Scene):
        for node_name in raw.graph.nodes_geometry:
            tf, geom_name = raw.graph[node_name]
            geom = raw.geometry.get(geom_name)
            if not isinstance(geom, trimesh.Trimesh) or len(geom.faces) == 0:
                continue
            m = geom.copy()
            m.apply_transform(tf)
            cad_mat = _extract_material_name(geom)
            # Clean display name
            disp = str(node_name if node_name and node_name != "world" else geom_name)
            extracted.append((disp, cad_mat, m))
    elif isinstance(raw, trimesh.Trimesh) and len(raw.faces) > 0:
        extracted.append((Path(source_filename).stem, _extract_material_name(raw), raw.copy()))

    if not extracted:
        raise ValueError(f"No valid 3D triangle meshes found in {source_filename}")

    # Split single-mesh STL / merged OBJ into disconnected components (up to 64)
    if len(extracted) == 1 and source_filename.lower().endswith((".stl", ".ply")):
        base_name, cad_mat, single_m = extracted[0]
        parts = single_m.split(only_watertight=False)
        if len(parts) > 1:
            parts.sort(key=lambda pm: len(pm.faces), reverse=True)
            total_f = max(1, len(single_m.faces))
            kept = [pm for pm in parts[:64] if len(pm.faces) >= max(4, int(0.0005 * total_f))]
            if kept:
                extracted = [(f"{base_name}_part_{i + 1}", cad_mat, pm) for i, pm in enumerate(kept)]

    # Apply unit scaling & optional Z-up -> Y-up rotation
    rot_z_to_y = rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0]) if up_axis.lower() == "z" else None
    all_mins, all_maxs = [], []
    scaled_meshes: List[trimesh.Trimesh] = []
    for _, _, m in extracted:
        if scale != 1.0:
            m.apply_scale(scale)
        if rot_z_to_y is not None:
            m.apply_transform(rot_z_to_y)
        all_mins.append(m.bounds[0])
        all_maxs.append(m.bounds[1])
        scaled_meshes.append(m)

    gmin_raw = np.min(np.vstack(all_mins), axis=0)
    gmax_raw = np.max(np.vstack(all_maxs), axis=0)
    cx = 0.5 * (gmin_raw[0] + gmax_raw[0])
    cz = 0.5 * (gmin_raw[2] + gmax_raw[2])
    min_y = gmin_raw[1]
    shift = np.array([-cx, -min_y, -cz], dtype=np.float64)

    parts_meta: List[Dict[str, Any]] = []
    final_meshes: List[trimesh.Trimesh] = []
    overrides = preset_overrides or {}

    for idx, ((disp, cad_mat, _), m) in enumerate(zip(extracted, scaled_meshes)):
        m.apply_translation(shift)
        # Allow preset overrides by part name
        ov = overrides.get(disp, {})
        meta = _compute_part_metadata(
            part_idx=idx,
            name=ov.get("name", disp),
            mesh=m,
            cad_mat_name=cad_mat,
            registry=reg,
            override_mat=ov.get("material_key"),
            override_role=ov.get("role"),
            bc_params=ov.get("bc"),
        )
        parts_meta.append(meta)
        final_meshes.append(m)

    pid = uuid.uuid4().hex[:10]
    pdir = project_dir(pid)
    gmin, gmax, gsize = _rebuild_scene_and_cache(pdir, parts_meta, final_meshes, reg)

    proj = {
        "project_id": pid,
        "name": project_name or Path(source_filename).stem.replace("_", " ").title(),
        "source_filename": source_filename,
        "unit": unit.lower(),
        "up_axis": up_axis.lower(),
        "bbox_min": gmin,
        "bbox_max": gmax,
        "size_m": gsize,
        "default_flow_mode": default_flow_mode,
        "default_fluid": default_fluid,
        "default_wind_ms": default_wind_ms,
        "parts": parts_meta,
    }
    save_project(proj)
    return proj


def create_blank_project(registry: Optional[MaterialRegistry] = None, name: str = "Custom 3D Model") -> Dict[str, Any]:
    reg = registry or MaterialRegistry()
    pid = uuid.uuid4().hex[:10]
    pdir = project_dir(pid)
    slab = trimesh.creation.box(extents=[10.0, 0.3, 8.0])
    slab.apply_translation([0.0, 0.15, 0.0])
    meta = _compute_part_metadata(
        0, "Concrete Foundation Slab", slab, "concrete", reg,
        override_mat="concrete", override_role="solid",
        primitive_spec={"kind": "box", "x": 0.0, "y": 0.15, "z": 0.0, "w": 10.0, "h": 0.3, "d": 8.0, "tilt_deg": 0.0, "rot_y_deg": 0.0},
    )
    gmin, gmax, gsize = _rebuild_scene_and_cache(pdir, [meta], [slab], reg)
    proj = {
        "project_id": pid,
        "name": name,
        "source_filename": "blank_project",
        "unit": "m",
        "up_axis": "y",
        "bbox_min": gmin,
        "bbox_max": gmax,
        "size_m": gsize,
        "default_flow_mode": "external",
        "default_fluid": "air",
        "default_wind_ms": 2.5,
        "parts": [meta],
    }
    save_project(proj)
    return proj


def _build_primitive_mesh(spec: Dict[str, Any]) -> trimesh.Trimesh:
    kind = spec.get("kind", "box")
    w = max(0.05, float(spec.get("w", 1.0)))
    h = max(0.05, float(spec.get("h", 1.0)))
    d = max(0.05, float(spec.get("d", 1.0)))
    if kind == "cylinder":
        m = trimesh.creation.cylinder(radius=w * 0.5, height=h, sections=24)
    elif kind == "pipe":
        r_out = max(0.03, w * 0.5)
        r_in = max(0.01, r_out * 0.78)
        m = _create_hollow_tube_along_y(r_out, r_in, h, sections=24)
    else:
        m = trimesh.creation.box(extents=[w, h, d])
    tilt = float(spec.get("tilt_deg", 0.0))
    rot_y = float(spec.get("rot_y_deg", 0.0))
    if abs(tilt) > 1e-4:
        m.apply_transform(rotation_matrix(math.radians(tilt), [0.0, 0.0, 1.0]))
    if abs(rot_y) > 1e-4:
        m.apply_transform(rotation_matrix(math.radians(rot_y), [0.0, 1.0, 0.0]))
    m.apply_translation([float(spec.get("x", 0.0)), float(spec.get("y", h * 0.5)), float(spec.get("z", 0.0))])
    return m


def add_primitive_part(project_id: str, spec: Dict[str, Any], registry: MaterialRegistry) -> Dict[str, Any]:
    proj = load_project(project_id)
    meshes_map = load_part_meshes(project_id)
    meshes = [trimesh.Trimesh(vertices=meshes_map[p["part_id"]][0], faces=meshes_map[p["part_id"]][1], process=False) for p in proj["parts"]]

    next_idx = max((p["index"] for p in proj["parts"]), default=-1) + 1
    m = _build_primitive_mesh(spec)
    role = spec.get("role", "solid")
    if role not in VALID_ROLES:
        role = "solid"
    mat_key = spec.get("material_key", "concrete")
    name = str(spec.get("name", "")).strip() or f"{role.title()} Part {next_idx + 1}"
    prim_spec = {
        "kind": spec.get("kind", "box"),
        "x": float(spec.get("x", 0.0)),
        "y": float(spec.get("y", 1.0)),
        "z": float(spec.get("z", 0.0)),
        "w": float(spec.get("w", 1.0)),
        "h": float(spec.get("h", 1.0)),
        "d": float(spec.get("d", 1.0)),
        "tilt_deg": float(spec.get("tilt_deg", 0.0)),
        "rot_y_deg": float(spec.get("rot_y_deg", 0.0)),
    }
    meta = _compute_part_metadata(next_idx, name, m, mat_key, registry, override_mat=mat_key, override_role=role, primitive_spec=prim_spec, bc_params=spec.get("bc"))
    proj["parts"].append(meta)
    meshes.append(m)

    gmin, gmax, gsize = _rebuild_scene_and_cache(project_dir(project_id), proj["parts"], meshes, registry)
    proj["bbox_min"], proj["bbox_max"], proj["size_m"] = gmin, gmax, gsize
    save_project(proj)
    return proj


def update_part(project_id: str, part_id: str, patch: Dict[str, Any], registry: MaterialRegistry) -> Dict[str, Any]:
    proj = load_project(project_id)
    meshes_map = load_part_meshes(project_id)
    meshes = [trimesh.Trimesh(vertices=meshes_map[p["part_id"]][0], faces=meshes_map[p["part_id"]][1], process=False) for p in proj["parts"]]

    found = False
    for idx, p in enumerate(proj["parts"]):
        if p["part_id"] != part_id:
            continue
        found = True
        if "name" in patch and patch["name"]:
            p["name"] = str(patch["name"]).strip()
        if "material_key" in patch and patch["material_key"]:
            p["material_key"] = str(patch["material_key"])
            p["auto_classified"] = False
        if "role" in patch and patch["role"] in VALID_ROLES:
            p["role"] = patch["role"]
        if "bc" in patch and isinstance(patch["bc"], dict):
            p["bc"] = {**p.get("bc", {}), **patch["bc"]}
        if "primitive" in patch and isinstance(patch["primitive"], dict) and p.get("primitive"):
            new_prim = {**p["primitive"], **patch["primitive"]}
            m_new = _build_primitive_mesh(new_prim)
            meshes[idx] = m_new
            updated = _compute_part_metadata(
                p["index"], p["name"], m_new, p["material_key"], registry,
                override_mat=p["material_key"], override_role=p["role"],
                primitive_spec=new_prim, bc_params=p["bc"],
            )
            updated["part_id"] = p["part_id"]
            proj["parts"][idx] = updated
        break

    if not found:
        raise FileNotFoundError(f"Part {part_id} not found in project {project_id}")

    gmin, gmax, gsize = _rebuild_scene_and_cache(project_dir(project_id), proj["parts"], meshes, registry)
    proj["bbox_min"], proj["bbox_max"], proj["size_m"] = gmin, gmax, gsize
    save_project(proj)
    return proj


def delete_part(project_id: str, part_id: str, registry: MaterialRegistry) -> Dict[str, Any]:
    proj = load_project(project_id)
    meshes_map = load_part_meshes(project_id)
    keep_parts = []
    keep_meshes = []
    for p in proj["parts"]:
        if p["part_id"] == part_id:
            continue
        keep_parts.append(p)
        keep_meshes.append(trimesh.Trimesh(vertices=meshes_map[p["part_id"]][0], faces=meshes_map[p["part_id"]][1], process=False))
    proj["parts"] = keep_parts
    gmin, gmax, gsize = _rebuild_scene_and_cache(project_dir(project_id), keep_parts, keep_meshes, registry)
    proj["bbox_min"], proj["bbox_max"], proj["size_m"] = gmin, gmax, gsize
    save_project(proj)
    return proj


def export_solid_stl(project_id: str, out_path: Path) -> None:
    """Combine all solid/roof/glazing parts into a single ASCII STL for OpenFOAM snappyHexMesh."""
    proj = load_project(project_id)
    meshes_map = load_part_meshes(project_id)
    solid_list = []
    for p in proj["parts"]:
        if p["role"] in ("cutout", "inlet", "outlet", "fan"):
            continue
        v, f = meshes_map[p["part_id"]]
        if len(f) > 0:
            solid_list.append(trimesh.Trimesh(vertices=v, faces=f, process=True))
    if not solid_list:
        raise ValueError("No solid geometry available to export to STL")
    combined = trimesh.util.concatenate(solid_list)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    combined.export(str(out_path), file_type="stl_ascii")


# =============================================================================
# BUILT-IN MULTI-PART 3D SAMPLE MODELS (.GLB)
# =============================================================================
def _create_hollow_tube_along_y(r_out: float, r_in: float, length: float, sections: int = 24) -> trimesh.Trimesh:
    """Create watertight hollow cylindrical tube centered at origin along Y."""
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    y0, y1 = -0.5 * length, 0.5 * length
    verts = []
    for y in (y0, y1):
        for a in angles:
            verts.append([r_out * math.cos(a), y, r_out * math.sin(a)])
        for a in angles:
            verts.append([r_in * math.cos(a), y, r_in * math.sin(a)])
    verts = np.asarray(verts, dtype=np.float64)
    n = sections
    faces = []
    for i in range(n):
        j = (i + 1) % n
        # Outer wall
        ob0, ob1 = i, j
        ot0, ot1 = 2 * n + i, 2 * n + j
        faces.append([ob0, ot0, ot1])
        faces.append([ob0, ot1, ob1])
        # Inner wall (reversed winding)
        ib0, ib1 = n + i, n + j
        it0, it1 = 3 * n + i, 3 * n + j
        faces.append([ib0, it1, it0])
        faces.append([ib0, ib1, it1])
        # Bottom ring
        faces.append([ob0, ob1, ib1])
        faces.append([ob0, ib1, ib0])
        # Top ring
        faces.append([ot0, it1, ot1])
        faces.append([ot0, it0, it1])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)


def _create_revolved_venturi_tube(stations: List[Tuple[float, float, float]], sections: int = 28) -> trimesh.Trimesh:
    """Create a watertight hollow tube along +X from (x, r_in, r_out) stations."""
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    n = sections
    m = len(stations)
    verts = []
    for x, r_in, r_out in stations:
        for a in angles:
            verts.append([x, r_out * math.cos(a), r_out * math.sin(a)])
        for a in angles:
            verts.append([x, r_in * math.cos(a), r_in * math.sin(a)])
    verts = np.asarray(verts, dtype=np.float64)
    faces = []
    for s in range(m - 1):
        b0 = s * 2 * n
        b1 = (s + 1) * 2 * n
        for i in range(n):
            j = (i + 1) % n
            # Outer
            faces.append([b0 + i, b0 + j, b1 + j])
            faces.append([b0 + i, b1 + j, b1 + i])
            # Inner (reversed)
            faces.append([b0 + n + i, b1 + n + j, b0 + n + j])
            faces.append([b0 + n + i, b1 + n + i, b1 + n + j])
    # End caps
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, n + j, j])
        faces.append([i, n + i, n + j])
        e = (m - 1) * 2 * n
        faces.append([e + i, e + j, e + n + j])
        faces.append([e + i, e + n + j, e + n + i])
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)


def _add_mesh(scene: trimesh.Scene, name: str, mesh: trimesh.Trimesh, rgba: List[int]) -> None:
    mat = trimesh.visual.material.PBRMaterial(
        name=name,
        baseColorFactor=rgba,
        alphaMode="BLEND" if rgba[3] < 250 else "OPAQUE",
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=mat)
    scene.add_geometry(mesh, node_name=name, geom_name=name)


def _make_box(w: float, h: float, d: float, x: float, y: float, z: float, tilt_deg: float = 0.0) -> trimesh.Trimesh:
    b = trimesh.creation.box(extents=[w, h, d])
    if abs(tilt_deg) > 1e-4:
        b.apply_transform(rotation_matrix(math.radians(tilt_deg), [0.0, 0.0, 1.0]))
    b.apply_translation([x, y, z])
    return b


SAMPLE_METADATA: List[Dict[str, Any]] = [
    {
        "id": "tropical_house",
        "name": "Tropical Stack House",
        "category": "Architecture",
        "desc": "Brick walls, concrete slab, pitched GI metal roof with ridge stack vent, timber partition & window cutouts.",
        "flow_mode": "external",
        "fluid": "air",
        "wind_ms": 2.2,
    },
    {
        "id": "venturi_pipe",
        "name": "Venturi Pipe (Internal Water)",
        "category": "Hydraulics",
        "desc": "Hollow steel pipe contracting to a narrow throat — demonstrates Bernoulli acceleration & pressure drop.",
        "flow_mode": "internal",
        "fluid": "water",
        "wind_ms": 1.2,
    },
    {
        "id": "ram_pump_3d",
        "name": "Hydraulic Ram Pump 3D Assembly",
        "category": "Hydraulics",
        "desc": "Multi-material pump assembly: galvanized drive pipe, cast-iron manifold, brass waste valve, air chamber, copper riser.",
        "flow_mode": "internal",
        "fluid": "water",
        "wind_ms": 1.4,
    },
    {
        "id": "finned_heatsink",
        "name": "Finned Copper-Aluminum Heatsink",
        "category": "Thermal / Electronics",
        "desc": "Copper baseplate, 7 aluminum cooling fins, and 80 °C processor heat block for conjugate heat transfer.",
        "flow_mode": "external",
        "fluid": "air",
        "wind_ms": 3.0,
    },
    {
        "id": "aero_vehicle",
        "name": "Aero Vehicle Shell (Wind Tunnel)",
        "category": "Aerodynamics",
        "desc": "Streamlined bluff body tuned for OpenFOAM 1912 k-ω SST drag force & wake simulation.",
        "flow_mode": "external",
        "fluid": "air",
        "wind_ms": 12.0,
    },
]


def generate_sample_models(force: bool = False) -> None:
    """Create 5 clean multi-part .glb sample models under data/samples/."""
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Tropical Stack House
    p_house = SAMPLES_DIR / "tropical_house.glb"
    if force or not p_house.exists():
        sc = trimesh.Scene()
        _add_mesh(sc, "Floor_Concrete_Slab", _make_box(10.0, 0.35, 7.2, 0.0, 0.175, 0.0), [133, 143, 156, 255])
        _add_mesh(sc, "West_Brick_Wall", _make_box(0.35, 4.0, 7.2, -4.825, 2.35, 0.0), [184, 106, 82, 255])
        _add_mesh(sc, "East_Brick_Wall", _make_box(0.35, 4.0, 7.2, 4.825, 2.35, 0.0), [184, 106, 82, 255])
        _add_mesh(sc, "North_Timber_Wall", _make_box(9.3, 4.0, 0.25, 0.0, 2.35, -3.475), [161, 114, 72, 255])
        _add_mesh(sc, "Interior_Wood_Partition", _make_box(0.25, 2.0, 6.2, 0.0, 1.35, 0.0), [161, 114, 72, 255])
        _add_mesh(sc, "South_Glass_Window", _make_box(5.0, 2.0, 0.12, -1.6, 2.35, 3.45), [56, 189, 248, 120])
        _add_mesh(sc, "West_Roof_GI_Metal", _make_box(6.2, 0.18, 8.2, -2.7, 5.15, 0.0, 24.0), [96, 112, 134, 255])
        _add_mesh(sc, "East_Roof_GI_Metal", _make_box(6.2, 0.18, 8.2, 2.7, 5.15, 0.0, -24.0), [96, 112, 134, 255])
        _add_mesh(sc, "Ridge_Cool_Roof_Cap", _make_box(2.0, 0.16, 8.2, 0.0, 6.9, 0.0), [220, 228, 238, 255])
        _add_mesh(sc, "West_Window_Cutout", _make_box(0.9, 1.9, 4.4, -4.825, 2.05, 0.0), [34, 211, 238, 70])
        _add_mesh(sc, "East_Window_Cutout", _make_box(0.9, 1.8, 4.4, 4.825, 3.0, 0.0), [34, 211, 238, 70])
        sc.export(str(p_house))

    # 2. Venturi Pipe (Internal Water Flow)
    p_vent = SAMPLES_DIR / "venturi_pipe.glb"
    if force or not p_vent.exists():
        sc = trimesh.Scene()
        stations = [
            (-3.0, 0.50, 0.62),
            (-1.5, 0.50, 0.62),
            (-0.6, 0.24, 0.36),
            (0.6, 0.24, 0.36),
            (1.6, 0.50, 0.62),
            (3.0, 0.50, 0.62),
        ]
        pipe_m = _create_revolved_venturi_tube(stations, sections=28)
        pipe_m.apply_translation([0.0, 0.72, 0.0])
        _add_mesh(sc, "Steel_Venturi_Pipe", pipe_m, [95, 108, 123, 255])
        # Pre-tagged Inlet & Outlet helper plugs inside bore
        inlet_m = _make_box(0.38, 0.90, 0.90, -2.75, 0.72, 0.0)
        outlet_m = _make_box(0.38, 0.90, 0.90, 2.75, 0.72, 0.0)
        _add_mesh(sc, "Flow_Inlet_Port", inlet_m, [14, 165, 233, 150])
        _add_mesh(sc, "Flow_Outlet_Port", outlet_m, [239, 68, 68, 150])
        sc.export(str(p_vent))

    # 3. Hydraulic Ram Pump 3D Assembly
    p_ram = SAMPLES_DIR / "ram_pump_3d.glb"
    if force or not p_ram.exists():
        sc = trimesh.Scene()
        # Hollow sloped steel drive pipe
        drive = _create_hollow_tube_along_y(0.24, 0.16, 4.2, sections=22)
        drive.apply_transform(rotation_matrix(math.radians(-78.0), [0.0, 0.0, 1.0]))
        drive.apply_translation([-2.0, 1.15, 0.0])
        _add_mesh(sc, "Steel_Drive_Pipe", drive, [95, 108, 123, 255])
        # Cast iron pump manifold box (hollowed cavity approx with outer jacket & side plates)
        _add_mesh(sc, "Cast_Iron_Manifold_Base", _make_box(1.9, 0.16, 0.78, 0.85, 0.35, 0.0), [69, 77, 89, 255])
        _add_mesh(sc, "Cast_Iron_Manifold_Top", _make_box(1.9, 0.14, 0.78, 0.85, 1.05, 0.0), [69, 77, 89, 255])
        _add_mesh(sc, "Cast_Iron_Manifold_Back", _make_box(1.9, 0.56, 0.14, 0.85, 0.70, -0.32), [69, 77, 89, 255])
        _add_mesh(sc, "Cast_Iron_Manifold_Front", _make_box(1.9, 0.56, 0.14, 0.85, 0.70, 0.32), [69, 77, 89, 255])
        # Brass waste valve housing at right end
        wv = _create_hollow_tube_along_y(0.22, 0.14, 0.55, sections=20)
        wv.apply_translation([1.45, 1.25, 0.0])
        _add_mesh(sc, "Brass_Waste_Valve", wv, [212, 169, 66, 255])
        # Steel cylindrical air pressure chamber
        chamber = _create_hollow_tube_along_y(0.42, 0.34, 1.8, sections=24)
        chamber.apply_translation([0.55, 1.98, 0.0])
        _add_mesh(sc, "Steel_Air_Chamber", chamber, [95, 108, 123, 255])
        dome = trimesh.creation.icosphere(subdivisions=2, radius=0.42)
        dome.apply_translation([0.55, 2.88, 0.0])
        _add_mesh(sc, "Steel_Chamber_Cap", dome, [95, 108, 123, 255])
        # Copper delivery riser pipe
        riser = _create_hollow_tube_along_y(0.11, 0.075, 2.2, sections=18)
        riser.apply_translation([1.05, 2.75, 0.0])
        _add_mesh(sc, "Copper_Delivery_Riser", riser, [200, 117, 71, 255])
        # Inlet & Outlet boundary ports
        _add_mesh(sc, "Drive_Inlet_Port", _make_box(0.45, 0.45, 0.45, -3.95, 1.55, 0.0), [14, 165, 233, 150])
        _add_mesh(sc, "Waste_Outlet_Port", _make_box(0.38, 0.32, 0.38, 1.45, 1.55, 0.0), [239, 68, 68, 150])
        _add_mesh(sc, "Delivery_Outlet_Port", _make_box(0.28, 0.28, 0.28, 1.05, 3.85, 0.0), [239, 68, 68, 150])
        sc.export(str(p_ram))

    # 4. Finned Copper-Aluminum Heatsink
    p_hs = SAMPLES_DIR / "finned_heatsink.glb"
    if force or not p_hs.exists():
        sc = trimesh.Scene()
        _add_mesh(sc, "CPU_Heater_Block", _make_box(0.18, 0.04, 0.18, 0.0, 0.02, 0.0), [249, 115, 22, 255])
        _add_mesh(sc, "Copper_Baseplate", _make_box(0.32, 0.03, 0.32, 0.0, 0.055, 0.0), [200, 117, 71, 255])
        for i in range(7):
            z_pos = -0.135 + i * 0.045
            _add_mesh(sc, f"Aluminum_Fin_{i + 1}", _make_box(0.32, 0.22, 0.014, 0.0, 0.18, z_pos), [182, 194, 208, 255])
        sc.export(str(p_hs))

    # 5. Aero Vehicle Shell (for OpenFOAM wind tunnel drag)
    p_car = SAMPLES_DIR / "aero_vehicle.glb"
    if force or not p_car.exists():
        sc = trimesh.Scene()
        # Faceted Ahmed-inspired streamlined car body along +X
        hull = _make_box(4.2, 0.72, 1.75, 0.0, 0.56, 0.0)
        cabin = _make_box(2.15, 0.62, 1.50, -0.15, 1.18, 0.0)
        # Slanted windshield & fastback ramps
        hood = _make_box(0.95, 0.24, 1.50, 1.28, 0.90, 0.0, -24.0)
        windshield = _make_box(0.95, 0.14, 1.48, 0.85, 1.20, 0.0, -34.0)
        fastback = _make_box(1.10, 0.16, 1.48, -1.25, 1.16, 0.0, 28.0)
        _add_mesh(sc, "Steel_Vehicle_Body", hull, [95, 108, 123, 255])
        _add_mesh(sc, "Steel_Vehicle_Cabin", cabin, [95, 108, 123, 255])
        _add_mesh(sc, "Aluminum_Hood", hood, [182, 194, 208, 255])
        _add_mesh(sc, "Glass_Windshield", windshield, [56, 189, 248, 130])
        _add_mesh(sc, "Steel_Fastback", fastback, [95, 108, 123, 255])
        # Four wheels
        for wx, wz, label in [(1.25, -0.82, "FL"), (1.25, 0.82, "FR"), (-1.25, -0.82, "RL"), (-1.25, 0.82, "RR")]:
            wh = trimesh.creation.cylinder(radius=0.33, height=0.26, sections=20)
            wh.apply_transform(rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0]))
            wh.apply_translation([wx, 0.33, wz])
            _add_mesh(sc, f"Wheel_{label}", wh, [69, 77, 89, 255])
        sc.export(str(p_car))


def create_project_from_sample(sample_id: str, registry: MaterialRegistry) -> Dict[str, Any]:
    generate_sample_models(force=False)
    sample = next((s for s in SAMPLE_METADATA if s["id"] == sample_id), None)
    if sample is None:
        raise FileNotFoundError(f"Unknown sample {sample_id}")
    glb_path = SAMPLES_DIR / f"{sample_id}.glb"
    return import_cad_file(
        glb_path,
        source_filename=f"{sample_id}.glb",
        unit="m",
        up_axis="y",
        registry=registry,
        project_name=sample["name"],
        default_flow_mode=sample["flow_mode"],
        default_fluid=sample["fluid"],
        default_wind_ms=sample["wind_ms"],
    )


# =============================================================================
# VOXELIZATION ENTRY POINT
# =============================================================================
def compute_domain_bounds(
    proj: Dict[str, Any],
    flow_mode: str = "external",
    flow_axis: str = "+x",
) -> Tuple[np.ndarray, np.ndarray]:
    bmin = np.asarray(proj["bbox_min"], dtype=np.float64)
    bmax = np.asarray(proj["bbox_max"], dtype=np.float64)
    size = np.maximum(bmax - bmin, 0.05)

    if flow_mode == "internal":
        pad = 0.06 * size
        dmin = bmin - pad
        dmax = bmax + pad
        return dmin, dmax

    # External wind tunnel domain: generous upstream, downstream wake, sides, and headroom
    dmin = bmin.copy()
    dmax = bmax.copy()
    pad_lat = 0.85 * max(size[0], size[2])
    pad_top = 1.05 * size[1]
    if flow_axis.startswith("+x"):
        dmin[0] -= 0.75 * size[0]
        dmax[0] += 1.65 * size[0]
        dmin[2] -= pad_lat * 0.65
        dmax[2] += pad_lat * 0.65
    elif flow_axis.startswith("-x"):
        dmin[0] -= 1.65 * size[0]
        dmax[0] += 0.75 * size[0]
        dmin[2] -= pad_lat * 0.65
        dmax[2] += pad_lat * 0.65
    else:
        dmin[0] -= pad_lat * 0.65
        dmax[0] += pad_lat * 0.65
        dmin[2] -= 0.85 * size[2]
        dmax[2] += 1.50 * size[2]
    # Keep ground plane at model base
    dmin[1] = max(bmin[1], 0.0) if bmin[1] >= 0.0 else bmin[1]
    dmax[1] += pad_top
    return dmin, dmax


def voxelize_project(
    proj: Dict[str, Any],
    nx: int, ny: int, nz: int,
    dmin: np.ndarray, dmax: np.ndarray,
    registry: MaterialRegistry,
    flow_mode: str = "external",
) -> Dict[str, np.ndarray]:
    """Convert normalized 3D CAD project into voxelized arrays ready for CFD/CHT solvers."""
    dx = float((dmax[0] - dmin[0]) / nx)
    dy = float((dmax[1] - dmin[1]) / ny)
    dz = float((dmax[2] - dmin[2]) / nz)
    shell_r = 0.66 * max(dx, dy, dz)

    part_grid = np.full((nx, ny, nz), -1, dtype=np.int16)
    bc_mask = np.zeros((nx, ny, nz), dtype=np.int8)  # 0=none, 1=inlet, 2=outlet, 3=fan, 4=heater
    bc_part_grid = np.full((nx, ny, nz), -1, dtype=np.int16)

    meshes_map = load_part_meshes(proj["project_id"])
    parts = proj["parts"]

    # Pass 1: Solid / Roofing / Glazing parts
    for idx, p in enumerate(parts):
        if p["role"] != "solid":
            continue
        pid = p["part_id"]
        if pid not in meshes_map:
            continue
        v, f = meshes_map[pid]
        if len(f) == 0:
            continue
        v64 = np.asarray(v, dtype=np.float64)
        f32 = np.asarray(f, dtype=np.int32)
        _rasterize_triangles_surface(
            v64, f32,
            float(dmin[0]), float(dmin[1]), float(dmin[2]),
            dx, dy, dz, nx, ny, nz, shell_r, idx, part_grid,
        )
        if p.get("is_watertight", False):
            _fill_watertight_parity_x(
                v64, f32,
                float(dmin[0]), float(dmin[1]), float(dmin[2]),
                dx, dy, dz, nx, ny, nz, idx, part_grid,
            )

    # Pass 2: Cutout openings carve solid voxels back to air/fluid
    for idx, p in enumerate(parts):
        if p["role"] != "cutout":
            continue
        bmin = p["bbox_min"]
        bmax = p["bbox_max"]
        _fill_box_mask(
            float(dmin[0]), float(dmin[1]), float(dmin[2]),
            dx, dy, dz, nx, ny, nz,
            bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2],
            -1, part_grid,
        )

    # Pass 3: Boundary/port zones (inlet, outlet, fan, heater)
    role_code = {"inlet": 1, "outlet": 2, "fan": 3, "heater": 4}
    for idx, p in enumerate(parts):
        r = p["role"]
        if r not in role_code:
            continue
        bmin = p["bbox_min"]
        bmax = p["bbox_max"]
        code = role_code[r]
        _fill_box_mask(
            float(dmin[0]), float(dmin[1]), float(dmin[2]),
            dx, dy, dz, nx, ny, nz,
            bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2],
            code, bc_mask,
        )
        _fill_box_mask(
            float(dmin[0]), float(dmin[1]), float(dmin[2]),
            dx, dy, dz, nx, ny, nz,
            bmin[0], bmin[1], bmin[2], bmax[0], bmax[1], bmax[2],
            idx, bc_part_grid,
        )
        # Ensure inlet/outlet/fan cells are fluid (not blocked by a solid end cap)
        if code in (1, 2, 3):
            mask_bc = bc_mask == code
            part_grid[mask_bc] = -1

    # Build solid_mask: 0=fluid, 1=solid/roof, 2=glazing, 3=heater solid
    solid_mask = np.zeros((nx, ny, nz), dtype=np.int8)
    mat_k = np.full((nx, ny, nz), 0.026, dtype=np.float32)
    mat_alpha = np.zeros((nx, ny, nz), dtype=np.float32)
    mat_trans = np.ones((nx, ny, nz), dtype=np.float32)
    mat_rho_cp = np.full((nx, ny, nz), 1200.0, dtype=np.float32)
    mat_uval = np.zeros((nx, ny, nz), dtype=np.float32)

    all_mats = registry.get_by_id_map()
    for idx, p in enumerate(parts):
        m_info = all_mats.get(p["material_key"]) or registry.get("concrete")
        sel = part_grid == idx
        if not np.any(sel):
            continue
        solid_mask[sel] = 2 if m_info["behavior"] == "glazing" else 1
        mat_k[sel] = float(m_info["k"])
        mat_alpha[sel] = float(m_info["absorb"])
        mat_trans[sel] = float(m_info["transmit"]) if m_info["behavior"] == "glazing" else 0.0
        mat_rho_cp[sel] = float(max(1e4, m_info["rho"] * m_info["cp"]))
        mat_uval[sel] = float(m_info["u_val"])

    # Active fluid flag: 1=active fluid, 0=solid, -1=inactive exterior void (in internal mode)
    active = np.where(solid_mask == 0, np.int8(1), np.int8(0))
    if flow_mode == "internal":
        reach = _flood_fill_internal(solid_mask, bc_mask)
        active[(solid_mask == 0) & (reach == 0)] = -1

    return {
        "part_grid": part_grid,
        "bc_mask": bc_mask,
        "bc_part_grid": bc_part_grid,
        "solid_mask": solid_mask,
        "active": active,
        "mat_k": mat_k,
        "mat_alpha": mat_alpha,
        "mat_trans": mat_trans,
        "mat_rho_cp": mat_rho_cp,
        "mat_uval": mat_uval,
        "dmin": dmin.astype(np.float64),
        "dmax": dmax.astype(np.float64),
        "dx": np.float64(dx),
        "dy": np.float64(dy),
        "dz": np.float64(dz),
    }
