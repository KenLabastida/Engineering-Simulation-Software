"""Real OpenFOAM 1912 FVM RANS (blockMesh -> snappyHexMesh -> potentialFoam -> simpleFoam) solver bridge."""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from backend.computations import build_engineering_computations
from backend.framework.checks import check_flow
from backend.geometry import compute_domain_bounds, export_solid_stl, grid_shape, voxelize_project
from backend.materials import MaterialRegistry
from backend.solver_cfd3d import frontal_area, trace_3d_streamlines

FOAM_ENV_DEFAULTS = {
    "WM_PROJECT_DIR": "/usr/share/openfoam",
    "FOAM_ETC": "/usr/share/openfoam/etc",
}


def get_foam_env() -> Dict[str, str]:
    env = os.environ.copy()
    for k, v in FOAM_ENV_DEFAULTS.items():
        if k not in env and Path(v).exists():
            env[k] = v
    return env


def check_openfoam_available() -> Dict[str, Any]:
    bins = {name: shutil.which(name) for name in ("blockMesh", "snappyHexMesh", "potentialFoam", "simpleFoam", "postProcess")}
    avail = all(v is not None for v in bins.values())
    ver = "1912" if avail else "unavailable"
    return {"available": avail, "version": ver, "wm_project_dir": get_foam_env().get("WM_PROJECT_DIR", ""), "binaries": bins}


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _foam_header(cls: str, obj: str, location: str = "") -> str:
    loc_line = f'    location    "{location}";\n' if location else ""
    return (
        "FoamFile\n{\n"
        "    version     2.0;\n"
        "    format      ascii;\n"
        f"    class       {cls};\n"
        f"{loc_line}"
        f"    object      {obj};\n"
        "}\n\n"
    )


def _generate_openfoam_case(
    case_dir: Path,
    proj: Dict[str, Any],
    fluid: Dict[str, Any],
    env: Dict[str, Any],
    resolution: str = "draft",
    flow_axis: str = "+x",
) -> Tuple[np.ndarray, np.ndarray, int]:
    if case_dir.exists():
        shutil.rmtree(case_dir)
    (case_dir / "constant" / "triSurface").mkdir(parents=True)
    (case_dir / "system").mkdir(parents=True)
    (case_dir / "0").mkdir(parents=True)

    # Export combined solid STL for snappyHexMesh
    stl_path = case_dir / "constant" / "triSurface" / "model.stl"
    export_solid_stl(proj["project_id"], stl_path)

    dmin, dmax = compute_domain_bounds(proj, flow_mode="external", flow_axis=flow_axis)
    x0, y0, z0 = [float(v) for v in dmin]
    x1, y1, z1 = [float(v) for v in dmax]

    # Force dominant flow along +X inside blockMesh by keeping user axis explicit in patch BCs
    inlet_u = max(0.2, float(env.get("flow_speed_ms", 5.0)))
    vx, vy, vz = (inlet_u, 0.0, 0.0)
    if flow_axis == "-x": vx = -inlet_u
    elif flow_axis == "+z": vx, vz = 0.0, inlet_u
    elif flow_axis == "-z": vx, vz = 0.0, -inlet_u

    base_cells = {"draft": (28, 16, 16), "standard": (36, 22, 22), "fine": (44, 28, 28)}.get(resolution, (28, 16, 16))
    n_iters = {"draft": 120, "standard": 200, "fine": 280}.get(resolution, 120)

    # Assign blockMesh boundary patch names based on flow axis
    if flow_axis == "+x":
        f_xmin, f_xmax, f_zmin, f_zmax = "inlet", "outlet", "sides", "sides"
    elif flow_axis == "-x":
        f_xmin, f_xmax, f_zmin, f_zmax = "outlet", "inlet", "sides", "sides"
    elif flow_axis == "+z":
        f_xmin, f_xmax, f_zmin, f_zmax = "sides", "sides", "inlet", "outlet"
    else:
        f_xmin, f_xmax, f_zmin, f_zmax = "sides", "sides", "outlet", "inlet"

    patch_faces = {"inlet": [], "outlet": [], "sides": []}
    patch_faces[f_xmin].append("(0 4 7 3)")
    patch_faces[f_xmax].append("(1 2 6 5)")
    patch_faces[f_zmin].append("(0 1 5 4)")
    patch_faces[f_zmax].append("(3 7 6 2)")

    inlet_str = "\n            ".join(patch_faces["inlet"])
    outlet_str = "\n            ".join(patch_faces["outlet"])
    sides_str = "\n            ".join(patch_faces["sides"])

    block_mesh = _foam_header("dictionary", "blockMeshDict") + f"""scale 1;
vertices
(
    ({x0:.4f} {y0:.4f} {z0:.4f})
    ({x1:.4f} {y0:.4f} {z0:.4f})
    ({x1:.4f} {y1:.4f} {z0:.4f})
    ({x0:.4f} {y1:.4f} {z0:.4f})
    ({x0:.4f} {y0:.4f} {z1:.4f})
    ({x1:.4f} {y0:.4f} {z1:.4f})
    ({x1:.4f} {y1:.4f} {z1:.4f})
    ({x0:.4f} {y1:.4f} {z1:.4f})
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({base_cells[0]} {base_cells[1]} {base_cells[2]}) simpleGrading (1 1 1)
);
boundary
(
    inlet
    {{
        type patch;
        faces
        (
            {inlet_str}
        );
    }}
    outlet
    {{
        type patch;
        faces
        (
            {outlet_str}
        );
    }}
    sides
    {{
        type patch;
        faces
        (
            {sides_str}
        );
    }}
    ground
    {{
        type wall;
        faces
        (
            (0 1 5 4)
        );
    }}
    top
    {{
        type patch;
        faces
        (
            (3 2 6 7)
        );
    }}
);
"""
    # Avoid duplicate face (0 1 5 4) between ground and sides when flow_axis is +/-x
    if flow_axis in ("+x", "-x"):
        # Correct vertex indices for Y-min (ground: y0 -> 0,1,5,4) and Z-min (front: z0 -> 0,3,2,1) and Z-max (back: z1 -> 4,5,6,7)
        # Let's write explicit unambiguous blockMesh faces!
        block_mesh = _foam_header("dictionary", "blockMeshDict") + f"""scale 1;
vertices
(
    ({x0:.4f} {y0:.4f} {z0:.4f})
    ({x1:.4f} {y0:.4f} {z0:.4f})
    ({x1:.4f} {y1:.4f} {z0:.4f})
    ({x0:.4f} {y1:.4f} {z0:.4f})
    ({x0:.4f} {y0:.4f} {z1:.4f})
    ({x1:.4f} {y0:.4f} {z1:.4f})
    ({x1:.4f} {y1:.4f} {z1:.4f})
    ({x0:.4f} {y1:.4f} {z1:.4f})
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({base_cells[0]} {base_cells[1]} {base_cells[2]}) simpleGrading (1 1 1)
);
boundary
(
    inlet
    {{
        type patch;
        faces ( {"(0 4 7 3)" if flow_axis == "+x" else "(1 2 6 5)"} );
    }}
    outlet
    {{
        type patch;
        faces ( {"(1 2 6 5)" if flow_axis == "+x" else "(0 4 7 3)"} );
    }}
    sides
    {{
        type patch;
        faces
        (
            (0 3 2 1)
            (4 5 6 7)
        );
    }}
    ground
    {{
        type wall;
        faces ( (0 1 5 4) );
    }}
    top
    {{
        type patch;
        faces ( (3 7 6 2) );
    }}
);
"""
    else:
        block_mesh = _foam_header("dictionary", "blockMeshDict") + f"""scale 1;
vertices
(
    ({x0:.4f} {y0:.4f} {z0:.4f})
    ({x1:.4f} {y0:.4f} {z0:.4f})
    ({x1:.4f} {y1:.4f} {z0:.4f})
    ({x0:.4f} {y1:.4f} {z0:.4f})
    ({x0:.4f} {y0:.4f} {z1:.4f})
    ({x1:.4f} {y0:.4f} {z1:.4f})
    ({x1:.4f} {y1:.4f} {z1:.4f})
    ({x0:.4f} {y1:.4f} {z1:.4f})
);
blocks
(
    hex (0 1 2 3 4 5 6 7) ({base_cells[0]} {base_cells[1]} {base_cells[2]}) simpleGrading (1 1 1)
);
boundary
(
    inlet
    {{
        type patch;
        faces ( {"(0 3 2 1)" if flow_axis == "+z" else "(4 5 6 7)"} );
    }}
    outlet
    {{
        type patch;
        faces ( {"(4 5 6 7)" if flow_axis == "+z" else "(0 3 2 1)"} );
    }}
    sides
    {{
        type patch;
        faces
        (
            (0 4 7 3)
            (1 2 6 5)
        );
    }}
    ground
    {{
        type wall;
        faces ( (0 1 5 4) );
    }}
    top
    {{
        type patch;
        faces ( (3 7 6 2) );
    }}
);
"""
    _write_text(case_dir / "system" / "blockMeshDict", block_mesh)

    # Pick a point strictly in free air upstream/above the model for snappyHexMesh
    loc_x = x0 + 0.12 * (x1 - x0) if flow_axis != "-x" else x1 - 0.12 * (x1 - x0)
    loc_y = y0 + 0.72 * (y1 - y0)
    # Nudge off any mesh plane: snappyHexMesh rejects a point lying exactly on a cell face
    loc_x += 0.00137 * (x1 - x0)
    loc_y += 0.00171 * (y1 - y0)
    loc_z = z0 + 0.50713 * (z1 - z0)

    snappy = _foam_header("dictionary", "snappyHexMeshDict") + f"""castellatedMesh true;
snap            true;
addLayers       false;
geometry
{{
    model.stl
    {{
        type triSurfaceMesh;
        name model;
    }}
}};
castellatedMeshControls
{{
    maxLocalCells 200000;
    maxGlobalCells 800000;
    minRefinementCells 0;
    maxLoadUnbalance 0.10;
    nCellsBetweenLevels 2;
    features ();
    refinementSurfaces
    {{
        model
        {{
            level (1 2);
            patchInfo {{ type wall; }}
        }}
    }}
    resolveFeatureAngle 30;
    refinementRegions {{}}
    locationInMesh ({loc_x:.4f} {loc_y:.4f} {loc_z:.4f});
    allowFreeStandingZoneFaces true;
}}
snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 30;
    nRelaxIter 5;
    nFeatureSnapIter 0;
}}
addLayersControls
{{
    relativeSizes true;
    layers {{}}
    expansionRatio 1.2;
    finalLayerThickness 0.3;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedianAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}
meshQualityControls
{{
    maxNonOrtho 70;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave 80;
    minVol 1e-13;
    minTetQuality -1e30;
    minArea -1;
    minTwist 0.01;
    minDeterminant 0.001;
    minFaceWeight 0.02;
    minVolRatio 0.01;
    minTriangleTwist -1;
    nSmoothScale 4;
    errorReduction 0.75;
}}
mergeTolerance 1e-6;
"""
    _write_text(case_dir / "system" / "snappyHexMeshDict", snappy)

    nu = float(fluid["nu"])

    control_dict = _foam_header("dictionary", "controlDict") + f"""application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {n_iters};
deltaT          1;
writeControl    timeStep;
writeInterval   {n_iters};
purgeWrite      1;
writeFormat     ascii;
writePrecision  6;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable false;
"""
    _write_text(case_dir / "system" / "controlDict", control_dict)

    fv_schemes = _foam_header("dictionary", "fvSchemes") + """ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U)      bounded Gauss upwind;
    div(phi,k)      bounded Gauss upwind;
    div(phi,omega)  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
wallDist { method meshWave; }
"""
    _write_text(case_dir / "system" / "fvSchemes", fv_schemes)

    fv_solution = _foam_header("dictionary", "fvSolution") + """solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-6;
        relTol          0.05;
    }
    "(U|k|omega)"
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-6;
        relTol          0.1;
    }
    Phi
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-6;
        relTol          0.01;
    }
}
SIMPLE
{
    nNonOrthogonalCorrectors 1;
    consistent yes;
    residualControl
    {
        p       1e-4;
        U       1e-4;
        "(k|omega)" 1e-4;
    }
}
potentialFlow
{
    nNonOrthogonalCorrectors 4;
}
relaxationFactors
{
    fields { p 0.35; }
    equations { U 0.55; k 0.5; omega 0.5; }
}
"""
    _write_text(case_dir / "system" / "fvSolution", fv_solution)

    transport = _foam_header("dictionary", "transportProperties", "constant") + f"""transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {nu:.6e};
"""
    _write_text(case_dir / "constant" / "transportProperties", transport)

    turbulence = _foam_header("dictionary", "turbulenceProperties", "constant") + """simulationType RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
"""
    _write_text(case_dir / "constant" / "turbulenceProperties", turbulence)

    # Turbulence BCs (5% intensity, mixing length ~7% of model height)
    turb_i = 0.05
    k_val = max(1e-4, 1.5 * (inlet_u * turb_i) ** 2)
    l_mix = max(0.05, 0.07 * max(proj["size_m"]))
    omega_val = max(0.1, math.sqrt(k_val) / (0.09 ** 0.25 * l_mix))

    _write_text(case_dir / "0" / "U", _foam_header("volVectorField", "U", "0") + f"""dimensions [0 1 -1 0 0 0 0];
internalField uniform ({vx:.4f} {vy:.4f} {vz:.4f});
boundaryField
{{
    inlet   {{ type fixedValue; value uniform ({vx:.4f} {vy:.4f} {vz:.4f}); }}
    outlet  {{ type inletOutlet; inletValue uniform (0 0 0); value uniform ({vx:.4f} {vy:.4f} {vz:.4f}); }}
    sides   {{ type slip; }}
    top     {{ type slip; }}
    ground  {{ type noSlip; }}
    model   {{ type noSlip; }}
}}
""")
    _write_text(case_dir / "0" / "p", _foam_header("volScalarField", "p", "0") + """dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet   { type zeroGradient; }
    outlet  { type fixedValue; value uniform 0; }
    sides   { type zeroGradient; }
    top     { type zeroGradient; }
    ground  { type zeroGradient; }
    model   { type zeroGradient; }
}
""")
    _write_text(case_dir / "0" / "k", _foam_header("volScalarField", "k", "0") + f"""dimensions [0 2 -2 0 0 0 0];
internalField uniform {k_val:.6f};
boundaryField
{{
    inlet   {{ type fixedValue; value uniform {k_val:.6f}; }}
    outlet  {{ type zeroGradient; }}
    sides   {{ type slip; }}
    top     {{ type slip; }}
    ground  {{ type kqRWallFunction; value uniform {k_val:.6f}; }}
    model   {{ type kqRWallFunction; value uniform {k_val:.6f}; }}
}}
""")
    _write_text(case_dir / "0" / "omega", _foam_header("volScalarField", "omega", "0") + f"""dimensions [0 0 -1 0 0 0 0];
internalField uniform {omega_val:.6f};
boundaryField
{{
    inlet   {{ type fixedValue; value uniform {omega_val:.6f}; }}
    outlet  {{ type zeroGradient; }}
    sides   {{ type slip; }}
    top     {{ type slip; }}
    ground  {{ type omegaWallFunction; value uniform {omega_val:.6f}; }}
    model   {{ type omegaWallFunction; value uniform {omega_val:.6f}; }}
}}
""")
    _write_text(case_dir / "0" / "nut", _foam_header("volScalarField", "nut", "0") + """dimensions [0 2 -1 0 0 0 0];
internalField uniform 0;
boundaryField
{
    inlet   { type calculated; value uniform 0; }
    outlet  { type calculated; value uniform 0; }
    sides   { type calculated; value uniform 0; }
    top     { type calculated; value uniform 0; }
    ground  { type nutkWallFunction; value uniform 0; }
    model   { type nutkWallFunction; value uniform 0; }
}
""")
    return dmin, dmax, n_iters


def _parse_foam_internal_field(path: Path, is_vector: bool) -> np.ndarray:
    """Fast parser for ASCII OpenFOAM volScalarField / volVectorField internalField."""
    txt = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"internalField\s+nonuniform\s+List<(?:vector|scalar)>\s*\n?(\d+)\s*\n?\((.*?)\)\s*;", txt, re.S)
    if m:
        body = m.group(2)
        if is_vector:
            vals = re.findall(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", body)
            return np.asarray(vals, dtype=np.float32)
        vals = re.findall(r"[-\d.eE+]+", body)
        return np.asarray(vals, dtype=np.float32)
    m_uni = re.search(r"internalField\s+uniform\s+(\([^)]+\)|[-\d.eE+]+)\s*;", txt)
    if m_uni:
        if is_vector:
            nums = [float(x) for x in re.findall(r"[-\d.eE+]+", m_uni.group(1))]
            return np.asarray([nums], dtype=np.float32)
        return np.asarray([float(m_uni.group(1))], dtype=np.float32)
    raise ValueError(f"Could not parse internalField from {path}")


def _parse_foam_list_body(path: Path) -> str:
    """Return the text strictly inside the top-level (...) list following FoamFile header."""
    txt = path.read_text(encoding="utf-8", errors="ignore")
    # Remove FoamFile { ... } header block before locating the list opening paren
    idx = txt.find("FoamFile")
    if idx != -1:
        end_hdr = txt.find("}", idx)
        if end_hdr != -1:
            txt = txt[end_hdr + 1 :]
    # Strip // comments
    txt = re.sub(r"//.*", "", txt)
    open_idx = txt.find("(")
    close_idx = txt.rfind(")")
    if open_idx == -1 or close_idx == -1 or close_idx <= open_idx:
        raise ValueError(f"Could not locate ASCII list body in {path}")
    return txt[open_idx + 1 : close_idx]


def _ints(txt: str) -> np.ndarray:
    return np.array(txt.split(), dtype=np.int64)


def _parse_patch_fluxes(path: Path, patches: Dict[str, int]) -> Optional[Dict[str, float]]:
    """Total volume flux (m3/s, outward positive) through each named boundary patch."""
    if not path.exists():
        return None
    txt = path.read_text(encoding="utf-8", errors="ignore")
    txt = txt[txt.find("boundaryField"):]
    out: Dict[str, float] = {}
    for name, n_faces in patches.items():
        m = re.search(rf"\b{re.escape(name)}\s*\{{(.*?)\}}", txt, re.S)
        if not m:
            return None
        lst = re.search(r"value\s+nonuniform\s+List<scalar>\s*\d*\s*\((.*?)\)", m.group(1), re.S)
        uni = re.search(r"value\s+uniform\s+([-\d.eE+]+)", m.group(1))
        if lst:
            out[name] = float(sum(float(x) for x in lst.group(1).split()))
        elif uni:
            out[name] = float(uni.group(1)) * n_faces
        else:
            return None
    return out


def _patch_sizes(case_dir: Path) -> Dict[str, int]:
    txt = (case_dir / "constant" / "polyMesh" / "boundary").read_text(encoding="utf-8", errors="ignore")
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"(\w+)\s*\{[^}]*?nFaces\s+(\d+)", txt, re.S)}


def _parse_polymesh_centres_and_force(
    case_dir: Path,
    p_kin_cells: np.ndarray,
    rho: float,
    patch_name: str = "model",
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Compute exact FVM cell centres and pressure force on patch directly from ASCII polyMesh."""
    pm = case_dir / "constant" / "polyMesh"
    pts_body = _parse_foam_list_body(pm / "points")
    pts_matches = re.findall(r"\(\s*([-\d.eE+]+)\s+([-\d.eE+]+)\s+([-\d.eE+]+)\s*\)", pts_body)
    points = np.asarray(pts_matches, dtype=np.float64)

    owner_body = _parse_foam_list_body(pm / "owner")
    owner = _ints(owner_body)
    nb_body = _parse_foam_list_body(pm / "neighbour")
    neighbour = _ints(nb_body)

    faces_body = _parse_foam_list_body(pm / "faces")
    face_matches = re.findall(r"\d+\(([^)]+)\)", faces_body)
    n_faces = len(face_matches)
    # the last cell may own no face, so look in both lists
    n_cells = int(max(owner.max(), neighbour.max() if neighbour.size else 0)) + 1 if owner.size else 0
    if n_cells == 0 or n_faces != owner.size:
        raise ValueError(f"Inconsistent polyMesh: n_faces={n_faces}, owner={owner.size}, n_cells={n_cells}")

    n_internal = neighbour.size
    face_verts = [_ints(s) for s in face_matches]

    cell_sum = np.zeros((n_cells, 3), dtype=np.float64)
    cell_cnt = np.zeros(n_cells, dtype=np.float64)

    # Vectorize quads (vast majority of hex/snappyHexMesh faces), loop remaining polygons
    quad_idx: List[int] = []
    quad_v: List[np.ndarray] = []
    for f_idx, verts in enumerate(face_verts):
        if verts.size == 4:
            quad_idx.append(f_idx)
            quad_v.append(verts)
        else:
            fc = points[verts].mean(axis=0)
            o = owner[f_idx]
            cell_sum[o] += fc
            cell_cnt[o] += 1.0
            if f_idx < n_internal:
                nb = neighbour[f_idx]
                cell_sum[nb] += fc
                cell_cnt[nb] += 1.0

    if quad_idx:
        qi = np.asarray(quad_idx, dtype=np.int64)
        qv = np.vstack(quad_v)
        qfc = points[qv].mean(axis=1)
        qo = owner[qi]
        np.add.at(cell_sum, qo, qfc)
        np.add.at(cell_cnt, qo, 1.0)
        int_mask = qi < n_internal
        if np.any(int_mask):
            qnb = neighbour[qi[int_mask]]
            np.add.at(cell_sum, qnb, qfc[int_mask])
            np.add.at(cell_cnt, qnb, 1.0)

    centres = (cell_sum / np.maximum(cell_cnt[:, None], 1.0)).astype(np.float32)

    # Parse target patch range from constant/polyMesh/boundary
    b_txt = (pm / "boundary").read_text(encoding="utf-8", errors="ignore")
    m_patch = re.search(rf"\b{re.escape(patch_name)}\s*\{{([^}}]*)\}}", b_txt, re.S)
    force = np.zeros(3, dtype=np.float64)
    if m_patch:
        pblock = m_patch.group(1)
        m_nf = re.search(r"nFaces\s+(\d+)\s*;", pblock)
        m_sf = re.search(r"startFace\s+(\d+)\s*;", pblock)
        if m_nf and m_sf:
            p_n = int(m_nf.group(1))
            p_s = int(m_sf.group(1))
            is_uniform_p = p_kin_cells.size == 1
            for f_idx in range(p_s, min(p_s + p_n, n_faces)):
                verts = face_verts[f_idx]
                if verts.size < 3:
                    continue
                p0 = points[verts[0]]
                sf = np.zeros(3, dtype=np.float64)
                for k in range(1, verts.size - 1):
                    sf += 0.5 * np.cross(points[verts[k]] - p0, points[verts[k + 1]] - p0)
                pk = float(p_kin_cells[0]) if is_uniform_p else float(p_kin_cells[owner[f_idx]])
                # OpenFOAM boundary face normal points outward from fluid owner into the wall
                force += (pk * rho) * sf

    return centres, (float(force[0]), float(force[1]), float(force[2]))


def _run_step(
    cmd: List[str],
    cwd: Path,
    foam_env: Dict[str, str],
    logs: List[str],
    progress_cb: Optional[Callable[[float, int, Dict[str, float], str], None]],
    base_pct: float,
    end_pct: float,
    total_iters: int = 120,
    parse_residuals: bool = False,
    residuals_out: Optional[List[Dict[str, float]]] = None,
) -> None:
    proc = subprocess.Popen(
        cmd, cwd=str(cwd), env=foam_env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    cur_iter = 0
    cur_res: Dict[str, float] = {}
    assert proc.stdout is not None
    for line in proc.stdout:
        ln = line.rstrip()
        if ln:
            logs.append(ln)
            if len(logs) > 400:
                del logs[:100]
        if parse_residuals:
            mt = re.match(r"^Time\s*=\s*(\d+)", ln)
            if mt:
                if cur_iter > 0 and residuals_out is not None and cur_res:
                    residuals_out.append({"iter": float(cur_iter), **cur_res})
                cur_iter = int(mt.group(1))
                cur_res = {}
                if progress_cb:
                    pct = base_pct + (end_pct - base_pct) * min(1.0, cur_iter / max(1, total_iters))
                    progress_cb(pct, cur_iter, residuals_out[-1] if residuals_out else {}, f"simpleFoam iter {cur_iter}/{total_iters}")
            mr = re.search(r"Solving for (Ux|Uy|Uz|p|k|omega),\s*Initial residual\s*=\s*([-\d.eE+]+)", ln)
            if mr:
                cur_res[mr.group(1)] = round(float(mr.group(2)), 6)
    if parse_residuals and cur_iter > 0 and residuals_out is not None and cur_res:
        residuals_out.append({"iter": float(cur_iter), **cur_res})
    rc = proc.wait()
    if rc != 0:
        tail = "\n".join(logs[-18:])
        raise RuntimeError(f"OpenFOAM command {' '.join(cmd)} failed (exit {rc}):\n{tail}")


def run_openfoam(
    proj: Dict[str, Any],
    case_dir: Path,
    registry: MaterialRegistry,
    fluid: Dict[str, Any],
    env: Dict[str, Any],
    flow_mode: str = "external",
    resolution: str = "draft",
    flow_axis: str = "+x",
    progress_cb: Optional[Callable[[float, int, Dict[str, float], str], None]] = None,
) -> Dict[str, Any]:
    """Execute full OpenFOAM 1912 pipeline and interpolate results onto 3D slice grid."""
    info = check_openfoam_available()
    if not info["available"]:
        raise RuntimeError("OpenFOAM 1912 binaries are not available on this host.")
    if flow_mode != "external":
        raise RuntimeError("OpenFOAM automated snappyHexMesh pipeline currently targets External flow mode. Switch Flow Mode to External or use the Built-in 3D CHT Solver for Internal pipes.")

    foam_env = get_foam_env()
    logs: List[str] = []
    residuals: List[Dict[str, float]] = []

    if progress_cb:
        progress_cb(4.0, 0, {}, "Generating OpenFOAM 1912 case & exporting STL...")
    dmin, dmax, n_iters = _generate_openfoam_case(case_dir, proj, fluid, env, resolution=resolution, flow_axis=flow_axis)

    if progress_cb:
        progress_cb(10.0, 0, {}, "Running blockMesh...")
    _run_step(["blockMesh"], case_dir, foam_env, logs, progress_cb, 10.0, 16.0)

    if progress_cb:
        progress_cb(18.0, 0, {}, "Running snappyHexMesh (3D hex-dominant meshing)...")
    _run_step(["snappyHexMesh", "-overwrite"], case_dir, foam_env, logs, progress_cb, 18.0, 38.0)

    if progress_cb:
        progress_cb(40.0, 0, {}, "Initializing flow with potentialFoam...")
    _run_step(["potentialFoam"], case_dir, foam_env, logs, progress_cb, 40.0, 48.0)

    if progress_cb:
        progress_cb(50.0, 0, {}, "Solving steady RANS k-ω SST with simpleFoam...")
    _run_step(["simpleFoam"], case_dir, foam_env, logs, progress_cb, 50.0, 86.0, total_iters=n_iters, parse_residuals=True, residuals_out=residuals)

    if progress_cb:
        progress_cb(88.0, n_iters, residuals[-1] if residuals else {}, "Parsing polyMesh cell centers & forces...")

    # Find latest numeric time directory
    time_dirs = []
    for d in case_dir.iterdir():
        if d.is_dir():
            try:
                tval = float(d.name)
                if tval > 0 and (d / "U").exists() and (d / "p").exists():
                    time_dirs.append((tval, d))
            except ValueError:
                pass
    if not time_dirs:
        raise RuntimeError("OpenFOAM finished without writing a readable time directory containing U and p.")
    time_dirs.sort(key=lambda x: x[0])
    latest_dir = time_dirs[-1][1]

    u_raw = _parse_foam_internal_field(latest_dir / "U", is_vector=True)
    p_kin = _parse_foam_internal_field(latest_dir / "p", is_vector=False)
    rho = float(fluid["rho"])
    centres, (fx, fy, fz) = _parse_polymesh_centres_and_force(case_dir, p_kin, rho, patch_name="model")
    p_pa_cells = p_kin * rho

    if u_raw.shape[0] == 1 and centres.shape[0] > 1:
        u_raw = np.repeat(u_raw, centres.shape[0], axis=0)
    if p_pa_cells.shape[0] == 1 and centres.shape[0] > 1:
        p_pa_cells = np.repeat(p_pa_cells, centres.shape[0], axis=0)

    # Package case directory as zip archive for download
    zip_path = case_dir.parent / "openfoam_case.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in case_dir.rglob("*"):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(case_dir)))

    # Interpolate onto uniform 3D slice grid using cKDTree
    if progress_cb:
        progress_cb(93.0, n_iters, residuals[-1] if residuals else {}, "Interpolating FVM mesh to 3D slice grid...")
    nx, ny, nz = grid_shape(dmin, dmax, resolution)
    vox = voxelize_project(proj, nx, ny, nz, dmin, dmax, registry, flow_mode="external")
    dx = float(vox["dx"]); dy = float(vox["dy"]); dz = float(vox["dz"])
    xs = dmin[0] + (np.arange(nx) + 0.5) * dx
    ys = dmin[1] + (np.arange(ny) + 0.5) * dy
    zs = dmin[2] + (np.arange(nz) + 0.5) * dz
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    tree = cKDTree(centres)
    _, nn_idx = tree.query(pts, workers=-1)
    u = u_raw[nn_idx, 0].reshape((nx, ny, nz)).astype(np.float32)
    v = u_raw[nn_idx, 1].reshape((nx, ny, nz)).astype(np.float32)
    w = u_raw[nn_idx, 2].reshape((nx, ny, nz)).astype(np.float32)
    p = p_pa_cells[nn_idx].reshape((nx, ny, nz)).astype(np.float32)
    p_surface = p.copy()
    t_amb = float(env.get("temp_c", 27.0))
    T = np.full((nx, ny, nz), t_amb, dtype=np.float32)

    active = vox["active"]
    solid_mask = vox["solid_mask"]
    part_grid = vox["part_grid"]
    blocked = active != 1
    u[blocked] = 0.0; v[blocked] = 0.0; w[blocked] = 0.0; p[blocked] = 0.0

    speed = np.sqrt(u * u + v * v + w * w)
    act_f = active == 1
    v_max = float(np.max(speed[act_f])) if np.any(act_f) else 0.0
    v_mean = float(np.mean(speed[act_f])) if np.any(act_f) else 0.0
    p_min = float(np.min(p[act_f])) if np.any(act_f) else 0.0
    p_max = float(np.max(p[act_f])) if np.any(act_f) else 0.0

    flow_speed = max(0.1, float(env.get("flow_speed_ms", 5.0)))
    sizes = _patch_sizes(case_dir)
    fluxes = _parse_patch_fluxes(latest_dir / "phi", {k: sizes[k] for k in ("inlet", "outlet") if k in sizes})
    q_in = abs(fluxes["inlet"]) if fluxes else 0.0
    q_out = abs(fluxes["outlet"]) if fluxes else 0.0
    streamlines = trace_3d_streamlines(u, v, w, T, active, vox["bc_mask"], dmin, dx, dy, dz, "external", flow_axis, n_lines=80, max_steps=95)

    all_mats = registry.get_by_id_map()
    part_results = []
    for idx, part in enumerate(proj["parts"]):
        mat = all_mats.get(part["material_key"]) or registry.get("concrete")
        m_sel = part_grid == idx
        p_avg = float(np.mean(p_surface[m_sel])) if np.any(m_sel) else 0.0
        part_results.append({
            "part_id": part["part_id"], "name": part["name"], "role": part["role"],
            "material_key": mat["key"], "material_name": mat["name"], "category": mat["category"],
            "k": mat["k"], "absorb": mat["absorb"], "u_val": mat["u_val"], "rho": mat["rho"],
            "volume_m3": part["volume_m3"], "t_avg_c": round(t_amb, 2), "t_peak_c": round(t_amb, 2),
            "p_avg_pa": round(p_avg, 2), "solar_w": 0.0, "solar_flux_wm2": 0.0,
        })

    field_stats = {
        "solar_irradiance_wm2": 0.0,
        "char_length_m": max(proj["size_m"]),
        "v_max": v_max, "v_mean": v_mean,
        "p_min": p_min, "p_max": p_max, "delta_p_pa": max(0.0, p_max - p_min),
        "q_in_m3s": q_in, "q_out_m3s": q_out,
        "mass_err_pct": 100.0 * abs(q_in - q_out) / q_in if q_in > 0 else None,
        "force_x_n": fx, "force_y_n": fy, "force_z_n": fz,
        "frontal_area_m2": frontal_area(solid_mask > 0, (dx, dy, dz), flow_axis),
        "t_fluid_avg": t_amb, "t_solid_avg": t_amb, "t_solid_peak": t_amb,
        "solar_absorbed_w": 0.0,
    }
    checks = check_flow(field_stats, rho, flow_speed)
    drag = max(abs(fx), abs(fy), abs(fz))
    along = (fx if flow_axis.endswith("x") else fz) * (1.0 if flow_axis.startswith("+") else -1.0)
    if along < 0:
        checks.append({"level": "error", "message": "The drag force points against the wind, which is not physical here. Check that the model is closed and not too thin for this mesh."})
    if drag > 10.0 * 0.5 * rho * flow_speed**2 * max(field_stats["frontal_area_m2"], 1e-6):
        checks.append({"level": "error", "message": f"A force of {drag:.3g} N is implausible for this size and speed. The run diverged."})
    worst = max([v for k, v in residuals[-1].items() if k in ("Ux", "Uy", "Uz", "p")] or [0.0]) if residuals else 0.0
    if worst > 0.01:
        checks.append({"level": "warning", "message": f"Residuals are still high ({worst:.3g}). The solution has not settled."})
    comps = build_engineering_computations(
        proj, engine="openfoam", flow_mode="external", fluid=fluid, env=env,
        grid_shape=(nx, ny, nz), field_stats=field_stats, part_results=part_results, checks=checks, flow_axis=flow_axis,
    )
    comps["cards"]["fvm_cells"] = int(centres.shape[0])

    return {
        "fields": {
            "u": u, "v": v, "w": w, "p": p, "T": T, "speed": speed,
            "active": active, "solid_mask": solid_mask, "part_grid": part_grid,
            "dmin": dmin, "dmax": dmax, "dx": dx, "dy": dy, "dz": dz,
        },
        "ranges": {
            "speed": [0.0, round(max(0.1, v_max), 3)],
            "pressure": [round(p_min, 2), round(max(p_min + 0.1, p_max), 2)],
            "temperature": [round(t_amb - 1.0, 2), round(t_amb + 1.0, 2)],
        },
        "streamlines": streamlines,
        "residuals": residuals,
        "computations": comps,
        "checks": checks,
        "openfoam_zip": str(zip_path),
        "logs": logs[-60:],
    }
