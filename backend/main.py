"""FastAPI backend server for AeroHydro 3D Engineering Hybrid Studio (Option B)."""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Literal, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.fluids import FLUID_CATALOG, get_fluid_properties
from backend.geometry import (
    RUNS_DIR,
    SAMPLE_METADATA,
    add_primitive_part,
    create_blank_project,
    create_project_from_sample,
    delete_part,
    generate_sample_models,
    import_cad_file,
    load_project,
    project_dir,
    update_part,
)
from backend.framework import components, drivers, solvers
from backend.framework.checks import grade
from backend.materials import MaterialRegistry
from backend.solver_cfd3d import warmup_numba_jit
from backend.solver_openfoam import check_openfoam_available
from backend.solver_rampump import simulate_ram_pump

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
REGISTRY = MaterialRegistry()
JOBS: Dict[str, Dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    generate_sample_models(force=False)
    try:
        warmup_numba_jit()
    except Exception as exc:
        print(f"[startup] Numba warmup warning: {exc}")
    yield


app = FastAPI(title="AeroHydro 3D Engineering Hybrid Studio", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8000", "http://127.0.0.1:8000"],
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# =============================================================================
# REQUEST SCHEMAS
# =============================================================================
class MaterialSpec(BaseModel):
    key: Optional[str] = None
    name: str
    category: Optional[str] = "Custom"
    behavior: Optional[str] = "solid"
    k: float = 0.5
    u_val: Optional[float] = None
    absorb: float = 0.55
    transmit: float = 0.0
    emissivity: float = 0.85
    rho: float = 1200.0
    cp: float = 900.0
    roughness_mm: float = 0.1
    youngs_gpa: float = 20.0
    hex: str = "#7a869a"
    desc: Optional[str] = None


class SimulateRequest(BaseModel):
    engine: str = "cfd3d"
    flow_mode: Literal["external", "internal"] = "external"
    resolution: Literal["draft", "standard", "fine"] = "standard"
    flow_axis: Literal["+x", "-x", "+z", "-z"] = "+x"
    fluid_key: Literal["air", "water", "oil", "steam", "custom"] = "air"
    custom_fluid: Optional[Dict[str, Any]] = None
    flow_speed_ms: float = Field(2.5, ge=0, le=100)
    temp_c: float = Field(27.0, ge=-40, le=400)
    gravity: float = Field(9.81, ge=0, le=30)
    thermal_enabled: bool = True
    solar_enabled: bool = True
    time_of_day: float = Field(12.5, ge=0, le=24)
    day_of_year: int = Field(80, ge=1, le=366)
    peak_irradiance_wm2: float = Field(950.0, ge=0, le=1400)
    latitude_deg: float = Field(14.6, ge=-89, le=89)


# =============================================================================
# FRONTEND & HEALTH
# =============================================================================
@app.get("/")
def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
def api_health():
    of_info = check_openfoam_available()
    return {
        "status": "ok",
        "openfoam": of_info,
        "numba": True,
        "materials_count": len(REGISTRY.list_all()),
        "samples_count": len(SAMPLE_METADATA),
    }


# =============================================================================
# MATERIALS & FLUIDS
# =============================================================================
@app.get("/api/materials")
def api_list_materials():
    return {"materials": REGISTRY.list_all()}


@app.post("/api/materials")
def api_upsert_material(spec: MaterialSpec):
    saved = REGISTRY.upsert(spec.model_dump(exclude_none=True))
    return {"material": saved, "materials": REGISTRY.list_all()}


@app.delete("/api/materials/{key}")
def api_delete_material(key: str):
    if not REGISTRY.delete_custom(key):
        raise HTTPException(status_code=404, detail=f"Custom material '{key}' not found")
    return {"deleted": key, "materials": REGISTRY.list_all()}


@app.get("/api/fluids")
def api_list_fluids():
    return {"fluids": FLUID_CATALOG}


@app.get("/api/fluids/props")
def api_fluid_props(key: str = "air", temp_c: float = 25.0):
    return get_fluid_properties(key, temp_c)


@app.get("/api/framework")
def api_framework():
    """Everything the UI needs to build its forms: drivers, components and solvers."""
    return {"drivers": drivers.DRIVERS, "components": components.catalog(), "solvers": solvers.catalog()}


# =============================================================================
# SAMPLES & UNIVERSAL 3D PROJECTS
# =============================================================================
@app.get("/api/samples")
def api_list_samples():
    return {"samples": SAMPLE_METADATA}


@app.post("/api/projects/from-sample/{sample_id}")
def api_project_from_sample(sample_id: str):
    try:
        proj = create_project_from_sample(sample_id, REGISTRY)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"project": proj, "model_url": f"/api/projects/{proj['project_id']}/model.glb"}


@app.post("/api/projects/blank")
def api_project_blank(name: str = "Custom 3D Model"):
    proj = create_blank_project(REGISTRY, name=name)
    return {"project": proj, "model_url": f"/api/projects/{proj['project_id']}/model.glb"}


def _safe_name(name: Optional[str], fallback: str) -> str:
    """Keep only the file name, so an upload can never write outside its own folder."""
    base = (name or "").replace("\\", "/").split("/")[-1].replace("\x00", "").strip()
    return base if base not in ("", ".", "..") else fallback


@app.post("/api/projects/upload")
async def api_project_upload(
    file: UploadFile = File(...),
    mtl_file: Optional[UploadFile] = File(None),
    unit: str = Form("m"),
    up_axis: str = Form("y"),
):
    fname = _safe_name(file.filename, "uploaded.glb")
    ext = Path(fname).suffix.lower()
    if ext not in (".glb", ".gltf", ".obj", ".stl", ".ply"):
        raise HTTPException(status_code=400, detail=f"Unsupported 3D format '{ext}'. Use .glb, .gltf, .obj, .stl, or .ply.")
    tmp_dir = RUNS_DIR / f"_tmp_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        main_path = tmp_dir / fname
        content = await file.read()
        main_path.write_bytes(content)
        if mtl_file is not None and mtl_file.filename:
            mtl_content = await mtl_file.read()
            (tmp_dir / _safe_name(mtl_file.filename, "model.mtl")).write_bytes(mtl_content)
        proj = import_cad_file(main_path, fname, unit=unit, up_axis=up_axis, registry=REGISTRY)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse 3D model: {exc}")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return {"project": proj, "model_url": f"/api/projects/{proj['project_id']}/model.glb"}


@app.get("/api/projects/{project_id}")
def api_get_project(project_id: str):
    try:
        proj = load_project(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    return {"project": proj, "model_url": f"/api/projects/{project_id}/model.glb"}


@app.get("/api/projects/{project_id}/model.glb")
def api_get_model_glb(project_id: str):
    glb = project_dir(project_id) / "model_normalized.glb"
    if not glb.exists():
        raise HTTPException(status_code=404, detail="Model GLB not found")
    return FileResponse(str(glb), media_type="model/gltf-binary")


@app.post("/api/projects/{project_id}/parts")
def api_add_part(project_id: str, spec: Dict[str, Any]):
    try:
        proj = add_primitive_part(project_id, spec, REGISTRY)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"project": proj, "model_url": f"/api/projects/{project_id}/model.glb?v={time.time_ns()}"}


@app.patch("/api/projects/{project_id}/parts/{part_id}")
def api_update_part(project_id: str, part_id: str, patch: Dict[str, Any]):
    try:
        proj = update_part(project_id, part_id, patch, REGISTRY)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"project": proj, "model_url": f"/api/projects/{project_id}/model.glb?v={time.time_ns()}"}


@app.delete("/api/projects/{project_id}/parts/{part_id}")
def api_delete_part(project_id: str, part_id: str):
    try:
        proj = delete_part(project_id, part_id, REGISTRY)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"project": proj, "model_url": f"/api/projects/{project_id}/model.glb?v={time.time_ns()}"}


# =============================================================================
# 3D MULTIPHYSICS CFD & OPENFOAM 1912 JOBS
# =============================================================================
def _execute_sim_job(job_id: str, proj: Dict[str, Any], req: SimulateRequest) -> None:
    pdir = project_dir(proj["project_id"])
    jdir = pdir / "jobs" / job_id
    jdir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    def progress_cb(pct: float, it_num: int, res_item: Dict[str, float], msg: str) -> None:
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["progress"] = round(min(99.0, pct), 1)
            job["iteration"] = it_num
            job["message"] = msg
            if res_item:
                if not job["residuals"] or job["residuals"][-1].get("iter") != res_item.get("iter"):
                    job["residuals"].append(res_item)
                    if len(job["residuals"]) > 180:
                        job["residuals"] = job["residuals"][-180:]

    try:
        fluid = get_fluid_properties(req.fluid_key, req.temp_c, custom=req.custom_fluid)
        env = {
            "flow_speed_ms": req.flow_speed_ms,
            "temp_c": req.temp_c,
            "gravity": req.gravity,
            "thermal_enabled": req.thermal_enabled,
            "solar_enabled": req.solar_enabled,
            "time_of_day": req.time_of_day,
            "peak_irradiance_wm2": req.peak_irradiance_wm2,
            "latitude_deg": req.latitude_deg,
            "day_of_year": req.day_of_year,
        }
        out = solvers.SOLVERS[req.engine].run(solvers.RunContext(
            project=proj, registry=REGISTRY, fluid=fluid, env=env, flow_mode=req.flow_mode,
            resolution=req.resolution, flow_axis=req.flow_axis, work_dir=pdir, progress_cb=progress_cb))

        fields = out["fields"]
        np.savez_compressed(
            str(jdir / "result.npz"),
            u=fields["u"], v=fields["v"], w=fields["w"],
            p=fields["p"], T=fields["T"], speed=fields["speed"],
            active=fields["active"], solid_mask=fields["solid_mask"],
            part_grid=fields["part_grid"],
            dmin=fields["dmin"], dmax=fields["dmax"],
            dx=fields["dx"], dy=fields["dy"], dz=fields["dz"],
        )
        (jdir / "report.txt").write_text(out["computations"]["report_text"], encoding="utf-8")

        elapsed = round(time.time() - t_start, 2)
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "completed"
            job["progress"] = 100.0
            job["elapsed_s"] = elapsed
            job["message"] = f"Completed in {elapsed:.1f}s"
            job["ranges"] = out["ranges"]
            job["streamlines"] = out["streamlines"]
            job["residuals"] = out["residuals"]
            job["computations"] = out["computations"]
            job["checks"] = out.get("checks", [])
            job["quality"] = grade(job["checks"])
            job["logs"] = out["logs"]
            job["grid_shape"] = list(fields["u"].shape)
            job["dmin"] = [round(float(x), 4) for x in fields["dmin"]]
            job["dmax"] = [round(float(x), 4) for x in fields["dmax"]]
            job["has_openfoam_zip"] = bool(out.get("openfoam_zip"))
            job["openfoam_zip"] = out.get("openfoam_zip")
            job["result_path"] = str(jdir / "result.npz")
            job["report_path"] = str(jdir / "report.txt")
    except Exception as exc:
        with JOBS_LOCK:
            job = JOBS[job_id]
            job["status"] = "failed"
            job["elapsed_s"] = round(time.time() - t_start, 2)
            job["quality"] = "failed"
            job["error"] = str(exc)
            job["message"] = f"Simulation failed: {str(exc)[:180]}"


@app.post("/api/projects/{project_id}/simulate")
def api_start_simulation(project_id: str, req: SimulateRequest):
    try:
        proj = load_project(project_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Project not found")
    solver = solvers.SOLVERS.get(req.engine)
    if solver is None:
        raise HTTPException(status_code=422, detail=f"Unknown solver '{req.engine}'. Available: {', '.join(solvers.SOLVERS)}.")
    problems = solver.problems(solvers.RunContext(
        project=proj, registry=REGISTRY, fluid={}, env={}, flow_mode=req.flow_mode, resolution=req.resolution,
        flow_axis=req.flow_axis, work_dir=project_dir(project_id), progress_cb=lambda *a: None))
    if problems:
        raise HTTPException(status_code=422, detail=" ".join(problems))
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "job_id": job_id,
            "project_id": project_id,
            "engine": req.engine,
            "flow_mode": req.flow_mode,
            "resolution": req.resolution,
            "status": "running",
            "progress": 2.0,
            "iteration": 0,
            "message": "Starting solver...",
            "residuals": [],
            "logs": [],
            "error": None,
            "has_openfoam_zip": False,
        }
    t = threading.Thread(target=_execute_sim_job, args=(job_id, proj, req), daemon=True)
    t.start()
    return {"job_id": job_id, "status": "running"}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        # Return public view without internal filesystem paths
        return {k: v for k, v in job.items() if k not in ("result_path", "report_path", "openfoam_zip")}


@app.get("/api/jobs/{job_id}/slice")
def api_get_slice(job_id: str, axis: str = "z", index: int = 16, field: str = "speed"):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job.get("status") != "completed":
            raise HTTPException(status_code=404, detail="Completed job not found")
        res_path = job["result_path"]

    data = np.load(res_path)
    field_key = "T" if field.lower() in ("temp", "temperature", "t") else ("p" if field.lower() in ("p", "pressure") else "speed")
    arr = data[field_key]
    active = data["active"]
    solid_mask = data["solid_mask"]
    nx, ny, nz = arr.shape
    ax = axis.lower()

    if ax == "x":
        idx = max(0, min(nx - 1, index))
        sl = arr[idx, :, :].T        # shape (nz, ny) -> flip for image mapping
        act = active[idx, :, :].T
        sol = solid_mask[idx, :, :].T
    elif ax == "y":
        idx = max(0, min(ny - 1, index))
        sl = arr[:, idx, :].T        # shape (nz, nx)
        act = active[:, idx, :].T
        sol = solid_mask[:, idx, :].T
    else:
        idx = max(0, min(nz - 1, index))
        sl = arr[:, :, idx].T        # shape (ny, nx)
        act = active[:, :, idx].T
        sol = solid_mask[:, :, idx].T

    valid = (act == 1) | ((field_key == "T") & (sol > 0))
    vals = sl[valid]
    vmin = float(np.min(vals)) if vals.size > 0 else 0.0
    vmax = float(np.max(vals)) if vals.size > 0 else 1.0
    return {
        "axis": ax,
        "index": idx,
        "field": field,
        "shape": [int(sl.shape[0]), int(sl.shape[1])],
        "vmin": round(vmin, 3),
        "vmax": round(max(vmin + 1e-4, vmax), 3),
        "values": np.round(sl, 3).tolist(),
        "mask": act.astype(int).tolist(),
        "solid": sol.astype(int).tolist(),
    }


@app.get("/api/jobs/{job_id}/probe")
def api_probe_point(job_id: str, x: float, y: float, z: float):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job.get("status") != "completed":
            raise HTTPException(status_code=404, detail="Completed job not found")
        res_path = job["result_path"]
        pid = job["project_id"]

    data = np.load(res_path)
    proj = load_project(pid)
    dmin = data["dmin"]; dx = float(data["dx"]); dy = float(data["dy"]); dz = float(data["dz"])
    nx, ny, nz = data["u"].shape
    ix = max(0, min(nx - 1, int((x - dmin[0]) / dx)))
    iy = max(0, min(ny - 1, int((y - dmin[1]) / dy)))
    iz = max(0, min(nz - 1, int((z - dmin[2]) / dz)))
    pidx = int(data["part_grid"][ix, iy, iz])
    part_name = "Fluid Domain"
    mat_name = "Open Fluid"
    if 0 <= pidx < len(proj["parts"]):
        p_meta = proj["parts"][pidx]
        part_name = p_meta["name"]
        mat_name = REGISTRY.get(p_meta["material_key"])["name"]
    return {
        "x": round(x, 3), "y": round(y, 3), "z": round(z, 3),
        "u": round(float(data["u"][ix, iy, iz]), 3),
        "v": round(float(data["v"][ix, iy, iz]), 3),
        "w": round(float(data["w"][ix, iy, iz]), 3),
        "speed_ms": round(float(data["speed"][ix, iy, iz]), 3),
        "p_pa": round(float(data["p"][ix, iy, iz]), 2),
        "temp_c": round(float(data["T"][ix, iy, iz]), 2),
        "is_solid": bool(data["solid_mask"][ix, iy, iz] > 0),
        "part_name": part_name,
        "material_name": mat_name,
    }


@app.get("/api/jobs/{job_id}/report")
def api_job_report(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or job.get("status") != "completed":
            raise HTTPException(status_code=404, detail="Completed job not found")
        rpath = Path(job["report_path"])
    return FileResponse(str(rpath), media_type="text/plain", filename=f"aerohydro_report_{job_id}.txt")


@app.get("/api/jobs/{job_id}/openfoam.zip")
def api_job_openfoam_zip(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job or not job.get("openfoam_zip"):
            raise HTTPException(status_code=404, detail="OpenFOAM archive not available for this job")
        zpath = Path(job["openfoam_zip"])
    if not zpath.exists():
        raise HTTPException(status_code=404, detail="Archive file missing")
    return FileResponse(str(zpath), media_type="application/zip", filename=f"openfoam_case_{job_id}.zip")


# =============================================================================
# HYDRAULIC RAM PUMP 1D MOC TRANSIENT ENDPOINT
# =============================================================================
@app.post("/api/rampump/simulate")
def api_rampump_simulate(params: Dict[str, Any]):
    try:
        return simulate_ram_pump(params, REGISTRY)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
