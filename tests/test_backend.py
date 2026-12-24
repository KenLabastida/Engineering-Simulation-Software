"""Comprehensive backend verification tests for AeroHydro 3D Engineering Studio (Option B)."""

from __future__ import annotations

import io
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from backend.main import app
from backend.solver_openfoam import check_openfoam_available

client = TestClient(app)
HAS_OPENFOAM = check_openfoam_available()["available"]


def _wait_job(job_id: str, timeout_s: float = 180.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        r = client.get(f"/api/jobs/{job_id}")
        assert r.status_code == 200
        j = r.json()
        if j["status"] in ("completed", "failed"):
            return j
        time.sleep(0.5)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


def test_1_health_and_samples_auto_classification():
    h = client.get("/api/health").json()
    assert h["status"] == "ok"

    # Tropical house materials
    r = client.post("/api/projects/from-sample/tropical_house")
    assert r.status_code == 200
    house = r.json()["project"]
    mats = {p["material_key"] for p in house["parts"]}
    assert "concrete" in mats
    assert "brick" in mats
    assert "gi_sheet" in mats
    assert "wood" in mats
    assert "glass" in mats

    # Ram pump 3D materials
    r2 = client.post("/api/projects/from-sample/ram_pump_3d")
    assert r2.status_code == 200
    ram = r2.json()["project"]
    rmats = {p["material_key"] for p in ram["parts"]}
    assert "steel_pipe" in rmats
    assert "brass" in rmats
    assert "copper" in rmats
    roles = {p["role"] for p in ram["parts"]}
    assert "inlet" in roles and "outlet" in roles

    # Remaining samples load cleanly
    for sid in ("venturi_pipe", "finned_heatsink", "aero_vehicle"):
        rs = client.post(f"/api/projects/from-sample/{sid}")
        assert rs.status_code == 200
        assert len(rs.json()["project"]["parts"]) >= 3


def test_2_obj_and_stl_upload_unit_scaling():
    # Create a 2000mm x 1000mm x 500mm box in OBJ format
    obj_text = """
o Wall_Brick_Sample
v 0 0 0
v 2000 0 0
v 2000 1000 0
v 0 1000 0
v 0 0 500
v 2000 0 500
v 2000 1000 500
v 0 1000 500
f 1 2 3 4
f 5 8 7 6
f 1 5 6 2
f 4 3 7 8
f 1 4 8 5
f 2 6 7 3
"""
    r = client.post(
        "/api/projects/upload",
        files={"file": ("wall_brick_test.obj", obj_text.encode("utf-8"), "text/plain")},
        data={"unit": "mm", "up_axis": "y"},
    )
    assert r.status_code == 200, r.text
    proj = r.json()["project"]
    assert math.isclose(proj["size_m"][0], 2.0, abs_tol=0.05)
    assert math.isclose(proj["size_m"][1], 1.0, abs_tol=0.05)
    assert math.isclose(proj["size_m"][2], 0.5, abs_tol=0.05)
    assert proj["parts"][0]["material_key"] == "brick"

    # Also test STL binary upload with mm scaling
    box = trimesh.creation.box(extents=[1000.0, 2000.0, 3000.0])
    buf = io.BytesIO()
    box.export(buf, file_type="stl")
    r_stl = client.post(
        "/api/projects/upload",
        files={"file": ("steel_block.stl", buf.getvalue(), "application/octet-stream")},
        data={"unit": "mm", "up_axis": "y"},
    )
    assert r_stl.status_code == 200, r_stl.text
    ps = r_stl.json()["project"]
    assert math.isclose(ps["size_m"][0], 1.0, abs_tol=0.05)
    assert math.isclose(ps["size_m"][1], 2.0, abs_tol=0.05)
    assert math.isclose(ps["size_m"][2], 3.0, abs_tol=0.05)
    assert ps["parts"][0]["material_key"] == "steel_pipe"


def test_3_custom_material_persistence():
    payload = {
        "name": "Pytest Nipa Thatch",
        "category": "Bio-Based",
        "behavior": "roof",
        "k": 0.14,
        "u_val": 0.85,
        "absorb": 0.42,
        "rho": 320,
        "cp": 1350,
        "hex": "#a88b4c",
    }
    r = client.post("/api/materials", json=payload)
    assert r.status_code == 200
    saved = r.json()["material"]
    key = saved["key"]
    assert any(m["key"] == key for m in client.get("/api/materials").json()["materials"])
    # Clean up test custom material
    rd = client.delete(f"/api/materials/{key}")
    assert rd.status_code == 200


def test_4_cfd3d_tropical_house_solar_material_effect():
    # GI metal roof baseline
    r = client.post("/api/projects/from-sample/tropical_house")
    proj = r.json()["project"]
    pid = proj["project_id"]

    req = {
        "engine": "cfd3d",
        "flow_mode": "external",
        "resolution": "draft",
        "flow_axis": "+x",
        "fluid_key": "air",
        "flow_speed_ms": 2.0,
        "temp_c": 28.0,
        "thermal_enabled": True,
        "solar_enabled": True,
        "time_of_day": 12.0,
        "peak_irradiance_wm2": 1000.0,
    }
    j1_id = client.post(f"/api/projects/{pid}/simulate", json=req).json()["job_id"]
    j1 = _wait_job(j1_id)
    assert j1["status"] == "completed", j1.get("error")
    roof_ids = {p["part_id"] for p in proj["parts"] if p["material_key"] == "gi_sheet"}
    r1_roofs = [pr for pr in j1["computations"]["part_results"] if pr["part_id"] in roof_ids]
    t_gi = max(pr["t_peak_c"] for pr in r1_roofs)
    w_gi = sum(pr["solar_w"] for pr in r1_roofs)
    assert math.isfinite(t_gi) and t_gi > 42.0, f"Expected hot GI roof >42C, got {t_gi}"

    # Verify slice and probe endpoints
    sl = client.get(f"/api/jobs/{j1_id}/slice?axis=z&index=16&field=temp")
    assert sl.status_code == 200 and len(sl.json()["values"]) == j1["grid_shape"][1]
    pr = client.get(f"/api/jobs/{j1_id}/probe?x=0&y=2.5&z=0")
    assert pr.status_code == 200 and math.isfinite(pr.json()["temp_c"])

    # Swap GI metal roofs -> cool_roof and verify drop!
    for p in proj["parts"]:
        if p["material_key"] == "gi_sheet":
            client.patch(f"/api/projects/{pid}/parts/{p['part_id']}", json={"material_key": "cool_roof"})
    j2_id = client.post(f"/api/projects/{pid}/simulate", json=req).json()["job_id"]
    j2 = _wait_job(j2_id)
    assert j2["status"] == "completed", j2.get("error")
    r2_roofs = [pr for pr in j2["computations"]["part_results"] if pr["part_id"] in roof_ids]
    t_cool = max(pr["t_peak_c"] for pr in r2_roofs)
    w_cool = sum(pr["solar_w"] for pr in r2_roofs)
    print(f"\n[House Solar Check] GI roof={t_gi:.1f}°C ({w_gi:.0f}W) -> CoolWhite roof={t_cool:.1f}°C ({w_cool:.0f}W)")
    assert t_cool < t_gi - 8.0
    assert w_cool < w_gi * 0.45


def test_5_cfd3d_venturi_internal_water_bernoulli():
    proj = client.post("/api/projects/from-sample/venturi_pipe").json()["project"]
    pid = proj["project_id"]
    req = {
        "engine": "cfd3d",
        "flow_mode": "internal",
        "resolution": "draft",
        "flow_axis": "+x",
        "fluid_key": "water",
        "flow_speed_ms": 1.0,
        "temp_c": 22.0,
        "thermal_enabled": False,
        "solar_enabled": False,
    }
    jid = client.post(f"/api/projects/{pid}/simulate", json=req).json()["job_id"]
    j = _wait_job(jid)
    assert j["status"] == "completed", j.get("error")
    # Probe upstream wide bore vs narrow throat center (x=0, y=0.72, z=0)
    p_in = client.get(f"/api/jobs/{jid}/probe?x=-1.8&y=0.72&z=0").json()
    p_throat = client.get(f"/api/jobs/{jid}/probe?x=0.0&y=0.72&z=0").json()
    print(f"\n[Venturi Water Check] Inlet v={p_in['speed_ms']:.2f} m/s P={p_in['p_pa']:.1f} Pa | Throat v={p_throat['speed_ms']:.2f} m/s P={p_throat['p_pa']:.1f} Pa")
    assert p_in["speed_ms"] == pytest.approx(1.0, rel=0.1)
    assert p_throat["speed_ms"] == pytest.approx((0.5 / 0.24) ** 2, rel=0.1)  # continuity
    ideal = 0.5 * 997.8 * ((0.5 / 0.24) ** 4 - 1.0)  # Bernoulli
    assert p_in["p_pa"] - p_throat["p_pa"] == pytest.approx(ideal, rel=0.15)
    assert j["computations"]["cards"]["pressure_forces"]["mass_err_pct"] < 0.1


@pytest.mark.skipif(not HAS_OPENFOAM, reason="OpenFOAM is optional and not installed here")
def test_6_openfoam_1912_aero_vehicle_end_to_end():
    proj = client.post("/api/projects/from-sample/aero_vehicle").json()["project"]
    pid = proj["project_id"]
    req = {
        "engine": "openfoam",
        "flow_mode": "external",
        "resolution": "draft",
        "flow_axis": "+x",
        "fluid_key": "air",
        "flow_speed_ms": 12.0,
        "temp_c": 25.0,
        "thermal_enabled": False,
        "solar_enabled": False,
    }
    jid = client.post(f"/api/projects/{pid}/simulate", json=req).json()["job_id"]
    j = _wait_job(jid, timeout_s=240.0)
    assert j["status"] == "completed", f"OpenFOAM failed: {j.get('error')}"
    pf = j["computations"]["cards"]["pressure_forces"]
    print(f"\n[OpenFOAM 1912 Check] FVM cells={j['computations']['cards'].get('fvm_cells')} | Fx={pf['fx_n']:.1f} N | Cd={pf['cd']:.3f} | v_max={j['computations']['cards']['fluid']['v_max_ms']:.2f} m/s")
    assert j["computations"]["cards"].get("fvm_cells", 0) > 1000
    assert 0.3 < pf["cd"] < 1.3
    assert pf["mass_err_pct"] < 1.0
    assert j["has_openfoam_zip"] is True
    rz = client.get(f"/api/jobs/{jid}/openfoam.zip")
    assert rz.status_code == 200
    zf = zipfile.ZipFile(io.BytesIO(rz.content))
    names = zf.namelist()
    assert any("simpleFoam" in n or "controlDict" in n for n in names)


def test_7_hydraulic_ram_pump_conservation_and_cavitation():
    r_ok = client.post("/api/rampump/simulate", json={
        "hs_m": 2.5, "hd_m": 12.0, "ld_m": 12.0, "dd_mm": 50,
        "material_key": "steel_pipe", "temp_c": 24.0, "duration_s": 10.0,
    })
    assert r_ok.status_code == 200
    s_ok = r_ok.json()["summary"]
    print(f"\n[Ram Pump Check] MassErr={s_ok['mass_error_pct']:.3f}% | Peak={s_ok['peak_pressure_kpa']:.1f} kPa | Qdel={s_ok['avg_q_del_lpm']:.1f} L/min | Eff={s_ok['eff_daubuisson_pct']:.1f}%")
    assert s_ok["mass_error_pct"] < 1.0
    assert s_ok["peak_pressure_kpa"] > s_ok["static_delivery_kpa"]

    # High temp water triggers cavitation
    r_hot = client.post("/api/rampump/simulate", json={
        "hs_m": 2.5, "hd_m": 12.0, "ld_m": 12.0, "dd_mm": 50,
        "material_key": "steel_pipe", "temp_c": 80.0, "duration_s": 6.0,
    })
    assert r_hot.status_code == 200
    assert r_hot.json()["summary"]["cavitation_detected"] is True
