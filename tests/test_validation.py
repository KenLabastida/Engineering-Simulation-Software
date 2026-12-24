"""Compare solver results with hand calculations and published values.

A failure here means the physics changed, not just the code. Do not widen a tolerance to make a
test pass; find out why the answer moved.
"""

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from helpers import REG, box, duct, project, room, solve

from backend import geometry as G
from backend.fluids import get_fluid_properties
from backend.framework.components import free_air_flow
from backend.framework.curves import eval_curve, parse_curve
from backend.main import app
from backend.solver_cfd3d import compute_sun_vector
from backend.solver_rampump import simulate_ram_pump

client = TestClient(app)


def port(cards, name):
    return next(p for p in cards["ports"] if p["name"] == name)


# ------------------------------------------------------------------ fans
def test_fixed_speed_fan_moves_speed_times_area_and_window_replaces_it():
    out, c = solve(room({"type": "fan_speed", "speed_ms": 3.0}))
    f = out["fields"]
    assert port(c, "fan")["q_m3s"] == pytest.approx(3.0 * 0.8**2, rel=0.01)
    i = int((-2.4 - f["dmin"][0]) / f["dx"])
    y, z = (int((v - f["dmin"][k]) / f["d" + "xyz"[k]]) for k, v in ((1, 0.4), (2, -1.6)))
    y2, z2 = (int((v - f["dmin"][k]) / f["d" + "xyz"[k]]) for k, v in ((1, 2.6), (2, 1.6)))
    window = f["u"][i, y:y2, z:z2].sum() * f["dy"] * f["dz"]
    assert window == pytest.approx(3.0 * 0.8**2, rel=0.02)


def test_fan_power_size_and_window_all_change_the_airflow():
    fan = {"type": "fan_power", "watts": 60, "efficiency_pct": 40}
    base = port(solve(room(fan))[1], "fan")["q_m3s"]
    ideal = free_air_flow(60, 0.4, 0.64, get_fluid_properties("air", 27)["rho"])
    assert 0.75 * ideal < base <= 1.05 * ideal
    assert port(solve(room({**fan, "watts": 120}))[1], "fan")["q_m3s"] > 1.12 * base
    assert port(solve(room(fan, size=0.5))[1], "fan")["q_m3s"] < 0.85 * base
    assert port(solve(room(fan, window=0.6))[1], "fan")["q_m3s"] < 0.8 * base


def test_fan_curve_operating_point():
    curve = "0:40, 1:20, 2:0"
    q = port(solve(room({"type": "fan_curve", "curve": curve}))[1], "fan")["q_m3s"]
    rho = get_fluid_properties("air", 27)["rho"]
    # hand balance: fan pressure = leaving velocity pressure + window loss (K = 1.5)
    lo, hi = 0.0, 2.0
    for _ in range(50):
        m = (lo + hi) / 2
        need = 0.5 * rho * m * m * (1 / 0.64**2 + 1.5 / 1.96**2)
        lo, hi = (m, hi) if eval_curve(parse_curve(curve), m) > need else (lo, m)
    assert q == pytest.approx(lo, rel=0.12)


# ------------------------------------------------------------------ pipes
@pytest.mark.parametrize("head", [0.5, 2.0])
def test_tank_height_drives_pipe_flow(head):
    _, c = solve(duct(4, {"type": "head", "value": head}), "water", "internal", "standard")
    v = port(c, "in")["q_m3s"] / 0.16
    assert v == pytest.approx(math.sqrt(2 * 9.81 * head / (1 + 0.02 * 3.4 / 0.4)), rel=0.12)


def test_flow_rate_and_filter_loss():
    filt = box("filter", 0.2, 0.4, 0.4, 0, 0.5, 0, role="resistance", direction=[1, 0, 0], component={"type": "loss", "k": 20})
    _, c = solve(duct(4, {"type": "flow_rate", "value": 9600}, filt), "water", "internal")
    assert port(c, "out")["q_m3s"] == pytest.approx(0.16, rel=0.001)
    assert port(c, "in")["p_pa"] == pytest.approx(20 * 0.5 * 996.5 * 1.0**2, rel=0.05)
    assert c["pressure_forces"]["mass_err_pct"] < 0.1


def test_pump_curve_operating_point():
    filt = box("filter", 0.2, 0.4, 0.4, 0, 0.5, 0, role="resistance", direction=[1, 0, 0], component={"type": "loss", "k": 20})
    _, c = solve(duct(4, {"type": "pump_curve", "curve": "0:20000, 19200:0"}, filt), "water", "internal")
    q = port(c, "in")["q_lpm"]
    pump = 20000 * (1 - q / 19200)
    system = 21 * 0.5 * 996.5 * (q / 60000 / 0.16) ** 2
    assert pump == pytest.approx(system, rel=0.06)


def test_port_speed_defaults_to_the_general_flow_speed():
    p = duct(3, {"type": "global_speed"})
    slow = port(solve(p, "water", "internal", flow_speed_ms=1.0)[1], "in")["q_m3s"]
    fast = port(solve(p, "water", "internal", flow_speed_ms=2.0)[1], "in")["q_m3s"]
    assert slow == pytest.approx(0.16, rel=0.05)
    assert fast == pytest.approx(2 * slow, rel=0.01)


# ------------------------------------------------------------------ drag
def test_cube_drag_in_every_direction():
    p = project(box("cube", 1, 1, 1, 0, 0.5, 0))
    from backend.solver_cfd3d import run_cfd3d
    for axis in ("+x", "-x", "+z", "-z"):
        c = run_cfd3d(p, REG, get_fluid_properties("air", 25), {"flow_speed_ms": 10, "temp_c": 25, "thermal_enabled": False},
                      resolution="draft", flow_axis=axis)["computations"]["cards"]["pressure_forces"]
        assert 0.95 < c["cd"] < 1.4, (axis, c["cd"])  # published: about 1.05 (free) to 1.3 (on ground)


# ------------------------------------------------------------------ heat and sun
def test_flat_roof_absorbs_the_right_sunlight_and_heat_balances():
    p = project(box("plate", 4, 0.1, 4, 0, 2, 0, mat="gi_sheet"))
    out, c = solve(p, temp=28, flow_speed_ms=2.0, thermal_enabled=True, solar_enabled=True, time_of_day=12,
                   peak_irradiance_wm2=1000, latitude_deg=0, day_of_year=81)
    t = c["thermal"]
    assert t["solar_absorbed_w"] == pytest.approx(0.78 * 1000 * 16, rel=0.05)
    assert t["heat_err_pct"] < 2.0
    # sol-air estimate with both faces losing 6 to 14 W/m2K (convection plus radiation)
    assert 28 + 780 / 28 < out["computations"]["part_results"][0]["t_avg_c"] < 28 + 780 / 12


def test_heater_power_leaves_as_heat():
    p = project(box("block", 1, 1, 1, 0, 0.5, 0, role="heater", mat="aluminum", driver={"type": "heat", "value": 1000}))
    t = solve(p, temp=28, flow_speed_ms=2.0, thermal_enabled=True)[1]["thermal"]
    assert t["heat_to_fluid_w"] + t["heat_radiated_w"] == pytest.approx(1000, rel=0.03)


def test_sun_position():
    east, up, south, _ = compute_sun_vector(12, 14.6, 81)  # equinox noon: elevation = 90 - latitude
    assert math.degrees(math.asin(up)) == pytest.approx(75.4, abs=0.6)
    assert south > 0 and abs(east) < 1e-6
    assert compute_sun_vector(8, 14.6, 81)[0] > 0.7  # morning sun is in the east (+x)
    assert compute_sun_vector(12, 14.6, 172)[2] < 0  # June: north of overhead in the Philippines
    assert compute_sun_vector(22, 14.6, 81)[3] == 0


# ------------------------------------------------------------------ ram pump
RAM = {"hs_m": 2.5, "hd_m": 12, "ld_m": 12, "dd_mm": 50, "material_key": "steel_pipe", "temp_c": 24}


@pytest.mark.parametrize("length", [4, 12])
def test_ram_pump_average_does_not_depend_on_run_time(length):
    q = [simulate_ram_pump({**RAM, "ld_m": length, "duration_s": d}, REG)["summary"]["avg_q_del_lpm"] for d in (10, 20)]
    assert q[0] == pytest.approx(q[1], rel=0.05)


@pytest.mark.parametrize("hd", [12, 30, 50, 80])
def test_ram_pump_never_falls_below_vapour_pressure(hd):
    s = simulate_ram_pump({**RAM, "hd_m": hd}, REG)["summary"]
    assert s["min_pressure_kpa"] > -101.33
    assert s["mass_error_pct"] < 0.5
    assert 0 < s["eff_daubuisson_pct"] < 90


# ------------------------------------------------------------------ grid conversion
def test_thin_walls_stay_sealed_and_openings_keep_their_size():
    p = project(box("sheet", 2, 2, 0.002, 0, 1, 0))
    d = (np.array([-1.5, 0, -1.0]), np.array([1.5, 2.5, 1.0]))
    v = G.voxelize_project(p, 30, 25, 20, *d, REG)
    assert v["solid_mask"][8:22, :18].max(axis=2).all()  # no holes
    assert (v["solid_mask"] > 0).sum(axis=2).max() == 1  # one cell thick


# ------------------------------------------------------------------ server safety
def test_upload_cannot_leave_its_folder():
    target = G.RUNS_DIR / "ESCAPED.obj"
    r = client.post("/api/projects/upload", files={"file": ("../ESCAPED.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n")}, data={"unit": "m"})
    assert r.status_code == 200
    assert not target.exists()
    assert client.get("/api/projects/..%2F..").status_code == 404


def test_unsupported_requests_are_refused_in_plain_words():
    pid = client.post("/api/projects/from-sample/venturi_pipe").json()["project"]["project_id"]
    url = f"/api/projects/{pid}/simulate"
    assert client.post(url, json={"engine": "nope"}).status_code == 422
    assert client.post(url, json={"fluid_key": "mercury"}).status_code == 422
    r = client.post(url, json={"engine": "openfoam", "flow_mode": "external"})
    assert r.status_code == 422 and "inlet" in r.json()["detail"]
    part = next(p for p in client.get(f"/api/projects/{pid}").json()["project"]["parts"] if p["role"] == "inlet")
    r = client.patch(f"/api/projects/{pid}/parts/{part['part_id']}", json={"bc": {"driver": {"type": "flow_rate", "value": -5}}})
    assert r.status_code == 400 and "between" in r.json()["detail"]


def test_framework_catalogue_lists_everything_the_form_needs():
    fw = client.get("/api/framework").json()
    assert {"velocity", "flow_rate", "pressure", "head", "pump_curve"} <= {d["key"] for d in fw["drivers"]}
    assert {"fan_power", "fan_curve", "fan_speed", "loss"} <= {c["key"] for c in fw["components"]}
    assert all(s["limits"] for s in fw["solvers"])
