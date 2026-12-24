"""Build small test models without going through the web API."""

from backend import geometry as G
from backend.fluids import get_fluid_properties
from backend.materials import MaterialRegistry
from backend.solver_cfd3d import run_cfd3d

REG = MaterialRegistry()


def project(*parts):
    pid = G.create_blank_project(REG, "test")["project_id"]
    old = [p["part_id"] for p in G.load_project(pid)["parts"]]
    for p in parts:
        G.add_primitive_part(pid, {"kind": "box", "material_key": "concrete", **p}, REG)
    for o in old:
        G.delete_part(pid, o, REG)
    return G.load_project(pid)


def box(name, w, h, d, x, y, z, role="solid", mat="concrete", **bc):
    return {"name": name, "role": role, "w": w, "h": h, "d": d, "x": x, "y": y, "z": z, "material_key": mat, "bc": bc or None}


def solve(proj, fluid="air", mode="external", res="draft", temp=27.0, **env):
    env = {"temp_c": temp, "flow_speed_ms": 0.0, "thermal_enabled": False, **env}
    out = run_cfd3d(proj, REG, get_fluid_properties(fluid, temp), env, flow_mode=mode, resolution=res)
    return out, out["computations"]["cards"]


def room(fan, size=0.8, window=1.4):
    t = 0.2
    return project(
        box("floor", 5, t, 4, 0, 0.1, 0), box("roof", 5, t, 4, 0, 2.9, 0),
        box("wall a", t, 3, 4, -2.4, 1.5, 0), box("wall b", t, 3, 4, 2.4, 1.5, 0),
        box("wall c", 5, 3, t, 0, 1.5, -1.9), box("wall d", 5, 3, t, 0, 1.5, 1.9),
        box("window", 0.8, window, window, -2.4, 1.5, 0, role="cutout"),
        box("fan", 0.3, size, size, 2.4, 1.5, 0, role="fan", direction=[1, 0, 0], component=fan))


def duct(length, inlet, *extra, side=0.4):
    """Square duct along x with 0.1 m walls; ports at both ends."""
    s, w, y = side, 0.1, 0.5
    return project(
        box("bottom", length, w, s + 2 * w, 0, y - s / 2 - w / 2, 0), box("top", length, w, s + 2 * w, 0, y + s / 2 + w / 2, 0),
        box("left", length, s, w, 0, y, -s / 2 - w / 2), box("right", length, s, w, 0, y, s / 2 + w / 2),
        box("in", 0.2, s, s, -length / 2 + 0.2, y, 0, role="inlet", direction=[1, 0, 0], driver=inlet),
        box("out", 0.2, s, s, length / 2 - 0.2, y, 0, role="outlet"), *extra)
