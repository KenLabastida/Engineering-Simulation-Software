"""Drivers: the quantities a user can set on a port or heat source.

Add a new driver by registering it here; the UI builds its form from `DRIVERS`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from backend.framework.curves import parse_curve

_F = lambda key, label, unit, default, lo=0.0, hi=1e9: {  # noqa: E731
    "key": key, "label": label, "unit": unit, "default": default, "min": lo, "max": hi}

DRIVERS: List[Dict[str, Any]] = [
    {"key": "global_speed", "name": "Use general flow speed", "roles": ["inlet"], "fields": []},
    {"key": "velocity", "name": "Speed", "roles": ["inlet"], "fields": [_F("value", "Speed", "m/s", 1.0, 0, 100)]},
    {"key": "flow_rate", "name": "Flow rate", "roles": ["inlet"], "fields": [_F("value", "Flow rate", "L/min", 100.0)]},
    {"key": "pressure", "name": "Pressure", "roles": ["inlet", "outlet"],
     "fields": [_F("value", "Gauge pressure", "Pa", 0.0, -1e5, 1e8)]},
    {"key": "head", "name": "Tank / water height", "roles": ["inlet"],
     "fields": [_F("value", "Height above outlet", "m", 2.0, 0, 5000)]},
    {"key": "pump_curve", "name": "Pump curve", "roles": ["inlet"],
     "fields": [{"key": "curve", "label": "Flow (L/min) : pressure (Pa) points", "unit": "", "default": "0:30000, 100:22000, 200:0", "type": "curve"}]},
    {"key": "temperature", "name": "Fixed temperature", "roles": ["heater"], "fields": [_F("value", "Temperature", "°C", 75.0, -50, 1500)]},
    {"key": "heat", "name": "Heat power", "roles": ["heater"], "fields": [_F("value", "Heat output", "W", 500.0)]},
]
_BY_KEY = {d["key"]: d for d in DRIVERS}
_DEFAULT = {"inlet": "global_speed", "outlet": "pressure", "heater": "temperature"}


def validate_driver(role: str, drv: Dict[str, Any]) -> Optional[str]:
    """Return a plain-language problem, or None when the driver is usable."""
    d = _BY_KEY.get(str(drv.get("type")))
    if d is None:
        return f"Unknown driver '{drv.get('type')}'."
    if role not in d["roles"]:
        return f"'{d['name']}' cannot be used on a part with the role '{role}'."
    for f in d["fields"]:
        v = drv.get(f["key"], f["default"])
        if f.get("type") == "curve":
            try:
                parse_curve(v)
            except ValueError as exc:
                return str(exc)
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            return f"{f['label']} must be a number."
        if not f["min"] <= v <= f["max"]:
            return f"{f['label']} must be between {f['min']:g} and {f['max']:g} {f['unit']}."
    return None


def resolve_driver(part: Dict[str, Any], flow_speed: float, rho: float, gravity: float) -> Dict[str, Any]:
    """Turn a part's driver into solver terms.

    Flow ports give {"kind": "flux", "velocity"| "flow"} or {"kind": "pressure", "p0", "curve"}.
    `p0` is total (stagnation) pressure in Pa, so a tank height gives rho*g*H.
    """
    role, bc = part["role"], part.get("bc", {})
    drv = bc.get("driver")
    if not drv:  # projects saved before drivers existed
        if role == "inlet" and float(bc.get("velocity_ms") or 0) > 0:
            drv = {"type": "velocity", "value": bc["velocity_ms"]}
        elif role == "heater":
            drv = {"type": "temperature", "value": bc.get("temp_c", 75.0)}
        else:
            drv = {"type": _DEFAULT[role]}
    problem = validate_driver(role, drv)
    if problem:
        raise ValueError(f"{part['name']}: {problem}")
    d = _BY_KEY[drv["type"]]
    val = float(drv.get("value", d["fields"][0]["default"])) if d["fields"] and "curve" not in d["fields"][0]["key"] else 0.0
    t = drv["type"]
    if t == "global_speed":
        return {"kind": "flux", "velocity": flow_speed}
    if t == "velocity":
        return {"kind": "flux", "velocity": val}
    if t == "flow_rate":
        return {"kind": "flux", "flow": val / 60000.0}
    if t == "pressure":
        return {"kind": "pressure", "p0": val}
    if t == "head":
        return {"kind": "pressure", "p0": rho * gravity * val}
    if t == "pump_curve":
        pts = parse_curve(drv.get("curve", d["fields"][0]["default"]))
        return {"kind": "pressure", "p0": pts[0][1], "curve": [(q / 60000.0, p) for q, p in pts]}
    if t == "heat":
        return {"kind": "heat", "watts": val}
    return {"kind": "temperature", "temp_c": val}
