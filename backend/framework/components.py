"""Components: parts that push, or resist, the fluid passing through them.

Each type maps flow to a pressure change. The 3D solver applies that change inside the part,
so the flow settles where the component meets the resistance of the building or pipework.
To add a machine, register one `ComponentType`; no solver code changes are needed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from backend.framework.curves import eval_curve, parse_curve


def _f(key, label, unit, default, lo=0.0, hi=1e9):
    return {"key": key, "label": label, "unit": unit, "default": default, "min": lo, "max": hi}


@dataclass
class ComponentType:
    key: str
    name: str
    role: str  # 'fan' pushes, 'resistance' resists
    desc: str
    fields: List[Dict[str, Any]]
    # (inputs, flow m3/s, area m2, density) -> pressure change in the flow direction, Pa
    pressure: Optional[Callable[[Dict[str, Any], float, float, float], float]] = None
    # resistance only: loss coefficient K in dp = K * rho * v^2 / 2
    loss_k: Optional[Callable[[Dict[str, Any]], float]] = None
    fixed_speed: bool = False
    shaft_power: Optional[Callable[[Dict[str, Any], float, float], float]] = field(default=None)


COMPONENTS: Dict[str, ComponentType] = {}


def register(c: ComponentType) -> ComponentType:
    COMPONENTS[c.key] = c
    return c


def free_air_flow(watts: float, eff: float, area: float, rho: float) -> float:
    """Ideal flow when all useful power goes into the leaving air: P*eff = rho*Q^3/(2*A^2)."""
    return (2.0 * watts * eff * area * area / rho) ** (1.0 / 3.0)


def _power_fan(p: Dict[str, Any], q: float, area: float, rho: float) -> float:
    useful = p["watts"] * p["efficiency_pct"] / 100.0
    if useful <= 0:
        return 0.0
    qf = free_air_flow(p["watts"], p["efficiency_pct"] / 100.0, area, rho)
    # Without a maker's curve the stall point is unknown: cap at 3x the free-air velocity pressure.
    cap = 3.0 * 0.5 * rho * (qf / area) ** 2
    return min(cap, useful / max(q, 1e-9))


register(ComponentType(
    "fan_power", "Fan by power", "fan",
    "Set watts and efficiency; the part's size and the system's resistance decide the airflow.",
    [_f("watts", "Electrical power", "W", 40.0, 0, 1e6), _f("efficiency_pct", "Overall efficiency", "%", 30.0, 1, 95)],
    pressure=_power_fan, shaft_power=lambda p, q, dp: p["watts"]))
register(ComponentType(
    "fan_curve", "Fan or pump by curve", "fan",
    "Use the maker's flow-pressure curve. The most reliable option.",
    [{"key": "curve", "label": "Flow (m³/s) : pressure (Pa) points", "unit": "", "default": "0:60, 0.4:45, 0.8:0", "type": "curve"}],
    pressure=lambda p, q, a, r: eval_curve(p["curve"], q)))
register(ComponentType(
    "fan_speed", "Fixed air speed", "fan",
    "Holds the speed whatever the resistance. Use only when the speed was measured in place.",
    [_f("speed_ms", "Air speed", "m/s", 2.5, 0, 100)], fixed_speed=True))
register(ComponentType(
    "loss", "Filter, screen, pad or valve", "resistance",
    "Resists flow with a loss coefficient K, where pressure drop = K·½·ρ·v².",
    [_f("k", "Loss coefficient K", "", 5.0, 0, 1e6)], loss_k=lambda p: p["k"]))


def catalog() -> List[Dict[str, Any]]:
    return [{"key": c.key, "name": c.name, "role": c.role, "desc": c.desc, "fields": c.fields} for c in COMPONENTS.values()]


def resolve_component(part: Dict[str, Any]) -> Dict[str, Any]:
    """Validate a part's component settings and return {'type': ComponentType, 'inputs': {...}}."""
    bc, role = part.get("bc", {}), part["role"]
    raw = bc.get("component")
    if not raw:
        raw = {"type": "loss"} if role == "resistance" else {"type": "fan_speed", "speed_ms": bc.get("velocity_ms") or 2.5}
    c = COMPONENTS.get(str(raw.get("type")))
    if c is None or c.role != role:
        raise ValueError(f"{part['name']}: component '{raw.get('type')}' is not available for the role '{role}'.")
    out: Dict[str, Any] = {}
    for f in c.fields:
        v = raw.get(f["key"], f["default"])
        if f.get("type") == "curve":
            try:
                out[f["key"]] = parse_curve(v)
            except ValueError as exc:
                raise ValueError(f"{part['name']}: {exc}")
            continue
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{part['name']}: {f['label']} must be a number.")
        if not math.isfinite(v) or not f["min"] <= v <= f["max"]:
            raise ValueError(f"{part['name']}: {f['label']} must be between {f['min']:g} and {f['max']:g} {f['unit']}.")
        out[f["key"]] = v
    return {"type": c, "inputs": out}
