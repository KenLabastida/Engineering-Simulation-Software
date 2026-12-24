"""Result checks, so a run that finished is not mistaken for a run that can be trusted."""

from __future__ import annotations

import math
from typing import Any, Dict, List


def grade(items: List[Dict[str, str]]) -> str:
    levels = {i["level"] for i in items}
    return "unreliable" if "error" in levels else ("check" if "warning" in levels else "ok")


def check_flow(stats: Dict[str, Any], rho: float, v_ref: float) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []

    def add(level: str, msg: str) -> None:
        out.append({"level": level, "message": msg})

    nums = [v for v in stats.values() if isinstance(v, (int, float))]
    if not all(math.isfinite(v) for v in nums):
        add("error", "The solution contains invalid numbers.")
        return out
    v_max = stats["v_max"]
    v_ref = max(v_ref, stats.get("v_mean", 0.0), 0.05)
    if v_max > 40.0 * v_ref:
        add("error", f"Peak speed {v_max:.3g} m/s is implausible for a reference speed of {v_ref:.3g} m/s.")
    limit = 50.0 * 0.5 * rho * max(v_ref, min(v_max, 40.0 * v_ref)) ** 2 + 3.0 * abs(stats.get("p_drive", 0.0))
    if max(abs(stats["p_min"]), abs(stats["p_max"])) > limit:
        add("error", "Pressures are far larger than the flow speed can explain. The run diverged.")
    err = stats.get("mass_err_pct")
    if err is None:
        add("warning", "Mass balance could not be measured for this run.")
    elif err > 5.0:
        add("error", f"Inflow and outflow differ by {err:.1f}%.")
    elif err > 1.0:
        add("warning", f"Inflow and outflow differ by {err:.1f}%.")
    ch = stats.get("change_pct")
    if ch is not None and ch > 10.0:
        add("warning", f"Flow, pressure or drag changed by {ch:.0f}% between the last two averaging periods. The flow may be naturally unsteady; treat values as approximate.")
    return out
