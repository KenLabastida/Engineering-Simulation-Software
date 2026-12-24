"""Temperature-dependent thermophysical fluid properties (Air, Water, Oil, Steam, Custom)."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

FLUID_CATALOG: List[Dict[str, str]] = [
    {"key": "air", "name": "Air (Ideal Gas, 1 atm)", "desc": "Atmospheric air for buildings, ducts, wind tunnels, electronics"},
    {"key": "water", "name": "Water (Liquid)", "desc": "Fresh liquid water with UNESCO density, Vogel viscosity & vapor pressure"},
    {"key": "oil", "name": "Hydraulic Oil (ISO VG 46)", "desc": "Mineral hydraulic fluid with strong temperature-dependent viscosity"},
    {"key": "steam", "name": "Steam (Vapor, ~1 atm)", "desc": "Water vapor for high-temperature thermal ducts & exchangers"},
    {"key": "custom", "name": "Custom Fluid", "desc": "User-defined density, viscosity, specific heat & vapor pressure"},
]


def get_fluid_properties(
    fluid_key: str = "air",
    temp_c: float = 25.0,
    custom: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute fluid properties at temperature `temp_c` (Celsius)."""
    t = max(-40.0, min(400.0, float(temp_c)))
    t_k = t + 273.15
    key = (fluid_key or "air").lower()

    if key == "water":
        tw = max(0.5, min(99.5, t))
        rho = (
            999.842594
            + 0.06793952 * tw
            - 0.00909529 * tw * tw
            + 1.001685e-4 * tw ** 3
            - 1.120083e-6 * tw ** 4
        )
        mu = 2.414e-5 * math.pow(10.0, 247.8 / (tw + 133.15))
        cp = 4184.0
        k_f = 0.569 + 0.0018 * tw - 6.7e-6 * tw * tw
        beta = max(5e-5, (0.00909529 * 2 * tw - 0.06793952) / rho + 2.0e-4)
        # Antoine equation for water vapor pressure (Pa)
        p_vap = 133.322 * math.pow(10.0, 8.07131 - 1730.63 / (233.426 + tw))
        bulk_mod = (2.02 + 0.0112 * tw - 0.000145 * tw * tw) * 1.0e9
        name = "Water (Liquid)"
    elif key == "oil":
        to = max(0.0, min(150.0, t))
        rho = max(750.0, 875.0 - 0.65 * (to - 15.0))
        # Typical ISO VG 46 exponential viscosity curve (Pa.s)
        mu = 0.040 * math.exp(-0.042 * (to - 40.0))
        cp = 1950.0
        k_f = 0.14
        beta = 7.0e-4
        p_vap = 100.0
        bulk_mod = 1.6e9
        name = "Hydraulic Oil (ISO VG 46)"
    elif key == "steam":
        ts = max(100.0, min(350.0, t))
        ts_k = ts + 273.15
        rho = 101325.0 / (461.5 * ts_k)
        mu = 1.23e-5 + 3.6e-8 * (ts - 100.0)
        cp = 2010.0
        k_f = 0.0248 + 7.5e-5 * (ts - 100.0)
        beta = 1.0 / ts_k
        p_vap = 0.0
        bulk_mod = 1.33e5
        name = "Steam (Vapor, ~1 atm)"
    elif key == "custom" and custom:
        rho = max(0.05, float(custom.get("rho", 1.2)))
        mu = max(1e-6, float(custom.get("mu", 1.8e-5)))
        cp = max(100.0, float(custom.get("cp", 1005.0)))
        k_f = max(0.005, float(custom.get("k_f", 0.026)))
        beta = max(1e-5, float(custom.get("beta", 1.0 / t_k)))
        p_vap = max(0.0, float(custom.get("p_vap", 0.0)))
        bulk_mod = max(1e4, float(custom.get("bulk_mod", 1.4e5)))
        name = str(custom.get("name", "Custom Fluid"))
    else:
        # Air (ideal gas + Sutherland viscosity)
        rho = 101325.0 / (287.05 * t_k)
        mu = 1.716e-5 * math.pow(t_k / 273.15, 1.5) * (273.15 + 110.4) / (t_k + 110.4)
        cp = 1005.0
        k_f = 0.0241 + 7.6e-5 * t
        beta = 1.0 / t_k
        p_vap = 0.0
        bulk_mod = 1.42e5
        name = "Air (Ideal Gas, 1 atm)"
        key = "air"

    nu = mu / rho
    prandtl = (mu * cp) / max(k_f, 1e-6)
    return {
        "key": key,
        "name": name,
        "temp_c": round(t, 2),
        "rho": round(rho, 4),
        "mu": mu,
        "nu": nu,
        "cp": round(cp, 1),
        "k_f": round(k_f, 5),
        "beta": beta,
        "p_vap": round(p_vap, 2),
        "bulk_mod": bulk_mod,
        "prandtl": round(prandtl, 4),
    }
