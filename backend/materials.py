"""Real engineering materials catalog with keyword auto-classification and JSON persistence."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CUSTOM_MAT_PATH = DATA_DIR / "custom_materials.json"

BUILTIN_MATERIALS: List[Dict[str, Any]] = [
    {
        "id": 0, "key": "air", "name": "Open Air", "category": "Fluid",
        "behavior": "fluid", "k": 0.026, "u_val": 0.0, "absorb": 0.0, "transmit": 1.0,
        "emissivity": 0.0, "rho": 1.18, "cp": 1005.0, "roughness_mm": 0.0, "youngs_gpa": 0.0,
        "hex": "#94a3b8", "desc": "Ambient free-flowing air domain",
        "keywords": ["air", "fluid", "void", "space"],
    },
    {
        "id": 1, "key": "concrete", "name": "Reinforced Concrete", "category": "Masonry",
        "behavior": "solid", "k": 1.40, "u_val": 2.40, "absorb": 0.65, "transmit": 0.0,
        "emissivity": 0.90, "rho": 2400.0, "cp": 880.0, "roughness_mm": 1.5, "youngs_gpa": 30.0,
        "hex": "#858f9c", "desc": "High thermal mass structural wall, column, or slab",
        "keywords": ["concrete", "slab", "foundation", "floor", "cement", "rc", "beam", "column", "wall"],
    },
    {
        "id": 2, "key": "brick", "name": "Hollow Block / Brick", "category": "Masonry",
        "behavior": "solid", "k": 0.72, "u_val": 1.65, "absorb": 0.68, "transmit": 0.0,
        "emissivity": 0.93, "rho": 1800.0, "cp": 840.0, "roughness_mm": 2.0, "youngs_gpa": 12.0,
        "hex": "#b86a52", "desc": "Clay brick / CHB masonry wall with moderate insulation",
        "keywords": ["brick", "chb", "block", "masonry", "cmu", "stone", "plaster"],
    },
    {
        "id": 3, "key": "gi_sheet", "name": "Corrugated GI Metal", "category": "Roofing",
        "behavior": "roof", "k": 50.0, "u_val": 5.20, "absorb": 0.78, "transmit": 0.0,
        "emissivity": 0.28, "rho": 7850.0, "cp": 490.0, "roughness_mm": 0.15, "youngs_gpa": 200.0,
        "hex": "#607086", "desc": "Thin galvanized iron roofing sheet; heats rapidly under sunlight",
        "keywords": ["gi", "galvanized", "corrugated", "metal_roof", "tin", "roof", "sheet", "zinc"],
    },
    {
        "id": 4, "key": "cool_roof", "name": "Insulated Cool White", "category": "Roofing",
        "behavior": "roof", "k": 0.04, "u_val": 0.45, "absorb": 0.22, "transmit": 0.0,
        "emissivity": 0.90, "rho": 450.0, "cp": 1200.0, "roughness_mm": 0.05, "youngs_gpa": 5.0,
        "hex": "#dce4ee", "desc": "High-albedo reflective insulated roofing panel",
        "keywords": ["cool_roof", "cool", "white_roof", "reflective", "ridge_cap", "insulated_roof"],
    },
    {
        "id": 5, "key": "clay_tile", "name": "Terracotta Roof Tile", "category": "Roofing",
        "behavior": "roof", "k": 0.84, "u_val": 1.85, "absorb": 0.65, "transmit": 0.0,
        "emissivity": 0.91, "rho": 1900.0, "cp": 840.0, "roughness_mm": 1.2, "youngs_gpa": 15.0,
        "hex": "#c2603e", "desc": "Clay roof tiles with high thermal lag",
        "keywords": ["clay", "tile", "terracotta", "shingle", "ceramic"],
    },
    {
        "id": 6, "key": "steel_pipe", "name": "Galvanized Steel Pipe", "category": "Metal",
        "behavior": "solid", "k": 45.0, "u_val": 5.80, "absorb": 0.55, "transmit": 0.0,
        "emissivity": 0.35, "rho": 7850.0, "cp": 490.0, "roughness_mm": 0.15, "youngs_gpa": 200.0,
        "hex": "#5f6c7b", "desc": "Rigid structural / drive pipe steel (high water-hammer wave speed)",
        "keywords": ["steel", "pipe", "drive_pipe", "chamber", "tank", "iron_pipe", "duct", "chassis", "body", "car", "vehicle"],
    },
    {
        "id": 7, "key": "cast_iron", "name": "Cast Iron Manifold", "category": "Metal",
        "behavior": "solid", "k": 55.0, "u_val": 5.50, "absorb": 0.72, "transmit": 0.0,
        "emissivity": 0.80, "rho": 7200.0, "cp": 460.0, "roughness_mm": 0.26, "youngs_gpa": 110.0,
        "hex": "#454d59", "desc": "Heavy cast-iron pump housing, flange, or engine block",
        "keywords": ["cast", "iron", "manifold", "housing", "pump_body", "flange"],
    },
    {
        "id": 8, "key": "aluminum", "name": "Aluminum Alloy", "category": "Metal",
        "behavior": "solid", "k": 205.0, "u_val": 4.80, "absorb": 0.32, "transmit": 0.0,
        "emissivity": 0.15, "rho": 2700.0, "cp": 900.0, "roughness_mm": 0.015, "youngs_gpa": 69.0,
        "hex": "#b6c2d0", "desc": "High-conductivity aluminum fin, heatsink, or reflective cladding",
        "keywords": ["alum", "aluminum", "aluminium", "fin", "cladding", "alloy", "frame"],
    },
    {
        "id": 9, "key": "copper", "name": "Copper Tube / Plate", "category": "Metal",
        "behavior": "solid", "k": 385.0, "u_val": 6.20, "absorb": 0.45, "transmit": 0.0,
        "emissivity": 0.18, "rho": 8960.0, "cp": 385.0, "roughness_mm": 0.0015, "youngs_gpa": 117.0,
        "hex": "#c87547", "desc": "Ultra-high thermal conductivity copper pipe or baseplate",
        "keywords": ["copper", "cu", "delivery", "riser", "baseplate", "coil"],
    },
    {
        "id": 10, "key": "brass", "name": "Brass Valve / Fitting", "category": "Metal",
        "behavior": "solid", "k": 109.0, "u_val": 5.40, "absorb": 0.42, "transmit": 0.0,
        "emissivity": 0.25, "rho": 8500.0, "cp": 380.0, "roughness_mm": 0.005, "youngs_gpa": 100.0,
        "hex": "#d4a942", "desc": "Machined brass waste valve, check valve, or pipe fitting",
        "keywords": ["brass", "bronze", "valve", "waste_valve", "check_valve", "fitting", "nozzle"],
    },
    {
        "id": 11, "key": "pvc", "name": "Schedule 80 PVC Pipe", "category": "Polymer",
        "behavior": "solid", "k": 0.19, "u_val": 2.10, "absorb": 0.40, "transmit": 0.0,
        "emissivity": 0.90, "rho": 1400.0, "cp": 900.0, "roughness_mm": 0.005, "youngs_gpa": 3.0,
        "hex": "#8ca0b3", "desc": "Elastic rigid PVC pipe (softens water-hammer surge vs steel)",
        "keywords": ["pvc", "plastic", "hdpe", "upvc", "polymer", "abs", "pipe_pvc"],
    },
    {
        "id": 12, "key": "wood", "name": "Hardwood / Timber", "category": "Timber",
        "behavior": "solid", "k": 0.15, "u_val": 1.15, "absorb": 0.60, "transmit": 0.0,
        "emissivity": 0.90, "rho": 680.0, "cp": 1600.0, "roughness_mm": 0.8, "youngs_gpa": 11.0,
        "hex": "#a17248", "desc": "Low-conductivity timber paneling, partition, or door",
        "keywords": ["wood", "timber", "plywood", "lumber", "door", "partition", "oak", "pine"],
    },
    {
        "id": 13, "key": "bamboo", "name": "Bamboo / Nipa Weave", "category": "Bio-Based",
        "behavior": "solid", "k": 0.17, "u_val": 1.25, "absorb": 0.55, "transmit": 0.0,
        "emissivity": 0.90, "rho": 580.0, "cp": 1400.0, "roughness_mm": 1.5, "youngs_gpa": 14.0,
        "hex": "#bd9e5c", "desc": "Lightweight natural tropical bamboo or nipa cladding",
        "keywords": ["bamboo", "nipa", "thatch", "cogon", "sawali"],
    },
    {
        "id": 14, "key": "glass", "name": "Clear Glass Glazing", "category": "Glazing",
        "behavior": "glazing", "k": 1.00, "u_val": 5.60, "absorb": 0.14, "transmit": 0.80,
        "emissivity": 0.84, "rho": 2500.0, "cp": 840.0, "roughness_mm": 0.001, "youngs_gpa": 70.0,
        "hex": "#38bdf8", "desc": "Blocks airflow; transmits 80% direct solar radiation inside",
        "keywords": ["glass", "window", "glaz", "skylight", "pane", "windshield"],
    },
    {
        "id": 15, "key": "polycarb", "name": "Twinwall Polycarbonate", "category": "Glazing",
        "behavior": "glazing", "k": 0.20, "u_val": 3.20, "absorb": 0.22, "transmit": 0.68,
        "emissivity": 0.88, "rho": 1200.0, "cp": 1200.0, "roughness_mm": 0.005, "youngs_gpa": 2.4,
        "hex": "#7dd3fc", "desc": "Insulated translucent skylight sheet (68% solar transmission)",
        "keywords": ["polycarb", "polycarbonate", "acrylic", "plexiglass", "translucent"],
    },
    {
        "id": 16, "key": "foam", "name": "Thermal Foam Insulation", "category": "Insulation",
        "behavior": "solid", "k": 0.032, "u_val": 0.35, "absorb": 0.35, "transmit": 0.0,
        "emissivity": 0.90, "rho": 35.0, "cp": 1400.0, "roughness_mm": 0.2, "youngs_gpa": 0.05,
        "hex": "#eac570", "desc": "PIR/EPS rigid insulation board; strongly resists heat transfer",
        "keywords": ["foam", "insul", "eps", "xps", "pir", "rockwool", "baffle"],
    },
    {
        "id": 17, "key": "soil", "name": "Compact Soil / Asphalt", "category": "Ground",
        "behavior": "solid", "k": 1.10, "u_val": 1.50, "absorb": 0.82, "transmit": 0.0,
        "emissivity": 0.93, "rho": 1900.0, "cp": 920.0, "roughness_mm": 5.0, "youngs_gpa": 0.5,
        "hex": "#6b5d4e", "desc": "Outdoor earth, dark soil bed, or asphalt ground surface",
        "keywords": ["soil", "earth", "ground", "asphalt", "terrain", "bed", "gravel"],
    },
]

# Ensure unique priority order when matching names (more specific materials first)
CLASSIFY_ORDER = [
    "cool_roof", "polycarb", "glass", "brass", "copper", "aluminum", "cast_iron",
    "pvc", "clay_tile", "gi_sheet", "steel_pipe", "bamboo", "wood", "foam", "brick",
    "soil", "concrete",
]


class MaterialRegistry:
    """Manages built-in and user-persisted custom materials."""

    def __init__(self, path: Path = CUSTOM_MAT_PATH) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._custom: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            self._custom = {}
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                self._custom = {m["key"]: m for m in raw if isinstance(m, dict) and "key" in m}
            elif isinstance(raw, dict):
                self._custom = raw
        except Exception:
            self._custom = {}

    def _save(self) -> None:
        self.path.write_text(json.dumps(list(self._custom.values()), indent=2), encoding="utf-8")

    def list_all(self) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen = set()
        for m in BUILTIN_MATERIALS:
            key = m["key"]
            seen.add(key)
            if key in self._custom:
                item = {**m, **self._custom[key], "builtin": True, "edited": True}
            else:
                item = {**m, "builtin": True, "edited": False}
            merged.append(item)
        next_id = len(BUILTIN_MATERIALS)
        for key, cm in self._custom.items():
            if key not in seen:
                merged.append({**cm, "id": next_id, "builtin": False, "edited": False})
                next_id += 1
        return merged

    def get(self, key: str) -> Dict[str, Any]:
        for m in self.list_all():
            if m["key"] == key:
                return m
        return {**BUILTIN_MATERIALS[1], "builtin": True, "edited": False}

    def get_by_id_map(self) -> Dict[str, Dict[str, Any]]:
        return {m["key"]: m for m in self.list_all()}

    def upsert(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        name = str(spec.get("name", "")).strip() or "Custom Material"
        key = str(spec.get("key", "")).strip()
        if not key:
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:24] or "custom"
            key = f"custom_{slug}"
            suffix = 1
            existing = {m["key"] for m in self.list_all()}
            base_key = key
            while key in existing:
                suffix += 1
                key = f"{base_key}_{suffix}"

        behavior = str(spec.get("behavior", "solid"))
        if behavior not in ("solid", "roof", "glazing"):
            behavior = "solid"

        def fval(name_k: str, default: float, lo: float, hi: float) -> float:
            try:
                v = float(spec.get(name_k, default))
            except (TypeError, ValueError):
                v = default
            return max(lo, min(hi, v))

        hex_col = str(spec.get("hex", "#7a869a")).strip()
        if not re.match(r"^#[0-9a-fA-F]{6}$", hex_col):
            hex_col = "#7a869a"

        k_val = fval("k", 0.5, 0.005, 500.0)
        u_val = fval("u_val", min(10.0, max(0.1, k_val * 2.0)), 0.05, 15.0)
        absorb = fval("absorb", 0.55, 0.01, 0.99)
        transmit = fval("transmit", 0.70 if behavior == "glazing" else 0.0, 0.0, 0.98)
        emissivity = fval("emissivity", 0.85, 0.02, 0.99)
        rho = fval("rho", 1200.0, 10.0, 22000.0)
        cp = fval("cp", 900.0, 100.0, 5000.0)
        roughness_mm = fval("roughness_mm", 0.1, 0.0005, 25.0)
        youngs_gpa = fval("youngs_gpa", 20.0, 0.01, 450.0)
        category = str(spec.get("category", "Custom")).strip() or "Custom"
        desc = str(spec.get("desc", "")).strip() or f"User material (k={k_val} W/m·K, α={absorb:.2f}, ρ={rho:.0f} kg/m³)"

        record = {
            "key": key,
            "name": name,
            "category": category,
            "behavior": behavior,
            "k": round(k_val, 4),
            "u_val": round(u_val, 3),
            "absorb": round(absorb, 3),
            "transmit": round(transmit if behavior == "glazing" else 0.0, 3),
            "emissivity": round(emissivity, 3),
            "rho": round(rho, 1),
            "cp": round(cp, 1),
            "roughness_mm": round(roughness_mm, 4),
            "youngs_gpa": round(youngs_gpa, 3),
            "hex": hex_col,
            "desc": desc,
            "keywords": [name.lower()],
        }
        self._custom[key] = record
        self._save()
        return self.get(key)

    def delete_custom(self, key: str) -> bool:
        if key not in self._custom:
            return False
        del self._custom[key]
        self._save()
        return True

    def auto_classify(
        self,
        part_name: str,
        cad_mat_name: str = "",
        bbox_dims: Optional[Dict[str, float]] = None,
    ) -> str:
        """Auto-map part and CAD material names to the closest real engineering material."""
        hay = f"{cad_mat_name} {part_name}".lower().replace("-", "_")
        # Check custom materials first by name
        for key, cm in self._custom.items():
            cname = cm.get("name", "").lower()
            if cname and len(cname) >= 3 and cname in hay:
                return key
        mat_map = {m["key"]: m for m in BUILTIN_MATERIALS}
        for key in CLASSIFY_ORDER:
            m = mat_map[key]
            for kw in m["keywords"]:
                if re.search(rf"(?:^|[_\s\d]){re.escape(kw)}(?:$|[_\s\d])", hay) or (len(kw) >= 4 and kw in hay):
                    return key
        # Geometric heuristic if unlabeled
        if bbox_dims:
            dx, dy, dz = bbox_dims.get("x", 1.0), bbox_dims.get("y", 1.0), bbox_dims.get("z", 1.0)
            if dy < 0.25 * max(dx, dz) and min(dx, dz) > 1.0:
                return "gi_sheet" if (bbox_dims.get("min_y", 0.0) > 1.5) else "concrete"
        return "concrete"

    @staticmethod
    def auto_detect_role(part_name: str) -> str:
        """Detect boundary/port role from CAD object name."""
        low = (part_name or "").lower().replace("-", "_")
        if any(tok in low for tok in ("inlet", "intake_port", "source_port", "flow_in")):
            return "inlet"
        if any(tok in low for tok in ("outlet", "exhaust_port", "discharge_port", "flow_out")):
            return "outlet"
        if any(tok in low for tok in ("cutout", "opening", "vent_hole", "window_hole", "hole_void")):
            return "cutout"
        if any(tok in low for tok in ("fan", "blower", "impeller")):
            return "fan"
        if any(tok in low for tok in ("heater", "furnace", "stove", "heat_src", "heat_block", "processor", "cpu_die")):
            return "heater"
        return "solid"
