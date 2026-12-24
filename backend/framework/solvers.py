"""Solver plug-ins. Each says what it can solve and refuses what it cannot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Protocol


@dataclass
class RunContext:
    project: Dict[str, Any]
    registry: Any
    fluid: Dict[str, Any]
    env: Dict[str, Any]
    flow_mode: str
    resolution: str
    flow_axis: str
    work_dir: Path
    progress_cb: Callable[..., None]


class Solver(Protocol):
    key: str
    name: str
    physics: List[str]
    limits: List[str]

    def available(self) -> bool: ...
    def problems(self, ctx: RunContext) -> List[str]: ...
    def run(self, ctx: RunContext) -> Dict[str, Any]: ...


SOLVERS: Dict[str, Solver] = {}


def register(s: Solver) -> Solver:
    SOLVERS[s.key] = s
    return s


def catalog() -> List[Dict[str, Any]]:
    return [{"key": s.key, "name": s.name, "available": s.available(), "physics": s.physics, "limits": s.limits} for s in SOLVERS.values()]


class BuiltIn3D:
    key = "cfd3d"
    name = "Built-in 3D flow and heat"
    physics = ["airflow", "liquid flow", "heat transfer", "sunlight", "fans, pumps, filters and valves"]
    limits = [
        "Steady results only: no moving parts, water hammer or free water surfaces.",
        "Low-speed flow only (below about 100 m/s in air).",
        "Coarse grid: small gaps and details under two cells wide are approximate.",
    ]

    def available(self) -> bool:
        return True

    def problems(self, ctx: RunContext) -> List[str]:
        out: List[str] = []
        roles = [p["role"] for p in ctx.project["parts"]]
        if not roles:
            out.append("The project has no parts.")
        if ctx.flow_mode == "internal":
            if not {"inlet", "fan"} & set(roles):
                out.append("Internal flow needs an inlet or a fan. Add a small box inside the pipe and give it the Inlet role.")
            if "outlet" not in roles and "inlet" in roles:
                out.append("Internal flow needs an outlet for the fluid to leave.")
        from backend.framework.components import resolve_component
        from backend.framework.drivers import resolve_driver
        for p in ctx.project["parts"]:
            try:
                if p["role"] in ("fan", "resistance"):
                    resolve_component(p)
                elif p["role"] in ("inlet", "outlet", "heater"):
                    resolve_driver(p, 1.0, 1.0, 9.81)
            except ValueError as exc:
                out.append(str(exc))
        return out

    def run(self, ctx: RunContext) -> Dict[str, Any]:
        from backend.solver_cfd3d import run_cfd3d
        return run_cfd3d(ctx.project, ctx.registry, ctx.fluid, ctx.env, flow_mode=ctx.flow_mode,
                         resolution=ctx.resolution, flow_axis=ctx.flow_axis, progress_cb=ctx.progress_cb)


class OpenFoam:
    key = "openfoam"
    name = "OpenFOAM 1912 (RANS k-ω SST)"
    physics = ["external airflow", "drag and lift"]
    limits = ["External flow around solid objects only.", "No fans, inlets, filters, heat or sunlight yet."]

    def available(self) -> bool:
        from backend.solver_openfoam import check_openfoam_available
        return bool(check_openfoam_available()["available"])

    def problems(self, ctx: RunContext) -> List[str]:
        out: List[str] = []
        if not self.available():
            out.append("OpenFOAM is not installed on this computer. Use the built-in 3D solver instead.")
        if ctx.flow_mode != "external":
            out.append("OpenFOAM runs support external flow only. Use the built-in 3D solver for pipes and cavities.")
        used = sorted({p["role"] for p in ctx.project["parts"]} & {"inlet", "outlet", "fan", "resistance", "heater"})
        if used:
            out.append(f"OpenFOAM runs would ignore these parts: {', '.join(used)}. Use the built-in 3D solver instead.")
        return out

    def run(self, ctx: RunContext) -> Dict[str, Any]:
        from backend.solver_openfoam import run_openfoam
        return run_openfoam(ctx.project, ctx.work_dir / "openfoam_case", ctx.registry, ctx.fluid, ctx.env,
                            flow_mode=ctx.flow_mode, resolution=ctx.resolution, flow_axis=ctx.flow_axis, progress_cb=ctx.progress_cb)


register(BuiltIn3D())
register(OpenFoam())
