"""Performance curves given as 'flow:pressure' points."""

from __future__ import annotations

from typing import Any, List, Sequence, Tuple


def parse_curve(raw: Any) -> List[Tuple[float, float]]:
    """Accept '0:120, 0.5:80, 1:0' or [[0,120],[0.5,80],[1,0]]."""
    try:
        if isinstance(raw, str):
            pts = [tuple(float(x) for x in p.split(":")) for p in raw.replace(";", ",").split(",") if p.strip()]
        else:
            pts = [(float(a), float(b)) for a, b in raw]
        pts = sorted((a, b) for a, b in pts)
    except (TypeError, ValueError):
        raise ValueError("Write the curve as flow:pressure points, for example 0:120, 0.5:80, 1:0.")
    if len(pts) < 2 or pts[0][0] < 0:
        raise ValueError("A curve needs at least two points, with flow starting at zero or above.")
    if any(b[0] == a[0] for a, b in zip(pts, pts[1:])):
        raise ValueError("Each flow value in a curve can appear only once.")
    if any(b[1] > a[1] for a, b in zip(pts, pts[1:])):
        raise ValueError("Pressure must fall (or stay level) as flow rises.")
    return pts


def eval_curve(pts: Sequence[Tuple[float, float]], q: float) -> float:
    """Linear interpolation; the end slopes continue past the last point."""
    if q <= pts[0][0]:
        return pts[0][1]
    for (q0, p0), (q1, p1) in zip(pts, pts[1:]):
        if q <= q1:
            return p0 + (p1 - p0) * (q - q0) / (q1 - q0)
    (q0, p0), (q1, p1) = pts[-2], pts[-1]
    return p1 + (p1 - p0) / (q1 - q0) * (q - q1)
