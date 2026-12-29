"""Radius-range score for a certified mesh.

Radii are measured from the validation center of mass to the welded vertices.
The score does not certify a body. `validate_stl` does that first.
"""

from __future__ import annotations

import numpy as np

RANGE_BAR = 0.10


def radius_range(vertices: np.ndarray, com: np.ndarray) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64).reshape(3)
    if vertices.size == 0:
        raise ValueError("mesh has no vertices")
    radii = np.linalg.norm(vertices - com, axis=1)
    min_radius = float(radii.min())
    max_radius = float(radii.max())
    if max_radius <= 0.0:
        raise ValueError("max radius is zero")
    spread = (max_radius - min_radius) / max_radius
    return {
        "min_radius": min_radius,
        "max_radius": max_radius,
        "range": float(spread),
        "meets_bar": bool(spread >= RANGE_BAR),
    }


def score_mesh(report: dict, vertices: np.ndarray) -> dict:
    """Score radius range only after a validation report supplies the COM."""
    if report.get("com") is None or report.get("volume") is None:
        raise ValueError("score needs volume and COM from the oriented mesh")
    stats = radius_range(vertices, report["com"])
    stats["certified"] = bool(report.get("passed"))
    stats["volume"] = float(report["volume"])
    return stats
