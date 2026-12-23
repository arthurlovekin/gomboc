from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Tolerances:
    weld: float = 1e-9
    contact: float = 1e-8
    height: float = 1e-10
    cluster_scale: float = 2.0


def bounding_box_diagonal(vertices: np.ndarray) -> float:
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    return float(np.linalg.norm(extent))


def scaled_tolerances(vertices: np.ndarray, tolerances: Tolerances | None = None) -> dict:
    tol = tolerances or Tolerances()
    diag = bounding_box_diagonal(vertices)
    return {
        "diag": diag,
        "weld": tol.weld * diag,
        "contact": tol.contact * diag,
        "height": tol.height * diag,
        "cluster_scale": tol.cluster_scale,
        "raw": tol,
    }
