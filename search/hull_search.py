"""Random convex-hull search.

`python -m search.hull_search --trials 20 --seed 1`

Each trial builds a convex hull, certifies it with `eval.validator.validate_stl`,
and scores radius range with `eval.score.score_mesh`. A trial is kept only when
the validator passes. This entry point does not treat earlier 8-face or 9-face
"strict" polyhedra as certified.
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from bodies.mesh_radial import write_stl
from eval.mesh_io import load_triangles
from eval.score import score_mesh
from eval.validator import prepare_mesh, validate_stl


def hull_mesh(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hull = ConvexHull(np.asarray(points, dtype=np.float64))
    vertices = np.asarray(points, dtype=np.float64)
    faces = np.asarray(hull.simplices, dtype=np.int32)
    # ConvexHull simplices are oriented, but the sign is not guaranteed outward.
    center = vertices[np.unique(faces)].mean(axis=0)
    oriented = []
    for face in faces:
        tri = vertices[face]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if float(np.dot(normal, tri.mean(axis=0) - center)) < 0.0:
            face = face[[0, 2, 1]]
        oriented.append(face)
    return vertices, np.asarray(oriented, dtype=np.int32)


def evaluate_points(points: np.ndarray, path: str) -> dict:
    vertices, faces = hull_mesh(points)
    write_stl(path, vertices, faces)
    report = validate_stl(path)
    welded, _scaled = prepare_mesh(load_triangles(path))
    score = score_mesh(report, welded.vertices)
    return {"report": report, "score": score}


def search(trials: int, seed: int, vertices_per_hull: int = 16) -> dict:
    rng = np.random.default_rng(seed)
    best = None
    certified = []
    with tempfile.TemporaryDirectory() as folder:
        for trial in range(trials):
            points = rng.normal(size=(vertices_per_hull, 3))
            path = str(Path(folder) / f"trial_{trial}.stl")
            try:
                result = evaluate_points(points, path)
            except Exception as exc:
                result = {"error": str(exc)}
            report = result.get("report") or {}
            score = result.get("score") or {}
            row = {
                "trial": trial,
                "passed": bool(report.get("passed")),
                "support_counts": report.get("support_counts"),
                "range": score.get("range"),
                "reasons": report.get("reasons"),
            }
            if row["passed"]:
                certified.append(row)
            if best is None or (
                row["passed"] and (not best["passed"] or (row["range"] or 0) > (best["range"] or 0))
            ) or (
                not best["passed"] and not row["passed"] and (row["range"] or 0) > (best.get("range") or 0)
            ):
                best = row
    return {"trials": trials, "seed": seed, "best": best, "certified": certified}


def main():
    parser = argparse.ArgumentParser(description="Search random convex hulls.")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--vertices", type=int, default=16)
    args = parser.parse_args()
    result = search(args.trials, args.seed, args.vertices)
    print(result)


if __name__ == "__main__":
    main()
