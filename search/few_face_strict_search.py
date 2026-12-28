"""Search strict mesh gömböc: S=1,U=1,saddle=0 under eval.validator."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection

from eval.mesh_io import load_triangles
from eval.validator import validate_stl
from search.few_face_polyhedron_search import counts, write_hull_stl

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
STORE = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def strict_cost(report: dict) -> float:
    c = counts(report)
    if not report.get("convex"):
        return 1e6
    cost = 1000.0 * c["saddle"]
    cost += 500.0 * (abs(c["S"] - 1) + abs(c["U"] - 1))
    if not report.get("passed"):
        cost += 200.0
    return cost


def validate_hull(points: np.ndarray, faces: np.ndarray, path: Path) -> tuple[dict, float]:
    write_hull_stl(points, faces, path)
    report = validate_stl(str(path))
    return report, strict_cost(report)


def eighty_face_baseline():
    stl = STORE / "eighty_face_trial37.stl"
    tris = load_triangles(str(stl))
    pts = np.unique(tris.reshape(-1, 3), axis=0)
    center = pts.mean(axis=0)
    dirs = pts - center
    radii = np.linalg.norm(dirs, axis=1)
    dirs = dirs / radii[:, None]
    return dirs, np.log(radii)


def objective_fixed_faces(logr: np.ndarray, dirs: np.ndarray, target_faces: int, path: Path) -> float:
    points = dirs * np.exp(logr)[:, None]
    try:
        hull = ConvexHull(points)
    except Exception:
        return 1e7
    if len(hull.simplices) != target_faces:
        return 5e5 + 50.0 * abs(len(hull.simplices) - target_faces)
    _, cost = validate_hull(points, hull.simplices, path)
    return cost


def search_eighty_face_strict(
    dirs: np.ndarray,
    logr0: np.ndarray,
    *,
    de_maxiter: int = 80,
    de_pop: int = 16,
    n_powell: int = 12,
) -> dict | None:
    path = OUT / "_strict80_tmp.stl"
    bounds = [(-0.28, 0.28)] * len(logr0)
    best_report = None
    best_cost = 1e9
    best_meta = {}

    def obj(x):
        return objective_fixed_faces(x, dirs, 80, path)

    t0 = time.time()
    de = differential_evolution(
        obj,
        bounds,
        seed=8040,
        maxiter=de_maxiter,
        popsize=de_pop,
        mutation=(0.5, 1.2),
        recombination=0.85,
        polish=False,
        workers=1,
    )
    if de.fun < best_cost:
        best_cost = de.fun
        logr = de.x
        points = dirs * np.exp(logr)[:, None]
        hull = ConvexHull(points)
        best_report, best_cost = validate_hull(points, hull.simplices, path)

    for seed in range(n_powell):
        x0 = logr0 + 0.015 * np.random.default_rng(seed).standard_normal(len(logr0))
        res = minimize(obj, x0, method="Powell", options={"maxiter": 100, "ftol": 1e-5})
        if res.fun < best_cost:
            points = dirs * np.exp(res.x)[:, None]
            hull = ConvexHull(points)
            best_report, best_cost = validate_hull(points, hull.simplices, path)

    # Annealed multi-start around best DE
    rng = np.random.default_rng(123)
    logr = de.x
    for _ in range(400):
        trial = logr + 0.008 * rng.standard_normal(len(logr))
        c = obj(trial)
        if c < best_cost:
            logr = trial
            points = dirs * np.exp(logr)[:, None]
            hull = ConvexHull(points)
            best_report, best_cost = validate_hull(points, hull.simplices, path)

    if best_report is None:
        return None
    points = dirs * np.exp(logr)[:, None]
    hull = ConvexHull(points)
    out_stl = OUT / "eighty_face_strict_best.stl"
    report, cost = validate_hull(points, hull.simplices, out_stl)
    row = {
        "kind": "eighty_face_radii_search",
        "faces": len(hull.simplices),
        "seconds": time.time() - t0,
        "cost": cost,
        **counts(report),
        "stl": str(out_stl),
        "strict_gomboc": counts(report)["saddle"] == 0 and counts(report)["S"] == 1 and counts(report)["U"] == 1,
    }
    return row


def planes_to_mesh(normals: np.ndarray, offsets: np.ndarray):
    halfspaces = np.column_stack([normals, -offsets])
    try:
        hs = HalfspaceIntersection(halfspaces, np.zeros(3))
    except Exception:
        return None
    verts = hs.intersections
    if len(verts) < 4:
        return None
    hull = ConvexHull(verts)
    return verts, hull.simplices


def pack_planes(normals: np.ndarray, log_offsets: np.ndarray) -> np.ndarray:
    return np.concatenate([normals.ravel(), log_offsets])


def unpack_planes(x: np.ndarray, n: int):
    raw = x[: 3 * n].reshape(n, 3)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    normals = raw / np.maximum(norms, 1e-12)
    offsets = np.exp(x[3 * n :]) + 0.25
    return normals, offsets


def objective_planes(x: np.ndarray, n_planes: int, max_faces: int, path: Path) -> float:
    normals, offsets = unpack_planes(x, n_planes)
    mesh = planes_to_mesh(normals, offsets)
    if mesh is None:
        return 1e7
    verts, faces = mesh
    nf = len(faces)
    if nf >= max_faces:
        return 3e5 + nf
    _, cost = validate_hull(verts, faces, path)
    return cost + 0.1 * nf


def search_plane_strict(
    n_planes: int,
    *,
    max_faces: int = 100,
    de_trials: int = 3,
    de_maxiter: int = 60,
) -> dict | None:
    path = OUT / f"_plane_strict_{n_planes}.stl"
    dim = 4 * n_planes
    bounds = [(-2.5, 2.5)] * (3 * n_planes) + [(-1.5, 1.2)] * n_planes
    best = None
    rng = np.random.default_rng(8040 + n_planes)
    for trial in range(de_trials):
        x0 = np.zeros(dim)
        x0[: 3 * n_planes] = rng.normal(size=3 * n_planes)
        x0[3 * n_planes :] = rng.uniform(-0.2, 0.4, n_planes)

        def obj(x):
            return objective_planes(x, n_planes, max_faces, path)

        res = differential_evolution(
            obj,
            bounds,
            seed=int(rng.integers(1e9)),
            maxiter=de_maxiter,
            popsize=14,
            polish=True,
            x0=x0,
        )
        normals, offsets = unpack_planes(res.x, n_planes)
        mesh = planes_to_mesh(normals, offsets)
        if mesh is None:
            continue
        verts, faces = mesh
        report, cost = validate_hull(verts, faces, path)
        row = {
            "kind": "plane_de",
            "n_planes": n_planes,
            "trial": trial,
            "faces": len(faces),
            "cost": cost,
            **counts(report),
        }
        row["strict_gomboc"] = row["saddle"] == 0 and row["S"] == 1 and row["U"] == 1 and row["convex"]
        if best is None or cost < best["cost"]:
            best = row
            if row["strict_gomboc"]:
                out = OUT / f"plane_strict_{n_planes}_{len(faces)}f.stl"
                write_hull_stl(verts, faces, out)
                best["stl"] = str(out)
    return best


def main():
    dirs, logr0 = eighty_face_baseline()
    eighty = search_eighty_face_strict(dirs, logr0, de_maxiter=100, de_pop=18, n_powell=20)
    planes = []
    for npanes in (12, 13, 14, 15, 16, 18, 20):
        row = search_plane_strict(npanes, max_faces=100, de_trials=4, de_maxiter=70)
        if row:
            planes.append(row)
            print("plane", row, flush=True)

    summary = {
        "eighty_face_strict_search": eighty,
        "plane_strict_searches": planes,
        "strict_hits": [r for r in [eighty, *planes] if r and r.get("strict_gomboc")],
    }
    path = OUT / "strict_search_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()