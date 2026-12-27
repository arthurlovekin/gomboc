"""Fast constrained search: only steps with mesh S=1,U=1 and exactly 80 faces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection

from eval.mesh_io import load_triangles
from eval.validator import validate_stl
from search.few_face_polyhedron_search import counts, write_hull_stl

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
STORE = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def hull80(logr, dirs, path):
    points = dirs * np.exp(logr)[:, None]
    try:
        hull = ConvexHull(points)
    except Exception:
        return None
    if len(hull.simplices) != 80:
        return None
    write_hull_stl(points, hull.simplices, path)
    return points, hull.simplices


def anneal_eighty(n_steps: int = 12000, seed: int = 42):
    stl = STORE / "eighty_face_trial37.stl"
    pts = np.unique(load_triangles(str(stl)).reshape(-1, 3), axis=0)
    center = pts.mean(0)
    dirs = pts - center
    radii = np.linalg.norm(dirs, axis=1)
    dirs = dirs / radii[:, None]
    logr = np.log(radii)
    path = OUT / "_anneal80.stl"
    rng = np.random.default_rng(seed)
    base = hull80(logr, dirs, path)
    if base is None:
        raise RuntimeError("baseline not 80 faces")
    report = validate_stl(str(path))
    c0 = counts(report)
    best_logr = logr.copy()
    best_saddle = c0["saddle"]
    best_c = c0
    scale = 0.012
    kept = 0
    for step in range(n_steps):
        trial = best_logr + scale * rng.standard_normal(len(logr))
        h = hull80(trial, dirs, path)
        if h is None:
            continue
        report = validate_stl(str(path))
        c = counts(report)
        if not report.get("convex") or c["S"] != 1 or c["U"] != 1:
            continue
        kept += 1
        if c["saddle"] < best_saddle:
            best_saddle = c["saddle"]
            best_c = c
            best_logr = trial
            print("improve", step, c, flush=True)
            if best_saddle == 0:
                break
        if step % 2000 == 1999:
            scale *= 0.7
    points, faces = hull80(best_logr, dirs, OUT / "eighty_face_anneal_best.stl")
    report = validate_stl(str(OUT / "eighty_face_anneal_best.stl"))
    return {
        "steps": n_steps,
        "kept_s1u1": kept,
        **counts(report),
        "strict": counts(report)["saddle"] == 0,
        "stl": str(OUT / "eighty_face_anneal_best.stl"),
    }


def random_plane_search(n_planes: int, trials: int, max_faces: int = 99):
    rng = np.random.default_rng(8040 + n_planes)
    best = None
    path = OUT / "_plane_rand.stl"
    for t in range(trials):
        dirs = rng.normal(size=(n_planes, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        offsets = rng.uniform(0.75, 1.35, n_planes)
        hs = np.column_stack([dirs, -offsets])
        try:
            inter = HalfspaceIntersection(hs, np.zeros(3))
        except Exception:
            continue
        verts = inter.intersections
        if len(verts) < 4:
            continue
        hull = ConvexHull(verts)
        if len(hull.simplices) >= max_faces:
            continue
        write_hull_stl(verts, hull.simplices, path)
        report = validate_stl(str(path))
        c = counts(report)
        row = {"n_planes": n_planes, "trial": t, "faces": len(hull.simplices), **c}
        if best is None or c["saddle"] < best["saddle"] or (
            c["saddle"] == best["saddle"] and c["S"] + c["U"] < best["S"] + best["U"]
        ):
            best = row
        if c["saddle"] == 0 and c["S"] == 1 and c["U"] == 1 and report.get("convex"):
            out = OUT / f"plane_strict_hit_{n_planes}_{len(hull.simplices)}.stl"
            write_hull_stl(verts, hull.simplices, out)
            row["stl"] = str(out)
            print("STRICT HIT", row, flush=True)
            return row
    return best


def main():
    eighty = anneal_eighty(15000)
    planes = [random_plane_search(n, 2500) for n in (12, 13, 14, 15, 16, 18, 20)]
    summary = {"eighty_anneal": eighty, "plane_random_best": planes}
    p = OUT / "strict_fast_summary.json"
    p.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()