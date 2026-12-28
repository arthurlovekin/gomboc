"""Extended strict search: 80-face constrained anneal + plane hull radii opt (<100 faces)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection

from eval.mesh_io import load_triangles
from eval.validator import validate_stl
from search.few_face_polyhedron_search import counts, write_hull_stl

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
STORE = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def baseline_dirs_logr(stl: Path):
    pts = np.unique(load_triangles(str(stl)).reshape(-1, 3), axis=0)
    center = pts.mean(0)
    dirs = pts - center
    radii = np.linalg.norm(dirs, axis=1)
    dirs = dirs / radii[:, None]
    return dirs, np.log(radii)


def validate_dirs_logr(dirs, logr, target_faces: int, out: Path) -> dict | None:
    points = dirs * np.exp(logr)[:, None]
    try:
        hull = ConvexHull(points)
    except Exception:
        return None
    if len(hull.simplices) != target_faces:
        return None
    write_hull_stl(points, hull.simplices, out)
    return validate_stl(str(out))


def anneal(dirs, logr0, target_faces: int, steps: int, seed: int = 7):
    rng = np.random.default_rng(seed)
    path = OUT / "_anneal_tmp.stl"
    report0 = validate_dirs_logr(dirs, logr0, target_faces, path)
    if report0 is None:
        raise RuntimeError("baseline face count mismatch")
    c0 = counts(report0)
    best_logr = logr0.copy()
    best = c0
    scale = 0.01
    for step in range(steps):
        trial = best_logr + scale * rng.standard_normal(len(logr0))
        report = validate_dirs_logr(dirs, trial, target_faces, path)
        if report is None:
            continue
        c = counts(report)
        if not report.get("convex") or c["S"] != 1 or c["U"] != 1:
            continue
        if c["saddle"] < best["saddle"]:
            best = c
            best_logr = trial.copy()
            print(f"  step {step}: saddles {c['saddle']}", flush=True)
            if c["saddle"] == 0:
                break
        if step > 0 and step % 4000 == 0:
            scale *= 0.75
    out = OUT / f"strict_anneal_{target_faces}f.stl"
    report = validate_dirs_logr(dirs, best_logr, target_faces, out)
    row = {"target_faces": target_faces, "steps": steps, **counts(report), "stl": str(out)}
    row["strict_gomboc"] = (
        report
        and report.get("convex")
        and row["S"] == 1
        and row["U"] == 1
        and row["saddle"] == 0
        and report.get("passed")
    )
    return row


def radii_powell(dirs, logr0, target_faces: int, maxiter: int = 150):
    path = OUT / "_powell_tmp.stl"

    def objective(logr):
        report = validate_dirs_logr(dirs, logr, target_faces, path)
        if report is None:
            return 1e6
        c = counts(report)
        if not report.get("convex"):
            return 1e5
        if c["S"] != 1 or c["U"] != 1:
            return 2e4 + 100 * (abs(c["S"] - 1) + abs(c["U"] - 1))
        return 1000 * c["saddle"]

    res = minimize(objective, logr0, method="Powell", options={"maxiter": maxiter, "ftol": 1e-6})
    out = OUT / f"strict_powell_{target_faces}f.stl"
    report = validate_dirs_logr(dirs, res.x, target_faces, out)
    row = {"target_faces": target_faces, "cost": float(res.fun), **counts(report), "stl": str(out)}
    row["strict_gomboc"] = bool(
        report and report.get("passed") and row["saddle"] == 0 and row["S"] == 1 and row["U"] == 1
    )
    return row


def random_planes(n_planes: int, trials: int, max_faces: int, rng: np.random.Generator):
    path = OUT / "_pr.stl"
    best_strict = None
    best_weak = None
    for t in range(trials):
        dirs = rng.normal(size=(n_planes, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        offsets = rng.uniform(0.8, 1.3, size=n_planes)
        hs = np.column_stack([dirs, -offsets])
        try:
            inter = HalfspaceIntersection(hs, np.zeros(3))
        except Exception:
            continue
        verts = inter.intersections
        if len(verts) < 4:
            continue
        hull = ConvexHull(verts)
        nf = len(hull.simplices)
        if nf >= max_faces or nf < 20:
            continue
        write_hull_stl(verts, hull.simplices, path)
        report = validate_stl(str(path))
        c = counts(report)
        if not report.get("convex"):
            continue
        row = {"n_planes": n_planes, "trial": t, "faces": nf, **c}
        if c["passed"] and c["S"] == 1 and c["U"] == 1:
            if best_weak is None or c["saddle"] < best_weak["saddle"] or (
                c["saddle"] == best_weak["saddle"] and nf < best_weak["faces"]
            ):
                best_weak = row
            if c["saddle"] == 0:
                outp = OUT / f"plane_strict_{n_planes}_{nf}f.stl"
                write_hull_stl(verts, hull.simplices, outp)
                row["stl"] = str(outp)
                best_strict = row
                print("STRICT PLANE", row, flush=True)
                return best_strict
    return best_strict or best_weak


def main():
    print("80-face baseline", flush=True)
    d80, l80 = baseline_dirs_logr(STORE / "eighty_face_trial37.stl")
    r0 = validate_stl(str(STORE / "eighty_face_trial37.stl"))
    print("baseline", counts(r0), flush=True)
    eighty_anneal = anneal(d80, l80, 80, steps=25000, seed=11)
    eighty_powell = radii_powell(d80, l80, 80, maxiter=200)
    print("40-face plane seed", flush=True)
    plane_stl = OUT / "plane_14_365_40.stl"
    d40, l40 = baseline_dirs_logr(plane_stl)
    r_plane = validate_stl(str(plane_stl))
    print("plane40 baseline", counts(r_plane), flush=True)
    plane_anneal = anneal(d40, l40, 40, steps=12000, seed=13)
    plane_powell = radii_powell(d40, l40, 40, maxiter=200)
    rng = np.random.default_rng(2026)
    plane_random = [
        random_planes(n, 3500, 100, rng) for n in (12, 14, 15, 16, 18, 20)
    ]
    summary = {
        "eighty_anneal": eighty_anneal,
        "eighty_powell": eighty_powell,
        "plane40_anneal": plane_anneal,
        "plane40_powell": plane_powell,
        "plane_random": plane_random,
    }
    for k, row in summary.items():
        if isinstance(row, dict) and row.get("strict_gomboc"):
            print("FOUND STRICT", k, row)
    outp = OUT / "strict_continue_summary.json"
    outp.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()