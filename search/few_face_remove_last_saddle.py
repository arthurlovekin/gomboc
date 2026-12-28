"""Try to remove the last saddle cluster on 80-face trial-37 hull (43 vertices)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial import ConvexHull

from eval.validator import validate_stl
from search.few_face_polyhedron_search import counts, random_asymmetric_hull, write_hull_stl
import search.few_face_polyhedron_search as mod

OUT = Path(__file__).resolve().parents[1] / "results/few_face_polyhedra"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def trial37_dirs_logr() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(8040)
    for trial in range(38):
        nv = int(rng.integers(24, 121))
        mod.RNG = rng
        if trial < 37:
            random_asymmetric_hull(nv)
            continue
        verts, _, _ = random_asymmetric_hull(nv)
        center = verts.mean(0)
        dirs = verts - center
        radii = np.linalg.norm(dirs, axis=1)
        dirs = dirs / radii[:, None]
        return dirs, np.log(radii)
    raise RuntimeError("trial 37 missing")


def evaluate(logr, dirs, path: Path) -> tuple[dict | None, dict]:
    points = dirs * np.exp(logr)[:, None]
    try:
        hull = ConvexHull(points)
    except Exception:
        return None, {"faces": -1}
    if len(hull.simplices) != 80:
        return None, {"faces": len(hull.simplices)}
    write_hull_stl(points, hull.simplices, path)
    report = validate_stl(str(path))
    return report, {"faces": 80, **counts(report)}


def main():
    dirs, logr0 = trial37_dirs_logr()
    path = OUT / "_last_saddle.stl"
    start_path = OUT / "strict_powell_80f_vertices.stl"

    def logr_from_hull_points(points: np.ndarray) -> np.ndarray:
        center = points.mean(0)
        logr = np.zeros(len(dirs))
        for i, d in enumerate(dirs):
            radii = points @ d
            logr[i] = np.log(max(float(radii.max()), 1e-9))
        return logr

    if start_path.is_file():
        report_start = validate_stl(str(start_path))
        print("start", counts(report_start), flush=True)
        pts = dirs * np.exp(logr0)[:, None]
        hull = ConvexHull(pts)
        logr_start = logr0.copy()
        _, c_h = evaluate(logr_start, dirs, path)
        # Powell optimum lives near logr0; recover from hull vertices of start STL
        from eval.mesh_io import load_triangles

        mesh_pts = np.unique(load_triangles(str(start_path)).reshape(-1, 3), axis=0)
        logr_start = logr_from_hull_points(mesh_pts)
        rep_fit, c_fit = evaluate(logr_start, dirs, path)
        if rep_fit is None or c_fit.get("S") != 1 or c_fit.get("U") != 1:
            logr_start = logr0.copy()
            rep_fit, c_fit = evaluate(logr_start, dirs, path)
    else:
        logr_start = logr0.copy()
        report_start = validate_stl(str(path))

    bounds = [(-0.32, 0.32)] * len(logr0)

    def objective(logr):
        report, c = evaluate(logr, dirs, path)
        if report is None:
            return 1e6
        if not report.get("convex"):
            return 1e5
        if c["S"] != 1 or c["U"] != 1:
            return 5e4 + 200 * (abs(c["S"] - 1) + abs(c["U"] - 1))
        return 5000 * c["saddle"]

    # Load best logr from strict_powell file via optimization from trial37 - use anneal from powell STl
    best_logr = logr_start.copy()
    best_c = counts(report_start)
    rng = np.random.default_rng(2027)
    scale = 0.008
    for step in range(80000):
        trial = best_logr + scale * rng.standard_normal(len(logr0))
        report, c = evaluate(trial, dirs, path)
        if report is None:
            continue
        if not report.get("convex") or c["S"] != 1 or c["U"] != 1:
            continue
        if c["saddle"] < best_c["saddle"]:
            best_c = c
            best_logr = trial.copy()
            print(f"anneal {step}", c, flush=True)
            if c["saddle"] == 0 and report.get("passed"):
                break
        if step % 10000 == 9999:
            scale *= 0.82

    res = minimize(objective, best_logr, method="Powell", options={"maxiter": 400, "ftol": 1e-8})
    report, c_final = evaluate(res.x, dirs, OUT / "eighty_face_strict_final.stl")
    print("powell", c_final, flush=True)

    de = differential_evolution(
        objective,
        bounds,
        seed=99,
        maxiter=60,
        popsize=12,
        polish=True,
        x0=best_logr,
    )
    report_de, c_de = evaluate(de.x, dirs, OUT / "eighty_face_strict_de2.stl")
    print("de", c_de, flush=True)

    evaluate(best_logr, dirs, OUT / "eighty_face_anneal_final.stl")
    candidates = [
        (c_final, OUT / "eighty_face_strict_final.stl"),
        (c_de, OUT / "eighty_face_strict_de2.stl"),
        (best_c, OUT / "eighty_face_anneal_final.stl"),
    ]
    winner = min(
        (
            (c, p)
            for c, p in candidates
            if isinstance(c, dict) and c.get("faces") == 80 and "saddle" in c
        ),
        key=lambda x: (x[0]["saddle"], x[0].get("S", 9) + x[0].get("U", 9)),
    )
    out_stl = MEDIA / "eighty_face_trial37_optimized.stl"
    out_stl.write_bytes(Path(winner[1]).read_bytes())
    report_w = validate_stl(str(out_stl))
    summary = {
        "winner": {**counts(report_w), "stl": str(out_stl), "passed": report_w.get("passed")},
        "anneal_best": best_c,
        "powell": c_final,
        "de": c_de,
        "support_function_edge_hull": "not applicable — requires analytic crease body + HullSupport, not a random convex hull",
        "support_function_vertex_hull": "not applicable — requires helix vertex-poke analytic body",
        "mesh_cert_with_saddle": "eval.validator passed allows saddle clusters; strict gömböc needs saddle=0; no repo checker certifies this polyhedron family",
    }
    (OUT / "last_saddle_search.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()