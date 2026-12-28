"""Search true convex polyhedron gömböcs (mesh equilibria only, not edge-hull).

Success: eval.validator mesh, S=1, U=1, saddle=0, no degenerate raw contacts,
COM radius range >= 0.10, convex watertight. Face count uses coplanar merge.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull, HalfspaceIntersection

from eval.contacts import _coplanar_face_groups
from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh
from eval.validator import validate_stl
from search.few_face_polyhedron_search import counts, random_asymmetric_hull, write_hull_stl
import search.few_face_polyhedron_search as mod

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
RANGE_MIN = 0.10


def mesh_range_and_faces(stl_path: str) -> dict:
    tris = load_triangles(stl_path)
    prelim = scaled_tolerances(tris.reshape(-1, 3))
    welded = weld_mesh(tris, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    normals = face_normals(welded)
    groups = _coplanar_face_groups(welded, normals, scaled["contact"])
    com = np.asarray(validate_stl(stl_path)["com"], dtype=np.float64)
    rho = np.linalg.norm(welded.vertices - com, axis=1)
    rmax = float(rho.max())
    rmin = float(rho.min())
    return {
        "raw_triangles": int(welded.faces.shape[0]),
        "coplanar_merged_faces": int(len(groups)),
        "range": float((rmax - rmin) / rmax) if rmax > 0 else 0.0,
        "vertices": int(len(welded.vertices)),
    }


def degenerate_count(report: dict) -> int:
    return sum(1 for c in report.get("raw_contacts") or [] if c.get("degenerate"))


def poly_gomboc_metrics(report: dict, stl_path: str) -> dict:
    geo = mesh_range_and_faces(stl_path)
    c = counts(report)
    deg = degenerate_count(report)
    strict = bool(
        report.get("convex")
        and report.get("watertight")
        and c["S"] == 1
        and c["U"] == 1
        and c["saddle"] == 0
        and deg == 0
        and geo["range"] >= RANGE_MIN
    )
    return {
        **c,
        **geo,
        "degenerate_contacts": deg,
        "strict_poly_gomboc": strict,
        "validator_passed": bool(report.get("passed")),
    }


def render_stable_down(stl_path: Path, report: dict, png_path: Path, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tris = load_triangles(str(stl_path))
    welded = weld_mesh(tris, scaled_tolerances(tris.reshape(-1, 3))["weld"])
    com = np.asarray(report["com"], dtype=np.float64)
    stable_pt = unstable_pt = None
    for cl in report.get("clustered_equilibria") or []:
        pt = np.asarray(cl.get("representative") or cl.get("point"), dtype=np.float64)
        if cl["type"] == "stable":
            stable_pt = pt
        elif cl["type"] == "unstable":
            unstable_pt = pt
    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_subplot(111, projection="3d")
    polys = Poly3DCollection(welded.vertices[welded.faces], alpha=0.9, linewidths=0.2, edgecolor="#222")
    polys.set_facecolor("#9ecae1")
    ax.add_collection3d(polys)
    if stable_pt is not None:
        ax.scatter(*stable_pt, c="green", s=160, depthshade=False, zorder=5)
    if unstable_pt is not None:
        ax.scatter(*unstable_pt, c="red", s=140, marker="^", depthshade=False, zorder=5)
    if stable_pt is not None:
        view = stable_pt - com
        ax.view_init(elev=18, azim=float(np.degrees(np.arctan2(view[1], view[0]))))
    ax.set_title(title)
    ax.set_box_aspect([1, 1, 1])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def audit_paths(paths: list[Path]) -> list[dict]:
    rows = []
    for p in paths:
        if not p.is_file():
            continue
        r = validate_stl(str(p))
        m = poly_gomboc_metrics(r, str(p))
        rows.append({"path": str(p), **m})
    return sorted(rows, key=lambda x: (not x["strict_poly_gomboc"], x["coplanar_merged_faces"], x["saddle"]))


def planes_mesh(x, n):
    raw = x[: 3 * n].reshape(n, 3)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    normals = raw / np.maximum(norms, 1e-12)
    offsets = np.exp(x[3 * n :]) + 0.3
    hs = np.column_stack([normals, -offsets])
    try:
        inter = HalfspaceIntersection(hs, np.zeros(3))
    except Exception:
        return None
    verts = inter.intersections
    if len(verts) < 4:
        return None
    hull = ConvexHull(verts)
    return verts, hull.simplices


def plane_de_bounded(n_planes: int, maxiter: int = 35, seed: int = 8041) -> dict | None:
    path = OUT / f"_poly_plane_{n_planes}.stl"
    dim = 4 * n_planes
    bounds = [(-2.5, 2.5)] * (3 * n_planes) + [(-1.2, 1.0)] * n_planes
    best = None

    def objective(x):
        nonlocal best
        mesh = planes_mesh(x, n_planes)
        if mesh is None:
            return 1e6
        verts, faces = mesh
        write_hull_stl(verts, faces, path)
        report = validate_stl(str(path))
        m = poly_gomboc_metrics(report, str(path))
        cost = (
            8000 * m["saddle"]
            + 400 * (abs(m["S"] - 1) + abs(m["U"] - 1))
            + 3000 * max(0.0, RANGE_MIN - m["range"])
            + 500 * m["degenerate_contacts"]
        )
        if not report.get("convex"):
            cost += 1e5
        row = {"method": "plane_de", "n_planes": n_planes, **m}
        if best is None or (m["saddle"], -m["range"], m["coplanar_merged_faces"]) < (
            best["saddle"],
            -best["range"],
            best["coplanar_merged_faces"],
        ):
            out = OUT / f"poly_plane_{n_planes}_{m['coplanar_merged_faces']}f.stl"
            write_hull_stl(verts, faces, out)
            best = {**row, "stl": str(out), "_report": report}
            if m["strict_poly_gomboc"]:
                print("STRICT PLANE", row, flush=True)
        return cost + 0.03 * m["coplanar_merged_faces"]

    differential_evolution(objective, bounds, seed=seed, maxiter=maxiter, popsize=14, polish=True)
    return best


def random_hull_bounded(n_trials: int = 2500, seed: int = 8042) -> dict | None:
    rng = np.random.default_rng(seed)
    mod.RNG = rng
    path = OUT / "_poly_rand.stl"
    best = None
    t0 = time.perf_counter()
    for trial in range(n_trials):
        nv = int(rng.integers(18, 72))
        verts, faces, _ = random_asymmetric_hull(nv)
        write_hull_stl(verts, faces, path)
        report = validate_stl(str(path))
        m = poly_gomboc_metrics(report, str(path))
        if m["coplanar_merged_faces"] < 24 or m["coplanar_merged_faces"] > 120:
            continue
        row = {"method": "random_hull", "trial": trial, "n_vertices": nv, **m}
        if best is None or (not row["strict_poly_gomboc"], row["saddle"], row["coplanar_merged_faces"]) < (
            not best["strict_poly_gomboc"],
            best["saddle"],
            best["coplanar_merged_faces"],
        ):
            out = OUT / f"poly_rand_best_{m['coplanar_merged_faces']}f_s{m['saddle']}.stl"
            write_hull_stl(verts, faces, out)
            best = {**row, "stl": str(out), "_report": report}
            if m["strict_poly_gomboc"]:
                print("STRICT RANDOM", row, flush=True)
                break
        if trial and trial % 500 == 0:
            print(f"random {trial}/{n_trials} {time.perf_counter()-t0:.0f}s best saddle={best and best['saddle']}", flush=True)
    return best


def eighty_face_refine(max_anneal: int = 12000, de_iter: int = 40) -> dict | None:
    from search.few_face_remove_last_saddle import trial37_dirs_logr, evaluate

    dirs, logr0 = trial37_dirs_logr()
    path = OUT / "_poly_80_refine.stl"
    bounds = [(-0.32, 0.32)] * len(logr0)

    def objective(logr):
        report, c = evaluate(logr, dirs, path)
        if report is None:
            return 1e6
        m = poly_gomboc_metrics(report, str(path))
        return (
            9000 * m["saddle"]
            + 300 * (abs(m["S"] - 1) + abs(m["U"] - 1))
            + 4000 * max(0.0, RANGE_MIN - m["range"])
            + 400 * m["degenerate_contacts"]
        )

    rng = np.random.default_rng(8043)
    best_logr = logr0.copy()
    _, c0 = evaluate(logr0, dirs, path)
    report0 = validate_stl(str(path))
    best_m = poly_gomboc_metrics(report0, str(path))
    scale = 0.01
    for step in range(max_anneal):
        trial = best_logr + scale * rng.standard_normal(len(logr0))
        report, _ = evaluate(trial, dirs, path)
        if report is None:
            continue
        m = poly_gomboc_metrics(report, str(path))
        if m["saddle"] < best_m["saddle"] or (
            m["saddle"] == best_m["saddle"] and m["range"] > best_m["range"]
        ):
            best_m, best_logr = m, trial.copy()
            if step % 500 == 0:
                print("80f anneal", step, m, flush=True)
            if m["strict_poly_gomboc"]:
                break
        if step % 4000 == 3999:
            scale *= 0.85

    de = differential_evolution(
        objective, bounds, seed=8043, maxiter=de_iter, popsize=10, polish=True, x0=best_logr
    )
    report, _ = evaluate(de.x, dirs, OUT / "poly_80_de.stl")
    m = poly_gomboc_metrics(report, str(OUT / "poly_80_de.stl"))
    out = OUT / f"poly_80_refine_s{m['saddle']}.stl"
    evaluate(de.x, dirs, out)
    return {"method": "eighty_refine", **m, "stl": str(out), "_report": report}


def main():
    known = list(OUT.glob("plane_de_*.stl")) + [
        OUT / "eighty_face_trial37.stl",
        MEDIA / "eighty_face_trial37_optimized.stl",
        OUT / "strict_powell_80f_vertices.stl",
    ]
    audited = audit_paths(known)
    planes = [plane_de_bounded(n, maxiter=32, seed=8040 + n) for n in (18, 19, 20, 21, 22, 24)]
    planes = [p for p in planes if p]
    rand_best = random_hull_bounded(2000)
    eighty = eighty_face_refine(max_anneal=8000, de_iter=35)
    candidates = audited + [{k: v for k, v in (p or {}).items() if k != "_report"} for p in planes if p]
    if rand_best:
        candidates.append({k: v for k, v in rand_best.items() if k != "_report"})
    if eighty:
        candidates.append({k: v for k, v in eighty.items() if k != "_report"})

    strict = [c for c in candidates if c.get("strict_poly_gomboc")]
    near = sorted(
        [c for c in candidates if not c.get("strict_poly_gomboc") and c.get("convex")],
        key=lambda x: (
            x.get("saddle", 99),
            abs(x.get("S", 0) - 1) + abs(x.get("U", 0) - 1),
            x.get("degenerate_contacts", 99),
            x.get("coplanar_merged_faces", 999),
        ),
    )
    upper = min((c["coplanar_merged_faces"] for c in strict), default=None)
    best_strict = min(strict, key=lambda x: x["coplanar_merged_faces"]) if strict else None
    best_near = near[0] if near else None

    if best_strict:
        stl = Path(best_strict["stl"])
        r = validate_stl(str(stl))
        render_stable_down(
            stl,
            r,
            MEDIA / f"poly-gomboc-{best_strict['coplanar_merged_faces']}f.png",
            f"strict poly gömböc {best_strict['coplanar_merged_faces']} faces range={best_strict['range']:.3f}",
        )
        r2 = validate_stl(str(stl))
        poly_gomboc_metrics(r2, str(stl))

    summary = {
        "goal": "convex polyhedron S=1 U=1 saddle=0 degenerate=0 range>=0.10 (coplanar face count)",
        "range_min": RANGE_MIN,
        "upper_bound_faces": upper,
        "best_strict": best_strict,
        "best_near_miss": best_near,
        "audited_known": audited,
        "note": "eval.validator passed does not require saddle=0; strict_poly_gomboc does.",
    }
    path = OUT / "poly_gomboc_search.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()