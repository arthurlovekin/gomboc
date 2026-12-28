"""Remove last saddles from best plane / 80-face near misses (exact equilibrium test)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution, minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection

from search.exact_polyhedral_equilibria import exact_polyhedral_report
from search.few_face_polyhedron_search import counts, random_asymmetric_hull, write_hull_stl
from search.few_face_remove_last_saddle import trial37_dirs_logr, evaluate
import search.few_face_polyhedron_search as mod

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
RANGE_MIN = 0.10


def metrics_from_stl(stl_path: Path) -> dict:
    r = exact_polyhedral_report(str(stl_path), range_min=RANGE_MIN)
    return r


def exact_cost(r: dict) -> float:
    if not r.get("convex"):
        return 1e6
    ex = r["exact_classified"]
    cost = 12000.0 * ex["saddle"]
    cost += 400.0 * (abs(ex["S"] - 1) + abs(ex["U"] - 1))
    cost += 3500.0 * max(0.0, RANGE_MIN - r["range"])
    if r.get("poincare_hopf_S_minus_saddle_plus_U") != 2:
        cost += 9000.0
    cost += 6000.0 * float(r.get("max_equilibrium_mesh_error") or 0.0)
    return cost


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


def plane_hunt(n_planes: int = 17, maxiter: int = 48, seed: int = 17028) -> dict | None:
    path = OUT / f"_saddle_plane_{n_planes}.stl"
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
        r = metrics_from_stl(path)
        cost = exact_cost(r) + 0.04 * r["coplanar_merged_faces"]
        if best is None or exact_cost(r) < exact_cost(best):
            out = OUT / f"poly_saddle_plane{n_planes}_{r['coplanar_merged_faces']}mf.stl"
            write_hull_stl(verts, faces, out)
            best = {**r, "stl": str(out), "method": f"plane_de_n{n_planes}"}
            if r["strict_poly_gomboc"]:
                print("STRICT PLANE", r["exact_classified"], r["coplanar_merged_faces"], flush=True)
        return cost

    print(f"plane_de n={n_planes} begin", flush=True)
    res = differential_evolution(
        objective, bounds, seed=seed, maxiter=maxiter, popsize=18, polish=True
    )
    print(f"plane_de n={n_planes} done fun={res.fun}", flush=True)
    return best


def eighty_hunt(max_anneal: int = 15000, de_iter: int = 55) -> dict | None:
    dirs, logr0 = trial37_dirs_logr()
    path = OUT / "_saddle_80.stl"
    bounds = [(-0.32, 0.32)] * len(logr0)
    best_logr = logr0.copy()
    _, c0 = evaluate(logr0, dirs, path)
    best_r = metrics_from_stl(path)

    def objective(logr):
        report, c = evaluate(logr, dirs, path)
        if report is None or c.get("faces") != 80:
            return 1e6
        return exact_cost(metrics_from_stl(path))

    rng = np.random.default_rng(8028)
    scale = 0.009
    t0 = time.perf_counter()
    for step in range(max_anneal):
        trial = best_logr + scale * rng.standard_normal(len(logr0))
        report, c = evaluate(trial, dirs, path)
        if report is None or c.get("faces") != 80:
            continue
        r = metrics_from_stl(path)
        if exact_cost(r) < exact_cost(best_r):
            best_r, best_logr = r, trial.copy()
            if step % 400 == 0:
                print(f"80f anneal {step}", r["exact_classified"], flush=True)
            if r["strict_poly_gomboc"]:
                break
        if step % 5000 == 4999:
            scale *= 0.85
    print(f"80f anneal {max_anneal} elapsed {time.perf_counter()-t0:.0f}s", flush=True)

    de = differential_evolution(
        objective, bounds, seed=8028, maxiter=de_iter, popsize=12, polish=True, x0=best_logr
    )
    evaluate(de.x, dirs, OUT / "poly_saddle_80_de.stl")
    r = metrics_from_stl(OUT / "poly_saddle_80_de.stl")
    out = OUT / f"poly_saddle_80_{r['exact_classified']['saddle']}sad.stl"
    evaluate(de.x, dirs, out)
    r = metrics_from_stl(out)
    return {**r, "stl": str(out), "method": "eighty_refine"}


def random_hunt(n_trials: int = 1200, seed: int = 2828) -> dict | None:
    rng = np.random.default_rng(seed)
    mod.RNG = rng
    path = OUT / "_saddle_rand.stl"
    best = None
    t0 = time.perf_counter()
    for trial in range(n_trials):
        nv = int(rng.integers(20, 70))
        verts, faces, _ = random_asymmetric_hull(nv)
        write_hull_stl(verts, faces, path)
        r = metrics_from_stl(path)
        if r["coplanar_merged_faces"] < 8 or r["coplanar_merged_faces"] > 100:
            continue
        if best is None or exact_cost(r) < exact_cost(best):
            out = OUT / f"poly_saddle_rand_{r['coplanar_merged_faces']}mf_{r['exact_classified']['saddle']}s.stl"
            write_hull_stl(verts, faces, out)
            best = {**r, "stl": str(out), "method": "random", "trial": trial}
            if r["strict_poly_gomboc"]:
                print("STRICT RAND", r, flush=True)
                break
        if trial and trial % 300 == 0:
            ec = best["exact_classified"] if best else None
            print(f"random {trial}/{n_trials} {time.perf_counter()-t0:.0f}s best {ec}", flush=True)
    return best


def render_strict(stl: Path, r: dict, png: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    from eval.mesh_io import load_triangles
    from eval.tolerances import scaled_tolerances
    from eval.topology import weld_mesh

    tris = load_triangles(str(stl))
    welded = weld_mesh(tris, scaled_tolerances(tris.reshape(-1, 3))["weld"])
    com = np.asarray(r["com"], dtype=np.float64)
    stable_pt = unstable_pt = None
    for row in r.get("per_equilibrium") or []:
        pt = np.asarray(row["point"], dtype=np.float64)
        if row["classified"] == "stable":
            stable_pt = pt
        elif row["classified"] == "unstable":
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
    sc = r["support_counts"]
    title = (
        f"support-test gömböc S={sc['S']} U={sc['U']} saddle={sc['saddle']} "
        f"{r['coplanar_merged_faces']} merged faces range={r['range']:.3f}"
    )
    ax.set_title(title)
    ax.set_box_aspect([1, 1, 1])
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    baseline_plane = metrics_from_stl(OUT / "plane_de_17_28f.stl")
    baseline_80 = metrics_from_stl(OUT / "eighty_face_trial37_optimized.stl")

    plane_best = plane_hunt(17, maxiter=48)
    plane_alt = plane_hunt(19, maxiter=40, seed=19028)
    eighty_best = eighty_hunt()
    rand_best = random_hunt(1200)

    candidates = [baseline_plane, baseline_80]
    for row in (plane_best, plane_alt, eighty_best, rand_best):
        if row:
            candidates.append(row)

    strict = [c for c in candidates if c.get("strict_poly_gomboc")]
    ranked = sorted(candidates, key=lambda c: exact_cost(c))
    best_strict = min(strict, key=lambda c: c["coplanar_merged_faces"]) if strict else None

    if best_strict:
        stl = Path(best_strict["stl"])
        canonical = OUT / f"poly_strict_gomboc_{best_strict['coplanar_merged_faces']}mf.stl"
        if stl.is_file() and stl.resolve() != canonical.resolve():
            canonical.write_bytes(stl.read_bytes())
        stl = canonical
        best_strict["stl"] = str(canonical)
        best_strict["path"] = str(canonical)
        render_strict(
            stl, best_strict, MEDIA / f"poly-gomboc-support-{best_strict['coplanar_merged_faces']}mf.png"
        )
        best_strict["recheck"] = metrics_from_stl(stl)

    summary = {
        "success_test": exact_polyhedral_report.__doc__,
        "range_min": RANGE_MIN,
        "plane_de_17_28f_baseline_exact": baseline_plane,
        "eighty_baseline_exact": baseline_80,
        "upper_bound_faces": min((c["coplanar_merged_faces"] for c in strict), default=None),
        "best_strict": best_strict,
        "best_overall_exact_cost": {k: ranked[0][k] for k in ranked[0] if k != "per_contact"} if ranked else None,
        "all_ranked_heads": [
            {
                "stl": c.get("stl"),
                "method": c.get("method"),
                "coplanar_merged_faces": c["coplanar_merged_faces"],
                "exact_classified": c["exact_classified"],
                "strict": c["strict_poly_gomboc"],
            }
            for c in ranked[:8]
        ],
    }
    out_path = OUT / "poly_gomboc_search.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print("WROTE", out_path, flush=True)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()