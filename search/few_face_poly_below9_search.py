"""Search for support-test polyhedral gömböcs with fewer than 9 merged faces."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull, HalfspaceIntersection

from search.exact_polyhedral_equilibria import exact_polyhedral_report
from search.few_face_polyhedron_search import hull_mesh, write_hull_stl
from search.poly_strict_gomboc_render import height_metrics, render_views

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
RANGE_MIN = 0.10


def exact_cost(r: dict) -> float:
    if not r.get("convex"):
        return 1e6
    ex = r["support_counts"]
    cost = 15000.0 * ex["saddle"]
    cost += 500.0 * (abs(ex["S"] - 1) + abs(ex["U"] - 1))
    cost += 4000.0 * max(0.0, RANGE_MIN - r["range"])
    if r.get("poincare_hopf_S_minus_saddle_plus_U") != 2:
        return 1e6
    return cost


def planes_mesh(x, n):
    raw = x[: 3 * n].reshape(n, 3)
    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    normals = raw / np.maximum(norms, 1e-12)
    offsets = np.exp(x[3 * n :]) + 0.25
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


def recheck(stl: Path) -> dict:
    return exact_polyhedral_report(str(stl), range_min=RANGE_MIN)


def shape_metrics(report: dict) -> dict:
    from eval.mesh_io import load_triangles
    from eval.tolerances import scaled_tolerances
    from eval.topology import weld_mesh

    tris = load_triangles(str(report["path"]))
    welded = weld_mesh(tris, scaled_tolerances(tris.reshape(-1, 3))["weld"])
    hm = height_metrics(report, welded)
    com = np.asarray(report["com"], dtype=np.float64)
    rho = np.linalg.norm(welded.vertices - com, axis=1)
    cv = float(np.std(rho) / max(np.mean(rho), 1e-12))
    bb = welded.vertices.max(axis=0) - welded.vertices.min(axis=0)
    aspect = float(np.max(bb) / max(np.min(bb), 1e-12))
    spike_ratio = hm["unstable_vertex_distance_from_com"] / max(
        hm["com_height_above_stable_face"], 1e-9
    )
    return {
        **hm,
        "vertex_radius_cv": cv,
        "bbox_aspect": aspect,
        "spike_ratio": spike_ratio,
    }


def shape_class(metrics: dict) -> str:
    if metrics["spike_ratio"] >= 35.0 or metrics["bbox_aspect"] >= 2.8:
        return "spiky"
    if metrics["vertex_radius_cv"] <= 0.22 and metrics["spike_ratio"] <= 25.0:
        return "round"
    return "intermediate"


def save_strict(stl: Path, r: dict, tag: str, registry: list[dict]) -> None:
    mf = r["coplanar_merged_faces"]
    out = OUT / f"poly_strict_{mf}mf_{tag}.stl"
    out.write_bytes(stl.read_bytes())
    row = recheck(out)
    if not row["strict_poly_gomboc"]:
        print("recheck failed", out, row["support_counts"], flush=True)
        return
    sm = shape_metrics(row)
    row["stl"] = str(out)
    row["tag"] = tag
    row["shape_metrics"] = sm
    row["shape_class"] = shape_class(sm)
    registry.append(row)
    print(
        "STRICT",
        mf,
        "faces",
        row["support_counts"],
        "range",
        round(row["range"], 4),
        "class",
        row["shape_class"],
        tag,
        flush=True,
    )


def plane_sweeps(registry: list[dict], seeds: list[int]) -> None:
    for seed in seeds:
        for n_planes in (11, 12, 13, 14, 15, 16):
            path = OUT / f"_below9_plane_{n_planes}_{seed}.stl"
            bounds = [(-3.0, 3.0)] * (3 * n_planes) + [(-1.3, 0.8)] * n_planes
            best_r = None

            def objective(x, n=n_planes, p=path):
                nonlocal best_r
                mesh = planes_mesh(x, n)
                if mesh is None:
                    return 1e6
                write_hull_stl(mesh[0], mesh[1], p)
                r = recheck(p)
                cost = exact_cost(r) + 0.12 * r["coplanar_merged_faces"]
                if r["strict_poly_gomboc"] and (
                    best_r is None or r["coplanar_merged_faces"] < best_r["coplanar_merged_faces"]
                ):
                    best_r = r
                    save_strict(p, r, f"plane{n_planes}_s{seed}", registry)
                return float(cost)

            print(f"plane n={n_planes} seed={seed}", flush=True)
            differential_evolution(
                objective,
                bounds,
                seed=seed,
                maxiter=55,
                popsize=20,
                polish=True,
                mutation=(0.5, 1.2),
                recombination=0.85,
                workers=1,
                updating="immediate",
            )


def random_hulls(registry: list[dict], n_trials: int, seed: int, family: str) -> None:
    rng = np.random.default_rng(seed)
    path = OUT / "_below9_rand.stl"
    t0 = time.perf_counter()
    for trial in range(n_trials):
        nv = int(rng.integers(14, 48))
        dirs = rng.normal(size=(nv, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        if family == "spiky":
            axis = rng.normal(3)
            axis /= np.linalg.norm(axis)
            stretch = float(rng.uniform(1.8, 4.5))
            squeeze = float(rng.uniform(0.35, 0.85))
            w = 1.0 + (stretch - 1.0) * (dirs @ axis) ** 2
            w += squeeze - 1.0
            w = np.maximum(w, 0.15)
            pts = dirs * w[:, None]
            spike = rng.normal(3)
            spike /= np.linalg.norm(spike)
            pts += spike * float(rng.uniform(1.2, 3.5))
        else:
            r = 1.0 + float(rng.uniform(-0.12, 0.12)) * rng.standard_normal(nv)
            r = np.clip(r, 0.55, 1.35)
            pts = dirs * r[:, None]
        try:
            verts, faces = hull_mesh(pts)
        except Exception:
            continue
        write_hull_stl(verts, faces, path)
        r = recheck(path)
        mf = r["coplanar_merged_faces"]
        if not r["strict_poly_gomboc"] or mf > 12:
            continue
        if mf >= 9 and exact_cost(r) > 2000:
            continue
        save_strict(path, r, f"{family}_t{trial}", registry)
        if trial and trial % 400 == 0:
            print(f"{family} {trial}/{n_trials} {time.perf_counter()-t0:.0f}s", flush=True)


def archive_representatives(registry: list[dict]) -> dict:
    strict = [r for r in registry if r.get("strict_poly_gomboc")]
    if not strict:
        return {"lowest_faces": None, "representatives": {}}
    strict.sort(key=lambda r: r["coplanar_merged_faces"])
    lowest = strict[0]
    by_class: dict[str, dict] = {}
    for r in strict:
        cls = r.get("shape_class") or shape_class(r["shape_metrics"])
        if cls in ("intermediate",):
            continue
        cur = by_class.get(cls)
        if cur is None or r["coplanar_merged_faces"] < cur["coplanar_merged_faces"]:
            by_class[cls] = r
    for cls, r in by_class.items():
        if cls not in by_class:
            continue
    if "spiky" not in by_class:
        spiky_cands = sorted(
            [r for r in strict if (r.get("shape_class") or "") == "spiky"]
            or [r for r in strict if r["shape_metrics"]["spike_ratio"] >= 30],
            key=lambda r: -r["shape_metrics"]["spike_ratio"],
        )
        if spiky_cands:
            by_class["spiky"] = spiky_cands[0]
    if "round" not in by_class:
        round_cands = sorted(
            [r for r in strict if (r.get("shape_class") or "") == "round"]
            or strict,
            key=lambda r: r["shape_metrics"]["vertex_radius_cv"],
        )
        if round_cands:
            by_class["round"] = round_cands[0]

    renders = {}
    for key, r in [("lowest", lowest), *[(c, by_class[c]) for c in sorted(by_class)]]:
        stl = Path(r["stl"])
        name = f"poly-{key}-{r['coplanar_merged_faces']}mf"
        media_stl = MEDIA / f"{name}.stl"
        media_stl.write_bytes(stl.read_bytes())
        r2 = recheck(media_stl)
        views = render_views(media_stl, r2, MEDIA, basename=name)
        renders[key] = {"stl": str(media_stl), "views": views, "recheck": r2}

    return {
        "lowest_faces": lowest["coplanar_merged_faces"],
        "lowest": {k: lowest[k] for k in ("stl", "support_counts", "range", "shape_class") if k in lowest}
        | {"shape_metrics": lowest["shape_metrics"], "recheck_support": recheck(Path(lowest["stl"]))["support_counts"]},
        "all_strict": [
            {
                "stl": r["stl"],
                "faces": r["coplanar_merged_faces"],
                "range": r["range"],
                "class": r.get("shape_class"),
                "spike_ratio": r["shape_metrics"]["spike_ratio"],
            }
            for r in strict
        ],
        "representatives": {
            cls: {
                "stl": r["stl"],
                "coplanar_merged_faces": r["coplanar_merged_faces"],
                "range": r["range"],
                "support_counts": r["support_counts"],
                "shape_class": r.get("shape_class"),
                "com_height_above_stable_face": r["shape_metrics"]["com_height_above_stable_face"],
                "spike_ratio": r["shape_metrics"]["spike_ratio"],
                "vertex_radius_cv": r["shape_metrics"]["vertex_radius_cv"],
            }
            for cls, r in by_class.items()
        },
        "renders": renders,
    }


def main():
    registry: list[dict] = []
    plane_sweeps(registry, seeds=[8040, 9127, 12028, 42])
    random_hulls(registry, n_trials=2500, seed=2801, family="spiky")
    random_hulls(registry, n_trials=2500, seed=2802, family="round")
    summary = archive_representatives(registry)
    summary["success_test"] = recheck.__doc__
    summary["n_strict_found"] = len([r for r in registry if r.get("strict_poly_gomboc")])
    out = OUT / "poly_below9_search.json"
    out.write_text(json.dumps(summary, indent=2, default=str))
    print("WROTE", out, flush=True)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()