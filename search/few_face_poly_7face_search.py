"""Hunt 7 or fewer merged-face support gömböcs + near-spherical class."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull, HalfspaceIntersection

from search.exact_polyhedral_equilibria import exact_polyhedral_report
from search.few_face_poly_below9_search import exact_cost, shape_class, shape_metrics
from search.few_face_polyhedron_search import hull_mesh, write_hull_stl
from search.poly_strict_gomboc_render import render_views

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
RANGE_MIN = 0.10

ICO = np.array(
    [
        [0, 1, 1.618],
        [0, -1, 1.618],
        [0, 1, -1.618],
        [0, -1, -1.618],
        [1, 1.618, 0],
        [-1, 1.618, 0],
        [1, -1.618, 0],
        [-1, -1.618, 0],
        [1.618, 0, 1],
        [-1.618, 0, 1],
        [1.618, 0, -1],
        [-1.618, 0, -1],
    ],
    dtype=np.float64,
)
ICO /= np.linalg.norm(ICO, axis=1, keepdims=True)
DIRS = np.vstack([ICO, -ICO])


def planes_mesh(x, n):
    jitter = x[: 3 * n].reshape(n, 3) * 0.42
    normals = DIRS[np.arange(n) % len(DIRS)] + jitter
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    offsets = np.exp(x[3 * n :]) * 0.22 + 0.82
    hs = np.column_stack([normals, -offsets])
    try:
        inter = HalfspaceIntersection(hs, np.zeros(3))
    except Exception:
        return None
    verts = inter.intersections
    if len(verts) < 4:
        return None
    return verts, ConvexHull(verts).simplices


def is_spherical_class(sm: dict) -> bool:
    return (
        sm["vertex_radius_cv"] <= 0.20
        and sm["bbox_aspect"] <= 1.32
        and sm["spike_ratio"] <= 35.0
    )


def archive_candidate(stl: Path, r: dict, registry: list[dict], tag: str) -> None:
    mf = r["coplanar_merged_faces"]
    out = OUT / f"poly_strict_{mf}mf_{tag}.stl"
    if out.exists():
        return
    out.write_bytes(stl.read_bytes())
    r2 = exact_polyhedral_report(str(out), range_min=RANGE_MIN)
    if not r2["strict_poly_gomboc"]:
        return
    sm = shape_metrics(r2)
    cls = "spherical" if is_spherical_class(sm) else shape_class(sm)
    row = {**r2, "stl": str(out), "tag": tag, "shape_metrics": sm, "shape_class": cls}
    registry.append(row)
    print(
        "STRICT",
        mf,
        r2["support_counts"],
        "range",
        round(r2["range"], 4),
        cls,
        tag,
        flush=True,
    )


def plane_hunt(registry: list[dict], n_planes: int, seed: int, maxiter: int = 62) -> None:
    tmp = OUT / f"_7f_plane_{n_planes}_{seed}.stl"
    n = n_planes
    bounds = [(-1.2, 1.2)] * (3 * n) + [(-0.55, 0.45)] * n

    def objective(x):
        mesh = planes_mesh(x, n)
        if mesh is None:
            return 1e6
        write_hull_stl(mesh[0], mesh[1], tmp)
        r = exact_polyhedral_report(str(tmp), range_min=RANGE_MIN)
        if r["strict_poly_gomboc"] and r["coplanar_merged_faces"] <= 10:
            archive_candidate(tmp, r, registry, f"p{n_planes}_s{seed}")
        cost = exact_cost(r) + 0.25 * r["coplanar_merged_faces"]
        if r["coplanar_merged_faces"] > 10:
            cost += 8000.0
        return float(cost)

    print(f"7f plane n={n_planes} seed={seed}", flush=True)
    differential_evolution(
        objective,
        bounds,
        seed=seed,
        maxiter=maxiter,
        popsize=22,
        polish=True,
        workers=1,
    )


def sphere_hull_hunt(registry: list[dict], n_trials: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    tmp = OUT / "_7f_sphere.stl"
    for trial in range(n_trials):
        nv = int(rng.integers(24, 52))
        dirs = rng.normal(size=(nv, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        r_scale = 1.0 + rng.uniform(-0.07, 0.07) * rng.standard_normal(nv)
        pts = dirs * np.clip(r_scale, 0.82, 1.18)[:, None]
        try:
            verts, faces = hull_mesh(pts)
        except Exception:
            continue
        write_hull_stl(verts, faces, tmp)
        r = exact_polyhedral_report(str(tmp), range_min=RANGE_MIN)
        if not r["strict_poly_gomboc"]:
            continue
        sm = shape_metrics(r)
        if is_spherical_class(sm) or r["coplanar_merged_faces"] <= 8:
            archive_candidate(tmp, r, registry, f"sphere_t{trial}_s{seed}")
        if trial and trial % 500 == 0:
            print(f"sphere hull {trial}/{n_trials}", flush=True)


def publish_representatives(registry: list[dict]) -> dict:
    strict = [r for r in registry if r.get("strict_poly_gomboc")]
    if not strict:
        return {}
    strict.sort(key=lambda r: r["coplanar_merged_faces"])
    lowest = strict[0]
    spiky = max(
        strict,
        key=lambda r: r["shape_metrics"]["spike_ratio"],
    )
    spherical = None
    for r in strict:
        if r.get("shape_class") == "spherical" or is_spherical_class(r["shape_metrics"]):
            if spherical is None or r["shape_metrics"]["vertex_radius_cv"] < spherical["shape_metrics"]["vertex_radius_cv"]:
                spherical = r
    out = {"lowest_faces": lowest["coplanar_merged_faces"], "renders": {}}
    for label, row in (
        ("candidate-lowest", lowest),
        ("candidate-spiky", spiky),
        ("candidate-spherical", spherical),
    ):
        if row is None:
            continue
        stl = Path(row["stl"])
        base = f"poly-{label}-{row['coplanar_merged_faces']}mf"
        media_stl = MEDIA / f"{base}.stl"
        media_stl.write_bytes(stl.read_bytes())
        r2 = exact_polyhedral_report(str(media_stl), range_min=RANGE_MIN)
        out["renders"][label] = render_views(media_stl, r2, MEDIA, basename=base)
        out[label] = {
            "stl": str(media_stl),
            "recheck": r2["support_counts"],
            "faces": r2["coplanar_merged_faces"],
            "range": r2["range"],
            "com_height": row["shape_metrics"]["com_height_above_stable_face"],
            "class": row.get("shape_class"),
        }
    return out


def main():
    registry: list[dict] = []
    t0 = time.perf_counter()
    for seed in (701, 702, 703, 808, 9127):
        for n in (9, 10, 11, 12):
            plane_hunt(registry, n, seed)
    sphere_hull_hunt(registry, 3500, seed=701)
    summary = {
        "elapsed_s": time.perf_counter() - t0,
        "n_strict": len(registry),
        "strict_faces": sorted({r["coplanar_merged_faces"] for r in registry}),
        **publish_representatives(registry),
    }
    path = OUT / "poly_7face_search.json"
    path.write_text(json.dumps(summary, indent=2, default=str))
    print("WROTE", path, flush=True)


if __name__ == "__main__":
    main()