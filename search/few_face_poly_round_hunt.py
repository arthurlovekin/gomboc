"""Focused hunt for rounder support gömböcs (near-sphere plane intersections)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution
from scipy.spatial import ConvexHull, HalfspaceIntersection

from search.exact_polyhedral_equilibria import exact_polyhedral_report
from search.few_face_poly_below9_search import (
    exact_cost,
    recheck,
    save_strict,
    shape_class,
    shape_metrics,
)
from search.few_face_polyhedron_search import write_hull_stl
from search.poly_strict_gomboc_render import render_views

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")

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


def round_planes_mesh(x, n):
    jitter = x[: 3 * n].reshape(n, 3) * 0.35
    dirs = np.vstack([ICO, -ICO])
    base = dirs[np.arange(n) % len(dirs)] + jitter
    normals = base / np.maximum(np.linalg.norm(base, axis=1, keepdims=True), 1e-12)
    offsets = np.exp(x[3 * n :]) * 0.25 + 0.85
    hs = np.column_stack([normals, -offsets])
    try:
        inter = HalfspaceIntersection(hs, np.zeros(3))
    except Exception:
        return None
    verts = inter.intersections
    if len(verts) < 4:
        return None
    return verts, ConvexHull(verts).simplices


def main():
    registry: list[dict] = []
    for seed in (4401, 4402, 4403):
        for n in (14, 15, 16, 18, 20):
            path = OUT / f"_round_plane_{n}_{seed}.stl"
            dim = 4 * n
            bounds = [(-1.0, 1.0)] * (3 * n) + [(-0.4, 0.5)] * n

            def objective(x, nn=n, p=path):
                mesh = round_planes_mesh(x, nn)
                if mesh is None:
                    return 1e6
                write_hull_stl(mesh[0], mesh[1], p)
                r = recheck(p)
                if r["strict_poly_gomboc"]:
                    sm = shape_metrics(r)
                    cls = shape_class(sm)
                    if cls == "round" or sm["vertex_radius_cv"] < 0.28:
                        save_strict(p, r, f"round{n}_s{seed}", registry)
                return float(exact_cost(r) + 0.08 * r["coplanar_merged_faces"])

            print("round plane", n, seed, flush=True)
            differential_evolution(
                objective,
                bounds,
                seed=seed,
                maxiter=45,
                popsize=16,
                polish=True,
                workers=1,
                updating="immediate",
            )

    round_strict = [
        r for r in registry if r.get("strict_poly_gomboc") and shape_class(r["shape_metrics"]) == "round"
    ]
    if not round_strict:
        round_strict = sorted(
            registry,
            key=lambda r: r["shape_metrics"]["vertex_radius_cv"],
        )[:3]

    best = min(round_strict, key=lambda r: r["shape_metrics"]["vertex_radius_cv"]) if round_strict else None
    if best:
        stl = Path(best["stl"])
        media_stl = MEDIA / f"poly-round-{best['coplanar_merged_faces']}mf.stl"
        media_stl.write_bytes(stl.read_bytes())
        r2 = recheck(media_stl)
        views = render_views(
            media_stl, r2, MEDIA, basename=f"poly-round-{best['coplanar_merged_faces']}mf"
        )
        best["media"] = {"stl": str(media_stl), "views": views}

    summary = {"best_round": best, "candidates": len(registry)}
    (OUT / "poly_round_hunt.json").write_text(json.dumps(summary, indent=2, default=str))
    print("WROTE round hunt", flush=True)


if __name__ == "__main__":
    main()