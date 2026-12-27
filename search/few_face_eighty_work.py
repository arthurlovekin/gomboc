"""Recover 80-face polyhedron (trial 37), render contacts, strict search, plane hull search."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, HalfspaceIntersection

from eval.validator import validate_stl
from search.few_face_polyhedron_search import (
    FACE_MAX,
    FACE_MIN,
    counts,
    hull_mesh,
    random_asymmetric_hull,
    write_hull_stl,
)

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
EIGHTY_SEED = 8040
EIGHTY_TRIAL = 37


def regenerate_eighty_face() -> tuple[Path, dict]:
    rng = np.random.default_rng(EIGHTY_SEED)
    import search.few_face_polyhedron_search as mod

    for trial in range(EIGHTY_TRIAL + 1):
        nv = int(rng.integers(24, 121))
        mod.RNG = rng
        verts, faces, nf = random_asymmetric_hull(nv)
        if trial != EIGHTY_TRIAL:
            continue
        path = OUT / "eighty_face_trial37.stl"
        OUT.mkdir(parents=True, exist_ok=True)
        write_hull_stl(verts, faces, path)
        report = validate_stl(str(path))
        row = {"trial": trial, "n_vertices": nv, "faces": nf, **counts(report)}
        return path, {"report": report, "meta": row}
    raise RuntimeError("trial 37 missing")


def cluster_points(report) -> dict[str, list[np.ndarray]]:
    out = {"stable": [], "unstable": [], "saddle": []}
    for cluster in report.get("clustered_equilibria") or []:
        pt = cluster.get("representative")
        if pt is None:
            continue
        out[cluster["type"]].append(np.asarray(pt, dtype=np.float64))
    return out


def render_eighty_face(stl_path: Path, report: dict, png_path: Path):
    from eval.mesh_io import load_triangles
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    tris = load_triangles(str(stl_path))
    pts = tris.reshape(-1, 3)
    contacts = cluster_points(report)
    stable = contacts["stable"][0] if contacts["stable"] else None
    unstable = contacts["unstable"][0] if contacts["unstable"] else None
    saddles = contacts["saddle"]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c="lightgray", s=3, alpha=0.35, depthshade=False)

    if stable is not None:
        ax.scatter(*stable, c="green", s=120, marker="o", label="stable", depthshade=False, zorder=5)
    if unstable is not None:
        ax.scatter(*unstable, c="red", s=120, marker="^", label="unstable", depthshade=False, zorder=5)
    for i, sad in enumerate(saddles):
        ax.scatter(*sad, c="orange", s=100, marker="x", label="saddle" if i == 0 else None, zorder=5)

    # View toward stable, with COM near origin
    com = np.asarray(report["com"], dtype=np.float64)
    if stable is not None:
        view = stable - com
        view = view / max(np.linalg.norm(view), 1e-12)
        ax.view_init(elev=20, azim=np.degrees(np.arctan2(view[1], view[0])))

    ax.set_title("80-face random hull (trial 37, seed 8040)\nGreen=stable, red=unstable, orange=saddles")
    ax.legend(loc="upper left")
    ax.set_box_aspect([1, 1, 1])
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return contacts


def strict_objective(params, base_dirs, face_count_penalty=0.0):
    """params: log-radius perturbations per base direction."""
    radii = np.exp(params)
    points = base_dirs * radii[:, None]
    try:
        hull = ConvexHull(points)
    except Exception:
        return 1e6
    nf = len(hull.simplices)
    if nf < 70 or nf > 95:
        return 1e5 + abs(nf - 80)
    path = OUT / "_opt_tmp.stl"
    write_hull_stl(points, hull.simplices, path)
    report = validate_stl(str(path))
    c = counts(report)
    if not report.get("convex"):
        return 5e5
    cost = 10.0 * abs(c["S"] - 1) + 10.0 * abs(c["U"] - 1) + 5.0 * c["saddle"]
    return cost + face_count_penalty * abs(nf - 80)


def optimize_strict_from_eighty(stl_path: Path) -> dict:
    from eval.mesh_io import load_triangles

    tris = load_triangles(str(stl_path))
    pts = np.unique(tris.reshape(-1, 3), axis=0)
    center = pts.mean(axis=0)
    dirs = pts - center
    norms = np.linalg.norm(dirs, axis=1, keepdims=True)
    dirs = dirs / np.maximum(norms, 1e-12)
    x0 = np.zeros(len(dirs))
    best = {"cost": 1e9}
    for _ in range(3):
        res = minimize(
            strict_objective,
            x0 + 0.02 * np.random.randn(len(x0)),
            args=(dirs,),
            method="Powell",
            options={"maxiter": 120, "ftol": 1e-4},
        )
        if res.fun < best["cost"]:
            radii = np.exp(res.x)
            points = dirs * radii[:, None]
            hull = ConvexHull(points)
            path = OUT / "eighty_face_strict_attempt.stl"
            write_hull_stl(points, hull.simplices, path)
            report = validate_stl(str(path))
            best = {"cost": float(res.fun), "path": str(path), **counts(report), "faces": len(hull.simplices)}
    return best


def planes_to_mesh(normals: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Halfspaces normals·x <= offsets (offsets > 0)."""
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


def search_plane_hulls(n_planes: int, n_trials: int, rng: np.random.Generator):
    results = []
    for trial in range(n_trials):
        dirs = rng.normal(size=(n_planes, 3))
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        offsets = rng.uniform(0.85, 1.25, size=n_planes)
        mesh = planes_to_mesh(dirs, offsets)
        if mesh is None:
            continue
        verts, faces = mesh
        nf = len(faces)
        if nf < 20 or nf > 200:
            continue
        path = OUT / f"plane_{n_planes}_{trial}_{nf}.stl"
        write_hull_stl(verts, faces, path)
        report = validate_stl(str(path))
        c = counts(report)
        row = {"n_planes": n_planes, "trial": trial, "faces": nf, **c}
        results.append(row)
        if c["passed"] and c["saddle"] == 0 and nf < 100:
            print("STRICT PLANE", row, flush=True)
    return results


def main():
    stl, bundle = regenerate_eighty_face()
    report = bundle["report"]
    png = MEDIA / "eighty-face-saddle.png"
    contacts = render_eighty_face(stl, report, png)
    opt = optimize_strict_from_eighty(stl)
    rng = np.random.default_rng(99)
    plane_results = []
    for npanes in (12, 14, 16, 18, 20):
        plane_results.extend(search_plane_hulls(npanes, 400, rng))
    strict_planes = [
        r
        for r in plane_results
        if r.get("passed") and r.get("saddle") == 0 and r.get("S") == 1 and r.get("U") == 1
    ]
    strict_planes_100 = [r for r in strict_planes if r["faces"] < 100]
    summary = {
        "eighty_face": {
            "regenerated_from_seed": EIGHTY_SEED,
            "trial": EIGHTY_TRIAL,
            "stl": str(stl),
            "note": "Original search did not persist STL; regenerated from RNG stream.",
            **bundle["meta"],
            "contacts": {k: [p.tolist() for p in v] for k, v in contacts.items()},
            "png": str(png),
        },
        "strict_optimize_80": opt,
        "plane_search": {
            "trials": len(plane_results),
            "strict_below_100": strict_planes_100[:10],
            "fewest_strict_faces": min((r["faces"] for r in strict_planes), default=None),
        },
    }
    out_json = OUT / "eighty_face_work_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()