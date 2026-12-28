"""Search low-face convex polyhedra with eval.validator (mesh checker).

Polyhedra are plain convex hull meshes; no support-function certificate is attempted.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from bodies.mesh_radial import write_stl
from eval.validator import validate_stl

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
RNG = np.random.default_rng(8040)

FACE_MIN = 80
FACE_MAX = 900


def counts(report):
    clusters = report.get("clustered_equilibria") or []
    return {
        "passed": bool(report["passed"]),
        "convex": report.get("convex"),
        "S": sum(c["type"] == "stable" for c in clusters),
        "U": sum(c["type"] == "unstable" for c in clusters),
        "saddle": sum(c["type"] == "saddle" for c in clusters),
        "reasons": report.get("reasons") or [],
    }


def hull_mesh(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hull = ConvexHull(points)
    return points, hull.simplices.astype(np.int32)


def write_hull_stl(points, faces, path: Path):
    write_stl(str(path), points.astype(np.float64), faces)


def random_asymmetric_hull(n_vertices: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Vertices on directions with multiplicative radius noise (breaks symmetry)."""
    dirs = RNG.normal(size=(n_vertices, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    # Asymmetric harmonics on radius
    theta = np.arctan2(dirs[:, 1], dirs[:, 0])
    polar = np.arcsin(np.clip(dirs[:, 2], -1, 1))
    r = (
        1.0
        + 0.08 * np.sin(polar) * np.cos(theta)
        + 0.05 * np.sin(3 * polar) * np.sin(2 * theta)
        + 0.03 * np.cos(4 * theta)
    )
    points = dirs * r[:, None]
    verts, faces = hull_mesh(points)
    return verts, faces, len(faces)


def subsample_certified_hull(seed_points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    idx = RNG.choice(len(seed_points), size=min(k, len(seed_points)), replace=False)
    pts = seed_points[idx]
    return hull_mesh(pts) + (len(ConvexHull(pts).simplices),)


def search_random(n_trials: int = 4000):
    best = []
    t0 = time.perf_counter()
    for trial in range(n_trials):
        nv = int(RNG.integers(24, 121))
        verts, faces, nf = random_asymmetric_hull(nv)
        if nf < FACE_MIN or nf > FACE_MAX:
            continue
        path = OUT / f"rand_{trial}_{nf}.stl"
        OUT.mkdir(parents=True, exist_ok=True)
        write_hull_stl(verts, faces, path)
        report = validate_stl(str(path))
        row = {"kind": "random_hull", "trial": trial, "n_vertices": nv, "faces": nf, **counts(report)}
        if row["passed"]:
            best.append(row)
            if row["saddle"] == 0:
                print("PASS strict random", row, flush=True)
            else:
                print("PASS random (has saddles)", row["faces"], row["saddle"], flush=True)
        path.unlink(missing_ok=True)
        if trial and trial % 500 == 0:
            print(f"random trials {trial}/{n_trials} elapsed {time.perf_counter()-t0:.0f}s", flush=True)
    return best


def search_seed_hulls():
    """Deliberate low-face hulls of small vertex sets (icosahedron perturbations, etc.)."""
    from analytic.split_helix_search import intersection_body, surface_cloud

    body = intersection_body()
    dense = surface_cloud(body, n_polar=48, n_azimuth=96)
    results = []
    for k in range(12, 80, 2):
        idx = np.linspace(0, len(dense) - 1, k, dtype=int)
        pts = dense[idx].copy()
        # jitter one pole direction to break symmetry
        pts[0] *= 1.07
        hull = ConvexHull(pts)
        nf = len(hull.simplices)
        if nf < FACE_MIN or nf > FACE_MAX:
            continue
        path = OUT / f"seed_k{k}_f{nf}.stl"
        OUT.mkdir(parents=True, exist_ok=True)
        write_hull_stl(pts, hull.simplices, path)
        report = validate_stl(str(path))
        row = {"kind": "certified_subsample_hull", "k": k, "faces": nf, **counts(report)}
        results.append(row)
        if report["passed"]:
            print("PASS seed", row, flush=True)
    return results


def platonic_perturbations():
    """Regular icosahedron / subdivided tetra with asymmetric stretch."""
    phi = (1 + 5**0.5) / 2
    icos = np.array(
        [
            (-1, phi, 0),
            (1, phi, 0),
            (-1, -phi, 0),
            (1, -phi, 0),
            (0, -1, phi),
            (0, 1, phi),
            (0, -1, -phi),
            (0, 1, -phi),
            (phi, 0, -1),
            (phi, 0, 1),
            (-phi, 0, -1),
            (-phi, 0, 1),
        ],
        dtype=np.float64,
    )
    icos /= np.linalg.norm(icos, axis=1, keepdims=True)
    results = []
    for sx, sy, sz in ((1.05, 0.97, 1.02), (1.08, 1.0, 0.95), (1.1, 0.9, 1.05)):
        pts = icos * np.array([sx, sy, sz])
        pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
        pts *= 1.0 + 0.04 * pts[:, 2:3]
        hull = ConvexHull(pts)
        nf = len(hull.simplices)
        path = OUT / f"icos_{sx}_{sy}_{sz}.stl"
        OUT.mkdir(parents=True, exist_ok=True)
        write_hull_stl(pts, hull.simplices, path)
        report = validate_stl(str(path))
        row = {"kind": "icos_perturb", "faces": nf, "stretch": [sx, sy, sz], **counts(report)}
        results.append(row)
        print("icos", row, flush=True)
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "face_band": [FACE_MIN, FACE_MAX],
        "checker": "eval.validator.validate_stl",
        "platonic": platonic_perturbations(),
        "seed_hulls": search_seed_hulls(),
        "random_passes": search_random(2500),
    }
    passes = [
        r
        for group in (summary["platonic"], summary["seed_hulls"], summary["random_passes"])
        for r in group
        if r.get("passed")
    ]
    strict = [r for r in passes if r.get("saddle") == 0]
    summary["pass_count"] = len(passes)
    summary["strict_pass_count"] = len(strict)
    summary["fewest_passing_faces"] = min((r["faces"] for r in passes), default=None)
    summary["fewest_strict_faces"] = min((r["faces"] for r in strict), default=None)
    out_path = OUT / "polyhedron_search_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", out_path, "passes", len(passes), "fewest", summary["fewest_passing_faces"], flush=True)


if __name__ == "__main__":
    main()