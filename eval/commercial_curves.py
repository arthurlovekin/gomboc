"""Measure crest, split, plan, and side curves on a gömböc STL mesh.

These curves are defined from the mesh geometry only. They do not assume any
analytic gömböc parameterization. ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from eval.geometry import face_normals, mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from eval.tolerances import scaled_tolerances


def _rotation_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation mapping unit vector a to unit vector b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-12:
        return np.eye(3)
    if c < -1.0 + 1e-12:
        helper = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v = np.cross(a, helper)
        v = v / np.linalg.norm(v)
        # 180 degree rotation
        return 2.0 * np.outer(v, v) - np.eye(3)
    skew = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + skew + skew @ skew / (1.0 + c)


def sample_surface_points(triangles: np.ndarray, count: int = 24_000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    triangles = np.asarray(triangles, dtype=np.float64)
    areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1) * 0.5
    probs = areas / areas.sum()
    picks = rng.choice(len(triangles), size=count, p=probs)
    u = rng.random(count)
    v = rng.random(count)
    mask = u + v > 1.0
    u[mask] = 1.0 - u[mask]
    v[mask] = 1.0 - v[mask]
    w = 1.0 - u - v
    tri = triangles[picks]
    return u[:, None] * tri[:, 0] + v[:, None] * tri[:, 1] + w[:, None] * tri[:, 2]


def _extrema_directions(points: np.ndarray, com: np.ndarray, n_bins: int = 360):
    stable_dirs = []
    unstable_dirs = []
    rho = np.linalg.norm(points - com, axis=1)
    for percentile, bucket in ((5, stable_dirs), (95, unstable_dirs)):
        cutoff = np.percentile(rho, percentile)
        if percentile < 50:
            subset = points[rho <= cutoff]
        else:
            subset = points[rho >= cutoff]
        for p in subset:
            d = p - com
            n = np.linalg.norm(d)
            if n > 0:
                bucket.append(d / n)
    stable = np.median(np.vstack(stable_dirs), axis=0)
    unstable = np.median(np.vstack(unstable_dirs), axis=0)
    return stable / np.linalg.norm(stable), unstable / np.linalg.norm(unstable)


def orient_stable_down(triangles: np.ndarray, com: np.ndarray):
    points = sample_surface_points(triangles, count=16_000)
    stable, unstable = _extrema_directions(points, com)
    rot = _rotation_align(unstable, np.array([0.0, 0.0, 1.0]))
    stable_rot = rot @ stable
    yaw = np.arctan2(stable_rot[1], stable_rot[0])
    cz, sz = np.cos(-yaw), np.sin(-yaw)
    ryaw = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    rot = ryaw @ rot
    meta = {
        "stable_direction_original": stable.tolist(),
        "unstable_direction_original": unstable.tolist(),
        "unstable_up_axis": [0.0, 0.0, 1.0],
    }
    return rot, meta


def normalize_body_points(points: np.ndarray, com: np.ndarray, rot: np.ndarray):
    centered = (points - com) @ rot.T
    scale = np.linalg.norm(centered, axis=1).max()
    return centered / scale, float(scale)


def spherical_from_com(points: np.ndarray):
    rho = np.linalg.norm(points, axis=1)
    polars = np.arccos(np.clip(points[:, 2] / np.maximum(rho, 1e-15), -1.0, 1.0))
    thetas = np.arctan2(points[:, 1], points[:, 0])
    return rho, thetas, polars


def measure_crest_path(points: np.ndarray, n_polar: int = 90, polar_max: float | None = None):
    """Ridge: at each polar angle, the azimuth where COM-radius is maximal."""
    rho, thetas, polars = spherical_from_com(points)
    if polar_max is None:
        polar_max = float(np.quantile(polars, 0.45))
    polar_bins = np.linspace(1e-3, polar_max, n_polar)
    path = []
    for polar in polar_bins:
        band = polars < polar + (polar_bins[1] - polar_bins[0]) * 0.6
        if not np.any(band):
            continue
        subset_theta = thetas[band]
        subset_rho = rho[band]
        order = np.argsort(subset_theta)
        subset_theta = subset_theta[order]
        subset_rho = subset_rho[order]
        # unwrap for local max search
        extended_theta = np.concatenate([subset_theta - 2 * np.pi, subset_theta, subset_theta + 2 * np.pi])
        extended_rho = np.concatenate([subset_rho, subset_rho, subset_rho])
        peaks = []
        for i in range(1, len(extended_theta) - 1):
            if extended_rho[i] >= extended_rho[i - 1] and extended_rho[i] >= extended_rho[i + 1]:
                peaks.append((extended_rho[i], extended_theta[i] % (2 * np.pi)))
        if not peaks:
            continue
        best_rho, best_theta = max(peaks)
        sin_p, cos_p = np.sin(polar), np.cos(polar)
        path.append(
            {
                "polar": float(polar),
                "theta": float(best_theta),
                "rho": float(best_rho),
                "xyz": [float(cos_p * np.cos(best_theta)), float(cos_p * np.sin(best_theta)), float(sin_p)],
            }
        )
    apex = max(path, key=lambda row: row["rho"]) if path else None
    return {"samples": path, "apex": apex, "polar_max": polar_max}


def measure_split(points: np.ndarray, welded_vertices: np.ndarray, welded_faces: np.ndarray, sharp_deg: float = 25.0):
    """Split point from sharp-edge junctions on the upper cap."""
    verts = welded_vertices
    faces = welded_faces
    edge_faces = {}
    for fi, face in enumerate(faces):
        for i in range(3):
            e = tuple(sorted((int(face[i]), int(face[(i + 1) % 3]))))
            edge_faces.setdefault(e, []).append(fi)
    class _Mesh:
        pass

    mesh = _Mesh()
    mesh.vertices = verts
    mesh.faces = faces
    mesh.edge_faces = np.full((0, 2), -1, dtype=np.int64)
    normals = face_normals(mesh)
    # vertex -> sharp edge count
    sharp_at = {}
    for e, flist in edge_faces.items():
        if len(flist) != 2:
            continue
        n0, n1 = normals[flist[0]], normals[flist[1]]
        ang = np.degrees(np.arccos(np.clip(np.dot(n0, n1), -1.0, 1.0)))
        if ang < sharp_deg:
            continue
        for vtx in e:
            sharp_at[vtx] = sharp_at.get(vtx, 0) + 1
    candidates = []
    for vtx, degree in sharp_at.items():
        if degree >= 3:
            p = verts[vtx]
            candidates.append((float(p[2]), degree, float(np.linalg.norm(p[:2])), vtx, p))
    candidates.sort(reverse=True)
    split = None
    branch_dirs = []
    if candidates:
        z, degree, rxy, vtx, p = candidates[0]
        split = {"xyz": p.tolist(), "sharp_edge_degree": degree, "vertex_index": int(vtx)}
        pcom = np.asarray(p)
        for e, flist in edge_faces.items():
            if vtx not in e or len(flist) != 2:
                continue
            n0, n1 = normals[flist[0]], normals[flist[1]]
            ang = np.degrees(np.arccos(np.clip(np.dot(n0, n1), -1.0, 1.0)))
            if ang < sharp_deg:
                continue
            other = e[0] if e[1] == vtx else e[1]
            d = verts[other] - pcom
            n = np.linalg.norm(d)
            if n > 1e-9:
                branch_dirs.append(d / n)
    # crest multi-peak split (mesh samples): polar band near apex
    rho, thetas, polars = spherical_from_com(points)
    apex_band = polars < np.quantile(polars, 0.12)
    crest_split = None
    if np.sum(apex_band) > 30:
        t = thetas[apex_band]
        r = rho[apex_band]
        hist, edges = np.histogram(t, bins=36, weights=r)
        peak_bins = [i for i in range(1, len(hist) - 1) if hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] > 0.9 * hist.max()]
        crest_split = {
            "local_theta_peak_count": len(peak_bins),
            "theta_peak_bins": peak_bins,
        }
    return {
        "sharp_junction": split,
        "branch_direction_count": len(branch_dirs),
        "crest_theta_peak_count": None if crest_split is None else crest_split["local_theta_peak_count"],
        "crest_split": crest_split,
    }


def measure_plan_outline(points: np.ndarray, n_theta: int = 180):
    """Top view (+z): radial envelope versus azimuth."""
    xy = points[:, :2]
    rho = np.linalg.norm(xy, axis=1)
    theta = np.arctan2(points[:, 1], points[:, 0])
    bins = np.linspace(-np.pi, np.pi, n_theta + 1)
    outline = []
    for i in range(n_theta):
        lo, hi = bins[i], bins[i + 1]
        mask = (theta >= lo) & (theta < hi)
        if not np.any(mask):
            continue
        outline.append(
            {
                "theta": float(0.5 * (lo + hi)),
                "radius_xy": float(np.max(rho[mask])),
            }
        )
    hull = ConvexHull(xy)
    hull_vertices = xy[hull.vertices]
    return {"polar_samples": outline, "convex_hull_xy": hull_vertices.tolist()}


def measure_side_profile(points: np.ndarray, n_z: int = 160):
    """Silhouette in the plane y=0 (symmetry cut): width versus z."""
    z = points[:, 2]
    width = np.abs(points[:, 1])
    radial = np.sqrt(points[:, 0] ** 2 + points[:, 1] ** 2)
    bins = np.linspace(z.min(), z.max(), n_z + 1)
    profile = []
    for i in range(n_z):
        lo, hi = bins[i], bins[i + 1]
        mask = (z >= lo) & (z < hi)
        if not np.any(mask):
            continue
        profile.append(
            {
                "z": float(0.5 * (lo + hi)),
                "width_y": float(np.max(width[mask])),
                "radius_axial": float(np.max(radial[mask])),
            }
        )
    return profile


def measure_mesh_curves(path: str | Path, *, surface_count: int = 24_000) -> dict:
    triangles = load_triangles(str(path))
    volume, com = mass_properties(triangles)
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    rot, orient = orient_stable_down(triangles, com)
    welded_centered = (welded.vertices - com) @ rot.T
    welded_scale = welded_centered / np.linalg.norm(welded_centered, axis=1).max()
    welded.vertices = welded.vertices  # keep original; use transformed copies
    surf = sample_surface_points(triangles, count=surface_count)
    surf_norm, scale = normalize_body_points(surf, com, rot)
    crest = measure_crest_path(surf_norm)
    split = measure_split(surf_norm, welded_scale, welded.faces)
    plan = measure_plan_outline(surf_norm)
    side = measure_side_profile(surf_norm)
    return {
        "path": str(path),
        "volume": volume,
        "com_original": com.tolist(),
        "scale_to_unit_max_rho": scale,
        "orientation": orient,
        "crest_path": crest,
        "split": split,
        "plan_outline": plan,
        "side_profile": side,
    }


def curve_distance(reference: dict, candidate: dict) -> dict:
    """RMSE distances between named curves on unit-normalized oriented meshes."""

    def side_rmse():
        a = reference["side_profile"]
        b = candidate["side_profile"]
        za = np.array([row["z"] for row in a])
        zb = np.array([row["z"] for row in b])
        zmin, zmax = max(za.min(), zb.min()), min(za.max(), zb.max())
        grid = np.linspace(zmin, zmax, 120)
        wa = np.interp(grid, za, np.array([row["width_y"] for row in a]))
        wb = np.interp(grid, zb, np.array([row["width_y"] for row in b]))
        ra = np.interp(grid, za, np.array([row["radius_axial"] for row in a]))
        rb = np.interp(grid, zb, np.array([row["radius_axial"] for row in b]))
        return {
            "side_width_y": float(np.sqrt(np.mean((wa - wb) ** 2))),
            "side_radius_axial": float(np.sqrt(np.mean((ra - rb) ** 2))),
        }

    def plan_rmse():
        a = reference["plan_outline"]["polar_samples"]
        b = candidate["plan_outline"]["polar_samples"]
        ta = np.array([row["theta"] for row in a])
        tb = np.array([row["theta"] for row in b])
        ra = np.array([row["radius_xy"] for row in a])
        rb = np.array([row["radius_xy"] for row in b])
        grid = np.linspace(-np.pi, np.pi, 120)
        ia = np.interp(grid, ta, ra, period=2 * np.pi)
        ib = np.interp(grid, tb, rb, period=2 * np.pi)
        return float(np.sqrt(np.mean((ia - ib) ** 2)))

    def crest_rmse():
        a = reference["crest_path"]["samples"]
        b = candidate["crest_path"]["samples"]
        if not a or not b:
            return None
        pa = np.array([row["polar"] for row in a])
        pb = np.array([row["polar"] for row in b])
        pmin, pmax = max(pa.min(), pb.min()), min(pa.max(), pb.max())
        grid = np.linspace(pmin, pmax, 80)
        ra = np.interp(grid, pa, np.array([row["rho"] for row in a]))
        rb = np.interp(grid, pb, np.array([row["rho"] for row in b]))
        xyz_a = np.vstack([np.interp(grid, pa, np.array([row["xyz"][k] for row in a])) for k in range(3)]).T
        xyz_b = np.vstack([np.interp(grid, pb, np.array([row["xyz"][k] for row in b])) for k in range(3)]).T
        return {
            "crest_rho": float(np.sqrt(np.mean((ra - rb) ** 2))),
            "crest_xyz": float(np.sqrt(np.mean(np.sum((xyz_a - xyz_b) ** 2, axis=1)))),
        }

    def split_distance():
        ref = reference["split"].get("sharp_junction")
        cand = candidate["split"].get("sharp_junction")
        if ref and cand:
            da = np.linalg.norm(np.array(ref["xyz"]) - np.array(cand["xyz"]))
        else:
            da = None
        apex_a = reference["crest_path"].get("apex")
        apex_b = candidate["crest_path"].get("apex")
        db = None
        if apex_a and apex_b:
            db = float(np.linalg.norm(np.array(apex_a["xyz"]) - np.array(apex_b["xyz"])))
        return {"sharp_junction_xyz": da, "crest_apex_xyz": db}

    side = side_rmse()
    crest = crest_rmse()
    plan = plan_rmse()
    split = split_distance()
    parts = [side["side_width_y"], side["side_radius_axial"], plan]
    if crest:
        parts.extend([crest["crest_rho"], crest["crest_xyz"]])
    silhouette_parts = [side["side_width_y"], side["side_radius_axial"], plan]
    silhouette = float(np.sqrt(np.mean(np.square(silhouette_parts))))
    if split["crest_apex_xyz"] is not None:
        parts.append(split["crest_apex_xyz"])
    combined = float(np.sqrt(np.mean(np.square(parts))))
    return {
        "side": side,
        "plan_radius_xy": plan,
        "crest": crest,
        "split": split,
        "silhouette_rmse": silhouette,
        "combined_rmse": combined,
    }


def main():
    root = Path(__file__).resolve().parents[1]
    out = {}
    for name in ("gomboc_binary.stl", "gomboc_binary_hull.stl"):
        path = root / "eval" / "stl" / name
        out[name] = measure_mesh_curves(path)
    path = root / "analytic" / "certified" / "popularized" / "mesh_reference_curves.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()