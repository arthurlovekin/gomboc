"""Measure crest, split, plan, and side curves on a gömböc STL mesh.

Orientation for the commercial scan uses the welded **vertex** ρ extrema on
``gomboc_binary.stl`` (stable and unstable nearly anti-parallel along ±Y in file
coordinates). The same rotation is applied to the convex hull mesh because hull
vertex extrema are not a stable/unstable pair. ``solved`` stays false.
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

_BINARY_ORIENTATION_CACHE: tuple[np.ndarray, dict] | None = None


def _rotation_align(a: np.ndarray, b: np.ndarray) -> np.ndarray:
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


def vertex_rho_extrema(welded_vertices: np.ndarray, com: np.ndarray):
    rho = np.linalg.norm(welded_vertices - com, axis=1)
    imin = int(np.argmin(rho))
    imax = int(np.argmax(rho))
    stable = welded_vertices[imin] - com
    unstable = welded_vertices[imax] - com
    stable = stable / np.linalg.norm(stable)
    unstable = unstable / np.linalg.norm(unstable)
    return stable, unstable, float(rho[imin]), float(rho[imax]), float(np.dot(stable, unstable))


def rotation_stable_down(stable: np.ndarray, unstable: np.ndarray):
    """Map stable contact direction to (0,0,-1) and unstable to (0,0,+1)."""
    rot = _rotation_align(stable, np.array([0.0, 0.0, -1.0]))
    unstable_rot = rot @ unstable
    yaw = np.arctan2(unstable_rot[1], unstable_rot[0])
    cz, sz = np.cos(-yaw), np.sin(-yaw)
    ryaw = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    rot = ryaw @ rot
    return rot


def reference_binary_orientation(root: Path | None = None):
    global _BINARY_ORIENTATION_CACHE
    if _BINARY_ORIENTATION_CACHE is not None:
        return _BINARY_ORIENTATION_CACHE
    root = Path(__file__).resolve().parents[1] if root is None else root
    path = root / "eval" / "stl" / "gomboc_binary.stl"
    triangles = load_triangles(str(path))
    _, com = mass_properties(triangles)
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    stable, unstable, rho_min, rho_max, align_dot = vertex_rho_extrema(welded.vertices, com)
    if align_dot > -0.85:
        raise RuntimeError("binary scan stable/unstable vertex directions are not opposite")
    rot = rotation_stable_down(stable, unstable)
    meta = {
        "method": "binary_welded_vertex_rho_extrema",
        "stable_direction_file": stable.tolist(),
        "unstable_direction_file": unstable.tolist(),
        "vertex_align_dot": align_dot,
        "rho_min": rho_min,
        "rho_max": rho_max,
        "stable_down_axis": [0.0, 0.0, -1.0],
        "unstable_up_axis": [0.0, 0.0, 1.0],
        "note": "Percentile rho clouds on the non-convex scan were not used.",
    }
    _BINARY_ORIENTATION_CACHE = (rot, meta)
    return _BINARY_ORIENTATION_CACHE


def normalize_body_points(points: np.ndarray, com: np.ndarray, rot: np.ndarray):
    centered = (points - com) @ rot.T
    scale = float(np.linalg.norm(centered, axis=1).max())
    return centered / scale, scale


def spherical_from_com(points: np.ndarray):
    rho = np.linalg.norm(points, axis=1)
    polars = np.arccos(np.clip(points[:, 2] / np.maximum(rho, 1e-15), -1.0, 1.0))
    thetas = np.arctan2(points[:, 1], points[:, 0])
    return rho, thetas, polars


def measure_crest_path(points: np.ndarray, n_polar: int = 72):
    """Upper-hemisphere ρ ridge with θ continuity (polar measured from +Z)."""
    rho, thetas, polars = spherical_from_com(points)
    upper = points[:, 2] > 0.02
    if not np.any(upper):
        return {"samples": [], "apex": None, "polar_max": 0.0}
    start = int(np.argmax(rho[upper]))
    upper_idx = np.flatnonzero(upper)
    start_global = upper_idx[start]
    prev_theta = float(thetas[start_global])
    polar_bins = np.linspace(float(polars[start_global]), 0.5 * np.pi - 0.02, n_polar)
    dp = polar_bins[1] - polar_bins[0] if len(polar_bins) > 1 else 0.05
    path = []
    for polar in polar_bins:
        band = upper & (polars >= polar - dp) & (polars <= polar + dp)
        if np.sum(band) < 8:
            continue
        cand_theta = thetas[band]
        cand_rho = rho[band]
        best_rho = -1.0
        best_theta = prev_theta
        for theta, val in zip(cand_theta, cand_rho):
            delta = (theta - prev_theta + np.pi) % (2 * np.pi) - np.pi
            theta_unwrap = prev_theta + delta
            if abs(delta) > 1.2:
                continue
            if float(val) > best_rho:
                best_rho = float(val)
                best_theta = float(theta_unwrap)
        if best_rho < 0:
            continue
        prev_theta = best_theta
        sin_p, cos_p = np.sin(polar), np.cos(polar)
        theta_pub = float((best_theta + np.pi) % (2 * np.pi) - np.pi)
        path.append(
            {
                "polar": float(polar),
                "theta": theta_pub,
                "rho": best_rho,
                "xyz": [float(sin_p * np.cos(theta_pub)), float(sin_p * np.sin(theta_pub)), float(cos_p)],
            }
        )
    apex = max(path, key=lambda row: row["rho"]) if path else None
    return {"samples": path, "apex": apex, "polar_max": 0.5 * np.pi - 0.02}


def classify_crest(path_samples: list[dict]):
    if len(path_samples) < 8:
        return {"kind": "insufficient", "slope_rad_per_rad": None, "r2": None}
    polars = np.array([row["polar"] for row in path_samples], dtype=np.float64)
    thetas = np.array([row["theta"] for row in path_samples], dtype=np.float64)
    thetas = np.unwrap(thetas)
    theta_range = float(np.max(thetas) - np.min(thetas))
    polar_range = float(np.max(polars) - np.min(polars))
    if polar_range < 0.05:
        return {"kind": "insufficient", "slope_rad_per_rad": None, "r2": None}
    A = np.vstack([polars, np.ones_like(polars)]).T
    coeff, *_ = np.linalg.lstsq(A, thetas, rcond=None)
    slope, intercept = float(coeff[0]), float(coeff[1])
    fit = slope * polars + intercept
    ss_res = float(np.sum((thetas - fit) ** 2))
    ss_tot = float(np.sum((thetas - np.mean(thetas)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    if theta_range < 0.35 and polar_range > 0.15:
        kind = "mostly_planar_ridge"
    elif r2 > 0.75 and abs(slope) > 0.8:
        kind = "helix"
    elif r2 > 0.5 and abs(slope) > 0.3:
        kind = "helical_trend"
    else:
        kind = "neither"
    return {
        "kind": kind,
        "slope_rad_per_rad": slope,
        "intercept": intercept,
        "r2": float(r2),
        "theta_range_rad": theta_range,
        "polar_range_rad": polar_range,
    }


def measure_split(points: np.ndarray, welded_vertices: np.ndarray, welded_faces: np.ndarray, sharp_deg: float = 25.0):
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
            candidates.append((float(p[2]), degree, vtx, p))
    candidates.sort(reverse=True)
    split = None
    if candidates:
        _, degree, vtx, p = candidates[0]
        split = {"xyz": p.tolist(), "sharp_edge_degree": degree, "vertex_index": int(vtx)}
    rho, thetas, polars = spherical_from_com(points)
    apex_band = (points[:, 2] > 0.55) & (polars < 0.45)
    crest_theta_peaks = None
    if np.sum(apex_band) > 30:
        hist, _ = np.histogram(thetas[apex_band], bins=36, weights=rho[apex_band])
        crest_theta_peaks = int(
            sum(
                1
                for i in range(1, len(hist) - 1)
                if hist[i] >= hist[i - 1] and hist[i] >= hist[i + 1] and hist[i] > 0.85 * hist.max()
            )
        )
    return {
        "sharp_junction": split,
        "crest_theta_peak_count": crest_theta_peaks,
        "four_way_split_measured": False,
    }


def measure_plan_outline(points: np.ndarray, n_theta: int = 180):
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
        outline.append({"theta": float(0.5 * (lo + hi)), "radius_xy": float(np.max(rho[mask]))})
    radii = np.array([row["radius_xy"] for row in outline])
    mean_r = float(np.mean(radii))
    ecc = float((radii.max() - radii.min()) / mean_r) if mean_r > 0 else 0.0
    stable_cap = points[:, 2] < -0.55
    cap_ecc = None
    if np.sum(stable_cap) > 50:
        xy_cap = points[stable_cap, :2]
        r_cap = np.linalg.norm(xy_cap, axis=1)
        cap_ecc = float((r_cap.max() - r_cap.min()) / max(np.mean(r_cap), 1e-9))
    return {
        "polar_samples": outline,
        "top_view_eccentricity": ecc,
        "stable_cap_eccentricity": cap_ecc,
        "top_view_note": "Orthographic envelope from +Z (unstable up); circular plan claim refers to stable rest.",
    }


def measure_side_profile(points: np.ndarray, n_z: int = 160):
    z = points[:, 2]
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
                "radius_axial": float(np.max(radial[mask])),
            }
        )
    return profile


def measure_mesh_curves(path: str | Path, *, surface_count: int = 24_000, rot: np.ndarray | None = None, orient_meta: dict | None = None):
    path = Path(path)
    root = Path(__file__).resolve().parents[1]
    triangles = load_triangles(str(path))
    volume, com = mass_properties(triangles)
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    if rot is None:
        rot, orient_meta = reference_binary_orientation(root)
    welded_centered = (welded.vertices - com) @ rot.T
    welded_scale = welded_centered / np.linalg.norm(welded_centered, axis=1).max()
    surf = sample_surface_points(triangles, count=surface_count)
    surf_norm, scale = normalize_body_points(surf, com, rot)
    crest = measure_crest_path(surf_norm)
    crest["classification"] = classify_crest(crest["samples"])
    split = measure_split(surf_norm, welded_scale, welded.faces)
    plan = measure_plan_outline(surf_norm)
    side = measure_side_profile(surf_norm)
    local_dot = None
    if path.name == "gomboc_binary.stl":
        _, _, _, _, local_dot = vertex_rho_extrema(welded.vertices, com)
    return {
        "path": str(path),
        "volume": volume,
        "com_original": com.tolist(),
        "scale_to_unit_max_rho": scale,
        "orientation": orient_meta,
        "local_vertex_extrema_dot": local_dot,
        "crest_path": crest,
        "split": split,
        "plan_outline": plan,
        "side_profile": side,
    }


def curve_distance(reference: dict, candidate: dict) -> dict:
    def side_rmse():
        a = reference["side_profile"]
        b = candidate["side_profile"]
        za = np.array([row["z"] for row in a])
        zb = np.array([row["z"] for row in b])
        zmin, zmax = max(za.min(), zb.min()), min(za.max(), zb.max())
        grid = np.linspace(zmin, zmax, 120)
        ra = np.interp(grid, za, np.array([row["radius_axial"] for row in a]))
        rb = np.interp(grid, zb, np.array([row["radius_axial"] for row in b]))
        return float(np.sqrt(np.mean((ra - rb) ** 2)))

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
        if pmax <= pmin:
            return None
        grid = np.linspace(pmin, pmax, 80)
        ra = np.interp(grid, pa, np.array([row["rho"] for row in a]))
        rb = np.interp(grid, pb, np.array([row["rho"] for row in b]))
        ta = np.unwrap(np.interp(grid, pa, np.array([row["theta"] for row in a])))
        tb = np.unwrap(np.interp(grid, pb, np.array([row["theta"] for row in b])))
        theta_rmse = float(np.sqrt(np.mean((ta - tb) ** 2)))
        return {"crest_rho": float(np.sqrt(np.mean((ra - rb) ** 2))), "crest_theta": theta_rmse}

    side = side_rmse()
    plan = plan_rmse()
    crest = crest_rmse()
    silhouette = float(np.sqrt(np.mean(np.square([side, plan]))))
    parts = [side, plan]
    if crest:
        parts.extend([crest["crest_rho"], crest["crest_theta"]])
    combined = float(np.sqrt(np.mean(np.square(parts))))
    return {
        "side_axial": side,
        "plan_radius_xy": plan,
        "crest": crest,
        "silhouette_rmse": silhouette,
        "combined_rmse": combined,
    }


def write_crest_plot(curves: dict, out_path: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, data, color in (
        ("binary", curves["gomboc_binary.stl"], "C0"),
        ("hull", curves["gomboc_binary_hull.stl"], "C1"),
    ):
        samples = data["crest_path"]["samples"]
        if not samples:
            continue
        polars = np.degrees([row["polar"] for row in samples])
        thetas = np.degrees(np.unwrap([row["theta"] for row in samples]))
        axes[0].plot(polars, thetas, ".-", label=label, color=color)
        cls = data["crest_path"]["classification"]
        if cls.get("slope_rad_per_rad") is not None:
            axes[0].set_title(f"{label}: {cls['kind']} slope={cls['slope_rad_per_rad']:.2f} r2={cls['r2']:.2f}")
    axes[0].set_xlabel("polar from +Z (deg)")
    axes[0].set_ylabel("crest azimuth (deg)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    for label, data, color in (
        ("binary", curves["gomboc_binary.stl"], "C0"),
        ("hull", curves["gomboc_binary_hull.stl"], "C1"),
    ):
        samples = data["crest_path"]["samples"]
        polars = [row["polar"] for row in samples]
        rhos = [row["rho"] for row in samples]
        axes[1].plot(polars, rhos, ".-", label=label, color=color)
        apex = data["crest_path"].get("apex")
        if apex:
            axes[1].scatter([apex["polar"]], [apex["rho"]], s=60, color=color)
    axes[1].set_xlabel("polar from +Z (rad)")
    axes[1].set_ylabel("crest rho")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def main():
    root = Path(__file__).resolve().parents[1]
    rot, orient_meta = reference_binary_orientation(root)
    out = {}
    for name in ("gomboc_binary.stl", "gomboc_binary_hull.stl"):
        out[name] = measure_mesh_curves(root / "eval" / "stl" / name, rot=rot, orient_meta=orient_meta)
    cert_dir = root / "analytic" / "certified" / "popularized"
    cert_dir.mkdir(parents=True, exist_ok=True)
    ref_path = cert_dir / "mesh_reference_curves.json"
    ref_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    media = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media/commercial_crest_theta_vs_polar.png")
    plot_path = write_crest_plot(out, media)
    if plot_path:
        out["crest_plot"] = plot_path
        ref_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(ref_path)


if __name__ == "__main__":
    main()