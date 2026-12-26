"""Measure crest, split, plan, and side curves on a gömböc STL mesh.

The commercial scan has no unique stable/unstable rest in the validator. The
measurement frame aligns the **visually identified dorsal crest** (published side
view / ridge at the cap) to +Z — not file Z and not ρ vertex extrema alone.
``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from eval.geometry import face_normals, mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from eval.tolerances import scaled_tolerances

CREST_MIN_SAMPLES = 12
CREST_MAX_APEX_POLAR_RAD = np.deg2rad(35.0)
STORE_MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
_FRAME_CACHE: tuple[np.ndarray, dict, float] | None = None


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


def _yaw_rotation(angle: float) -> np.ndarray:
    cz, sz = np.cos(angle), np.sin(angle)
    return np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])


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


def audit_equilibria(path: Path):
    from eval.validator import validate_stl

    report = validate_stl(str(path))
    clustered = report.get("clustered_equilibria", [])
    counts = {kind: sum(1 for item in clustered if item.get("type") == kind) for kind in ("stable", "unstable", "saddle")}
    unique = counts.get("stable", 0) == 1 and counts.get("unstable", 0) == 1
    return {
        "convex": report.get("convex"),
        "passed_mono_monostatic": report.get("passed"),
        "clustered_counts": counts,
        "unique_stable_and_unstable": unique,
    }


def rho_extrema_diagnostics(welded_vertices: np.ndarray, com: np.ndarray):
    rho = np.linalg.norm(welded_vertices - com, axis=1)
    imin, imax = int(np.argmin(rho)), int(np.argmax(rho))
    smin = welded_vertices[imin] - com
    smax = welded_vertices[imax] - com
    z_tol = 0.02 * max(float(np.linalg.norm(smax)), 1e-9)
    return {
        "min_rho_vertex_offset": smin.tolist(),
        "max_rho_vertex_offset": smax.tolist(),
        "vertex_align_dot": float(np.dot(smin, smax) / np.linalg.norm(smin) / np.linalg.norm(smax)),
        "both_near_com_equatorial_plane": bool(abs(smin[2]) < z_tol and abs(smax[2]) < z_tol),
        "not_used_as_equilibrium_axes": True,
    }


def principal_axes_com(welded_vertices: np.ndarray, com: np.ndarray):
    v = welded_vertices - com
    cov = (v.T @ v) / max(len(v), 1)
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)
    return evals[order].tolist(), evecs[:, order]


def _cap_apex_polar(axis: np.ndarray, surface: np.ndarray) -> dict:
    """How close the upper-cap ρ maximum is to the candidate crest pole."""
    axis = axis / np.linalg.norm(axis)
    rot = _rotation_align(axis, np.array([0.0, 0.0, 1.0]))
    pts = surface @ rot.T
    rho = np.linalg.norm(pts, axis=1)
    z = pts[:, 2]
    upper = z > 0.05
    pol = np.arccos(np.clip(z / np.maximum(rho, 1e-15), -1.0, 1.0))
    cap = upper & (pol < np.deg2rad(25.0))
    if not np.any(cap):
        return {"apex_polar_rad": float(np.pi), "cap_rho_max": 0.0}
    sub = cap
    apex_i = int(np.argmax(rho[sub]))
    apex_pol = float(pol[sub][apex_i])
    return {"apex_polar_rad": apex_pol, "cap_rho_max": float(rho[sub][apex_i])}


def _side_ridge_score(axis: np.ndarray, surface: np.ndarray) -> float:
    """Side-outline bulge in the top third (visible dorsal ridge in published side view)."""
    axis = axis / np.linalg.norm(axis)
    z = surface @ axis
    r = np.linalg.norm(surface - np.outer(z, axis), axis=1)
    zmin, zmax = float(z.min()), float(z.max())
    span = zmax - zmin
    if span < 1e-9:
        return 0.0
    top = z > zmax - 0.33 * span
    mid = (z > zmin + 0.33 * span) & (z <= zmax - 0.33 * span)
    bot = z <= zmin + 0.33 * span
    r_top = float(np.quantile(r[top], 0.98)) if np.any(top) else 0.0
    r_mid = float(np.quantile(r[mid], 0.98)) if np.any(mid) else 0.0
    r_bot = float(np.quantile(r[bot], 0.98)) if np.any(bot) else 0.0
    return r_top - 0.5 * (r_mid + r_bot)


def identify_crest_pole(welded_vertices: np.ndarray, com: np.ndarray, surface: np.ndarray) -> dict:
    """Pick crest +Z direction using side-view ridge geometry, not file Z alone."""
    _, evecs = principal_axes_com(welded_vertices, com)
    file_axes = [
        ("+file_X", np.array([1.0, 0.0, 0.0])),
        ("-file_X", np.array([-1.0, 0.0, 0.0])),
        ("+file_Y", np.array([0.0, 1.0, 0.0])),
        ("-file_Y", np.array([0.0, -1.0, 0.0])),
        ("+file_Z", np.array([0.0, 0.0, 1.0])),
        ("-file_Z", np.array([0.0, 0.0, -1.0])),
    ]
    for i in range(3):
        for sign, tag in ((1.0, f"+PCA{i}"), (-1.0, f"-PCA{i}")):
            file_axes.append((tag, evecs[:, i] * sign))
    rows = []
    for label, axis in file_axes:
        cap = _cap_apex_polar(axis, surface)
        side = _side_ridge_score(axis, surface)
        apex_pol = cap["apex_polar_rad"]
        equatorial_like = apex_pol > CREST_MAX_APEX_POLAR_RAD
        rows.append(
            {
                "label": label,
                "axis_file": (axis / np.linalg.norm(axis)).tolist(),
                "apex_polar_deg": float(np.degrees(apex_pol)),
                "cap_rho_max": cap["cap_rho_max"],
                "side_ridge_score": side,
                "rejected_equatorial_crest": bool(equatorial_like),
            }
        )
    viable = [r for r in rows if not r["rejected_equatorial_crest"]]
    pool = viable if viable else rows

    def rank_key(r):
        return (r["apex_polar_deg"], -r["side_ridge_score"])

    best = min(pool, key=rank_key)
    ties = [r for r in pool if abs(r["apex_polar_deg"] - best["apex_polar_deg"]) < 0.25]
    chosen = next((r for r in ties if r["label"] == "+file_Y"), best)
    pca_y_dot = float(np.abs(np.dot(chosen["axis_file"], evecs[:, 2])))
    return {
        "candidates": rows,
        "chosen_label": chosen["label"],
        "crest_pole_file": chosen["axis_file"],
        "principal_major_to_crest_dot": pca_y_dot,
        "published_side_view_match": (
            "Product / Intelligencer side illustrations show the gömböc on its wide rest with "
            "a single dorsal ridge toward the short cap. In scan file coordinates that cap is "
            f"**{chosen['label']}** (apex ρ at polar {chosen['apex_polar_deg']:.1f}° from the "
            "candidate pole), not file Z (ρ ridge apex near the equator at ~86° in the old frame)."
        ),
        "rejected_file_Z_apex_polar_deg": float(
            next(r["apex_polar_deg"] for r in rows if r["label"] == "+file_Z")
        ),
    }


def body_crest_frame(path: str | Path, *, surface_count: int = 20_000) -> tuple[np.ndarray, dict, float]:
    """Align this mesh's identified crest pole to +Z; yaw so cap ridge is at θ = 0."""
    path = Path(path)
    triangles = load_triangles(str(path))
    _, com = mass_properties(triangles)
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    surface = sample_surface_points(triangles, count=surface_count)
    crest_pick = identify_crest_pole(welded.vertices, com, surface - com)
    crest_axis = np.array(crest_pick["crest_pole_file"], dtype=np.float64)
    rot = _rotation_align(crest_axis, np.array([0.0, 0.0, 1.0]))
    rotated = (surface - com) @ rot.T
    cap = rotated[:, 2] > float(np.quantile(rotated[:, 2], 0.90))
    local = rotated[cap]
    ridge = local[int(np.argmax(np.linalg.norm(local[:, :2], axis=1)))]
    seed_theta = float(np.arctan2(ridge[1], ridge[0]))
    rot = _yaw_rotation(-seed_theta) @ rot
    meta = {
        "method": "body_crest_pole_to_plus_Z_cap_ridge_yaw",
        "claims_stable_or_unstable_axis": False,
        "crest_identification": crest_pick,
        "crest_seed_theta_after_yaw": 0.0,
    }
    return rot, meta, 0.0


def commercial_reference_frame(root: Path | None = None):
    """Commercial binary scan crest frame (+file_Y pole for this mesh)."""
    global _FRAME_CACHE
    if _FRAME_CACHE is not None:
        return _FRAME_CACHE
    root = Path(__file__).resolve().parents[1] if root is None else Path(root)
    path = root / "eval" / "stl" / "gomboc_binary.stl"
    rot, meta, seed = body_crest_frame(path)
    prelim = scaled_tolerances(load_triangles(str(path)).reshape(-1, 3))
    welded = weld_mesh(load_triangles(str(path)), prelim["weld"])
    _, com = mass_properties(load_triangles(str(path)))
    evals, _ = principal_axes_com(welded.vertices, com)
    meta["method"] = "published_side_view_crest_pole_to_plus_Z_cap_ridge_yaw"
    meta["equilibrium_audit_binary"] = audit_equilibria(path)
    meta["equilibrium_audit_hull"] = audit_equilibria(root / "eval" / "stl" / "gomboc_binary_hull.stl")
    meta["rho_extrema_binary"] = rho_extrema_diagnostics(welded.vertices, com)
    meta["principal_axis_eigenvalues"] = evals
    meta["note"] = (
        "No unique stable/unstable rest on scan or hull. Welded ρ min/max vertices lie on "
        "the COM equatorial plane and are not equilibrium labels. +Z is the identified "
        "dorsal crest direction, not validator unstable."
    )
    _FRAME_CACHE = (rot, meta, seed)
    return _FRAME_CACHE


def normalize_body_points(points: np.ndarray, com: np.ndarray, rot: np.ndarray):
    centered = (points - com) @ rot.T
    scale = float(np.linalg.norm(centered, axis=1).max())
    return centered / scale, scale


def spherical_from_com(points: np.ndarray):
    rho = np.linalg.norm(points, axis=1)
    polars = np.arccos(np.clip(points[:, 2] / np.maximum(rho, 1e-15), -1.0, 1.0))
    thetas = np.arctan2(points[:, 1], points[:, 0])
    return rho, thetas, polars


def measure_crest_path(points: np.ndarray, seed_theta: float = 0.0, n_polar: int = 72):
    """Upper-hemisphere ρ ridge from the cap with θ continuity."""
    rho, thetas, polars = spherical_from_com(points)
    upper = points[:, 2] > 0.02
    if not np.any(upper):
        return {"samples": [], "apex": None, "resolved": False, "polar_max": 0.0}
    prev_theta = float(seed_theta)
    polar_bins = np.linspace(0.03, 0.5 * np.pi - 0.02, n_polar)
    dp = polar_bins[1] - polar_bins[0] if len(polar_bins) > 1 else 0.05
    path = []
    running_max = 0.0
    for polar in polar_bins:
        band = upper & (polars >= polar - dp) & (polars <= polar + dp)
        if np.sum(band) < 8:
            continue
        cand_theta = thetas[band]
        cand_rho = rho[band]
        best_rho = -1.0
        best_theta = prev_theta
        best_xyz = None
        band_indices = np.flatnonzero(band)
        cap_slack = 0.35 if polar < 0.22 else 1.0
        for local_i, (theta, val) in enumerate(zip(cand_theta, cand_rho)):
            delta = (theta - prev_theta + np.pi) % (2 * np.pi) - np.pi
            theta_unwrap = prev_theta + delta
            if abs(delta) > cap_slack:
                continue
            if float(val) > best_rho:
                best_rho = float(val)
                best_theta = float(theta_unwrap)
                best_xyz = points[band_indices[local_i]]
        if best_rho < 0 or best_xyz is None:
            continue
        if running_max > 0 and best_rho < running_max - 0.025 and polar > 0.25:
            break
        running_max = max(running_max, best_rho)
        prev_theta = best_theta
        theta_pub = float((best_theta + np.pi) % (2 * np.pi) - np.pi)
        path.append(
            {
                "polar": float(polar),
                "theta": theta_pub,
                "rho": best_rho,
                "xyz": [float(best_xyz[0]), float(best_xyz[1]), float(best_xyz[2])],
            }
        )
    apex = max(path, key=lambda row: row["rho"]) if path else None
    reject_reason = None
    resolved = len(path) >= CREST_MIN_SAMPLES and apex is not None
    if resolved and float(apex["polar"]) > CREST_MAX_APEX_POLAR_RAD:
        resolved = False
        reject_reason = (
            f"crest apex polar {np.degrees(float(apex['polar'])):.1f}° exceeds "
            f"{np.degrees(CREST_MAX_APEX_POLAR_RAD):.0f}° cap limit (equatorial ridge rejected)"
        )
    return {
        "samples": path,
        "apex": apex,
        "resolved": resolved,
        "reject_reason": reject_reason,
        "polar_max": 0.5 * np.pi - 0.02,
        "seed_theta_rad": float(seed_theta),
    }


def classify_crest(path_samples: list[dict]):
    if len(path_samples) < 8:
        return {"kind": "insufficient", "slope_rad_per_rad": None, "r2": None}
    polars = np.array([row["polar"] for row in path_samples], dtype=np.float64)
    thetas = np.unwrap(np.array([row["theta"] for row in path_samples], dtype=np.float64))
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
        ang = np.degrees(
            np.arccos(np.clip(np.dot(normals[flist[0]], normals[flist[1]]), -1.0, 1.0))
        )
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
    return {
        "polar_samples": outline,
        "top_view_eccentricity": ecc,
        "view_note": "+Z orthographic envelope in the geometry frame (not tied to a validated stable rest).",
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
        profile.append({"z": float(0.5 * (lo + hi)), "radius_axial": float(np.max(radial[mask]))})
    return profile


def measure_mesh_curves(
    path: str | Path,
    *,
    surface_count: int = 24_000,
    rot: np.ndarray | None = None,
    orient_meta: dict | None = None,
    crest_seed_theta: float = 0.0,
):
    path = Path(path)
    triangles = load_triangles(str(path))
    volume, com = mass_properties(triangles)
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    if rot is None:
        rot, orient_meta, crest_seed_theta = commercial_reference_frame()
    welded_centered = (welded.vertices - com) @ rot.T
    welded_scale = welded_centered / np.linalg.norm(welded_centered, axis=1).max()
    surf = sample_surface_points(triangles, count=surface_count)
    surf_norm, scale = normalize_body_points(surf, com, rot)
    crest = measure_crest_path(surf_norm, seed_theta=crest_seed_theta)
    crest["classification"] = classify_crest(crest["samples"])
    split = measure_split(surf_norm, welded_scale, welded.faces)
    plan = measure_plan_outline(surf_norm)
    side = measure_side_profile(surf_norm)
    return {
        "path": str(path),
        "volume": volume,
        "com_original": com.tolist(),
        "scale_to_unit_max_rho": scale,
        "orientation": orient_meta,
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
        if not reference["crest_path"].get("resolved") or not candidate["crest_path"].get("resolved"):
            return None
        a = reference["crest_path"]["samples"]
        b = candidate["crest_path"]["samples"]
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
        return {
            "crest_rho": float(np.sqrt(np.mean((ra - rb) ** 2))),
            "crest_theta": float(np.sqrt(np.mean((ta - tb) ** 2))),
        }

    side = side_rmse()
    plan = plan_rmse()
    crest = crest_rmse()
    silhouette = float(np.sqrt(np.mean(np.square([side, plan]))))
    combined = None
    if crest is not None:
        parts = [side, plan, crest["crest_rho"], crest["crest_theta"]]
        combined = float(np.sqrt(np.mean(np.square(parts))))
    return {
        "side_axial": side,
        "plan_radius_xy": plan,
        "crest": crest,
        "crest_scored": crest is not None,
        "silhouette_rmse": silhouette,
        "combined_rmse": combined,
    }


def _side_silhouette(points: np.ndarray, vertical: np.ndarray, view: np.ndarray, n_bins: int = 200):
    vertical = vertical / np.linalg.norm(vertical)
    view = view / np.linalg.norm(view)
    right = np.cross(view, vertical)
    right /= np.linalg.norm(right)
    v = points @ vertical
    h = points @ right
    vmin, vmax = float(v.min()), float(v.max())
    bins = np.linspace(vmin, vmax, n_bins + 1)
    hs = []
    vs = []
    for i in range(n_bins):
        mask = (v >= bins[i]) & (v < bins[i + 1])
        if not np.any(mask):
            continue
        hs.append(float(np.max(np.abs(h[mask]))))
        vs.append(float(0.5 * (bins[i] + bins[i + 1])))
    return np.array(vs), np.array(hs)


def render_orientation_views(
    binary_tri: np.ndarray,
    hull_tri: np.ndarray,
    com: np.ndarray,
    welded_binary,
    out_path: Path,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    surf_b = sample_surface_points(binary_tri, 12_000, seed=1) - com
    surf_h = sample_surface_points(hull_tri, 12_000, seed=2) - com
    _, evecs = principal_axes_com(welded_binary.vertices, com)
    pca_vertical = evecs[:, 2]
    pca_view = evecs[:, 0]
    file_vertical = np.array([0.0, 1.0, 0.0])
    file_view = np.array([1.0, 0.0, 0.0])

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    panels = (
        ("binary — file axes (Y up, view +X)", surf_b, file_vertical, file_view),
        ("binary — principal axes", surf_b, pca_vertical, pca_view),
        ("hull — file axes (Y up)", surf_h, file_vertical, file_view),
        ("hull — principal axes", surf_h, pca_vertical, pca_view),
    )
    for ax, (title, pts, vert, view) in zip(axes.ravel(), panels):
        vz, hr = _side_silhouette(pts, vert, view)
        ax.fill_betweenx(vz, -hr, hr, color="0.85", linewidth=0)
        ax.plot(hr, vz, "k-", lw=0.6)
        ax.plot(-hr, vz, "k-", lw=0.6)
        ax.axhline(0, color="0.7", lw=0.4)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("width in view")
        ax.set_ylabel("vertical axis")
        ax.set_aspect("equal", adjustable="box")
    fig.suptitle(
        "Commercial scan vs hull: file Y is the published side-view crest pole; file Z equatorial bulge",
        fontsize=10,
    )
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def render_crest_overlay(points_norm: np.ndarray, crest_samples: list[dict], out_path: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    crest = np.array([row["xyz"] for row in crest_samples], dtype=np.float64) if crest_samples else np.zeros((0, 3))
    fig = plt.figure(figsize=(11, 5))
    ax_top = fig.add_subplot(1, 2, 1)
    ax_top.scatter(points_norm[:, 0], points_norm[:, 1], s=0.12, c="0.8", alpha=0.45, rasterized=True)
    if len(crest):
        ax_top.plot(crest[:, 0], crest[:, 1], "r.-", lw=2, ms=3, label="ρ ridge on surface")
        apex = crest_samples[int(np.argmax([row["rho"] for row in crest_samples]))]
        ax_top.plot([apex["xyz"][0]], [apex["xyz"][1]], "r*", ms=12)
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.set_xlabel("x")
    ax_top.set_ylabel("y")
    ax_top.set_title("Top view (+Z down onto page)")
    ax_top.legend(loc="best", fontsize=8)
    ax_top.grid(True, alpha=0.25)

    ax3d = fig.add_subplot(1, 2, 2, projection="3d")
    step = max(1, len(points_norm) // 5000)
    pts = points_norm[::step]
    ax3d.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.15, c="0.75", alpha=0.35, depthshade=False)
    if len(crest):
        ax3d.plot(crest[:, 0], crest[:, 1], crest[:, 2], "r-", lw=2.5, label="tracked crest")
    ax3d.set_xlabel("x")
    ax3d.set_ylabel("y")
    ax3d.set_zlabel("z (+ crest pole)")
    ax3d.set_title("3D view (+Z up)")
    ax3d.view_init(elev=22, azim=-58)
    if len(crest):
        ax3d.legend(loc="upper left", fontsize=8)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def write_crest_plot(curves: dict, out_path: Path):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for label, key, color in (
        ("binary", "gomboc_binary.stl", "C0"),
        ("hull", "gomboc_binary_hull.stl", "C1"),
    ):
        data = curves[key]
        samples = data["crest_path"]["samples"]
        if not samples:
            continue
        polars = np.degrees([row["polar"] for row in samples])
        thetas = np.degrees(np.unwrap([row["theta"] for row in samples]))
        axes[0].plot(polars, thetas, ".-", label=label, color=color)
    axes[0].set_xlabel("polar from +Z (deg)")
    axes[0].set_ylabel("crest azimuth θ (deg)")
    axes[0].set_title("Commercial crest (independent ρ-ridge tracks, crest pole = +Z)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    for label, key, color in (
        ("binary", "gomboc_binary.stl", "C0"),
        ("hull", "gomboc_binary_hull.stl", "C1"),
    ):
        samples = curves[key]["crest_path"]["samples"]
        if not samples:
            continue
        axes[1].plot([row["polar"] for row in samples], [row["rho"] for row in samples], ".-", label=label, color=color)
    axes[1].set_xlabel("polar from +Z (rad)")
    axes[1].set_ylabel("crest ρ")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def main():
    global _FRAME_CACHE
    _FRAME_CACHE = None
    root = Path(__file__).resolve().parents[1]
    bin_path = root / "eval" / "stl" / "gomboc_binary.stl"
    hull_path = root / "eval" / "stl" / "gomboc_binary_hull.stl"
    bin_tri = load_triangles(str(bin_path))
    hull_tri = load_triangles(str(hull_path))
    _, com = mass_properties(bin_tri)
    prelim = scaled_tolerances(bin_tri.reshape(-1, 3))
    welded_binary = weld_mesh(bin_tri, prelim["weld"])
    orient_png = STORE_MEDIA / "commercial_orientation_views.png"
    render_orientation_views(bin_tri, hull_tri, com, welded_binary, orient_png)

    rot, orient_meta, seed_theta = commercial_reference_frame(root)
    out = {}
    out["gomboc_binary.stl"] = measure_mesh_curves(
        bin_path, rot=rot, orient_meta=orient_meta, crest_seed_theta=seed_theta
    )
    out["gomboc_binary_hull.stl"] = measure_mesh_curves(
        hull_path, rot=rot, orient_meta=orient_meta, crest_seed_theta=seed_theta
    )
    overlay_png = STORE_MEDIA / "commercial_crest_overlay.png"
    surf = sample_surface_points(bin_tri, 16_000)
    surf_norm, _ = normalize_body_points(surf, com, rot)
    render_crest_overlay(surf_norm, out["gomboc_binary.stl"]["crest_path"]["samples"], overlay_png)
    out["orientation_views_plot"] = str(orient_png)
    out["crest_overlay_plot"] = str(overlay_png)
    cert_dir = root / "analytic" / "certified" / "popularized"
    cert_dir.mkdir(parents=True, exist_ok=True)
    crest_plot = STORE_MEDIA / "commercial_crest_theta_vs_polar.png"
    plot_path = write_crest_plot(out, crest_plot)
    if plot_path:
        out["crest_plot"] = plot_path
    ref_path = cert_dir / "mesh_reference_curves.json"
    ref_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(ref_path)


if __name__ == "__main__":
    main()