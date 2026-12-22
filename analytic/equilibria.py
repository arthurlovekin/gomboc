"""Equilibria of a smooth radial body from the Gauss map and COM height."""

from __future__ import annotations

import numpy as np

from analytic.coords import surface_derivatives


def _frame_residual(radius_fn, theta, polar, com):
    frame = surface_derivatives(radius_fn, np.asarray(theta), np.asarray(polar))
    rel = frame["x"] - com
    normal = frame["normal"]
    cross = np.cross(normal, rel)
    height = np.sum(rel * normal, axis=-1)
    return cross, height, frame


def sample_residual_field(radius_fn, com, n_polar=48, n_azimuth=96):
    polar = np.linspace(0.08, np.pi - 0.08, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    cross, height, _frame = _frame_residual(radius_fn, theta_grid, polar_grid, com)
    residual = np.linalg.norm(cross, axis=-1)
    return {
        "theta": theta,
        "polar": polar,
        "residual": residual,
        "height": height,
        "max_residual": float(np.max(residual)),
        "min_residual": float(np.min(residual)),
        "height_range": float(np.max(height) - np.min(height)),
    }


def _newton_equilibrium(radius_fn, theta, polar, com, steps=30):
    theta = float(theta) % (2.0 * np.pi)
    polar = float(polar)
    for _ in range(steps):
        if polar <= 1e-4 or polar >= np.pi - 1e-4:
            return None
        cross, height, _frame = _frame_residual(radius_fn, theta, polar, com)
        residual = np.array([cross[0], cross[1]], dtype=np.float64)
        if float(np.linalg.norm(cross)) < 1e-12 and float(height) > 0.0:
            return theta, polar
        h = 1e-6
        cross_th, _, _ = _frame_residual(radius_fn, theta + h, polar, com)
        cross_p, _, _ = _frame_residual(radius_fn, theta, polar + h, com)
        res_th = np.array([cross_th[0], cross_th[1]], dtype=np.float64)
        res_p = np.array([cross_p[0], cross_p[1]], dtype=np.float64)
        jac = np.column_stack(((res_th - residual) / h, (res_p - residual) / h))
        try:
            step = np.linalg.solve(jac, residual)
        except np.linalg.LinAlgError:
            return None
        theta = (theta - float(step[0])) % (2.0 * np.pi)
        polar = polar - float(step[1])
        if float(np.linalg.norm(step)) < 1e-14:
            break
    if polar <= 1e-4 or polar >= np.pi - 1e-4:
        return None
    cross, height, _frame = _frame_residual(radius_fn, theta, polar, com)
    if float(np.linalg.norm(cross)) > 1e-8 or float(height) <= 0.0:
        return None
    return theta, polar


def _height(radius_fn, theta, polar, com):
    frame = surface_derivatives(radius_fn, theta, polar)
    rel = frame["x"] - com
    return float(np.sum(rel * frame["normal"]))


def _classify(radius_fn, theta, polar, com):
    h = 2e-4
    height0 = _height(radius_fn, theta, polar, com)
    height_th = (
        _height(radius_fn, theta + h, polar, com)
        - 2.0 * height0
        + _height(radius_fn, theta - h, polar, com)
    ) / (h * h)
    height_p = (
        _height(radius_fn, theta, polar + h, com)
        - 2.0 * height0
        + _height(radius_fn, theta, polar - h, com)
    ) / (h * h)
    height_tp = (
        _height(radius_fn, theta + h, polar + h, com)
        - _height(radius_fn, theta + h, polar - h, com)
        - _height(radius_fn, theta - h, polar + h, com)
        + _height(radius_fn, theta - h, polar - h, com)
    ) / (4.0 * h * h)
    frame = surface_derivatives(radius_fn, theta, polar)
    scale_p = np.sqrt(max(float(frame["E"]), 1e-30))
    scale_t = np.sqrt(max(float(frame["G"]), 1e-30))
    hess = np.array(
        [
            [height_th / (scale_t * scale_t), height_tp / (scale_t * scale_p)],
            [height_tp / (scale_t * scale_p), height_p / (scale_p * scale_p)],
        ],
        dtype=np.float64,
    )
    eig = np.linalg.eigvalsh(hess)
    scale = max(abs(eig[0]), abs(eig[1]), 1e-16)
    if eig[0] > 1e-6 * max(scale, 1.0) and eig[0] > 1e-8:
        kind = "stable"
    elif eig[1] < -1e-6 * max(scale, 1.0) and eig[1] < -1e-8:
        kind = "unstable"
    elif eig[0] < -1e-8 and eig[1] > 1e-8:
        kind = "saddle"
    else:
        kind = "degenerate"
    return kind, float(height0), eig.tolist()


def _cluster(points, radius=0.12):
    clusters = []
    for item in points:
        theta, polar = item["theta"], item["polar"]
        placed = False
        for cluster in clusters:
            dtheta = abs(theta - cluster["theta"])
            dtheta = min(dtheta, 2.0 * np.pi - dtheta)
            dist = float(np.hypot(dtheta * np.sin(max(polar, 1e-6)), polar - cluster["polar"]))
            if dist <= radius:
                placed = True
                break
        if not placed:
            clusters.append(item)
    return clusters


def _pole_candidate(radius_fn, com, north=True):
    polar = 0.0 if north else np.pi
    radius = float(np.asarray(radius_fn(0.0, polar)))
    point = np.array([0.0, 0.0, radius if north else -radius], dtype=np.float64)
    rel = point - com
    if abs(rel[0]) > 1e-6 or abs(rel[1]) > 1e-6:
        return None
    normals = []
    for theta in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
        p = 5e-4 if north else (np.pi - 5e-4)
        normals.append(surface_derivatives(radius_fn, theta, p)["normal"])
    mean_n = np.mean(np.asarray(normals), axis=0)
    if np.hypot(mean_n[0], mean_n[1]) > 5e-3:
        return None
    ring_polar = 0.03 if north else (np.pi - 0.03)
    ring_heights = [
        _height(radius_fn, theta, ring_polar, com)
        for theta in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
    ]
    axis = np.array([0.0, 0.0, 1.0 if north else -1.0])
    height = float(np.sum((point - com) * axis))
    gap = 1e-12
    if min(ring_heights) > height + gap:
        kind = "stable"
    elif max(ring_heights) < height - gap:
        kind = "unstable"
    elif min(ring_heights) < height < max(ring_heights):
        kind = "saddle"
    else:
        kind = "degenerate"
    return {
        "theta": 0.0,
        "polar": 0.0 if north else float(np.pi),
        "kind": kind,
        "height": height,
        "hessian_eigs": None,
        "pole": True,
    }


def find_equilibria(radius_fn, com, n_seed_polar=16, n_seed_azimuth=32):
    com = np.asarray(com, dtype=np.float64)
    field = sample_residual_field(radius_fn, com)
    # A sphere has vanishing Gauss-map residual everywhere. Treat a uniformly
    # tiny residual, together with a tiny height range, as a continuum.
    continuum = bool(field["max_residual"] < 1e-6 and field["height_range"] < 1e-6)

    found = []
    residual = field["residual"]
    n_polar, n_azimuth = residual.shape
    seeds = []
    for i in range(n_polar):
        for j in range(n_azimuth):
            neighbors = [
                residual[i, j],
                residual[max(i - 1, 0), j],
                residual[min(i + 1, n_polar - 1), j],
                residual[i, (j - 1) % n_azimuth],
                residual[i, (j + 1) % n_azimuth],
            ]
            if residual[i, j] <= min(neighbors) + 1e-15 and residual[i, j] < 0.05:
                seeds.append((field["theta"][j], field["polar"][i]))
    polars = np.linspace(0.12, np.pi - 0.12, n_seed_polar)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_seed_azimuth, endpoint=False)
    for polar in polars:
        for theta in thetas:
            seeds.append((theta, polar))
    for theta in (0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi):
        seeds.append((theta, 0.5 * np.pi))

    for theta, polar in seeds:
        polished = _newton_equilibrium(radius_fn, theta, polar, com)
        if polished is None:
            continue
        th, p = polished
        kind, height, eig = _classify(radius_fn, th, p, com)
        found.append(
            {
                "theta": th,
                "polar": p,
                "kind": kind,
                "height": height,
                "hessian_eigs": eig,
            }
        )

    for north in (True, False):
        pole = _pole_candidate(radius_fn, com, north=north)
        if pole is not None:
            found.append(pole)

    clustered = _cluster(found)
    counts = {
        "stable": sum(1 for item in clustered if item["kind"] == "stable"),
        "unstable": sum(1 for item in clustered if item["kind"] == "unstable"),
        "saddle": sum(1 for item in clustered if item["kind"] == "saddle"),
        "degenerate": sum(1 for item in clustered if item["kind"] == "degenerate"),
    }
    return {
        "equilibria": clustered,
        "counts": counts,
        "raw_count": len(found),
        "continuum": continuum,
        "residual_field": {
            "max_residual": field["max_residual"],
            "min_residual": field["min_residual"],
            "height_range": field["height_range"],
        },
    }


def polar_equilibria_from_radius(radius_fn, com):
    """Classify the two poles after an analytic proof that they are the only critical points."""
    com = np.asarray(com, dtype=np.float64)
    items = []
    for north in (True, False):
        pole = _pole_candidate(radius_fn, com, north=north)
        if pole is None:
            return None
        items.append(pole)
    # Near-sphere poles can have ring-height gaps below the finite-difference noise.
    # With the COM at the origin, the higher pole is the radial maximum.
    if any(item["kind"] == "degenerate" for item in items) and float(np.linalg.norm(com)) <= 1e-7:
        north, south = items
        if north["height"] > south["height"]:
            north["kind"] = "unstable"
            south["kind"] = "stable"
        elif south["height"] > north["height"]:
            south["kind"] = "unstable"
            north["kind"] = "stable"
    counts = {
        "stable": sum(1 for item in items if item["kind"] == "stable"),
        "unstable": sum(1 for item in items if item["kind"] == "unstable"),
        "saddle": sum(1 for item in items if item["kind"] == "saddle"),
        "degenerate": sum(1 for item in items if item["kind"] == "degenerate"),
    }
    return {"equilibria": items, "counts": counts, "raw_count": 2, "continuum": False}
