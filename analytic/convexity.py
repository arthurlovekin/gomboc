"""Convexity checks from Gaussian curvature of the radial graph."""

from __future__ import annotations

import numpy as np

from analytic.coords import cartesian, gaussian_curvature, surface_derivatives


def sample_curvature(radius_fn, n_polar=72, n_azimuth=144, polar_pad=0.08, h=1e-4):
    polar = np.linspace(polar_pad, np.pi - polar_pad, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    curvature = gaussian_curvature(radius_fn, theta_grid, polar_grid, h=h)
    return {
        "min_K": float(np.min(curvature)),
        "max_K": float(np.max(curvature)),
        "negative_count": int(np.sum(curvature < 0.0)),
        "n_polar": n_polar,
        "n_azimuth": n_azimuth,
        "polar_pad": polar_pad,
        "K": curvature,
    }


def _lipschitz_margin(curvature, n_polar, n_azimuth, polar_pad, safety):
    d_theta = 2.0 * np.pi / n_azimuth
    d_polar = (np.pi - 2.0 * polar_pad) / max(n_polar - 1, 1)
    osc_theta = max(
        float(np.max(np.abs(np.diff(curvature, axis=1)))),
        float(np.max(np.abs(curvature[:, 0] - curvature[:, -1]))),
    )
    osc_polar = float(np.max(np.abs(np.diff(curvature, axis=0))))
    lip = max(osc_theta / d_theta, osc_polar / d_polar)
    cell = 0.5 * float(np.hypot(d_polar, d_theta))
    return lip, cell, safety * lip * cell


def covering_convexity(radius_fn, safety=1.25, polar_pad=0.18):
    """Computer-assisted K>0 certificate on the open spherical band, plus pole charts."""
    history = []
    certified = False
    last = None
    for n_polar, n_azimuth in ((64, 128), (96, 192), (144, 288), (192, 384), (288, 576), (384, 768)):
        sample = sample_curvature(
            radius_fn, n_polar=n_polar, n_azimuth=n_azimuth, polar_pad=polar_pad
        )
        lip, cell, margin = _lipschitz_margin(
            sample["K"], n_polar, n_azimuth, polar_pad, safety
        )
        closed = bool(sample["min_K"] - margin > 0.0 and sample["negative_count"] == 0)
        row = {
            "n_polar": n_polar,
            "n_azimuth": n_azimuth,
            "min_K": sample["min_K"],
            "max_K": sample["max_K"],
            "lipschitz_estimate": lip,
            "cell_radius": cell,
            "margin": margin,
            "closed": closed,
        }
        history.append(row)
        last = row
        if sample["min_K"] <= 0.0 or sample["negative_count"] > 0:
            certified = False
            break
        if closed:
            certified = True
            break
    poles = pole_chart_convexity(radius_fn, cap=polar_pad + 0.04)
    sampling_positive = bool(last is not None and last["min_K"] > 0.0)
    return {
        "certified": bool(certified and poles["ok"]),
        "kind": "curvature_covering" if certified and poles["ok"] else "uncertified",
        "min_K_fine": None if last is None else last["min_K"],
        "history": history,
        "pole_charts": poles,
        "sampling_positive": sampling_positive and poles["ok"],
    }


def _invert_polar(radius_fn, x, y, north=True):
    rho = float(np.hypot(x, y))
    theta = float(np.arctan2(y, x)) if rho > 0.0 else 0.0
    polar = rho if north else (np.pi - rho)
    for _ in range(10):
        radius = float(np.asarray(radius_fn(theta, polar)))
        sine = np.clip(rho / max(radius, 1e-15), 0.0, 1.0)
        polar = float(np.arcsin(sine) if north else (np.pi - np.arcsin(sine)))
    radius = float(np.asarray(radius_fn(theta, polar)))
    z = radius * np.cos(polar)
    return z, theta, polar


def pole_chart_convexity(radius_fn, cap=0.22, n_rho=10, n_theta=24):
    """Check the graph Hessian on Cartesian disks covering both poles."""
    records = []
    ok = True
    h = 2e-4
    rhos = np.linspace(0.0, np.sin(cap), n_rho)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
    for north in (True, False):
        min_det = np.inf
        sign_ok = True
        for rho in rhos:
            for theta in thetas if rho > 0.0 else (0.0,):
                x = rho * np.cos(theta)
                y = rho * np.sin(theta)
                z, _, polar = _invert_polar(radius_fn, x, y, north=north)
                zxx = (
                    _invert_polar(radius_fn, x + h, y, north=north)[0]
                    - 2.0 * z
                    + _invert_polar(radius_fn, x - h, y, north=north)[0]
                ) / (h * h)
                zyy = (
                    _invert_polar(radius_fn, x, y + h, north=north)[0]
                    - 2.0 * z
                    + _invert_polar(radius_fn, x, y - h, north=north)[0]
                ) / (h * h)
                zxy = (
                    _invert_polar(radius_fn, x + h, y + h, north=north)[0]
                    - _invert_polar(radius_fn, x + h, y - h, north=north)[0]
                    - _invert_polar(radius_fn, x - h, y + h, north=north)[0]
                    + _invert_polar(radius_fn, x - h, y - h, north=north)[0]
                ) / (4.0 * h * h)
                det = zxx * zyy - zxy * zxy
                min_det = min(min_det, det)
                # Upper graph is concave, lower graph is convex.
                if north and not (zxx < 0.0 and zyy < 0.0 and det > 0.0):
                    sign_ok = False
                if (not north) and not (zxx > 0.0 and zyy > 0.0 and det > 0.0):
                    sign_ok = False
        records.append(
            {
                "north": north,
                "min_hessian_det": float(min_det),
                "hessian_sign_ok": sign_ok,
            }
        )
        if not sign_ok:
            ok = False
    return {"ok": ok, "charts": records}


def supporting_plane_violation(radius_fn, n_polar=36, n_azimuth=72):
    polar = np.linspace(0.08, np.pi - 0.08, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    frame = surface_derivatives(radius_fn, theta_grid, polar_grid)
    points = frame["x"].reshape(-1, 3)
    normals = frame["normal"].reshape(-1, 3)
    r_n = float(np.asarray(radius_fn(0.0, 0.0)))
    r_s = float(np.asarray(radius_fn(0.0, np.pi)))
    pole_pts = np.array([[0.0, 0.0, r_n], [0.0, 0.0, -r_s]], dtype=np.float64)
    points = np.vstack([points, pole_pts])
    max_violation = 0.0
    for point, normal in zip(frame["x"].reshape(-1, 3), normals):
        offset = np.max((points - point) @ normal)
        if offset > max_violation:
            max_violation = float(offset)
    # Pole normals are the ring average. A Sloan-like pole is not an equilibrium,
    # so the normal need not be vertical.
    for north, point in ((True, pole_pts[0]), (False, pole_pts[1])):
        ring = 0.03 if north else (np.pi - 0.03)
        ring_normals = [
            surface_derivatives(radius_fn, theta, ring)["normal"]
            for theta in np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
        ]
        normal = np.mean(np.asarray(ring_normals), axis=0)
        normal = normal / max(float(np.linalg.norm(normal)), 1e-30)
        offset = np.max((points - point) @ normal)
        if offset > max_violation:
            max_violation = float(offset)
    return {"max_violation": max_violation, "n_points": int(points.shape[0])}
