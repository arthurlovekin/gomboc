"""Volume, center of mass, and COM-radius range of a radial body."""

from __future__ import annotations

import numpy as np
from numpy.polynomial.legendre import leggauss


def mass_properties(radius_fn, n_polar=96, n_azimuth=192):
    mu, weight = leggauss(n_polar)
    polar = np.arccos(np.clip(mu, -1.0, 1.0))
    theta = (np.arange(n_azimuth, dtype=np.float64) + 0.5) * (2.0 * np.pi / n_azimuth)
    dtheta = 2.0 * np.pi / n_azimuth
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    radius = np.asarray(radius_fn(theta_grid, polar_grid), dtype=np.float64)
    if np.any(~np.isfinite(radius)) or np.any(radius <= 0.0):
        raise ValueError("radius must be positive and finite")
    r3 = radius ** 3
    r4 = radius ** 4
    sin_polar = np.sin(polar_grid)
    volume = float(np.sum(weight * np.sum(r3 / 3.0, axis=1)) * dtheta)
    if volume <= 0.0:
        raise ValueError("volume must be positive")
    cx = float(np.sum(weight * np.sum((r4 / 4.0) * sin_polar * np.cos(theta_grid), axis=1)) * dtheta / volume)
    cy = float(np.sum(weight * np.sum((r4 / 4.0) * sin_polar * np.sin(theta_grid), axis=1)) * dtheta / volume)
    cz = float(np.sum(weight * np.sum((r4 / 4.0) * np.cos(polar_grid), axis=1)) * dtheta / volume)
    return {
        "volume": volume,
        "com": np.array([cx, cy, cz], dtype=np.float64),
        "n_polar": n_polar,
        "n_azimuth": n_azimuth,
    }


def converged_mass_properties(radius_fn, start=(64, 128), refinements=3, com_tol=1e-12):
    n_polar, n_azimuth = start
    previous = None
    history = []
    for _ in range(refinements):
        current = mass_properties(radius_fn, n_polar=n_polar, n_azimuth=n_azimuth)
        history.append(
            {
                "n_polar": n_polar,
                "n_azimuth": n_azimuth,
                "volume": current["volume"],
                "com": current["com"].tolist(),
            }
        )
        if previous is not None:
            delta = float(np.linalg.norm(current["com"] - previous["com"]))
            if delta <= com_tol:
                current["history"] = history
                current["com_delta"] = delta
                return current
        previous = current
        n_polar *= 2
        n_azimuth *= 2
    current["history"] = history
    current["com_delta"] = (
        float(np.linalg.norm(np.array(history[-1]["com"]) - np.array(history[-2]["com"])))
        if len(history) > 1
        else None
    )
    return current


def com_radius_range(radius_fn, com, n_polar=80, n_azimuth=160):
    mu, _weight = leggauss(n_polar)
    polar = np.arccos(np.clip(mu, -1.0, 1.0))
    theta = (np.arange(n_azimuth, dtype=np.float64) + 0.5) * (2.0 * np.pi / n_azimuth)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    radius = np.asarray(radius_fn(theta_grid, polar_grid), dtype=np.float64)
    points = np.stack(
        (
            radius * np.sin(polar_grid) * np.cos(theta_grid),
            radius * np.sin(polar_grid) * np.sin(theta_grid),
            radius * np.cos(polar_grid),
        ),
        axis=-1,
    )
    rho = np.linalg.norm(points - np.asarray(com, dtype=np.float64), axis=-1)
    # poles
    r_n = float(radius_fn(np.array(0.0), np.array(0.0)))
    r_s = float(radius_fn(np.array(0.0), np.array(np.pi)))
    pole_rho = np.array(
        [
            np.linalg.norm(np.array([0.0, 0.0, r_n]) - com),
            np.linalg.norm(np.array([0.0, 0.0, -r_s]) - com),
        ]
    )
    rho_min = float(min(rho.min(), pole_rho.min()))
    rho_max = float(max(rho.max(), pole_rho.max()))
    return {
        "rho_min": rho_min,
        "rho_max": rho_max,
        "range": (rho_max - rho_min) / rho_max,
    }
