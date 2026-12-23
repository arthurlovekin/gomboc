"""Continuous checker for smooth radial gömböc candidates.

This is not the STL mesh validator. For a smooth strictly convex homogeneous
body, a surface point is an equilibrium when the outward normal is parallel to
the vector from the center of mass to that point. Equivalently, after the
center of mass is placed at the origin, equilibria are the critical points of
the radial function. The checker therefore:

1. integrates volume and center of mass from the radial formula,
2. rebuilds the radius about that center of mass when the offset is not tiny,
3. tests strict convexity by Gaussian curvature and supporting planes,
4. finds critical points of the centered radius,
5. classifies them as stable, unstable, or saddle,
6. reports how far surface normals miss a small inner sphere about the
   center of mass.

A fine triangle mesh is not built, and no 512x1024 contact sweep is run.
"""

from __future__ import annotations

import numpy as np

from bodies.radial import spherical_basis, spherical_grid, surface_points


def finite_derivatives(radius, theta, phi, eps=1e-5):
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    r = np.asarray(radius(theta, phi), dtype=float)
    rt = (radius(theta + eps, phi) - radius(theta - eps, phi)) / (2.0 * eps)
    rp = (radius(theta, phi + eps) - radius(theta, phi - eps)) / (2.0 * eps)
    rtt = (radius(theta + eps, phi) - 2.0 * r + radius(theta - eps, phi)) / eps ** 2
    rpp = (radius(theta, phi + eps) - 2.0 * r + radius(theta, phi - eps)) / eps ** 2
    rtp = (
        radius(theta + eps, phi + eps)
        - radius(theta + eps, phi - eps)
        - radius(theta - eps, phi + eps)
        + radius(theta - eps, phi - eps)
    ) / (4.0 * eps ** 2)
    return r, rt, rp, rtt, rtp, rpp


def mass_properties(radius, n_theta=80, n_phi=160):
    theta, phi = spherical_grid(n_theta, n_phi, pole_eps=1e-4)
    r = np.asarray(radius(theta, phi), dtype=float)
    if not np.all(np.isfinite(r)) or np.any(r <= 0.0):
        raise ValueError("radius must be positive and finite")
    dth = theta[1, 0] - theta[0, 0]
    dph = 2.0 * np.pi / n_phi
    weight = np.sin(theta) * dth * dph
    volume = float(np.sum((r ** 3) / 3.0 * weight))
    er, _, _ = spherical_basis(theta, phi)
    moment = np.sum((r ** 4)[..., None] / 4.0 * er * weight[..., None], axis=(0, 1))
    return volume, moment / volume


def _surface_jets(radius, theta, phi, eps=1e-5):
    r, rt, rp, rtt, rtp, rpp = finite_derivatives(radius, theta, phi, eps)
    er, et, ep = spherical_basis(theta, phi)
    st = np.sin(theta)
    ct = np.cos(theta)
    xt = rt[..., None] * er + r[..., None] * et
    xp = rp[..., None] * er + r[..., None] * st[..., None] * ep
    xtt = rtt[..., None] * er + 2.0 * rt[..., None] * et - r[..., None] * er
    xtp = (
        rtp[..., None] * er
        + rt[..., None] * st[..., None] * ep
        + rp[..., None] * et
        + r[..., None] * ct[..., None] * ep
    )
    rho = np.stack(
        [np.cos(phi), np.sin(phi), np.zeros_like(np.asarray(phi, dtype=float))],
        axis=-1,
    )
    xpp = (
        rpp[..., None] * er
        + 2.0 * rp[..., None] * st[..., None] * ep
        - r[..., None] * st[..., None] * rho
    )
    normal = np.cross(xt, xp)
    normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True)
    sign = np.sign(np.sum(normal * er, axis=-1, keepdims=True))
    sign = np.where(sign == 0.0, 1.0, sign)
    return {
        "points": r[..., None] * er,
        "normal": normal * sign,
        "xt": xt,
        "xp": xp,
        "xtt": xtt,
        "xtp": xtp,
        "xpp": xpp,
        "r": r,
        "er": er,
    }


def gaussian_curvature(radius, theta, phi, eps=1e-4):
    jet = _surface_jets(radius, theta, phi, eps)
    e = np.sum(jet["xt"] * jet["xt"], axis=-1)
    f = np.sum(jet["xt"] * jet["xp"], axis=-1)
    g = np.sum(jet["xp"] * jet["xp"], axis=-1)
    ell = np.sum(jet["xtt"] * jet["normal"], axis=-1)
    m = np.sum(jet["xtp"] * jet["normal"], axis=-1)
    n = np.sum(jet["xpp"] * jet["normal"], axis=-1)
    return (ell * n - m ** 2) / (e * g - f ** 2)


def supporting_plane_violation(radius, n_theta=36, n_phi=72, pole_eps=0.04):
    theta, phi = spherical_grid(n_theta, n_phi, pole_eps=pole_eps)
    jet = _surface_jets(radius, theta, phi)
    points = jet["points"].reshape(-1, 3)
    normals = jet["normal"].reshape(-1, 3)
    dots = points @ normals.T - np.sum(points * normals, axis=1)
    return float(np.max(dots))


def _orthonormal_gradient(radius, theta, phi, eps=1e-6):
    _, rt, rp, _, _, _ = finite_derivatives(radius, theta, phi, eps)
    return float(rt), float(rp) / float(np.sin(theta))


def hessian_orthonormal(radius, theta, phi, eps=1e-4):
    _, rt, rp, rtt, rtp, rpp = finite_derivatives(radius, float(theta), float(phi), eps)
    st = np.sin(theta)
    ct = np.cos(theta)
    htt = float(rtt)
    htp = float(rtp) / st - float(rp) * ct / st ** 2
    hpp = float(rpp) / st ** 2 + float(rt) * ct / st
    return htt, htp, hpp


def classify_hessian(radius, theta, phi):
    htt, htp, hpp = hessian_orthonormal(radius, theta, phi)
    det = htt * hpp - htp ** 2
    trace = htt + hpp
    if det > 1e-8 and trace < 0.0:
        kind = "unstable"
    elif det > 1e-8 and trace > 0.0:
        kind = "stable"
    elif det < -1e-8:
        kind = "saddle"
    else:
        kind = "degenerate"
    return kind, det, trace


def _newton_critical(radius, theta, phi, steps=25):
    theta = float(theta)
    phi = float(phi)
    for _ in range(steps):
        theta = min(max(theta, 1e-3), np.pi - 1e-3)
        gt, gp = _orthonormal_gradient(radius, theta, phi)
        g2 = gt * gt + gp * gp
        if g2 < 1e-18:
            break
        eps = 1e-5
        rt = float((radius(theta + eps, phi) - radius(theta - eps, phi)) / (2.0 * eps))
        rp = float((radius(theta, phi + eps) - radius(theta, phi - eps)) / (2.0 * eps))
        rt_t = float((radius(theta + 2 * eps, phi) - radius(theta, phi)) / (2.0 * eps))
        rp_t = float((radius(theta + eps, phi + eps) - radius(theta + eps, phi - eps)) / (2.0 * eps))
        rt_m = float((radius(theta, phi) - radius(theta - 2 * eps, phi)) / (2.0 * eps))
        rp_m = float((radius(theta - eps, phi + eps) - radius(theta - eps, phi - eps)) / (2.0 * eps))
        rt_p = float((radius(theta + eps, phi + eps) - radius(theta - eps, phi + eps)) / (2.0 * eps))
        rp_p = float((radius(theta, phi + 2 * eps) - radius(theta, phi)) / (2.0 * eps))
        rt_n = float((radius(theta + eps, phi - eps) - radius(theta - eps, phi - eps)) / (2.0 * eps))
        rp_n = float((radius(theta, phi) - radius(theta, phi - 2 * eps)) / (2.0 * eps))
        hessian = np.array(
            [
                [(rt_t - rt_m) / (2.0 * eps), (rt_p - rt_n) / (2.0 * eps)],
                [(rt_p - rt_n) / (2.0 * eps), (rp_p - rp_n) / (2.0 * eps)],
            ],
            dtype=float,
        )
        try:
            delta = np.linalg.solve(hessian, -np.array([rt, rp], dtype=float))
        except np.linalg.LinAlgError:
            delta = -0.05 * np.array([gt, gp], dtype=float)
        step = 1.0
        moved = False
        for _attempt in range(8):
            nxt_t = min(max(theta + step * float(delta[0]), 1e-3), np.pi - 1e-3)
            nxt_p = phi + step * float(delta[1])
            ngt, ngp = _orthonormal_gradient(radius, nxt_t, nxt_p)
            if ngt * ngt + ngp * ngp <= g2 + 1e-18:
                theta, phi = nxt_t, nxt_p
                moved = True
                break
            step *= 0.5
        if not moved:
            theta = min(max(theta - 0.05 * gt, 1e-3), np.pi - 1e-3)
            phi = phi - 0.05 * gp * float(np.sin(theta))
    return theta, phi


def _spherical_distance(t1, p1, t2, p2):
    v1 = np.array([np.sin(t1) * np.cos(p1), np.sin(t1) * np.sin(p1), np.cos(t1)])
    v2 = np.array([np.sin(t2) * np.cos(p2), np.sin(t2) * np.sin(p2), np.cos(t2)])
    return float(np.arccos(np.clip(np.dot(v1, v2), -1.0, 1.0)))


def _gradient_seeds(radius, n_theta=28, n_phi=56):
    theta, phi = spherical_grid(n_theta, n_phi, pole_eps=0.05)
    r, rt, rp, _, _, _ = finite_derivatives(radius, theta, phi, eps=1e-5)
    gnorm = np.hypot(rt, rp / np.sin(theta))
    median = float(np.median(gnorm))
    seeds = []
    n_t, n_p = gnorm.shape
    for i in range(n_t):
        for j in range(n_p):
            r_neigh = []
            g_neigh = []
            for di in (-1, 0, 1):
                ii = i + di
                if ii < 0 or ii >= n_t:
                    continue
                for dj in (-1, 0, 1):
                    if di == 0 and dj == 0:
                        continue
                    jj = (j + dj) % n_p
                    r_neigh.append(float(r[ii, jj]))
                    g_neigh.append(float(gnorm[ii, jj]))
            rval = float(r[i, j])
            gval = float(gnorm[i, j])
            radius_extremum = (rval <= min(r_neigh) or rval >= max(r_neigh)) and (
                rval < max(r_neigh) or rval > min(r_neigh)
            )
            grad_minimum = gval <= min(g_neigh)
            if radius_extremum or grad_minimum:
                seeds.append((float(theta[i, j]), float(phi[i, j])))
    flat = np.argsort(gnorm.ravel())[:12]
    for idx in flat:
        i, j = np.unravel_index(int(idx), gnorm.shape)
        seeds.append((float(theta[i, j]), float(phi[i, j])))
    return seeds, median, float(np.min(gnorm))


def _pole_critical(radius, north, ring_theta=0.05):
    pole_theta = 0.0 if north else np.pi
    pole_r = float(np.asarray(radius(pole_theta, 0.0)))
    ph = np.linspace(0.0, 2.0 * np.pi, 36, endpoint=False)
    th = ring_theta if north else np.pi - ring_theta
    ring = np.asarray(radius(th, ph), dtype=float)
    if float(np.ptp(ring)) > 5e-4:
        return None
    mean = float(np.mean(ring))
    if pole_r > mean + 1e-6:
        kind = "unstable"
    elif pole_r < mean - 1e-6:
        kind = "stable"
    else:
        kind = "degenerate"
    return {
        "theta": pole_theta,
        "phi": 0.0,
        "radius": pole_r,
        "kind": kind,
        "grad": float(np.ptp(ring)),
        "hess_det": None,
        "hess_trace": None,
    }


def find_critical_points(radius):
    seeds, median_grad, min_grad = _gradient_seeds(radius)
    found = []
    for th0, ph0 in seeds:
        th, ph = _newton_critical(radius, th0, ph0)
        if th <= 0.03 or th >= np.pi - 0.03:
            continue
        gt, gp = _orthonormal_gradient(radius, th, ph)
        gnorm = float(np.hypot(gt, gp))
        if gnorm > 2e-5:
            continue
        if any(_spherical_distance(th, ph, rec["theta"], rec["phi"]) < 0.05 for rec in found):
            continue
        kind, det, trace = classify_hessian(radius, th, ph)
        found.append(
            {
                "theta": float(th),
                "phi": float(ph % (2.0 * np.pi)),
                "radius": float(np.asarray(radius(th, ph))),
                "kind": kind,
                "grad": gnorm,
                "hess_det": det,
                "hess_trace": trace,
            }
        )
    for north in (True, False):
        pole = _pole_critical(radius, north)
        if pole is None:
            continue
        if any(_spherical_distance(pole["theta"], pole["phi"], rec["theta"], rec["phi"]) < 0.08 for rec in found):
            continue
        found.append(pole)
    return found, {"median_grad": median_grad, "min_grad": min_grad, "n_seeds": len(seeds)}


def _ray_radius(points_fn, com, direction, guess_theta, guess_phi):
    theta = float(guess_theta)
    phi = float(guess_phi)
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    for _ in range(16):
        theta = min(max(theta, 1e-4), np.pi - 1e-4)
        point = np.asarray(points_fn(theta, phi), dtype=float).reshape(3)
        rel = point - com
        rel_n = rel / np.linalg.norm(rel)
        helper = np.array([0.0, 0.0, 1.0]) if abs(direction[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        t1 = np.cross(direction, helper)
        t1 /= np.linalg.norm(t1)
        t2 = np.cross(direction, t1)
        residual = np.array([np.dot(rel_n, t1), np.dot(rel_n, t2)])
        if np.linalg.norm(residual) < 1e-10 and np.dot(rel, direction) > 0.0:
            return float(np.dot(rel, direction))
        eps = 1e-5
        rel_t = np.asarray(points_fn(theta + eps, phi), dtype=float).reshape(3) - com
        rel_p = np.asarray(points_fn(theta, phi + eps), dtype=float).reshape(3) - com
        rn_t = rel_t / np.linalg.norm(rel_t)
        rn_p = rel_p / np.linalg.norm(rel_p)
        jac = np.array(
            [
                [np.dot(rn_t - rel_n, t1) / eps, np.dot(rn_p - rel_n, t1) / eps],
                [np.dot(rn_t - rel_n, t2) / eps, np.dot(rn_p - rel_n, t2) / eps],
            ]
        )
        try:
            delta = np.linalg.solve(jac, -residual)
        except np.linalg.LinAlgError:
            delta = -0.2 * residual
        theta += float(delta[0])
        phi += float(delta[1])
    point = np.asarray(points_fn(theta, phi), dtype=float).reshape(3)
    return float(np.linalg.norm(point - com))


def centered_radius_function(radius, com):
    com = np.asarray(com, dtype=float)
    if np.linalg.norm(com) < 1e-7:
        return radius

    def points_fn(theta, phi):
        return surface_points(radius, theta, phi)

    def centered(theta, phi):
        theta_arr = np.asarray(theta, dtype=float)
        phi_arr = np.asarray(phi, dtype=float)
        scalar = theta_arr.ndim == 0 and phi_arr.ndim == 0
        theta_b, phi_b = np.broadcast_arrays(np.atleast_1d(theta_arr), np.atleast_1d(phi_arr))
        out = np.empty(theta_b.shape, dtype=float)
        for idx in np.ndindex(theta_b.shape):
            th = float(theta_b[idx])
            ph = float(phi_b[idx])
            direction = np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)])
            out[idx] = _ray_radius(points_fn, com, direction, th, ph)
        if scalar:
            return float(out.reshape(-1)[0])
        return out.reshape(np.broadcast(theta_arr, phi_arr).shape)

    return centered


def normal_miss_report(radius, com, inner_radius, n_theta=40, n_phi=80):
    theta, phi = spherical_grid(n_theta, n_phi, pole_eps=0.03)
    jet = _surface_jets(radius, theta, phi)
    rel = jet["points"] - np.asarray(com, dtype=float)
    miss = np.linalg.norm(np.cross(rel, jet["normal"]), axis=-1)
    return {
        "min": float(np.min(miss)),
        "median": float(np.median(miss)),
        "max": float(np.max(miss)),
        "ge_inner_fraction": float(np.mean(miss >= inner_radius)),
        "near_com_count": int(np.sum(miss < inner_radius)),
    }


def _counts(critical):
    return {
        "stable": sum(1 for c in critical if c["kind"] == "stable"),
        "unstable": sum(1 for c in critical if c["kind"] == "unstable"),
        "saddle": sum(1 for c in critical if c["kind"] == "saddle"),
        "degenerate": sum(1 for c in critical if c["kind"] == "degenerate"),
    }


def check_radial_body(radius, *, name="body", inner_radius=None):
    volume, com = mass_properties(radius)
    centered = centered_radius_function(radius, com)

    theta_k, phi_k = spherical_grid(56, 112, pole_eps=0.16)
    curvature = gaussian_curvature(centered, theta_k, phi_k)
    k_min = float(np.min(curvature))
    k_max = float(np.max(curvature))
    k_neg_fraction = float(np.mean(curvature < 0.0))
    plane_violation = supporting_plane_violation(radius)

    theta_r, phi_r = spherical_grid(48, 96, pole_eps=0.02)
    radii = np.asarray(centered(theta_r, phi_r), dtype=float)
    r_min = float(np.min(radii))
    r_max = float(np.max(radii))
    radius_range = (r_max - r_min) / r_max if r_max > 0.0 else 0.0

    _, median_grad_probe, min_grad_probe = _gradient_seeds(centered)
    degenerate_sphere = radius_range < 1e-4 or median_grad_probe < 1e-5
    if degenerate_sphere:
        critical = []
        grad_info = {"median_grad": median_grad_probe, "min_grad": min_grad_probe, "n_seeds": 0}
    else:
        critical, grad_info = find_critical_points(centered)
    counts = _counts(critical)

    probe = normal_miss_report(radius, com, 0.0)
    if inner_radius is None:
        inner_radius = 0.5 * max(probe["median"], 1e-6)
    miss = normal_miss_report(radius, com, inner_radius)

    convex = k_min > 1e-4 and k_neg_fraction == 0.0 and plane_violation <= 5e-4
    mono = (
        counts["stable"] == 1
        and counts["unstable"] == 1
        and counts["saddle"] == 0
        and counts["degenerate"] == 0
        and not degenerate_sphere
    )
    kept = bool(convex and mono)

    reasons = []
    if not convex:
        reasons.append("not strictly convex")
    if degenerate_sphere:
        reasons.append("degenerate equilibrium set")
    elif not mono:
        reasons.append(
            "equilibrium counts S={stable} U={unstable} saddle={saddle} degenerate={degenerate}".format(
                **counts
            )
        )

    return {
        "name": name,
        "volume": volume,
        "com": [float(x) for x in np.asarray(com).reshape(3)],
        "com_offset": float(np.linalg.norm(com)),
        "k_min": k_min,
        "k_max": k_max,
        "k_neg_fraction": k_neg_fraction,
        "plane_violation": plane_violation,
        "convex": bool(convex),
        "r_min": r_min,
        "r_max": r_max,
        "radius_range": float(radius_range),
        "inner_radius": float(inner_radius),
        "normal_miss_min": miss["min"],
        "normal_miss_median": miss["median"],
        "normal_miss_max": miss["max"],
        "normal_miss_ge_inner_fraction": miss["ge_inner_fraction"],
        "normals_near_com": miss["near_com_count"],
        "equilibria": critical,
        "counts": counts,
        "median_grad": grad_info["median_grad"],
        "kept": kept,
        "reasons": reasons,
        "solved": False,
        "certificate": "continuous-radial",
    }


def check_body(body, **kwargs):
    report = check_radial_body(body.radius, name=body.name, **kwargs)
    report["params"] = body.params
    return report
