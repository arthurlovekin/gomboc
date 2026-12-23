"""Search helical sphere perturbations for mono-monostatic candidates.

The construction follows the sphere-normal picture: start from a sphere whose
center of mass is at the origin, twist the surface with helical ripples so
that inward normals miss a small inner sphere, and keep bodies that remain
convex, homogeneous, and have exactly one stable and one unstable equilibrium.

The live STL validator is not used. Certification here is the continuous
radial checker in eval.continuous_checker.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bodies.radial import (
    RadialBody,
    make_ellipsoid,
    make_helical,
    make_shaped_helical,
    make_sloan1,
    make_sloan2,
    make_smooth_helical,
    make_sphere,
    make_two_harmonic,
    spherical_grid,
)
from eval.continuous_checker import check_body, gaussian_curvature


def _public_report(report):
    skip = {"equilibria"}
    out = {k: v for k, v in report.items() if k not in skip}
    out["equilibria"] = [
        {
            "kind": item["kind"],
            "theta": item["theta"],
            "phi": item["phi"],
            "radius": item["radius"],
        }
        for item in report["equilibria"]
    ]
    return out


def confirm_kept(body, report):
    theta, phi = spherical_grid(80, 160, pole_eps=0.12)
    curvature = gaussian_curvature(body.radius, theta, phi)
    k_min = float(np.min(curvature))
    confirmed = bool(report["kept"] and k_min > 1e-4 and float(np.mean(curvature < 0.0)) == 0.0)
    return {"k_min_confirm": k_min, "confirmed": confirmed}


def pole_curvature_spread(radius, theta=0.06, n_phi=36):
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    curvature = gaussian_curvature(radius, np.full_like(phi, theta), phi)
    return float(np.ptp(curvature))


def nonsmooth_phase_correction_radius(theta, phi, beta=0.036, eps=-0.8941603660583496):
    """Winding-3 correction that cancels the center of mass but not the poles.

    The added phase leaves P'(0) nonzero, so curvature near a pole depends on
    direction. That correction is rejected even if a coarse check looks convex.
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    phase = 3.0 * theta + eps * np.sin(theta) ** 2 * np.sin(2.0 * theta)
    envelope = np.maximum(np.sin(theta), 0.0)
    u = 1.0 + 4.0 * beta * envelope * np.cos(phi - phase)
    if np.any(u <= 0.0):
        return np.full(np.broadcast(theta, phi).shape, np.nan)
    return u ** 0.25


def make_nonsmooth_phase_correction(beta=0.036):
    return RadialBody(
        "nonsmooth_phase_correction",
        lambda th, ph, b=beta: nonsmooth_phase_correction_radius(th, ph, beta=b),
        {
            "family": "nonsmooth_phase_correction",
            "beta": beta,
            "pole_smooth": False,
        },
    )


def evaluate(body):
    t0 = time.time()
    report = check_body(body)
    report["seconds"] = time.time() - t0
    if report["kept"]:
        report.update(confirm_kept(body, report))
        report["kept"] = bool(report["kept"] and report["confirmed"])
        if not report["confirmed"]:
            report["reasons"] = list(report["reasons"]) + ["confirmation curvature failed"]
    else:
        report["k_min_confirm"] = None
        report["confirmed"] = False
    report["solved"] = False
    return report


def max_kept_beta(factory, lo, hi, steps=12):
    best = None
    history = []
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        report = evaluate(factory(mid))
        history.append(_public_report(report))
        if report["kept"]:
            best = report
            lo = mid
        else:
            hi = mid
    return best, history, lo


def write_ascii_stl(path, radius, n_theta=48, n_phi=96):
    theta = np.linspace(0.0, np.pi, n_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    verts = []
    for th in theta:
        if th == 0.0 or th == np.pi:
            r = float(np.asarray(radius(th, 0.0)))
            verts.append([0.0, 0.0, r * np.cos(th)])
        else:
            for ph in phi:
                r = float(np.asarray(radius(th, ph)))
                verts.append(
                    [
                        r * np.sin(th) * np.cos(ph),
                        r * np.sin(th) * np.sin(ph),
                        r * np.cos(th),
                    ]
                )
    # poles are single vertices; rings have n_phi vertices
    def ring_index(ring, j):
        if ring == 0:
            return 0
        if ring == n_theta - 1:
            return 1 + (n_theta - 2) * n_phi
        return 1 + (ring - 1) * n_phi + (j % n_phi)

    faces = []
    for j in range(n_phi):
        faces.append((ring_index(0, 0), ring_index(1, j), ring_index(1, j + 1)))
        faces.append(
            (
                ring_index(n_theta - 1, 0),
                ring_index(n_theta - 2, j + 1),
                ring_index(n_theta - 2, j),
            )
        )
    for ring in range(1, n_theta - 2):
        for j in range(n_phi):
            a = ring_index(ring, j)
            b = ring_index(ring, j + 1)
            c = ring_index(ring + 1, j)
            d = ring_index(ring + 1, j + 1)
            faces.append((a, c, b))
            faces.append((b, c, d))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("solid sphere_normal_candidate\n")
        for i0, i1, i2 in faces:
            p0 = np.asarray(verts[i0], dtype=float)
            p1 = np.asarray(verts[i1], dtype=float)
            p2 = np.asarray(verts[i2], dtype=float)
            normal = np.cross(p1 - p0, p2 - p0)
            norm = np.linalg.norm(normal)
            if norm == 0.0:
                continue
            normal = normal / norm
            handle.write(
                "  facet normal {:.9e} {:.9e} {:.9e}\n".format(*normal)
            )
            handle.write("    outer loop\n")
            for p in (p0, p1, p2):
                handle.write("      vertex {:.9e} {:.9e} {:.9e}\n".format(*p))
            handle.write("    endloop\n")
            handle.write("  endfacet\n")
        handle.write("endsolid sphere_normal_candidate\n")


def run_search():
    started = time.time()
    controls = []
    for body in (make_sphere(), make_ellipsoid(), make_sloan1(0.02), make_sloan1(0.05), make_sloan2(0.02)):
        controls.append(_public_report(evaluate(body)))

    kept = []
    trials = []

    def consider(body, require_pole_smooth=False):
        report = evaluate(body)
        spread = pole_curvature_spread(body.radius)
        report["pole_curvature_spread"] = spread
        if require_pole_smooth and spread > 0.02:
            report["kept"] = False
            report["confirmed"] = False
            report["reasons"] = list(report["reasons"]) + ["correction is not smooth at the poles"]
        trials.append(_public_report(report))
        if report["kept"]:
            kept.append((body, report))
        return report

    # Helical winding scan. Odd windings near Sloan's 5 keep the COM closer to the origin.
    for winding in (5.0, 7.0, 9.0, 11.0):
        for beta in np.linspace(0.004, 0.040, 10):
            consider(make_helical(float(beta), winding))

    # Sloan's two published phases, pushed toward the convexity boundary.
    sloan1_best, sloan1_hist, sloan1_beta = max_kept_beta(make_sloan1, 0.01, 0.05)
    sloan2_best, sloan2_hist, sloan2_beta = max_kept_beta(make_sloan2, 0.01, 0.05)
    trials.extend(sloan1_hist)
    trials.extend(sloan2_hist)
    if sloan1_best is not None:
        kept.append((make_sloan1(sloan1_best["params"]["beta"]), sloan1_best))
    if sloan2_best is not None:
        kept.append((make_sloan2(sloan2_best["params"]["beta"]), sloan2_best))

    # Polar flattening plus a helix. These usually create extra equilibria.
    for polar in (-0.04, -0.02, 0.02, 0.04):
        for beta in (0.01, 0.02, 0.03):
            consider(make_helical(beta, 5.0, polar=polar))

    # A second helical harmonic.
    for gamma in (0.002, 0.004, 0.008):
        for beta in (0.012, 0.020, 0.028):
            consider(make_two_harmonic(beta, gamma))

    # Slower windings raise the convex amplitude, but once the checker moves
    # the origin to the true center of mass they gain extra equilibria.
    # These checks recenter, so only a few representative trials are run.
    for winding, beta in ((3.0, 0.052), (3.0, 0.058), (3.5, 0.058), (4.0, 0.052)):
        consider(make_helical(beta, winding))

    # COM-cancelled phase near winding 3.8, with polar shaping that does not
    # add equilibria, and envelopes that concentrate or spread the ripple.
    for polar in (-0.026, -0.020, -0.010, 0.0, 0.010):
        for beta in (0.034, 0.037, 0.039, 0.040):
            consider(make_shaped_helical(beta, polar=polar))
    # A non-sine envelope shifts the center of mass. One trial records that
    # the recentered body is still judged by the continuous checker.
    consider(make_shaped_helical(0.036, polar=-0.026, envelope_power=1.15))

    # Polar -0.026 adds equilibria at smaller amplitudes and is kept only in a
    # narrow band below the convexity boundary. Scan that band directly.
    shaped_beta = None
    for polar in (-0.024, -0.025, -0.026):
        for beta in np.linspace(0.0392, 0.0404, 7):
            report = consider(make_shaped_helical(float(beta), polar=polar))
            if report["kept"] and (shaped_beta is None or float(beta) > shaped_beta):
                shaped_beta = float(beta)

    # Smooth correction of the winding-3 body. The uncorrected winding is not
    # smooth at the poles, and a center-of-mass correction that leaves the
    # poles unsmooth is rejected. The pole-smooth phase keeps two equilibria
    # and can be kept below its convexity boundary, but range 0.10 is not convex.
    consider(make_nonsmooth_phase_correction(0.036), require_pole_smooth=True)
    consider(make_nonsmooth_phase_correction(0.052), require_pole_smooth=True)
    smooth_beta = None
    for polar in (-0.0285, -0.028, -0.024, -0.012, 0.0):
        for beta in (0.0400, 0.0424, 0.0432, 0.0434, 0.0435, 0.04352):
            report = consider(make_smooth_helical(float(beta), polar=polar), require_pole_smooth=True)
            if report["kept"] and (smooth_beta is None or report["radius_range"] > smooth_beta):
                smooth_beta = report["radius_range"]
    consider(make_smooth_helical(0.052, polar=0.0), require_pole_smooth=True)
    consider(make_smooth_helical(0.054, polar=-0.024), require_pole_smooth=True)
    consider(make_smooth_helical(0.0435, polar=-0.029), require_pole_smooth=True)

    # Deduplicate kept bodies by family parameters and keep the largest range.
    unique = {}
    for body, report in kept:
        key = json.dumps(report.get("params", {}), sort_keys=True)
        prev = unique.get(key)
        if prev is None or report["radius_range"] > prev[1]["radius_range"]:
            unique[key] = (body, report)
    kept_unique = list(unique.values())
    kept_unique.sort(key=lambda item: item[1]["radius_range"], reverse=True)

    best = kept_unique[0] if kept_unique else None
    stl_path = None
    if best is not None:
        stl_path = os.path.join(ROOT, "results", "best_kept_candidate.stl")
        write_ascii_stl(stl_path, best[0].radius)

    best_range = None if best is None else best[1]["radius_range"]
    reached_range = bool(best_range is not None and best_range >= 0.10)
    summary = {
        "method": "helical sphere-normal perturbation with continuous radial checker",
        "certificate": "continuous-radial",
        "mesh_validator_used": False,
        "solved": False,
        "reached_radius_range_0_10": reached_range,
        "largest_kept_radius_range": best_range,
        "solved_reason": "radius range of every kept body is below 0.10, and no print was made",
        "n_trials": len(trials),
        "n_kept": len(kept_unique),
        "elapsed_seconds": time.time() - started,
        "sloan1_boundary_beta": sloan1_beta,
        "sloan2_boundary_beta": sloan2_beta,
        "shaped_boundary_beta": shaped_beta,
        "smooth_boundary_range": smooth_beta,
        "controls": controls,
        "kept": [_public_report(report) for _, report in kept_unique],
        "best": None if best is None else _public_report(best[1]),
        "best_stl": stl_path,
        "trials": trials,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "sphere_normal_search.json"),
    )
    args = parser.parse_args()
    summary = run_search()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    best = summary["best"]
    print("trials", summary["n_trials"], "kept", summary["n_kept"], "elapsed", round(summary["elapsed_seconds"], 2))
    if best is None:
        print("no kept candidate")
    else:
        print(
            "best",
            best["name"],
            best.get("params"),
            "range",
            round(best["radius_range"], 4),
            "S/U",
            best["counts"]["stable"],
            best["counts"]["unstable"],
            "solved",
            best["solved"],
        )
    print("wrote", args.out)


if __name__ == "__main__":
    main()
