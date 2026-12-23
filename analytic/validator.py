"""Analytic gömböc validator.

A mesh contact count is not used. Certification requires:
- positive radial graph
- converged COM
- computer-assisted convexity from Gaussian curvature
- exactly one stable and one unstable equilibrium of COM height
- no saddles or degenerate equilibria
- Poincaré-Hopf checksum 2
"""

from __future__ import annotations

import numpy as np

from analytic.convexity import covering_convexity, supporting_plane_violation
from analytic.equilibria import find_equilibria, polar_equilibria_from_radius
from analytic.mass import com_radius_range, converged_mass_properties


RANGE_BAR = 0.10


def _positive_radius(radius_fn):
    theta = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
    polar = np.linspace(0.0, np.pi, 33)
    theta_grid, polar_grid = np.meshgrid(theta, polar)
    radius = np.asarray(radius_fn(theta_grid, polar_grid), dtype=np.float64)
    return {
        "ok": bool(np.all(np.isfinite(radius)) and np.all(radius > 0.0)),
        "min_radius": float(np.min(radius)),
        "max_radius": float(np.max(radius)),
    }


def certify(radius_fn, name, parameters, proof_notes=None, lemma=None):
    report = {
        "name": name,
        "parameters": parameters,
        "certified": False,
        "solved": False,
        "reasons": [],
        "proof_notes": proof_notes or [],
        "lemma": lemma,
    }
    positivity = _positive_radius(radius_fn)
    report["positivity"] = positivity
    if not positivity["ok"]:
        report["reasons"].append("radius is not positive and finite")
        return report

    try:
        mass = converged_mass_properties(radius_fn)
    except ValueError as exc:
        report["reasons"].append(str(exc))
        return report
    report["volume"] = mass["volume"]
    report["com"] = mass["com"].tolist()
    report["com_delta"] = mass.get("com_delta")
    report["mass_history"] = mass.get("history")

    convexity = covering_convexity(radius_fn)
    report["convexity"] = {
        key: value
        for key, value in convexity.items()
        if key != "polar_caps"
    }
    report["convexity"]["pole_charts"] = convexity["pole_charts"]
    support = supporting_plane_violation(radius_fn)
    report["supporting_plane_sampling"] = support

    com_norm = float(np.linalg.norm(mass["com"]))
    report["com_norm"] = com_norm
    use_poles = bool(
        lemma is not None
        and lemma.get("holds")
        and com_norm <= 1e-7
    )
    if use_poles:
        equilibria = polar_equilibria_from_radius(radius_fn, mass["com"])
        if equilibria is None:
            equilibria = find_equilibria(radius_fn, mass["com"])
            report["equilibrium_method"] = "gauss_map_after_pole_check_failed"
        else:
            report["equilibrium_method"] = "lemma_a1_poles_after_com_centering"
    else:
        equilibria = find_equilibria(radius_fn, mass["com"])
        report["equilibrium_method"] = "gauss_map"
    report["equilibria"] = equilibria["equilibria"]
    report["counts"] = equilibria["counts"]
    report["continuum"] = equilibria.get("continuum", False)
    if equilibria.get("residual_field"):
        report["residual_field"] = equilibria["residual_field"]
    checksum = (
        equilibria["counts"]["stable"]
        - equilibria["counts"]["saddle"]
        + equilibria["counts"]["unstable"]
    )
    report["poincare_hopf"] = checksum

    radii = com_radius_range(radius_fn, mass["com"])
    report["radius"] = radii
    report["range_meets_bar"] = bool(radii["range"] >= RANGE_BAR)

    if lemma is not None and not lemma.get("holds", True) and "holds_for_radial_critical_points" not in lemma:
        report["reasons"].append("family lemma check failed")
    if not convexity["certified"]:
        if convexity["sampling_positive"]:
            report["reasons"].append("curvature stayed positive on samples, but the covering margin did not close")
        else:
            report["reasons"].append("not analytically convex: Gaussian curvature is not certified positive")
    if support["max_violation"] > 1e-6:
        report["reasons"].append("sampled supporting-plane violation is positive")
    counts = equilibria["counts"]
    if report.get("continuum"):
        report["reasons"].append("equilibrium residual vanishes on a continuum")
    if counts["degenerate"]:
        report["reasons"].append("degenerate equilibrium")
    if not (counts["stable"] == 1 and counts["unstable"] == 1 and counts["saddle"] == 0):
        report["reasons"].append(
            "equilibrium counts are S={stable}, U={unstable}, saddle={saddle}".format(**counts)
        )
    if checksum != 2:
        report["reasons"].append("Poincaré-Hopf checksum is not 2")

    report["certified"] = len(report["reasons"]) == 0
    # Print tolerance is unnamed, so solved stays false even if range meets 0.10.
    report["solved"] = False
    report["solved_blockers"] = [
        "print tolerance is unnamed",
    ]
    if not report["certified"]:
        report["solved_blockers"].append("body is not certified")
    elif not report["range_meets_bar"]:
        report["solved_blockers"].append("COM radius range is below 0.10")
    return report
