"""Redistribute the whole-body helix past the uniform-scale covering wall.

Raising the same helical scale past ``0.99625`` is not this search. The second
phase harmonic and the first helical amplitude move together, so a smooth body
can certify a larger COM-radius range. A smooth body is kept only when
``analytic.validator.certify`` accepts it. An edged hull is accepted only by
``support_function_edge_hull``. ``solved`` stays false.
"""

from __future__ import annotations

import numpy as np

from analytic.robust_range_search import measure_equilibrium_well, polished_com_radius_range
from analytic.search import LINEAR_PHASE_B
from analytic.split_helix_search import BASE, FORMULA, INTERSECTION, intersection_body
from analytic.validator import certify
from analytic.whole_body_search import (
    SMOOTH_CHECKER,
    SMOOTH_RHO_MAX,
    helix_radius_share,
)


EDGE_CHECKER = "support_function_edge_hull"

# Previous certified uniform-scale body.
PREVIOUS_SCALE = 0.99625
PREVIOUS_POLISHED_RANGE = 0.13261145649197628
PREVIOUS_HESSIAN = 0.008387535186418191
PREVIOUS_HEIGHT = 4.1929221162306796e-05

# Phase and amplitude redistribution that still closed covering.
PHASE_C1_DELTA = 0.13
BETA_DELTA = 0.003732
REDIST_SCALE = 0.99625
REDIST_P4 = -0.0079
REDIST_NAME = "cross_helix_s0.99625_c1p0.130_b0.071882_p4m0.0079"

# Cleaner crease: smallest dense-accepted poke on half-length 0.60.
CLEAN_HALF_LENGTH = 0.60
CLEAN_POKE = 0.0066
CLEAN_COUNT = 161
CLEAN_NAME = "alignclean_L0.60_p0.0066"

# Stable well of the previous cleaner crease. A new crease must stay at least this deep.
ALIGNCLEAN_HESSIAN = 0.008219611769351843
ALIGNCLEAN_HEIGHT = 4.108974736916071e-05

STABLE_HESSIAN_FLOOR = 0.004947272880806503
STABLE_HEIGHT_FLOOR = 2.4755698698197826e-05


def redistributed_coeffs(c1_delta=PHASE_C1_DELTA):
    coeffs = [float(value) for value in LINEAR_PHASE_B]
    coeffs[1] = coeffs[1] + float(c1_delta)
    return tuple(coeffs)


def redistributed_base(beta_delta=BETA_DELTA):
    base = dict(BASE)
    base["beta"] = float(BASE["beta"]) + float(beta_delta)
    return base


def redistributed_params(scale=REDIST_SCALE, p4=REDIST_P4):
    params = dict(INTERSECTION)
    params["scale"] = float(scale)
    params["p4"] = float(p4)
    params["ridges"] = tuple(tuple(item) for item in INTERSECTION["ridges"])
    return params


def redistributed_helix(c1_delta=PHASE_C1_DELTA, beta_delta=BETA_DELTA):
    """Smooth intersecting-helix body with the second phase harmonic retuned."""
    return intersection_body(
        redistributed_params(),
        redistributed_base(beta_delta),
        redistributed_coeffs(c1_delta),
    )


def well_at_least_alignclean(hessian, height):
    return bool(
        hessian is not None
        and height is not None
        and float(hessian) >= ALIGNCLEAN_HESSIAN
        and float(height) >= ALIGNCLEAN_HEIGHT
    )


def clears_stable_floor(hessian, height):
    return bool(
        hessian is not None
        and height is not None
        and float(hessian) >= STABLE_HESSIAN_FLOOR
        and float(height) >= STABLE_HEIGHT_FLOOR
    )


def certify_redistributed_helix(
    c1_delta=PHASE_C1_DELTA,
    beta_delta=BETA_DELTA,
    name=REDIST_NAME,
):
    """Certify the redistributed smooth helix with the analytic validator."""
    params = redistributed_params()
    base = redistributed_base(beta_delta)
    coeffs = redistributed_coeffs(c1_delta)
    body = intersection_body(params, base, coeffs)
    report = certify(
        body,
        name,
        {
            "formula": FORMULA,
            "base": base,
            "intersection": {
                "scale": params["scale"],
                "p4": params["p4"],
                "theta_u": params["theta_u"],
                "polar_u": params["polar_u"],
                "ridges": [list(item) for item in params["ridges"]],
            },
            "coeffs": list(coeffs),
            "phase_c1_delta": float(c1_delta),
            "beta_delta": float(beta_delta),
        },
        proof_notes=[
            "Three helical ridges cross at the unstable equilibrium.",
            "The second phase harmonic and the first helical amplitude were moved together.",
            "The smooth analytic validator certified this radial graph.",
        ],
    )
    report["checker"] = SMOOTH_CHECKER
    report["smooth_validator_used"] = True
    if report.get("certified") and report.get("equilibria"):
        com = np.asarray(report["com"], dtype=np.float64)
        wells = {}
        for item in report["equilibria"]:
            if item["kind"] in ("stable", "unstable"):
                wells[item["kind"]] = measure_equilibrium_well(body, item, com)
        polished = polished_com_radius_range(body, com)
        report["robustness"] = {
            "com": report["com"],
            "counts": report["counts"],
            "wells": wells,
            "polished_radius": polished,
        }
        if "stable" in wells and "unstable" in wells:
            report["robustness"]["height_gap"] = float(
                wells["unstable"]["height"] - wells["stable"]["height"]
            )
        report["helix_share"] = helix_radius_share(
            polished["rho_min"], polished["rho_max"], polished["rho_max"]
        )
    report["solved"] = False
    return report, body


def crease_underlying_body():
    """Scale-0.996 intersecting helix used by the cleaner ridge crease."""
    return intersection_body()
