"""Whole-body helix and a cleaner crease along that helix.

A smooth body is certified only by ``analytic.validator.certify``. An edged
hull is accepted only by ``support_function_edge_hull``. The smooth analytic
validator is not a certificate for an edged body. ``solved`` stays false.
"""

from __future__ import annotations

import numpy as np

from analytic.robust_range_search import measure_equilibrium_well, polished_com_radius_range
from analytic.search import LINEAR_PHASE_B
from analytic.split_helix_search import BASE, FORMULA, INTERSECTION, intersection_body
from analytic.validator import certify


SMOOTH_CHECKER = "analytic.validator.certify"
EDGE_CHECKER = "support_function_edge_hull"

# Intersecting-helix body at the previous certified scale.
SMOOTH_SCALE_PREVIOUS = 0.996
SMOOTH_RANGE_PREVIOUS = 0.13258171026131252
SMOOTH_HESSIAN_PREVIOUS = 0.008386780981227642
SMOOTH_RHO_MAX = 1.0797492073230048

# Largest helical scale whose curvature covering still closed in this search.
WHOLE_BODY_SCALE = 0.99625
WHOLE_BODY_NAME = "cross_helix_s0.99625_a0.0027_k1.15_t0.0005_p4m0.0079"

# Long fading crease that follows the helical ridge with a small poke.
CLEAN_HALF_LENGTH = 0.60
CLEAN_POKE = 0.007
CLEAN_COUNT = 161
CLEAN_NAME = "alignclean_L0.60_p0.007"

ALIGNLONG_RANGE = 0.1539423345565938
ALIGNLONG_HESSIAN = 0.006978498797353635
ALIGNLONG_HEIGHT = 3.488398640838497e-05
ALIGNLONG_RHO_MIN = 0.9378526719475043
ALIGNLONG_RHO_MAX = 1.1084973403745355

STABLE_HESSIAN_FLOOR = 0.004947272880806503
STABLE_HEIGHT_FLOOR = 2.4755698698197826e-05


def whole_body_params(scale=WHOLE_BODY_SCALE):
    params = dict(INTERSECTION)
    params["scale"] = float(scale)
    return params


def whole_body_helix(scale=WHOLE_BODY_SCALE):
    """Smooth intersecting-helix body at the given helical scale."""
    return intersection_body(whole_body_params(scale))


def helix_radius_share(rho_min, rho_max, smooth_rho_max=SMOOTH_RHO_MAX):
    """Fraction of the COM-radius span that is not a rise of the maximum radius.

    A smooth helix has share 1. A poke that only lifts the maximum radius
    lowers the share.
    """
    span = float(rho_max) - float(rho_min)
    if span <= 0.0:
        raise ValueError("COM-radius span must be positive")
    extra = max(0.0, float(rho_max) - float(smooth_rho_max))
    return float(1.0 - extra / span)


def alignlong_helix_share():
    return helix_radius_share(ALIGNLONG_RHO_MIN, ALIGNLONG_RHO_MAX, SMOOTH_RHO_MAX)


def well_at_least_alignlong(hessian, height):
    return bool(
        hessian is not None
        and height is not None
        and float(hessian) >= ALIGNLONG_HESSIAN
        and float(height) >= ALIGNLONG_HEIGHT
    )


def clears_stable_floor(hessian, height):
    return bool(
        hessian is not None
        and height is not None
        and float(hessian) >= STABLE_HESSIAN_FLOOR
        and float(height) >= STABLE_HEIGHT_FLOOR
    )


def beats_elegance(rho_min, rho_max, hessian, height, smooth_rho_max=SMOOTH_RHO_MAX):
    """More of the radius change comes from the helix, and the well stays as deep as alignlong."""
    share = helix_radius_share(rho_min, rho_max, smooth_rho_max)
    return bool(share > alignlong_helix_share() and well_at_least_alignlong(hessian, height))


def certify_whole_body_helix(scale=WHOLE_BODY_SCALE, name=WHOLE_BODY_NAME):
    """Certify a smooth whole-body helix with the analytic validator."""
    params = whole_body_params(scale)
    body = intersection_body(params)
    report = certify(
        body,
        name,
        {
            "formula": FORMULA,
            "base": BASE,
            "intersection": {
                "scale": params["scale"],
                "p4": params["p4"],
                "theta_u": params["theta_u"],
                "polar_u": params["polar_u"],
                "ridges": [list(item) for item in params["ridges"]],
            },
            "coeffs": list(LINEAR_PHASE_B),
        },
        proof_notes=[
            "Three helical ridges cross at the unstable equilibrium.",
            "The smooth analytic validator certified this radial graph.",
            "The helical scale is the largest tried value whose curvature covering still closed.",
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
