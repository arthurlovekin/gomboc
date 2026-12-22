"""Search a mixed helical radial family past the previous certified range.

A body is archived only when ``analytic.validator.certify`` accepts it and the
COM radius range is either at least 0.10 or a new best above 0.0869. The print
tolerance is unnamed, so ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.convexity import covering_convexity
from analytic.equilibria import find_equilibria
from analytic.mass import com_radius_range, converged_mass_properties
from analytic.radial import mixed_helical_body, spherical_harmonic_body
from analytic.validator import certify


OUT_DIR = Path(__file__).resolve().parent / "certified" / "radial_coefficients"
RANGE_BAR = 0.10
PREVIOUS_BEST = 0.08690837685039214
FORMULA = (
    "r^4 = 1 + 4 beta sin(polar) cos(theta-P) "
    "+ c2 sin(polar)^3 cos(2(theta-P)) + p4 P4"
)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _counts_ok(counts):
    return (
        counts.get("stable") == 1
        and counts.get("unstable") == 1
        and counts.get("saddle") == 0
        and counts.get("degenerate") == 0
    )


def mixed_parameters(**kwargs):
    params = {
        "beta": 0.0,
        "c2": 0.0,
        "env2": 3,
        "c3": 0.0,
        "env3": 4,
        "p2": 0.0,
        "p4": 0.0,
        "p6": 0.0,
    }
    params.update(kwargs)
    return params


def build_mixed(params):
    return mixed_helical_body(
        params["beta"],
        c2=params["c2"],
        env2=params["env2"],
        c3=params["c3"],
        env3=params["env3"],
        p2=params["p2"],
        p4=params["p4"],
        p6=params["p6"],
    )


def _name_mixed(params):
    return "mixed_b{beta:.4f}_c2{c2:.3f}_p4{p4:.4f}".format(**params)


def screen_body(body):
    """Covering, range, and equilibrium counts. Not a substitute for certify."""
    covering = covering_convexity(body)
    if not covering["certified"]:
        return {
            "ok": False,
            "covering": False,
            "min_K": covering.get("min_K_fine"),
            "reason": "covering",
        }
    mass = converged_mass_properties(body)
    radii = com_radius_range(body, mass["com"])
    equilibria = find_equilibria(body, mass["com"])
    return {
        "ok": bool(_counts_ok(equilibria["counts"])),
        "covering": True,
        "range": radii["range"],
        "min_K": covering.get("min_K_fine"),
        "counts": equilibria["counts"],
    }


class SearchLog:
    def __init__(self):
        self.trials = []
        self.kept = []
        self.best_range = PREVIOUS_BEST

    def consider(self, report):
        rng = None if "radius" not in report else report["radius"]["range"]
        row = {
            "name": report["name"],
            "parameters": report["parameters"],
            "certified": report["certified"],
            "reasons": report["reasons"],
            "counts": report.get("counts"),
            "range": rng,
            "solved": False,
        }
        self.trials.append(row)
        keep = bool(
            report["certified"]
            and rng is not None
            and (rng >= RANGE_BAR or rng > self.best_range)
        )
        status = "KEPT" if keep else ("certified" if report["certified"] else "rejected")
        print(f"{status:10s} {report['name']:40s} range={rng} reasons={report['reasons']}", flush=True)
        if keep:
            self.kept.append(report)
            self.best_range = max(self.best_range, rng)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUT_DIR / f"{report['name']}.json"
            path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
        return report


def frontier_parameters():
    """Neighborhood that the range search actually certified or rejected."""
    rows = []
    for beta in (0.0535, 0.0536, 0.0537, 0.0538, 0.0539):
        for c2 in (0.021, 0.022, 0.023):
            for p4 in (0.0185, 0.0190, 0.0195):
                rows.append(mixed_parameters(beta=beta, c2=c2, p4=p4))
    for beta in (0.0538, 0.05385, 0.0539):
        for c2 in (0.023, 0.0235, 0.024):
            for p4 in (0.0195, 0.0200, 0.0205):
                rows.append(mixed_parameters(beta=beta, c2=c2, p4=p4))
    # Negative P6 raised the covering margin and split the stable equilibrium.
    for p6 in (-0.003, -0.006, -0.009):
        rows.append(mixed_parameters(beta=0.0535, c2=0.022, p4=0.019, p6=p6))
    unique = []
    seen = set()
    for params in rows:
        key = (params["beta"], params["c2"], params["p4"], params["p6"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(params)
    return unique


def search_mixed(log):
    notes = [
        "Sloan formula 2 is the helical seed. The second harmonic restores convexity at larger amplitude.",
        "P4 raises the curvature covering margin. Larger P4, a negative P6, or a larger second harmonic split the stable equilibrium.",
        "This family is separate from the linear curvature-tuned phase, the mixed winding phases, and the single zonal Sloan extras.",
    ]
    screened = []
    for params in frontier_parameters():
        body = build_mixed(params)
        screen = screen_body(body)
        print(
            f"screen beta={params['beta']} c2={params['c2']} p4={params['p4']} p6={params['p6']} "
            f"cover={screen.get('covering')} range={screen.get('range')} counts={screen.get('counts')}",
            flush=True,
        )
        if screen.get("ok") and (screen.get("range") or 0.0) > PREVIOUS_BEST:
            screened.append((screen["range"], params, body))
    screened.sort(key=lambda item: item[0], reverse=True)
    for rng, params, body in screened:
        if rng < RANGE_BAR and rng <= log.best_range:
            continue
        report = certify(
            body,
            _name_mixed(params),
            {**params, "formula": FORMULA},
            proof_notes=notes,
        )
        log.consider(report)
    return None if not screened else screened[0]


def search_spherical_harmonics(log):
    notes = [
        "Low-order real spherical harmonics on r = 1 + sum c_lm Y_lm.",
        "Archived only if certify accepts the body and the range beats the current best or reaches 0.10.",
    ]
    trials = (
        {(3, 1): 0.04, (2, 2): 0.01},
        {(3, 1): 0.05, (3, -1): 0.012, (4, 0): 0.01},
        {(2, 2): 0.03, (3, 3): 0.02, (4, 1): 0.01},
    )
    for coeffs in trials:
        body = spherical_harmonic_body(coeffs)
        screen = screen_body(body)
        print(f"sh {coeffs} screen={screen}", flush=True)
        if not screen.get("ok"):
            continue
        rng = screen.get("range") or 0.0
        if rng < RANGE_BAR and rng <= log.best_range:
            continue
        name = "sh_" + "_".join(
            f"{l}{m}_{amp:.3f}".replace("-", "m").replace(".", "p")
            for (l, m), amp in sorted(coeffs.items())
        )
        report = certify(
            body,
            name,
            {
                "coefficients": {f"{l},{m}": amp for (l, m), amp in coeffs.items()},
                "formula": "r = 1 + sum c_lm Y_lm",
            },
            proof_notes=notes,
        )
        log.consider(report)


def run_search():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = SearchLog()
    search_mixed(log)
    search_spherical_harmonics(log)
    ranges = [item["radius"]["range"] for item in log.kept]
    best_range = max(ranges) if ranges else None
    summary = {
        "definition": "convex homogeneous body with exactly one stable and one unstable equilibrium",
        "validator": "analytic.validator.certify",
        "mesh_validator_used": False,
        "print_tolerance": "unnamed",
        "solved": False,
        "range_bar": RANGE_BAR,
        "previous_best": PREVIOUS_BEST,
        "range_bar_reached": bool(best_range is not None and best_range >= RANGE_BAR),
        "n_kept": len(log.kept),
        "kept_names": [item["name"] for item in log.kept],
        "best_certified_range": best_range,
        "trials": log.trials,
    }
    (OUT_DIR / "search_summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8"
    )
    print(
        "kept",
        summary["n_kept"],
        "best range",
        summary["best_certified_range"],
        "bar reached",
        summary["range_bar_reached"],
        flush=True,
    )
    return summary


if __name__ == "__main__":
    run_search()
