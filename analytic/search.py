"""Try analytic parameterizations and keep every certified body."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.bodies import (
    linear_sloan_like_radius,
    scaled_power_sloan_radius,
    sphere,
    spheroid,
    wrapped_cosine_radius,
)
from analytic.calibrate import calibrate_vd_c
from analytic.jets import sloan1_body, sloan2_body, sloan_n_body, varkonyi_domokos_body
from analytic.proofs import (
    sloan_com_integral,
    sloan_p_cubic,
    sloan_p_linear,
    sloan_radial_critical_points,
    varkonyi_domokos_lemma_a1,
)
from analytic.validator import certify


OUT_DIR = Path(__file__).resolve().parent / "certified"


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


def _record(report):
    return {
        "name": report["name"],
        "parameters": report["parameters"],
        "certified": report["certified"],
        "reasons": report["reasons"],
        "counts": report.get("counts"),
        "range": None if "radius" not in report else report["radius"]["range"],
        "com": report.get("com"),
        "min_K": None if "convexity" not in report else report["convexity"].get("min_K_fine"),
        "equilibrium_method": report.get("equilibrium_method"),
        "solved": False,
    }


def _bisect_certified(builder, lemma, lo, hi, steps=8):
    best = None
    best_beta = None
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        report = certify(builder(mid), "bisect", {"beta": mid}, lemma=lemma)
        if report["certified"]:
            best = report
            best_beta = mid
            lo = mid
        else:
            hi = mid
    return best_beta, best, lo, hi


def run_search():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trials = []
    certified = []

    def consider(report):
        row = _record(report)
        trials.append(row)
        if report["certified"]:
            certified.append(report)
            path = OUT_DIR / f"{report['name']}.json"
            path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
        status = "CERTIFIED" if report["certified"] else "rejected"
        print(f"{status:10s} {report['name']:28s} range={row['range']} reasons={report['reasons']}")
        return report

    consider(certify(sphere, "control_sphere", {}))
    consider(certify(lambda theta, polar: spheroid(theta, polar, 1.0, 1.25), "control_spheroid", {"axis_c": 1.25}))

    # 2006 family: calibrate c so the COM is at the origin, then raise d while the certificate holds.
    vd_candidates = []
    for d in (1.0e-5, 3.0e-5, 5.0e-5, 6.0e-5, 7.0e-5, 1.0e-4):
        c = float(calibrate_vd_c(d))
        lemma = varkonyi_domokos_lemma_a1(c)
        body = varkonyi_domokos_body(c, d)
        report = certify(
            body,
            f"varkonyi_domokos_d{d:.0e}",
            {"c": c, "d": d, "formula": "R = 1 + d * DeltaR, equations (1)-(8)"},
            proof_notes=[
                "Lemma A.1: only the poles are critical points of R for c>0.",
                "c is calibrated so the homogeneous COM is at the origin.",
                "Convexity is a curvature-covering check plus Cartesian pole charts.",
            ],
            lemma=lemma,
        )
        consider(report)
        if report["certified"]:
            vd_candidates.append(report)

    sloan_notes = [
        "Published beta is only a candidate until this validator certifies it.",
        "Radial critical points follow from the Sloan case split, then COM centering.",
        "Convexity is checked independently; the note's beta bound is not assumed.",
    ]
    print("Sloan1 COM integral", sloan_com_integral(lambda polar: sloan_p_linear(polar, 5.0)))
    print("Sloan2 COM integral", sloan_com_integral(sloan_p_cubic))

    for beta in (0.01, 0.02, 0.05, 0.15):
        consider(
            certify(
                sloan1_body(beta),
                f"sloan1_beta{beta:.2f}",
                {"beta": beta, "formula": "r^4 = 1 + 4 beta sin(polar) cos(theta - 5 polar)"},
                proof_notes=sloan_notes,
                lemma=sloan_radial_critical_points("sloan1"),
            )
        )
    best_beta, best_report, _, _ = _bisect_certified(
        sloan1_body, sloan_radial_critical_points("sloan1"), 0.02, 0.04
    )
    if best_report is not None:
        best_report["name"] = f"sloan1_beta{best_beta:.5f}"
        best_report["parameters"] = {"beta": best_beta, "search": "largest certified beta in (0.02, 0.04)"}
        consider(best_report)

    for beta in (0.01, 0.02, 0.05, 0.17):
        consider(
            certify(
                sloan2_body(beta),
                f"sloan2_beta{beta:.2f}",
                {"beta": beta, "formula": "r^4 = 1 + 4 beta sin(polar) cos(theta - P(polar))"},
                proof_notes=sloan_notes,
                lemma=sloan_radial_critical_points("sloan2"),
            )
        )
    best_beta, best_report, _, _ = _bisect_certified(
        sloan2_body, sloan_radial_critical_points("sloan2"), 0.02, 0.045
    )
    if best_report is not None:
        best_report["name"] = f"sloan2_beta{best_beta:.5f}"
        best_report["parameters"] = {"beta": best_beta, "search": "largest certified beta in (0.02, 0.045)"}
        consider(best_report)

    for n in (7, 9):
        consider(
            certify(
                sloan_n_body(0.01, n),
                f"sloan_n{n}_beta0.01",
                {"beta": 0.01, "n": n},
                proof_notes=["Odd n>=5 satisfies the Sloan COM integral; convexity is checked here."],
            )
        )

    for beta in (0.02, 0.04):
        consider(
            certify(
                lambda theta, polar, b=beta: linear_sloan_like_radius(theta, polar, b, 5.0),
                f"linear_sloan_like_beta{beta:.2f}",
                {"beta": beta, "formula": "r = 1 + beta sin(polar) cos(theta - 5 polar)"},
                proof_notes=["COM is not forced to the origin by the r^4 identity."],
            )
        )
        consider(
            certify(
                lambda theta, polar, b=beta: scaled_power_sloan_radius(theta, polar, b, power=2.0, n=5.0),
                f"power2_sloan_beta{beta:.2f}",
                {"beta": beta, "power": 2.0},
            )
        )

    consider(
        certify(
            lambda theta, polar: wrapped_cosine_radius(theta, polar),
            "wrapped_cosine_old_experiment",
            {"wrap": 1.0, "dr": 0.2},
            proof_notes=["Old plot family; not a published gömböc formula."],
        )
    )

    summary = {
        "definition": "convex homogeneous body with exactly one stable and one unstable equilibrium",
        "mesh_validator_used": False,
        "print_tolerance": "unnamed",
        "solved": False,
        "n_trials": len(trials),
        "n_certified": len(certified),
        "certified_names": [item["name"] for item in certified],
        "best_certified_range": max((item["radius"]["range"] for item in certified), default=None),
        "trials": trials,
    }
    (OUT_DIR / "search_summary.json").write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
    print("certified", summary["n_certified"], "best range", summary["best_certified_range"])
    return summary


if __name__ == "__main__":
    run_search()
