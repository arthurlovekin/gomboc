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
from analytic.jets import (
    corrected_linear_phase_body,
    mixed_phase_body,
    phase_power_body,
    sloan1_body,
    sloan2_body,
    sloan_n_body,
    spheroid_wave_body,
    varkonyi_domokos_body,
    zonal_sloan_body,
)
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

    _continue_range_search(consider)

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


# Phase found by minimizing equatorial curvature while keeping the COM near the origin.
# It is a trial family, not a published formula.
LINEAR_PHASE_B = (2.48362049, -0.77244872, 0.35893107, 0.25649812, 0.01688372, -0.01932349)
R4_PHASE_A = (3.2374, -0.3091, 0.2585, 0.0428, -0.0274)


def _continue_range_search(consider):
    """Search past Sloan formula 2. Keep a body only if certify() accepts it."""
    notes = [
        "Trial family for the range search. Not a published gömböc formula.",
        "Kept only when the analytic validator certifies convexity and exactly two equilibria.",
    ]

    # Higher winding: COM can still vanish, but curvature fails at smaller amplitude.
    for n, betas in (
        (7, (0.012, 0.015, 0.018)),
        (9, (0.010, 0.012)),
        (11, (0.006, 0.008)),
        (13, (0.004, 0.006)),
    ):
        for beta in betas:
            consider(
                certify(
                    sloan_n_body(beta, n),
                    f"sloan_n{n}_beta{beta:.3f}",
                    {"beta": beta, "n": n, "formula": "r^4 = 1 + 4 beta sin(polar) cos(theta - n polar)"},
                    proof_notes=notes,
                )
            )

    # Mixed phases. The n=2 and n=3 amplitudes cancel the Sloan COM integral.
    i2, i3, i4 = 0.8, 0.39269908169872414, 0.11428571428571427
    for a2 in (0.030, 0.040, 0.046):
        a3 = a2 * i2 / i3
        consider(
            certify(
                mixed_phase_body((a3, a2), (3.0, 2.0), (0.0, -0.5 * np.pi)),
                f"mixed_n2n3_a2_{a2:.3f}",
                {"a2": a2, "a3": a3, "windings": [3, 2], "shifts": [0.0, -0.5 * np.pi]},
                proof_notes=notes + ["Amplitudes chosen so the first-moment COM integral cancels."],
            )
        )
    for a4 in (0.050, 0.056):
        a3 = a4 * i4 / i3
        consider(
            certify(
                mixed_phase_body((a3, a4), (3.0, 4.0), (0.0, 0.5 * np.pi)),
                f"mixed_n3n4_a4_{a4:.3f}",
                {"a3": a3, "a4": a4, "windings": [3, 4]},
                proof_notes=notes,
            )
        )
    consider(
        certify(
            mixed_phase_body((0.015, 0.008), (5.0, 7.0), (0.0, 0.0)),
            "mixed_n5n7",
            {"a5": 0.015, "a7": 0.008},
            proof_notes=notes + ["Both windings have a vanishing Sloan COM integral."],
        )
    )

    # Extra radial terms.
    for kind, gamma, beta in (
        ("p2", -0.08, 0.03),
        ("p2", -0.12, 0.04),
        ("p2", -0.02, 0.031),
        ("cos", 0.08, 0.03),
        ("cos3", 0.04, 0.02),
    ):
        consider(
            certify(
                zonal_sloan_body(beta, gamma, kind=kind),
                f"zonal_{kind}_g{gamma:+.2f}_b{beta:.3f}",
                {"beta": beta, "gamma": gamma, "kind": kind},
                proof_notes=notes,
            )
        )
    for axis_c, beta, n in ((0.90, 0.03, 5.0), (0.92, 0.04, 5.0), (0.90, 0.03, 7.0), (1.10, 0.03, 5.0)):
        consider(
            certify(
                spheroid_wave_body(axis_c, beta, n=n),
                f"spheroid_c{axis_c:.2f}_b{beta:.2f}_n{n:.0f}",
                {"axis_c": axis_c, "beta": beta, "n": n},
                proof_notes=notes,
            )
        )

    # Amplitude continuation of curvature-tuned phases.
    for beta in (0.034, 0.036, 0.038):
        consider(
            certify(
                phase_power_body(beta, R4_PHASE_A, power=4.0),
                f"r4_phase_a_beta{beta:.3f}",
                {"beta": beta, "coeffs": list(R4_PHASE_A), "power": 4.0},
                proof_notes=notes,
            )
        )
    best_beta, best_report, _, _ = _bisect_certified(
        lambda beta: phase_power_body(beta, LINEAR_PHASE_B, power=1.0),
        None,
        0.040,
        0.046,
        steps=6,
    )
    if best_report is not None:
        best_report["name"] = f"linear_phase_b_beta{best_beta:.5f}"
        best_report["parameters"] = {
            "beta": best_beta,
            "coeffs": list(LINEAR_PHASE_B),
            "power": 1.0,
            "search": "largest certified beta in (0.040, 0.046)",
        }
        consider(best_report)
    for beta in (0.044, 0.046, 0.050, 0.053):
        consider(
            certify(
                phase_power_body(beta, LINEAR_PHASE_B, power=1.0),
                f"linear_phase_b_beta{beta:.3f}",
                {"beta": beta, "coeffs": list(LINEAR_PHASE_B), "power": 1.0},
                proof_notes=notes,
            )
        )


def run_correction_search():
    """Small corrections of the three near misses. Keep a body only if certify() accepts it."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "search_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "definition": "convex homogeneous body with exactly one stable and one unstable equilibrium",
            "mesh_validator_used": False,
            "print_tolerance": "unnamed",
            "solved": False,
            "trials": [],
            "certified_names": [],
        }
    trials = list(summary.get("trials", []))
    certified_names = list(summary.get("certified_names", []))
    notes = [
        "Small correction of a near miss. Not a published gömböc formula.",
        "Kept only when the analytic validator certifies convexity and exactly two equilibria.",
    ]

    def consider(report):
        row = _record(report)
        trials.append(row)
        if report["certified"]:
            if report["name"] not in certified_names:
                certified_names.append(report["name"])
            path = OUT_DIR / f"{report['name']}.json"
            path.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
        status = "CERTIFIED" if report["certified"] else "rejected"
        print(f"{status:10s} {report['name']:32s} range={row['range']} reasons={report['reasons']}")
        return report

    # Linear phase at beta 0.053 missed only because Gaussian curvature turned negative.
    # A pole-smooth second harmonic restores curvature. p>=2 keeps the poles C2.
    for beta, delta, power in (
        (0.053, 0.004, 2.0),
        (0.053, 0.004, 3.0),
        (0.0535, 0.0045, 2.0),
        (0.054, 0.004, 2.0),
        (0.054, 0.0045, 3.0),
        (0.053, 0.004, 1.0),
    ):
        consider(
            certify(
                corrected_linear_phase_body(beta, delta, LINEAR_PHASE_B, correction_power=power),
                f"corrected_linear_b{beta:.4f}_d{delta:.4f}_p{power:.0f}",
                {
                    "beta": beta,
                    "delta": delta,
                    "correction_power": power,
                    "coeffs": list(LINEAR_PHASE_B),
                    "formula": "r = 1 + beta sin(polar) cos(psi) + delta sin(polar)^p cos(2 psi)",
                },
                proof_notes=notes,
            )
        )

    # Mixed n=2+3: a small n=5 term, whose Sloan COM integral vanishes.
    i2, i3 = 0.8, 0.39269908169872414
    for a2, a5 in ((0.048, 0.002), (0.049, 0.003), (0.050, 0.004), (0.052, 0.008)):
        a3 = a2 * i2 / i3
        consider(
            certify(
                mixed_phase_body((a3, a2, a5), (3.0, 2.0, 5.0), (0.0, -0.5 * np.pi, 0.0)),
                f"mixed_n2n3_a2_{a2:.3f}_a5_{a5:.3f}",
                {"a2": a2, "a3": a3, "a5": a5},
                proof_notes=notes + ["The n=5 amplitude is a small correction of the n=2+3 near miss."],
            )
        )

    # Oblate near miss: raise the winding and add the same smooth second harmonic.
    for beta, delta in ((0.04, 0.01), (0.04, 0.02), (0.05, 0.02), (0.08, 0.03)):
        consider(
            certify(
                _oblate_corrected_body(beta, -0.12, delta),
                f"oblate_g-0.12_b{beta:.2f}_d{delta:.2f}",
                {"beta": beta, "gamma": -0.12, "delta": delta},
                proof_notes=notes,
            )
        )

    certified_ranges = []
    for name in certified_names:
        path = OUT_DIR / f"{name}.json"
        if path.exists():
            certified_ranges.append(json.loads(path.read_text(encoding="utf-8"))["radius"]["range"])
    summary["trials"] = trials
    summary["n_trials"] = len(trials)
    summary["certified_names"] = certified_names
    summary["n_certified"] = len(certified_names)
    summary["best_certified_range"] = max(certified_ranges, default=None)
    summary["reached_range_bar"] = bool(
        summary["best_certified_range"] is not None and summary["best_certified_range"] >= 0.10
    )
    summary["solved"] = False
    summary_path.write_text(json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8")
    print("certified", summary["n_certified"], "best range", summary["best_certified_range"])
    return summary


def _oblate_corrected_body(beta, gamma, delta):
    import sympy as sp

    psi = _theta_symbol() - 5 * _polar_symbol()
    radius_expr = (
        1
        + 4 * float(beta) * sp.sin(_polar_symbol()) * sp.cos(psi)
        + float(gamma) * (3 * sp.cos(_polar_symbol()) ** 2 - 1)
        + float(delta) * sp.sin(_polar_symbol()) ** 2 * sp.cos(2 * psi)
    ) ** sp.Rational(1, 4)

    def radius(theta, polar):
        polar = np.asarray(polar, dtype=np.float64)
        theta = np.asarray(theta, dtype=np.float64)
        wave_psi = theta - 5.0 * polar
        r4 = (
            1.0
            + 4.0 * beta * np.sin(polar) * np.cos(wave_psi)
            + gamma * (3.0 * np.cos(polar) ** 2 - 1.0)
            + delta * np.sin(polar) ** 2 * np.cos(2.0 * wave_psi)
        )
        return np.power(r4, 0.25)

    from analytic.jets import RadialBody, _lambdify_jet, _POLAR, _THETA

    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())
    return RadialBody(radius, jet, "oblate_corrected")


def _theta_symbol():
    from analytic.jets import _THETA
    return _THETA


def _polar_symbol():
    from analytic.jets import _POLAR
    return _POLAR


if __name__ == "__main__":
    run_search()
    run_correction_search()
