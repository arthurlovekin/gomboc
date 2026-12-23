"""Search for a larger certified COM-radius range that stays printable.

A body is kept only when ``analytic.validator.certify`` accepts it and both
equilibrium wells are at least as deep as the current analytic best,
``corrected_linear_b0.0540_d0.0040_p2``. Depth is the smaller absolute
height-Hessian eigenvalue and the COM-height change at surface distance 0.10
along the shallow direction. The print tolerance is unnamed, so ``solved``
stays false.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import sympy as sp

from analytic.bodies import harmonic_phase
from analytic.convexity import covering_convexity, sample_curvature
from analytic.coords import surface_derivatives
from analytic.equilibria import _height, find_equilibria
from analytic.jets import (
    RadialBody,
    _POLAR,
    _THETA,
    _lambdify_jet,
    corrected_linear_phase_body,
)
from analytic.mass import com_radius_range, converged_mass_properties
from analytic.radial import _legendre_zonal, rotation_mapping_to_z
from analytic.search import LINEAR_PHASE_B
from analytic.validator import certify


OUT_DIR = Path(__file__).resolve().parent / "certified" / "robust_range"
CURRENT_BEST_NAME = "corrected_linear_b0.0540_d0.0040_p2"
CURRENT_BEST = {
    "beta": 0.0540,
    "delta": 0.0040,
    "correction_power": 2.0,
}
RANGE_BAR = 0.1020
PREVIOUS_ARCHIVED_RANGE = 0.10196943064612089
FORMULA = (
    "r = 1 + beta sin(polar) cos(psi) + delta sin(polar)^p cos(2 psi)"
    " + delta3 sin(polar)^p3 cos(3 psi) + p4 P4(cos polar)"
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


def _phase_expr(coeffs):
    expr = float(coeffs[0]) * _POLAR
    for index, coeff in enumerate(coeffs[1:], start=1):
        expr = expr + float(coeff) * sp.sin(2 * index * _POLAR)
    return expr


def corrected_linear_radius(
    theta,
    polar,
    beta,
    delta,
    coeffs,
    correction_power=2.0,
    delta3=0.0,
    third_power=3.0,
    p4=0.0,
):
    """Pole-smooth corrected linear radius, with an optional third harmonic and P4."""
    polar = np.asarray(polar, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    psi = theta - harmonic_phase(polar, coeffs)
    sine = np.sin(polar)
    radius = (
        1.0
        + beta * sine * np.cos(psi)
        + delta * np.power(sine, correction_power) * np.cos(2.0 * psi)
    )
    if delta3 != 0.0:
        radius = radius + delta3 * np.power(sine, third_power) * np.cos(3.0 * psi)
    if p4 != 0.0:
        radius = radius + p4 * _legendre_zonal(polar, 4)
    if np.any(radius <= 0.0):
        raise ValueError("corrected radius became non-positive")
    return radius


def corrected_linear_search_body(
    beta,
    delta,
    coeffs=LINEAR_PHASE_B,
    correction_power=2.0,
    delta3=0.0,
    third_power=3.0,
    p4=0.0,
):
    """Radial body for the corrected linear family used by this search."""
    if delta3 == 0.0 and p4 == 0.0:
        return corrected_linear_phase_body(beta, delta, coeffs, correction_power)
    phase = _phase_expr(coeffs)
    psi = _THETA - phase
    radius_expr = (
        1
        + float(beta) * sp.sin(_POLAR) * sp.cos(psi)
        + float(delta) * sp.sin(_POLAR) ** float(correction_power) * sp.cos(2 * psi)
    )
    if delta3 != 0.0:
        radius_expr = radius_expr + float(delta3) * sp.sin(_POLAR) ** float(third_power) * sp.cos(
            3 * psi
        )
    if p4 != 0.0:
        x = sp.cos(_POLAR)
        radius_expr = radius_expr + float(p4) * (35 * x ** 4 - 30 * x ** 2 + 3) / 8
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())

    def radius(theta, polar):
        return corrected_linear_radius(
            theta,
            polar,
            beta,
            delta,
            coeffs,
            correction_power,
            delta3,
            third_power,
            p4,
        )

    return RadialBody(radius, jet, "corrected_linear_search")


def mixed_r4_linear_phase_body(beta, c2, p4=0.0, env2=3, coeffs=LINEAR_PHASE_B):
    """Mixed radial family on the linear curvature-tuned phase.

    r^4 = 1 + 4 beta sin(polar) cos(psi) + c2 sin(polar)^env2 cos(2 psi) + p4 P4.
    """
    phase = _phase_expr(coeffs)
    psi = _THETA - phase
    x = sp.cos(_POLAR)
    r4 = (
        1
        + 4 * float(beta) * sp.sin(_POLAR) * sp.cos(psi)
        + float(c2) * sp.sin(_POLAR) ** int(env2) * sp.cos(2 * psi)
        + float(p4) * (35 * x ** 4 - 30 * x ** 2 + 3) / 8
    )
    radius_expr = r4 ** sp.Rational(1, 4)
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())

    def radius(theta, polar):
        polar = np.asarray(polar, dtype=np.float64)
        theta = np.asarray(theta, dtype=np.float64)
        psi_value = theta - harmonic_phase(polar, coeffs)
        value = (
            1.0
            + 4.0 * beta * np.sin(polar) * np.cos(psi_value)
            + c2 * np.sin(polar) ** env2 * np.cos(2.0 * psi_value)
            + p4 * _legendre_zonal(polar, 4)
        )
        if np.any(value <= 0.0):
            raise ValueError("mixed r^4 became non-positive")
        return np.power(value, 0.25)

    return RadialBody(radius, jet, "mixed_r4_linear_phase")


def _hessian_frame(body, theta, polar, com, h=2e-4):
    height0 = _height(body, theta, polar, com)
    height_th = (
        _height(body, theta + h, polar, com)
        - 2.0 * height0
        + _height(body, theta - h, polar, com)
    ) / (h * h)
    height_p = (
        _height(body, theta, polar + h, com)
        - 2.0 * height0
        + _height(body, theta, polar - h, com)
    ) / (h * h)
    height_tp = (
        _height(body, theta + h, polar + h, com)
        - _height(body, theta + h, polar - h, com)
        - _height(body, theta - h, polar + h, com)
        + _height(body, theta - h, polar - h, com)
    ) / (4.0 * h * h)
    frame = surface_derivatives(body, theta, polar)
    scale_p = np.sqrt(max(float(frame["E"]), 1e-30))
    scale_t = np.sqrt(max(float(frame["G"]), 1e-30))
    hess = np.array(
        [
            [height_th / (scale_t * scale_t), height_tp / (scale_t * scale_p)],
            [height_tp / (scale_t * scale_p), height_p / (scale_p * scale_p)],
        ],
        dtype=np.float64,
    )
    eig, vec = np.linalg.eigh(hess)
    return eig, vec, scale_t, scale_p


def _walk_surface(body, theta, polar, dtheta, dpolar, distance):
    """Follow a parameter direction until the surface arc length reaches distance."""
    theta = float(theta)
    polar = float(polar)
    previous = surface_derivatives(body, theta, polar)["x"].reshape(3)
    traveled = 0.0
    for _ in range(400):
        remain = distance - traveled
        if remain <= 1e-12:
            break
        frame = surface_derivatives(body, theta, polar)
        velocity = frame["xt"].reshape(3) * dtheta + frame["xp"].reshape(3) * dpolar
        speed = float(np.linalg.norm(velocity))
        step = remain / max(speed, 1e-15)
        theta_next = theta + dtheta * step
        polar_next = min(max(polar + dpolar * step, 1e-6), np.pi - 1e-6)
        point = surface_derivatives(body, theta_next, polar_next)["x"].reshape(3)
        segment = float(np.linalg.norm(point - previous))
        if segment > remain * 1.001 and segment > 1e-15:
            fraction = remain / segment
            theta_next = theta + (theta_next - theta) * fraction
            polar_next = polar + (polar_next - polar) * fraction
            point = surface_derivatives(body, theta_next, polar_next)["x"].reshape(3)
            segment = float(np.linalg.norm(point - previous))
        traveled += segment
        theta, polar = theta_next, polar_next
        previous = point
    return theta, polar, traveled


def measure_equilibrium_well(body, equilibrium, com, distance=0.10):
    """Smaller |height Hessian| and the worse shallow height change at ``distance``."""
    eig, vec, scale_t, scale_p = _hessian_frame(
        body, equilibrium["theta"], equilibrium["polar"], com
    )
    index = 0 if equilibrium["kind"] == "stable" else 1
    dtheta = float(vec[0, index]) / scale_t
    dpolar = float(vec[1, index]) / scale_p
    height0 = float(equilibrium["height"])
    changes = []
    for sign in (1.0, -1.0):
        theta, polar, _traveled = _walk_surface(
            body,
            equilibrium["theta"],
            equilibrium["polar"],
            sign * dtheta,
            sign * dpolar,
            distance,
        )
        height = _height(body, theta, polar, com)
        if equilibrium["kind"] == "stable":
            changes.append(height - height0)
        else:
            changes.append(height0 - height)
    smaller = float(min(abs(eig[0]), abs(eig[1])))
    return {
        "kind": equilibrium["kind"],
        "theta": float(equilibrium["theta"]),
        "polar": float(equilibrium["polar"]),
        "height": height0,
        "hessian_eigenvalues": [float(eig[0]), float(eig[1])],
        "smaller_abs_hessian": smaller,
        "height_change_distance_0_10": float(min(changes)),
        "height_change_both_sides": [float(changes[0]), float(changes[1])],
    }


def polished_com_radius_range(body, com, n_polar=160, n_azimuth=320):
    """COM-radius range on a dense grid, with a local polish of both extrema."""
    coarse = com_radius_range(body, com, n_polar=n_polar, n_azimuth=n_azimuth)
    mu, _weight = np.polynomial.legendre.leggauss(n_polar)
    polar = np.arccos(np.clip(mu, -1.0, 1.0))
    theta = (np.arange(n_azimuth, dtype=np.float64) + 0.5) * (2.0 * np.pi / n_azimuth)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    radius = np.asarray(body(theta_grid, polar_grid), dtype=np.float64)
    points = np.stack(
        (
            radius * np.sin(polar_grid) * np.cos(theta_grid),
            radius * np.sin(polar_grid) * np.sin(theta_grid),
            radius * np.cos(polar_grid),
        ),
        axis=-1,
    )
    rho = np.linalg.norm(points - np.asarray(com, dtype=np.float64), axis=-1)
    min_index = np.unravel_index(int(np.argmin(rho)), rho.shape)
    max_index = np.unravel_index(int(np.argmax(rho)), rho.shape)

    def _polish(theta0, polar0, maximize):
        theta = float(theta0)
        polar = float(polar0)
        step_t = 2.0 * np.pi / n_azimuth
        step_p = float(np.pi / max(n_polar, 1))
        best = _rho_at(body, com, theta, polar)
        for _ in range(12):
            improved = False
            for dt, dp in (
                (step_t, 0.0),
                (-step_t, 0.0),
                (0.0, step_p),
                (0.0, -step_p),
                (step_t, step_p),
                (step_t, -step_p),
                (-step_t, step_p),
                (-step_t, -step_p),
            ):
                trial = _rho_at(body, com, theta + dt, min(max(polar + dp, 1e-6), np.pi - 1e-6))
                if (maximize and trial > best) or ((not maximize) and trial < best):
                    best = trial
                    theta = (theta + dt) % (2.0 * np.pi)
                    polar = min(max(polar + dp, 1e-6), np.pi - 1e-6)
                    improved = True
            if not improved:
                step_t *= 0.5
                step_p *= 0.5
        return best

    rho_min = min(
        coarse["rho_min"],
        _polish(theta[min_index[1]], polar[min_index[0]], maximize=False),
    )
    rho_max = max(
        coarse["rho_max"],
        _polish(theta[max_index[1]], polar[max_index[0]], maximize=True),
    )
    return {
        "rho_min": float(rho_min),
        "rho_max": float(rho_max),
        "range": float((rho_max - rho_min) / rho_max),
    }


def _rho_at(body, com, theta, polar):
    radius = float(np.asarray(body(theta, polar)))
    point = np.array(
        [
            radius * np.sin(polar) * np.cos(theta),
            radius * np.sin(polar) * np.sin(theta),
            radius * np.cos(polar),
        ],
        dtype=np.float64,
    )
    return float(np.linalg.norm(point - np.asarray(com, dtype=np.float64)))


def area_weighted_radius_moments(body, com, n_polar=96, n_azimuth=192):
    """Surface-area-weighted mean, variance, and standard deviation of COM radius."""
    mu, weight = np.polynomial.legendre.leggauss(n_polar)
    polar = np.arccos(np.clip(mu, -1.0, 1.0))
    theta = (np.arange(n_azimuth, dtype=np.float64) + 0.5) * (2.0 * np.pi / n_azimuth)
    dtheta = 2.0 * np.pi / n_azimuth
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    frame = surface_derivatives(body, theta_grid, polar_grid)
    area = np.linalg.norm(np.cross(frame["xp"], frame["xt"]), axis=-1)
    rho = np.linalg.norm(frame["x"] - np.asarray(com, dtype=np.float64), axis=-1)
    weights = weight[:, None] * area * dtheta
    total = float(np.sum(weights))
    mean = float(np.sum(weights * rho) / total)
    variance = float(np.sum(weights * (rho - mean) ** 2) / total)
    return {
        "mean": mean,
        "variance": variance,
        "std": float(np.sqrt(max(variance, 0.0))),
        "area": total,
    }


def measure_robustness(body, com=None, equilibria=None):
    """Well depths, height gap, polished range, and area-weighted radius moments."""
    if com is None:
        com = converged_mass_properties(body)["com"]
    com = np.asarray(com, dtype=np.float64)
    if equilibria is None:
        equilibria = find_equilibria(body, com)
    wells = {}
    for item in equilibria["equilibria"]:
        if item["kind"] in ("stable", "unstable") and item.get("hessian_eigs") is not None:
            wells[item["kind"]] = measure_equilibrium_well(body, item, com)
    height_gap = None
    if "stable" in wells and "unstable" in wells:
        height_gap = float(wells["unstable"]["height"] - wells["stable"]["height"])
    radii = polished_com_radius_range(body, com)
    moments = area_weighted_radius_moments(body, com)
    return {
        "com": com.tolist(),
        "counts": equilibria["counts"],
        "wells": wells,
        "height_gap": height_gap,
        "radius": radii,
        "area_weighted_radius": moments,
    }


def robustness_gates_from_best(measurement):
    stable = measurement["wells"]["stable"]
    unstable = measurement["wells"]["unstable"]
    return {
        "stable_hessian": stable["smaller_abs_hessian"],
        "unstable_hessian": unstable["smaller_abs_hessian"],
        "stable_height_change": stable["height_change_distance_0_10"],
        "unstable_height_change": unstable["height_change_distance_0_10"],
    }


def passes_robustness(measurement, gates, atol_hessian=1e-10, atol_height=1e-12):
    wells = measurement.get("wells") or {}
    if "stable" not in wells or "unstable" not in wells:
        return False
    stable = wells["stable"]
    unstable = wells["unstable"]
    return bool(
        stable["smaller_abs_hessian"] + atol_hessian >= gates["stable_hessian"]
        and unstable["smaller_abs_hessian"] + atol_hessian >= gates["unstable_hessian"]
        and stable["height_change_distance_0_10"] + atol_height >= gates["stable_height_change"]
        and unstable["height_change_distance_0_10"] + atol_height >= gates["unstable_height_change"]
    )


def _counts_ok(counts):
    return (
        counts.get("stable") == 1
        and counts.get("unstable") == 1
        and counts.get("saddle") == 0
        and counts.get("degenerate") == 0
    )


def screen_candidate(body, gates):
    """Cheap rejection before the analytic certificate.

    Covering, equilibrium counts, and the robustness gate are checked here.
    ``certify`` remains the hard gate.
    """
    sample = sample_curvature(body, n_polar=36, n_azimuth=72)
    if sample["negative_count"] or sample["min_K"] <= 0.0:
        return {"ok": False, "reason": "sampled curvature", "min_K": sample["min_K"]}
    covering = covering_convexity(body)
    if not covering["certified"]:
        return {
            "ok": False,
            "reason": "covering",
            "min_K": covering.get("min_K_fine"),
        }
    mass = converged_mass_properties(body)
    archived = com_radius_range(body, mass["com"])
    equilibria = find_equilibria(body, mass["com"])
    if not _counts_ok(equilibria["counts"]):
        return {
            "ok": False,
            "reason": "counts",
            "counts": equilibria["counts"],
            "range": archived["range"],
            "min_K": covering.get("min_K_fine"),
        }
    measurement = measure_robustness(body, mass["com"], equilibria)
    robust = passes_robustness(measurement, gates)
    return {
        "ok": robust,
        "reason": None if robust else "robustness",
        "counts": equilibria["counts"],
        "range": archived["range"],
        "polished_range": measurement["radius"]["range"],
        "min_K": covering.get("min_K_fine"),
        "measurement": measurement,
        "robust": robust,
    }


def _signed_tag(value, digits):
    return f"{float(value):+.{digits}f}".replace("+", "p").replace("-", "m")


def _name_corrected(params):
    name = "corrected_linear_b{beta:.6f}_d{delta:.5f}_p{correction_power:g}".format(**params)
    if params.get("delta3"):
        # Five decimals keep neighboring third-harmonic amplitudes distinct.
        name += "_d3" + _signed_tag(params["delta3"], 5)
        third_power = float(params.get("third_power", 3.0))
        if abs(third_power - 3.0) > 1e-12:
            name += f"_tp{third_power:g}"
    if params.get("p4"):
        # Keep five decimals when the fourth digit is not enough to name the amplitude.
        text = f"{params['p4']:+.5f}"
        if text.endswith("0") and abs(params["p4"] * 10000 - round(params["p4"] * 10000)) < 1e-9:
            text = f"{params['p4']:+.4f}"
        name += "_p4" + text.replace("+", "p").replace("-", "m")
    return name


def _name_mixed(params):
    return "mixed_r4_linear_b{beta:.4f}_c2{c2:.4f}_p4{p4:+.4f}".format(**params).replace(
        "+", "p"
    ).replace("-", "m")


class SearchLog:
    def __init__(self, gates):
        self.gates = gates
        self.trials = []
        self.kept = []

    def consider(self, report, measurement):
        rng = None if "radius" not in report else report["radius"]["range"]
        row = {
            "name": report["name"],
            "parameters": report["parameters"],
            "certified": report["certified"],
            "reasons": report["reasons"],
            "counts": report.get("counts"),
            "range": rng,
            "robust": passes_robustness(measurement, self.gates) if measurement else False,
            "solved": False,
        }
        if measurement:
            row["polished_range"] = measurement["radius"]["range"]
            row["height_gap"] = measurement["height_gap"]
            row["variance"] = measurement["area_weighted_radius"]["variance"]
            row["stable_hessian"] = measurement["wells"].get("stable", {}).get(
                "smaller_abs_hessian"
            )
            row["unstable_hessian"] = measurement["wells"].get("unstable", {}).get(
                "smaller_abs_hessian"
            )
        self.trials.append(row)
        keep = bool(report["certified"] and row["robust"])
        status = "KEPT" if keep else ("certified" if report["certified"] else "rejected")
        print(
            f"{status:10s} {report['name']:48s} range={rng} robust={row['robust']} "
            f"reasons={report['reasons']}",
            flush=True,
        )
        if keep:
            archived = dict(report)
            archived["robustness"] = measurement
            archived["robustness_gates"] = self.gates
            archived["solved"] = False
            self.kept.append(archived)
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            path = OUT_DIR / f"{report['name']}.json"
            path.write_text(json.dumps(_jsonable(archived), indent=2) + "\n", encoding="utf-8")
        return report


def _screen_corrected_params(payload):
    params, gates = payload
    body = corrected_linear_search_body(
        params["beta"],
        params["delta"],
        LINEAR_PHASE_B,
        params["correction_power"],
        delta3=params.get("delta3", 0.0),
        third_power=params.get("third_power", 3.0),
        p4=params.get("p4", 0.0),
    )
    sample = sample_curvature(body, n_polar=24, n_azimuth=48)
    mass = converged_mass_properties(body)
    archived = com_radius_range(body, mass["com"])
    if sample["min_K"] <= 0.0 or archived["range"] < RANGE_BAR:
        return {
            "name": _name_corrected(params),
            "parameters": params,
            "certified": False,
            "range": archived["range"],
            "reason": "range or curvature",
            "solved": False,
            "screen_ok": False,
        }
    screen = screen_candidate(body, gates)
    return {
        "name": _name_corrected(params),
        "parameters": params,
        "certified": False,
        "range": archived["range"],
        "reason": screen.get("reason"),
        "solved": False,
        "screen_ok": bool(screen.get("ok")),
        "screen": {
            key: screen.get(key)
            for key in ("ok", "reason", "range", "polished_range", "counts", "min_K", "robust")
        },
    }


def _evaluate_and_maybe_certify(log, body, name, parameters, notes):
    screen = screen_candidate(body, log.gates)
    print(
        f"screen {name} ok={screen.get('ok')} reason={screen.get('reason')} "
        f"range={screen.get('range')} counts={screen.get('counts')}",
        flush=True,
    )
    row = {
        "name": name,
        "parameters": parameters,
        "screen": {
            key: screen.get(key)
            for key in ("ok", "reason", "range", "polished_range", "counts", "min_K", "robust")
        },
        "certified": False,
        "solved": False,
    }
    if not screen.get("ok"):
        log.trials.append(row)
        return None
    report = certify(body, name, parameters, proof_notes=notes)
    measurement = screen["measurement"]
    # Recompute the wells from the certificate equilibria so the archive matches certify.
    mass_com = np.asarray(report["com"], dtype=np.float64)
    measurement = measure_robustness(
        body,
        mass_com,
        {"equilibria": report["equilibria"], "counts": report["counts"]},
    )
    log.consider(report, measurement)
    return report


def current_best_body():
    return corrected_linear_phase_body(
        CURRENT_BEST["beta"],
        CURRENT_BEST["delta"],
        LINEAR_PHASE_B,
        CURRENT_BEST["correction_power"],
    )


def measure_current_best():
    body = current_best_body()
    mass = converged_mass_properties(body)
    equilibria = find_equilibria(body, mass["com"])
    measurement = measure_robustness(body, mass["com"], equilibria)
    gates = robustness_gates_from_best(measurement)
    return body, measurement, gates


def corrected_linear_grid():
    rows = []
    for power in (2.0, 2.5, 3.0):
        for beta in np.round(np.arange(0.0540, 0.05981, 0.0004), 6):
            for delta in np.round(np.arange(0.0036, 0.00561, 0.0004), 5):
                rows.append(
                    {
                        "beta": float(beta),
                        "delta": float(delta),
                        "correction_power": float(power),
                        "delta3": 0.0,
                        "p4": 0.0,
                    }
                )
    # Covering edge found by the range search. Kept in the grid so a re-run can
    # recover the same frontier without relying on an external log.
    for beta in (0.05950, 0.05955, 0.05956, 0.059565, 0.05957):
        for delta in (0.00510, 0.00520, 0.00522, 0.00525):
            rows.append(
                {
                    "beta": float(beta),
                    "delta": float(delta),
                    "correction_power": 2.5,
                    "delta3": 0.0,
                    "p4": 0.0,
                }
            )
    unique = []
    seen = set()
    for params in rows:
        key = (params["beta"], params["delta"], params["correction_power"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(params)
    return unique


def extra_harmonic_trials(best_params):
    rows = []
    for delta3 in (-0.001, 0.001, -0.0005, 0.0005):
        params = dict(best_params)
        params["delta3"] = float(delta3)
        params["third_power"] = 3.0
        rows.append(params)
    return rows


def p4_combination_trials(best_params):
    rows = []
    for p4 in (-0.004, -0.002, -0.0015, -0.0014, -0.0012, -0.001, 0.001, 0.002):
        params = dict(best_params)
        params["p4"] = float(p4)
        rows.append(params)
    for beta in (0.05980, 0.05984, 0.05988, 0.05989, 0.0600, 0.0604):
        for delta in (0.00512, 0.00514, float(best_params["delta"])):
            for p4 in (-0.0014, -0.0012, -0.0010, -0.0008, 0.002):
                params = dict(best_params)
                params["beta"] = float(beta)
                params["delta"] = float(delta)
                params["p4"] = float(p4)
                rows.append(params)
    unique = []
    seen = set()
    for params in rows:
        key = (params["beta"], params["delta"], params["correction_power"], params.get("p4", 0.0))
        if key in seen:
            continue
        seen.add(key)
        unique.append(params)
    return unique


def harmonic_frontier_trials():
    """Closing neighborhood of the third-harmonic range frontier.

    The climb that found this neighborhood raised correction power, then added
    one pole-smooth third harmonic and a zonal P4 term. These points are the
    last robust screen passers around the certified best.
    """
    rows = []
    for beta in (0.06815, 0.06816, 0.06817):
        for delta in (0.01116, 0.01117, 0.01118, 0.01119, 0.01120):
            for delta3 in (0.00171, 0.00172, 0.00173):
                for p4 in (-0.00784, -0.00786, -0.00788, -0.00789, -0.00790, -0.00791):
                    rows.append(
                        {
                            "beta": float(beta),
                            "delta": float(delta),
                            "correction_power": 3.9,
                            "delta3": float(delta3),
                            "third_power": 5.0,
                            "p4": float(p4),
                        }
                    )
    return rows


def mixed_r4_trials():
    rows = []
    for beta, c2, p4 in (
        (0.0538, 0.023, 0.0195),
        (0.0540, 0.020, 0.0000),
        (0.0560, 0.022, 0.0100),
        (0.0560, 0.022, -0.0040),
        (0.0580, 0.024, 0.0150),
        (0.0580, 0.024, -0.0040),
    ):
        rows.append({"beta": beta, "c2": c2, "p4": p4, "env2": 3})
    return rows


def run_search():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _body, baseline, gates = measure_current_best()
    log = SearchLog(gates)
    notes = [
        "Corrected linear family continued past the previous certified range.",
        "Kept only when the analytic validator certifies the body and both wells are at least as deep as the previous analytic best.",
        "Helical windings and free spherical harmonics were not searched.",
    ]

    best_params = {
        "beta": CURRENT_BEST["beta"],
        "delta": CURRENT_BEST["delta"],
        "correction_power": CURRENT_BEST["correction_power"],
        "delta3": 0.0,
        "third_power": 3.0,
        "p4": 0.0,
        "coeffs": list(LINEAR_PHASE_B),
        "formula": FORMULA,
    }
    best_range = PREVIOUS_ARCHIVED_RANGE

    grid = corrected_linear_grid()
    screened = []
    with ProcessPoolExecutor() as pool:
        for row in pool.map(_screen_corrected_params, ((params, gates) for params in grid)):
            screened.append(row)
            print(
                f"screen {row['name']} ok={row.get('screen_ok')} reason={row.get('reason')} "
                f"range={row.get('range')}",
                flush=True,
            )
    for row in screened:
        if not row.get("screen_ok"):
            log.trials.append(row)
            continue
        params = row["parameters"]
        body = corrected_linear_search_body(
            params["beta"],
            params["delta"],
            LINEAR_PHASE_B,
            params["correction_power"],
        )
        report = _evaluate_and_maybe_certify(
            log,
            body,
            _name_corrected(params),
            {**params, "coeffs": list(LINEAR_PHASE_B), "formula": FORMULA},
            notes,
        )
        if report is not None and report["certified"] and report["radius"]["range"] > best_range:
            best_range = report["radius"]["range"]
            best_params = {**best_params, **params}

    for params in extra_harmonic_trials(best_params):
        body = corrected_linear_search_body(
            params["beta"],
            params["delta"],
            LINEAR_PHASE_B,
            params["correction_power"],
            delta3=params["delta3"],
            third_power=params.get("third_power", 3.0),
        )
        _evaluate_and_maybe_certify(
            log,
            body,
            _name_corrected(params),
            {**params, "coeffs": list(LINEAR_PHASE_B), "formula": FORMULA},
            notes + ["One further pole-smooth third harmonic."],
        )

    for params in p4_combination_trials(best_params):
        body = corrected_linear_search_body(
            params["beta"],
            params["delta"],
            LINEAR_PHASE_B,
            params["correction_power"],
            p4=params["p4"],
        )
        report = _evaluate_and_maybe_certify(
            log,
            body,
            _name_corrected(params),
            {**params, "coeffs": list(LINEAR_PHASE_B), "formula": FORMULA},
            notes + ["Pole-smooth correction combined with a zonal P4 term."],
        )
        if report is not None and report["certified"] and report["radius"]["range"] > best_range:
            # Robustness already required for a keep. Track range only among kept bodies.
            if log.kept and log.kept[-1]["name"] == report["name"]:
                best_range = report["radius"]["range"]
                best_params = {**best_params, **params}

    mixed_notes = notes + [
        "Mixed radial second harmonic and P4, rewritten on the linear curvature-tuned phase."
    ]
    for params in mixed_r4_trials():
        body = mixed_r4_linear_phase_body(params["beta"], params["c2"], params["p4"], params["env2"])
        _evaluate_and_maybe_certify(
            log,
            body,
            _name_mixed(params),
            {
                **params,
                "coeffs": list(LINEAR_PHASE_B),
                "formula": "r^4 = 1 + 4 beta sin(polar) cos(psi) + c2 sin(polar)^3 cos(2 psi) + p4 P4",
            },
            mixed_notes,
        )

    harmonic_notes = notes + [
        "Pole-smooth third harmonic and zonal P4 on the closing range frontier."
    ]
    frontier = harmonic_frontier_trials()
    screened = []
    with ProcessPoolExecutor() as pool:
        for row in pool.map(_screen_corrected_params, ((params, gates) for params in frontier)):
            screened.append(row)
            print(
                f"screen {row['name']} ok={row.get('screen_ok')} reason={row.get('reason')} "
                f"range={row.get('range')}",
                flush=True,
            )
    for row in screened:
        if not row.get("screen_ok"):
            log.trials.append(row)
            continue
        params = row["parameters"]
        archived_path = OUT_DIR / f"{row['name']}.json"
        if archived_path.exists():
            continue
        body = corrected_linear_search_body(
            params["beta"],
            params["delta"],
            LINEAR_PHASE_B,
            params["correction_power"],
            delta3=params.get("delta3", 0.0),
            third_power=params.get("third_power", 3.0),
            p4=params.get("p4", 0.0),
        )
        _evaluate_and_maybe_certify(
            log,
            body,
            row["name"],
            {**params, "coeffs": list(LINEAR_PHASE_B), "formula": FORMULA},
            harmonic_notes,
        )

    kept_ranges = [item["radius"]["range"] for item in log.kept]
    best_kept = None
    if log.kept:
        best_kept = max(log.kept, key=lambda item: item["radius"]["range"])
    summary = {
        "definition": "convex homogeneous body with exactly one stable and one unstable equilibrium",
        "validator": "analytic.validator.certify",
        "mesh_validator_used": False,
        "print_tolerance": "unnamed",
        "solved": False,
        "range_bar": RANGE_BAR,
        "previous_best": CURRENT_BEST_NAME,
        "previous_archived_range": PREVIOUS_ARCHIVED_RANGE,
        "robustness_gates": gates,
        "baseline_measurement": baseline,
        "n_trials": len(log.trials),
        "n_kept": len(log.kept),
        "kept_names": [item["name"] for item in log.kept],
        "best_certified_range": None if best_kept is None else best_kept["radius"]["range"],
        "best_name": None if best_kept is None else best_kept["name"],
        "beat_range_bar": bool(
            best_kept is not None and best_kept["radius"]["range"] > RANGE_BAR
        ),
        "trials": log.trials,
    }
    (OUT_DIR / "search_summary.json").write_text(
        json.dumps(_jsonable(summary), indent=2) + "\n", encoding="utf-8"
    )
    print(
        "kept",
        summary["n_kept"],
        "best",
        summary["best_name"],
        "range",
        summary["best_certified_range"],
        flush=True,
    )
    return summary


def _surface_point(body, theta, polar):
    radius = float(np.asarray(body(theta, polar)))
    return np.array(
        [
            radius * np.sin(polar) * np.cos(theta),
            radius * np.sin(polar) * np.sin(theta),
            radius * np.cos(polar),
        ],
        dtype=np.float64,
    )


def resting_rotation(body, stable_equilibrium, com):
    """Rotation that puts the stable contact at the lowest point."""
    frame = surface_derivatives(body, stable_equilibrium["theta"], stable_equilibrium["polar"])
    normal = np.asarray(frame["normal"], dtype=np.float64).reshape(3)
    # The outward normal at a stable rest contact points downward.
    return rotation_mapping_to_z(-normal)


def write_print_stl(body, com, stable_equilibrium, path, n_polar=256, n_azimuth=512):
    """Watertight STL rotated so the stable equilibrium is the lowest point."""
    rotation = resting_rotation(body, stable_equilibrium, com)
    polars = np.linspace(0.0, np.pi, n_polar)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    grid = np.zeros((n_polar, n_azimuth, 3), dtype=np.float64)
    for i, polar in enumerate(polars):
        for j, theta in enumerate(thetas):
            grid[i, j] = rotation @ _surface_point(body, theta, polar)
    triangles = []
    for i in range(n_polar - 1):
        for j in range(n_azimuth):
            j2 = (j + 1) % n_azimuth
            p00 = grid[i, j]
            p01 = grid[i, j2]
            p10 = grid[i + 1, j]
            p11 = grid[i + 1, j2]
            if i == 0:
                triangles.append((p00, p10, p11))
            elif i == n_polar - 2:
                triangles.append((p00, p10, p01))
            else:
                triangles.append((p00, p10, p11))
                triangles.append((p00, p11, p01))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"solid {path.stem}\n")
        for tri in triangles:
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            length = float(np.linalg.norm(normal))
            if length > 0.0:
                normal = normal / length
            handle.write(
                "  facet normal {:.16e} {:.16e} {:.16e}\n".format(*normal)
            )
            handle.write("    outer loop\n")
            for vertex in tri:
                handle.write("      vertex {:.16e} {:.16e} {:.16e}\n".format(*vertex))
            handle.write("    endloop\n")
            handle.write("  endfacet\n")
        handle.write(f"endsolid {path.stem}\n")
    return {
        "path": str(path),
        "n_polar": n_polar,
        "n_azimuth": n_azimuth,
        "n_triangles": len(triangles),
        "z_min": float(grid[:, :, 2].min()),
        "z_max": float(grid[:, :, 2].max()),
    }


def write_radius_png(body, com, equilibria, path, name):
    """COM-radius colorscale with visible-side equilibrium markers."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    com = np.asarray(com, dtype=np.float64)
    n_polar, n_azimuth = 96, 192
    polar = np.linspace(0.0, np.pi, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    radius = np.asarray(body(theta_grid, polar_grid), dtype=np.float64)
    points = np.stack(
        (
            radius * np.sin(polar_grid) * np.cos(theta_grid),
            radius * np.sin(polar_grid) * np.sin(theta_grid),
            radius * np.cos(polar_grid),
        ),
        axis=-1,
    )
    rho = np.linalg.norm(points - com, axis=-1)
    contacts = {}
    for item in equilibria:
        if item["kind"] in ("stable", "unstable"):
            contacts[item["kind"]] = _surface_point(body, item["theta"], item["polar"])

    fig = plt.figure(figsize=(10.5, 4.8))
    views = (
        ("stable", contacts["stable"] - com, "view toward the stable contact"),
        ("unstable", contacts["unstable"] - com, "view toward the unstable contact"),
    )
    for index, (_kind, direction, title) in enumerate(views, start=1):
        axis = fig.add_subplot(1, 2, index, projection="3d")
        axis.plot_surface(
            points[:, :, 0],
            points[:, :, 1],
            points[:, :, 2],
            facecolors=plt.cm.viridis(
                (rho - rho.min()) / max(float(rho.max() - rho.min()), 1e-15)
            ),
            linewidth=0,
            antialiased=False,
            shade=False,
        )
        view = direction / max(float(np.linalg.norm(direction)), 1e-15)
        for kind, marker, label in (
            ("stable", "o", "stable"),
            ("unstable", "x", "unstable"),
        ):
            contact = contacts[kind]
            outward = contact - com
            if float(np.dot(outward, view)) <= 0.0:
                continue
            # Lift the marker off the surface so the 3D axes do not hide it.
            shown = contact + 0.04 * outward / max(float(np.linalg.norm(outward)), 1e-15)
            axis.scatter(
                [shown[0]],
                [shown[1]],
                [shown[2]],
                c="white" if kind == "stable" else "black",
                edgecolors="black" if kind == "stable" else "none",
                marker=marker,
                s=90,
                linewidths=1.4,
                label=label,
                depthshade=False,
                zorder=10,
            )
        axis.set_title(title)
        axis.set_xlabel("x")
        axis.set_ylabel("y")
        axis.set_zlabel("z")
        elev = float(np.degrees(np.arcsin(np.clip(view[2], -1.0, 1.0))))
        azim = float(np.degrees(np.arctan2(view[1], view[0])))
        axis.view_init(elev=elev, azim=azim)
        axis.tick_params(labelsize=8)
        axis.legend(loc="upper left")
    mapped = plt.cm.ScalarMappable(
        cmap="viridis",
        norm=plt.Normalize(vmin=float(rho.min()), vmax=float(rho.max())),
    )
    mapped.set_array([])
    fig.colorbar(mapped, ax=fig.axes, shrink=0.72, label="COM radius")
    fig.suptitle(f"{name}  COM radius")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return str(path)


if __name__ == "__main__":
    run_search()
