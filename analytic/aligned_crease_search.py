"""Creases that follow the helical radius ridge through the unstable contact.

The earlier edge search placed each crease on the added ridge of slope 1.15.
That ridge is a small correction. The visible helical lump is the radius
crest of the base helix. This module traces that crest and builds a crease
along it. An edged body is accepted only by ``support_function_edge_hull``.
The smooth analytic validator is not a certificate for an edged body.
``solved`` stays false.
"""

from __future__ import annotations

import numpy as np

from analytic.bodies import harmonic_phase
from analytic.coords import surface_derivatives
from analytic.search import LINEAR_PHASE_B
from analytic.split_helix_search import INTERSECTION
from analytic.unstable_edge_search import _unit, fade_weight


def _wrap(angle):
    return float((float(angle) + np.pi) % (2.0 * np.pi) - np.pi)


def track_radius_ridge(body, polar, theta_guess, half_width=0.45, samples=361):
    """Azimuth of the local radius maximum near ``theta_guess``."""
    polar = float(np.clip(polar, 1e-3, np.pi - 1e-3))
    offsets = np.linspace(-half_width, half_width, int(samples))
    thetas = (float(theta_guess) + offsets) % (2.0 * np.pi)
    radius = np.asarray(body(thetas, np.full(thetas.shape, polar)), dtype=np.float64)
    index = int(np.argmax(radius))
    theta = float(thetas[index])
    step = float(half_width) / max(int(samples) - 1, 1)
    for _ in range(14):
        improved = False
        for delta in (-step, step):
            trial = (theta + delta) % (2.0 * np.pi)
            value = float(np.asarray(body(trial, polar)))
            if value > float(np.asarray(body(theta, polar))) + 1e-15:
                theta = trial
                improved = True
        if not improved:
            step *= 0.5
    return float(theta % (2.0 * np.pi))


def ridge_point(body, theta, polar):
    frame = surface_derivatives(body, float(theta), float(polar))
    return {
        "theta": float(theta),
        "polar": float(polar),
        "point": np.asarray(frame["x"], dtype=np.float64).reshape(3),
        "normal": _unit(frame["normal"]),
        "xp": np.asarray(frame["xp"], dtype=np.float64).reshape(3),
        "xt": np.asarray(frame["xt"], dtype=np.float64).reshape(3),
    }


def local_ridge_tangent(body, polar, theta, step=2e-3):
    polar = float(polar)
    theta_m = track_radius_ridge(body, polar - step, theta)
    theta_p = track_radius_ridge(body, polar + step, theta)
    minus = ridge_point(body, theta_m, polar - step)["point"]
    plus = ridge_point(body, theta_p, polar + step)["point"]
    return _unit(plus - minus)


def undirected_angle_deg(first, second):
    cosine = abs(float(np.clip(np.dot(_unit(first), _unit(second)), -1.0, 1.0)))
    return float(np.degrees(np.arccos(cosine)))


def crease_alignment(body, samples, theta_u=None, polar_u=None):
    """Angle between a crease and the radius ridge, at the contact and along the span."""
    theta_u = INTERSECTION["theta_u"] if theta_u is None else float(theta_u)
    polar_u = INTERSECTION["polar_u"] if polar_u is None else float(polar_u)
    if len(samples) < 3:
        raise ValueError("crease needs at least three samples")
    mid = len(samples) // 2
    contact_tangent = samples[mid + 1]["point"] - samples[mid - 1]["point"]
    ridge_tangent = local_ridge_tangent(body, polar_u, theta_u)
    angles = []
    theta = theta_u
    tracked = {mid: theta_u}
    for index in range(mid, len(samples)):
        theta = track_radius_ridge(body, samples[index]["polar"], theta)
        tracked[index] = theta
    theta = theta_u
    for index in range(mid, -1, -1):
        theta = track_radius_ridge(body, samples[index]["polar"], theta)
        tracked[index] = theta
    for index in range(1, len(samples) - 1):
        tangent = samples[index + 1]["point"] - samples[index - 1]["point"]
        local = local_ridge_tangent(body, samples[index]["polar"], tracked[index])
        angles.append(undirected_angle_deg(tangent, local))
    start_offset = _wrap(samples[0]["theta"] - tracked[0])
    end_offset = _wrap(samples[-1]["theta"] - tracked[len(samples) - 1])
    return {
        "contact_angle_deg": undirected_angle_deg(contact_tangent, ridge_tangent),
        "span_angle_min_deg": float(min(angles)),
        "span_angle_mean_deg": float(np.mean(angles)),
        "span_angle_max_deg": float(max(angles)),
        "start_theta_offset_deg": float(np.degrees(start_offset)),
        "end_theta_offset_deg": float(np.degrees(end_offset)),
        "ridge": "radius maximum tracked from the unstable contact",
    }


def aligned_crease_curve(
    body,
    half_length,
    poke,
    fade=True,
    power=2.0,
    count=81,
    theta_u=None,
    polar_u=None,
    end_weight=1.0,
):
    """Exterior samples on the helical radius ridge, offset along the surface normal.

    ``fade`` returns the crease to the surface at both ends. A sharp crease keeps
    ``end_weight`` above zero, so the edge remains. ``end_weight`` below 1 lets
    the poke rise toward the unstable contact, which a constant poke along this
    ridge does not do: the ridge radius barely changes, and both endpoints become
    unstable vertices.
    """
    theta_u = INTERSECTION["theta_u"] if theta_u is None else float(theta_u)
    polar_u = INTERSECTION["polar_u"] if polar_u is None else float(polar_u)
    half_length = float(half_length)
    count = int(count)
    if count < 3 or count % 2 == 0:
        raise ValueError("aligned crease count must be an odd integer of at least 3")
    half = count // 2
    minus = []
    theta = theta_u
    previous = polar_u
    for polar in polar_u + np.linspace(0.0, -half_length, half + 1):
        guess = theta + 4.07 * (float(polar) - previous)
        theta = track_radius_ridge(body, polar, guess)
        minus.append((float(polar), theta))
        previous = float(polar)
    plus = []
    theta = theta_u
    previous = polar_u
    for polar in polar_u + np.linspace(0.0, half_length, half + 1):
        guess = theta + 4.07 * (float(polar) - previous)
        theta = track_radius_ridge(body, polar, guess)
        plus.append((float(polar), theta))
        previous = float(polar)
    ordered = list(reversed(minus))[:-1] + plus
    bases = []
    for polar, theta in ordered:
        bases.append(ridge_point(body, theta, polar))
    samples = []
    for index, base in enumerate(bases):
        offset = base["polar"] - polar_u
        if fade:
            weight = fade_weight(offset, half_length, True, power)
        else:
            span = abs(float(offset)) / half_length if half_length > 0.0 else 1.0
            rise = max(0.0, 1.0 - span ** float(power))
            weight = float(end_weight) + (1.0 - float(end_weight)) * rise
            if span > 1.0 + 1e-12:
                weight = 0.0
        if index == 0:
            tangent = _unit(bases[1]["point"] - base["point"])
        elif index + 1 == len(bases):
            tangent = _unit(base["point"] - bases[index - 1]["point"])
        else:
            tangent = _unit(bases[index + 1]["point"] - bases[index - 1]["point"])
        binormal = _unit(np.cross(base["normal"], tangent))
        point = base["point"] + float(poke) * weight * base["normal"]
        samples.append(
            {
                "point": point,
                "base": base["point"],
                "normal": base["normal"],
                "tangent": tangent,
                "binormal": binormal,
                "theta": base["theta"],
                "polar": base["polar"],
                "poke": float(poke) * weight,
                "weight": weight,
            }
        )
    return samples


def aligned_branch_curve(body, polar, side, length, poke, fade=True, power=2.0, count=25, theta_guess=None):
    """A branch leaving the radius ridge along the ridge binormal."""
    theta_guess = INTERSECTION["theta_u"] if theta_guess is None else float(theta_guess)
    theta = track_radius_ridge(body, polar, theta_guess)
    base = ridge_point(body, theta, polar)
    tangent = local_ridge_tangent(body, polar, theta)
    binormal = _unit(np.cross(base["normal"], tangent))
    samples = []
    for step in np.linspace(0.0, float(length), int(count)):
        weight = fade_weight(step, length, fade, power) if fade else 1.0
        probe = base["point"] + float(step) * float(side) * binormal
        theta_p = float(np.arctan2(probe[1], probe[0]) % (2.0 * np.pi))
        polar_p = float(
            np.clip(
                np.arccos(np.clip(probe[2] / max(float(np.linalg.norm(probe)), 1e-15), -1.0, 1.0)),
                1e-3,
                np.pi - 1e-3,
            )
        )
        frame = surface_derivatives(body, theta_p, polar_p)
        point = np.asarray(frame["x"], dtype=np.float64).reshape(3)
        normal = _unit(frame["normal"])
        samples.append(point + float(poke) * weight * normal)
    return np.asarray(samples, dtype=np.float64)


def phase_slope_at(polar, coeffs=LINEAR_PHASE_B):
    polar = float(polar)
    step = 1e-5
    return float(
        (harmonic_phase(polar + step, coeffs) - harmonic_phase(polar - step, coeffs)) / (2.0 * step)
    )
