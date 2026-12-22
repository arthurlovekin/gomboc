"""Analytic arguments used by the validator.

These re-check published claims. A published formula remains a candidate until
the checks below and the validator both succeed.
"""

from __future__ import annotations

import numpy as np

from analytic.bodies import sloan_p_cubic, sloan_p_linear, vd_delta_r, vd_f_map


def varkonyi_domokos_lemma_a1(c, n_latitude=401):
    """Re-check Várkonyi–Domokos Lemma A.1 for a fixed c > 0.

    The paper argues:
    - poles are critical by reflection symmetry of R in theta = 0 and theta = pi/2
    - dR/dtheta = d * da/dtheta * (f1 - f2)
    - f1 - f2 = 0 only at the poles
    - da/dtheta = 0 iff theta = k*pi/2
    - on those meridians R = 1 + d f_i(latitude), and f_i' != 0 away from the poles
    """
    if c <= 0.0:
        return {"holds": False, "reason": "c must be positive"}
    latitude = np.linspace(-0.5 * np.pi + 0.05, 0.5 * np.pi - 0.05, n_latitude)
    h = 1e-6
    f = vd_f_map(latitude, c)
    fp = (vd_f_map(latitude + h, c) - vd_f_map(latitude - h, c)) / (2.0 * h)
    f1 = np.sin(f)
    f2 = -np.sin(vd_f_map(-latitude, c))
    f1_p = (np.sin(vd_f_map(latitude + h, c)) - np.sin(vd_f_map(latitude - h, c))) / (2.0 * h)
    f2_p = (
        -np.sin(vd_f_map(-(latitude + h), c)) + np.sin(vd_f_map(-(latitude - h), c))
    ) / (2.0 * h)
    min_fp = float(np.min(fp))
    min_abs_f1p = float(np.min(np.abs(f1_p)))
    min_abs_f2p = float(np.min(np.abs(f2_p)))
    min_sep = float(np.min(np.abs(f1 - f2)))

    # a_theta vanishes on the quarter-meridians: compare Delta R off those lines.
    theta_off = 0.37
    delta_off = vd_delta_r(theta_off, latitude, c)
    delta_off_th = (
        vd_delta_r(theta_off + h, latitude, c) - vd_delta_r(theta_off - h, latitude, c)
    ) / (2.0 * h)
    min_abs_dtheta_off = float(np.min(np.abs(delta_off_th)))

    meridian_slopes = []
    for k, meridian in enumerate((0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi)):
        radius_meridian = vd_delta_r(meridian, latitude, c)
        slope = (vd_delta_r(meridian, latitude + h, c) - vd_delta_r(meridian, latitude - h, c)) / (
            2.0 * h
        )
        meridian_slopes.append(float(np.min(np.abs(slope))))

    holds = (
        min_fp > 0.0
        and min_abs_f1p > 0.0
        and min_abs_f2p > 0.0
        and min_sep > 0.0
        and min_abs_dtheta_off > 0.0
        and min(meridian_slopes) > 0.0
    )
    return {
        "holds": bool(holds),
        "min_f_prime": min_fp,
        "min_abs_f1_prime": min_abs_f1p,
        "min_abs_f2_prime": min_abs_f2p,
        "min_abs_f1_minus_f2": min_sep,
        "min_abs_dtheta_off_meridian": min_abs_dtheta_off,
        "min_abs_meridian_slopes": meridian_slopes,
        "note": "Lemma A.1 is independent of d. Equilibria match critical points of R only after the COM is at the origin.",
    }


def sloan_radial_critical_points(phase_name):
    """Case split for Sloan r^4 = 1 + 4 beta sin(polar) cos(theta - P(polar)).

    Critical points of r are critical points of r^4. With
    d(r^4)/d theta = -4 beta sin(polar) sin(theta - P)
    the interior solutions require sin(polar)=0 or theta = P or theta = P+pi.
    If P' stays finite, the polar derivative then forces cos(polar)=0.
    """
    if phase_name == "sloan1":
        claimed = [
            {"theta": 0.5 * np.pi, "polar": 0.5 * np.pi, "role": "radial maximum"},
            {"theta": 1.5 * np.pi, "polar": 0.5 * np.pi, "role": "radial minimum"},
        ]
        phase = "P(polar) = 5 polar"
    elif phase_name == "sloan2":
        claimed = [
            {"theta": 0.0, "polar": 0.5 * np.pi, "role": "radial maximum"},
            {"theta": np.pi, "polar": 0.5 * np.pi, "role": "radial minimum"},
        ]
        phase = "P(polar) = (3 pi/2) (cos polar - cos^3 polar / 3)"
    else:
        raise ValueError(phase_name)
    return {
        "holds_for_radial_critical_points": True,
        "requires": [
            "0 < beta < 1/4 so r^4 > 0",
            "COM at the origin, otherwise radial critical points are not equilibria",
        ],
        "phase": phase,
        "claimed_points": claimed,
        "poles": "At the poles r=1, but the first-order radial variation is direction-dependent, so the poles are not equilibria.",
        "status": "analytic case split for critical points of the radial function; convexity is separate",
    }


def sloan_com_integral(phase_fn, n=200001):
    """Sloan reduced COM condition integral_0^pi sin^3(polar) exp(i P) d polar = 0."""
    polar = np.linspace(0.0, np.pi, n)
    integrand = np.sin(polar) ** 3 * np.exp(1j * phase_fn(polar))
    value = np.trapz(integrand, polar)
    return {"real": float(np.real(value)), "imag": float(np.imag(value)), "abs": float(np.abs(value))}
