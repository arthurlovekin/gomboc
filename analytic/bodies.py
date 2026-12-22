"""Published and trial radial parameterizations.

Angle convention in this module: theta azimuth, polar colatitude from +z.
The 2006 paper uses latitude phi = pi/2 - polar.
Sloan 2023 uses the same polar angle as this module.
"""

from __future__ import annotations

import numpy as np


def sphere(theta, polar):
    theta = np.asarray(theta, dtype=np.float64)
    polar = np.asarray(polar, dtype=np.float64)
    return np.ones(np.broadcast(theta, polar).shape, dtype=np.float64)


def spheroid(theta, polar, a=1.0, c=1.2):
    """Spheroid x^2/a^2 + y^2/a^2 + z^2/c^2 = 1, as a radial graph."""
    polar = np.asarray(polar, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    sp = np.sin(polar)
    cp = np.cos(polar)
    return 1.0 / np.sqrt((sp * sp) / (a * a) + (cp * cp) / (c * c)) * np.ones(
        np.broadcast(theta, polar).shape, dtype=np.float64
    )


def vd_f_map(latitude, c):
    latitude = np.asarray(latitude, dtype=np.float64)
    expo = np.exp(latitude / (np.pi * c) + 1.0 / (2.0 * c))
    return np.pi * ((expo - 1.0) / (np.exp(1.0 / c) - 1.0) - 0.5)


def vd_delta_r(theta, latitude, c):
    theta = np.asarray(theta, dtype=np.float64)
    latitude = np.asarray(latitude, dtype=np.float64)
    theta_b, lat_b = np.broadcast_arrays(theta, latitude)
    out = np.empty(theta_b.shape, dtype=np.float64)
    pole_n = np.abs(lat_b - 0.5 * np.pi) <= 1e-14
    pole_s = np.abs(lat_b + 0.5 * np.pi) <= 1e-14
    mid = ~(pole_n | pole_s)
    out[pole_n] = 1.0
    out[pole_s] = -1.0
    if np.any(mid):
        fp = vd_f_map(lat_b[mid], c)
        fm = vd_f_map(-lat_b[mid], c)
        f1 = np.sin(fp)
        f2 = -np.sin(fm)
        cos2 = np.cos(theta_b[mid]) ** 2
        sin2 = np.sin(theta_b[mid]) ** 2
        denom = cos2 * (1.0 - f1 ** 2) + sin2 * (1.0 - f2 ** 2)
        a = (cos2 * (1.0 - f1 ** 2)) / denom
        out[mid] = a * f1 + (1.0 - a) * f2
    return out


def varkonyi_domokos_radius(theta, polar, c, d):
    """Várkonyi–Domokos 2006, equations (1)–(8)."""
    polar = np.asarray(polar, dtype=np.float64)
    latitude = 0.5 * np.pi - polar
    return 1.0 + d * vd_delta_r(theta, latitude, c)


def sloan_p_linear(polar, n):
    return n * polar


def sloan_p_cubic(polar):
    cosp = np.cos(polar)
    return 1.5 * np.pi * (cosp - (cosp ** 3) / 3.0)


def sloan_radius(theta, polar, beta, phase_fn):
    """Sloan family r^4 = 1 + 4 beta sin(polar) cos(theta - P(polar))."""
    polar = np.asarray(polar, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    r4 = 1.0 + 4.0 * beta * np.sin(polar) * np.cos(theta - phase_fn(polar))
    if np.any(r4 <= 0.0):
        raise ValueError("Sloan r^4 became non-positive")
    return np.power(r4, 0.25)


def sloan1_radius(theta, polar, beta):
    return sloan_radius(theta, polar, beta, lambda p: sloan_p_linear(p, 5.0))


def sloan2_radius(theta, polar, beta):
    return sloan_radius(theta, polar, beta, sloan_p_cubic)


def linear_sloan_like_radius(theta, polar, beta, n=5.0):
    """Trial family r = 1 + beta sin(polar) cos(theta - n polar)."""
    return 1.0 + beta * np.sin(polar) * np.cos(theta - n * polar)


def wrapped_cosine_radius(theta, polar, wrap=1.0, lump_width=np.pi, lump_offset=0.0, r0=1.0, dr=0.2):
    """Old experiment family from old_experiments/parametrization_experiments.py.

    That file mixed angle names. Here theta is azimuth and polar is colatitude,
    matching the plotted map x = r sin(polar) cos(theta).
    """
    return dr * np.cos(0.5 * np.pi * ((theta + lump_offset) - wrap * polar) / lump_width) + r0


def scaled_power_sloan_radius(theta, polar, beta, power=4.0, n=5.0):
    r_pow = 1.0 + 4.0 * beta * np.sin(polar) * np.cos(theta - n * polar)
    if np.any(r_pow <= 0.0):
        raise ValueError("powered radius became non-positive")
    return np.power(r_pow, 1.0 / power)
