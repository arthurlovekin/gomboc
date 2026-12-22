"""Low-parameter radial families used by the coefficient search.

Angle convention matches the rest of the package: theta is azimuth and
polar is colatitude from +z.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

from analytic.jets import RadialBody, _lambdify_jet


_THETA, _POLAR = sp.symbols("theta polar", real=True)
_JET_CACHE = {}


def sloan2_phase(polar):
    polar = np.asarray(polar, dtype=np.float64)
    cosp = np.cos(polar)
    return 1.5 * np.pi * (cosp - (cosp ** 3) / 3.0)


def _legendre_zonal(polar, degree):
    x = np.cos(np.asarray(polar, dtype=np.float64))
    if degree == 2:
        return 0.5 * (3.0 * x * x - 1.0)
    if degree == 4:
        return (35.0 * x ** 4 - 30.0 * x * x + 3.0) / 8.0
    if degree == 6:
        return (231.0 * x ** 6 - 315.0 * x ** 4 + 105.0 * x * x - 5.0) / 16.0
    raise ValueError(f"unsupported zonal degree {degree}")


def mixed_helical_radius(
    theta,
    polar,
    beta,
    c2=0.0,
    env2=3,
    c3=0.0,
    env3=4,
    p2=0.0,
    p4=0.0,
    p6=0.0,
):
    """Sloan formula 2 plus helical and zonal corrections.

    r^4 = 1 + 4 beta sin(polar) cos(theta - P)
          + c2 sin(polar)^env2 cos(2 (theta - P))
          + c3 sin(polar)^env3 cos(3 (theta - P))
          + p2 P2 + p4 P4 + p6 P6
    """
    polar = np.asarray(polar, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    phase = sloan2_phase(polar)
    sine = np.sin(polar)
    angle = theta - phase
    r4 = 1.0 + 4.0 * beta * sine * np.cos(angle)
    if c2 != 0.0:
        r4 = r4 + c2 * np.power(sine, env2) * np.cos(2.0 * angle)
    if c3 != 0.0:
        r4 = r4 + c3 * np.power(sine, env3) * np.cos(3.0 * angle)
    if p2 != 0.0:
        r4 = r4 + p2 * _legendre_zonal(polar, 2)
    if p4 != 0.0:
        r4 = r4 + p4 * _legendre_zonal(polar, 4)
    if p6 != 0.0:
        r4 = r4 + p6 * _legendre_zonal(polar, 6)
    if np.any(r4 <= 0.0):
        raise ValueError("mixed helical r^4 became non-positive")
    return np.power(r4, 0.25)


def _mixed_radius_expr(env2, env3):
    beta, c2, c3, p2, p4, p6 = sp.symbols("beta c2 c3 p2 p4 p6", real=True)
    phase = sp.Rational(3, 2) * sp.pi * (sp.cos(_POLAR) - sp.cos(_POLAR) ** 3 / 3)
    sine = sp.sin(_POLAR)
    angle = _THETA - phase
    x = sp.cos(_POLAR)
    leg2 = (3 * x ** 2 - 1) / 2
    leg4 = (35 * x ** 4 - 30 * x ** 2 + 3) / 8
    leg6 = (231 * x ** 6 - 315 * x ** 4 + 105 * x ** 2 - 5) / 16
    r4 = (
        1
        + 4 * beta * sine * sp.cos(angle)
        + c2 * sine ** env2 * sp.cos(2 * angle)
        + c3 * sine ** env3 * sp.cos(3 * angle)
        + p2 * leg2
        + p4 * leg4
        + p6 * leg6
    )
    return r4 ** sp.Rational(1, 4), (beta, c2, c3, p2, p4, p6)


def _mixed_jet_template(env2, env3):
    key = ("mixed_template", int(env2), int(env3))
    cached = _JET_CACHE.get(key)
    if cached is not None:
        return cached
    radius_expr, symbols = _mixed_radius_expr(int(env2), int(env3))
    rt = sp.diff(radius_expr, _THETA)
    rp = sp.diff(radius_expr, _POLAR)
    jet_expr = (
        radius_expr,
        rt,
        rp,
        sp.diff(rt, _THETA),
        sp.diff(rp, _POLAR),
        sp.diff(rt, _POLAR),
    )
    raw = sp.lambdify((_THETA, _POLAR, *symbols), jet_expr, modules="numpy")
    _JET_CACHE[key] = raw
    return raw


def mixed_helical_body(
    beta,
    c2=0.0,
    env2=3,
    c3=0.0,
    env3=4,
    p2=0.0,
    p4=0.0,
    p6=0.0,
):
    raw = _mixed_jet_template(env2, env3)
    values = (beta, c2, c3, p2, p4, p6)

    def jet(theta_value, polar_value):
        polar_value = np.asarray(polar_value, dtype=np.float64)
        polar_safe = np.clip(polar_value, 1e-8, np.pi - 1e-8)
        outputs = raw(theta_value, polar_safe, *values)
        return tuple(np.asarray(item, dtype=np.float64) for item in outputs)

    def radius(theta, polar):
        return mixed_helical_radius(
            theta,
            polar,
            beta,
            c2=c2,
            env2=env2,
            c3=c3,
            env3=env3,
            p2=p2,
            p4=p4,
            p6=p6,
        )

    return RadialBody(radius, jet, "mixed_helical")


def _associated_legendre(l, m, x):
    """Unnormalized associated Legendre P_l^m(x) for 0 <= m <= l <= 4."""
    x = np.asarray(x, dtype=np.float64)
    if m < 0 or m > l:
        raise ValueError("associated Legendre requires 0 <= m <= l")
    if l == 0:
        return np.ones_like(x)
    if l == 1 and m == 0:
        return x
    if l == 1 and m == 1:
        return -np.sqrt(np.maximum(0.0, 1.0 - x * x))
    # Recurrence from P_m^m and P_{m+1}^m.
    pmm = np.ones_like(x)
    if m > 0:
        somx2 = np.sqrt(np.maximum(0.0, 1.0 - x * x))
        fact = 1.0
        for _ in range(m):
            pmm *= -fact * somx2
            fact += 2.0
    if l == m:
        return pmm
    pmmp1 = x * (2 * m + 1) * pmm
    if l == m + 1:
        return pmmp1
    pll = pmmp1
    p_ll_minus = pmm
    for ll in range(m + 2, l + 1):
        pll = ((2 * ll - 1) * x * pmmp1 - (ll + m - 1) * p_ll_minus) / (ll - m)
        p_ll_minus = pmmp1
        pmmp1 = pll
    return pll


def real_spherical_harmonic(l, m, theta, polar):
    """Real spherical harmonic with the Condon-Shortley phase kept on P_l^m."""
    theta = np.asarray(theta, dtype=np.float64)
    polar = np.asarray(polar, dtype=np.float64)
    x = np.cos(polar)
    if m == 0:
        return _associated_legendre(l, 0, x) * np.ones(np.broadcast(theta, polar).shape)
    if m > 0:
        return _associated_legendre(l, m, x) * np.cos(m * theta)
    return _associated_legendre(l, -m, x) * np.sin((-m) * theta)


def spherical_harmonic_radius(theta, polar, coefficients):
    """Radius r = 1 + sum c_{l m} Y_{l m}(theta, polar), real harmonics."""
    theta = np.asarray(theta, dtype=np.float64)
    polar = np.asarray(polar, dtype=np.float64)
    radius = np.ones(np.broadcast(theta, polar).shape, dtype=np.float64)
    for (l, m), amp in coefficients.items():
        if amp == 0.0:
            continue
        radius = radius + float(amp) * real_spherical_harmonic(int(l), int(m), theta, polar)
    return radius


def _sh_radius_expr(keys):
    symbols = sp.symbols(" ".join(f"c{l}_{m}".replace("-", "m") for l, m in keys), real=True)
    if not isinstance(symbols, tuple):
        symbols = (symbols,)
    radius = sp.Integer(1)
    x = sp.cos(_POLAR)
    for symbol, (l, m) in zip(symbols, keys):
        # Low-order associated Legendre written out so the jet stays elementary.
        if m == 0:
            leg = sp.legendre(l, x)
            harmonic = leg
        elif m > 0:
            leg = sp.assoc_legendre(l, m, x)
            harmonic = leg * sp.cos(m * _THETA)
        else:
            leg = sp.assoc_legendre(l, -m, x)
            harmonic = leg * sp.sin((-m) * _THETA)
        radius = radius + symbol * harmonic
    return radius, symbols


def spherical_harmonic_body(coefficients):
    cleaned = {
        (int(l), int(m)): float(amp)
        for (l, m), amp in coefficients.items()
        if float(amp) != 0.0
    }
    keys = tuple(sorted(cleaned))
    values = tuple(cleaned[key] for key in keys)
    cache_key = ("sh", keys, values)
    cached = _JET_CACHE.get(cache_key)
    if cached is None and keys:
        radius_expr, symbols = _sh_radius_expr(keys)
        cached = _lambdify_jet(radius_expr, _THETA, _POLAR, symbols, values)
        _JET_CACHE[cache_key] = cached

    def radius(theta, polar):
        return spherical_harmonic_radius(theta, polar, cleaned)

    if cached is None:
        jet = lambda theta, polar: (
            np.ones(np.broadcast(theta, polar).shape),
            np.zeros(np.broadcast(theta, polar).shape),
            np.zeros(np.broadcast(theta, polar).shape),
            np.zeros(np.broadcast(theta, polar).shape),
            np.zeros(np.broadcast(theta, polar).shape),
            np.zeros(np.broadcast(theta, polar).shape),
        )
    else:
        jet = cached
    return RadialBody(radius, jet, "spherical_harmonic")


def rotation_mapping_to_z(direction):
    """Rotation taking a nonzero direction onto +z."""
    direction = np.asarray(direction, dtype=np.float64)
    direction = direction / np.linalg.norm(direction)
    target = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    axis = np.cross(direction, target)
    sine = float(np.linalg.norm(axis))
    cosine = float(np.dot(direction, target))
    if sine < 1e-15:
        if cosine > 0.0:
            return np.eye(3)
        return np.diag([1.0, -1.0, -1.0])
    axis = axis / sine
    kx, ky, kz = axis
    skew = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    return np.eye(3) + sine * skew + (1.0 - cosine) * (skew @ skew)


def _unit_vectors(theta, polar):
    theta = np.asarray(theta, dtype=np.float64)
    polar = np.asarray(polar, dtype=np.float64)
    sine = np.sin(polar)
    return np.stack(
        (sine * np.cos(theta), sine * np.sin(theta), np.cos(polar)),
        axis=-1,
    )


class RotatedBody:
    """Same solid, with coordinates rotated so a chosen direction becomes +z."""

    def __init__(self, base, rotation, name=None):
        self.base = base
        self.rotation = np.asarray(rotation, dtype=np.float64)
        self.name = name or getattr(base, "name", "rotated")

    def __call__(self, theta, polar):
        units = _unit_vectors(theta, polar)
        old = units @ self.rotation
        polar_old = np.arccos(np.clip(old[..., 2], -1.0, 1.0))
        theta_old = np.mod(np.arctan2(old[..., 1], old[..., 0]), 2.0 * np.pi)
        return self.base(theta_old, polar_old)


def align_direction_to_pole(body, direction):
    rotation = rotation_mapping_to_z(direction)
    return RotatedBody(body, rotation, name=getattr(body, "name", "aligned"))
