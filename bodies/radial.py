"""Smooth radial bodies used by the sphere-normal gömböc search.

Coordinates follow the physics convention: theta is the polar angle from +z,
phi is the azimuth. A body is the set of points r * u(theta, phi) with
r = radius(theta, phi). The origin is the intended center of the starting
sphere; the checker recomputes the homogeneous center of mass.
"""

from __future__ import annotations

import numpy as np


def spherical_grid(n_theta, n_phi, pole_eps=1e-4):
    theta = np.linspace(pole_eps, np.pi - pole_eps, n_theta)
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    return np.meshgrid(theta, phi, indexing="ij")


def spherical_basis(theta, phi):
    theta, phi = np.broadcast_arrays(
        np.asarray(theta, dtype=float), np.asarray(phi, dtype=float)
    )
    st, ct = np.sin(theta), np.cos(theta)
    sp, cp = np.sin(phi), np.cos(phi)
    er = np.stack([st * cp, st * sp, ct], axis=-1)
    et = np.stack([ct * cp, ct * sp, -st], axis=-1)
    ep = np.stack([-sp, cp, np.zeros_like(phi)], axis=-1)
    return er, et, ep


def surface_points(radius, theta, phi):
    er, _, _ = spherical_basis(theta, phi)
    r = np.asarray(radius(theta, phi), dtype=float)
    return r[..., None] * er


def sphere_radius(theta, phi):
    return np.ones_like(np.asarray(theta, dtype=float) + 0.0 * np.asarray(phi, dtype=float))


def ellipsoid_radius(theta, phi, axes=(1.2, 1.0, 0.8)):
    er, _, _ = spherical_basis(theta, phi)
    a, b, c = axes
    return 1.0 / np.sqrt((er[..., 0] / a) ** 2 + (er[..., 1] / b) ** 2 + (er[..., 2] / c) ** 2)


def sloan_phase_linear(theta, winding=5.0):
    return winding * theta


def sloan_phase_smooth(theta):
    # Sloan gömböc 2: eta(theta) = (3 pi / 2) (cos theta - cos^3 theta / 3)
    ct = np.cos(theta)
    return 1.5 * np.pi * (ct - (ct ** 3) / 3.0)


def helical_radius(theta, phi, beta, phase, power=4.0, polar=0.0):
    """Radial helical ripple.

    r**power = 1 + polar * (3 cos^2 theta - 1) + 4 * beta * sin(theta) * cos(phi - phase(theta))

    polar = 0 and phase = 5 theta recovers Sloan gömböc 1. The sine envelope
    vanishes at the poles, so the starting sphere is twisted most strongly
    around the equator.
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    u = (
        1.0
        + polar * (3.0 * np.cos(theta) ** 2 - 1.0)
        + 4.0 * beta * np.sin(theta) * np.cos(phi - phase(theta))
    )
    if np.any(u <= 0.0):
        return np.full(np.broadcast(theta, phi).shape, np.nan)
    return u ** (1.0 / power)


# Phase fitted so the winding-3.8 helix keeps the homogeneous center of mass
# at the origin. The linear winding is slower than Sloan's 5, which leaves
# more curvature margin, and the sine corrections cancel the residual COM.
SHAPED_WINDING = 3.8
SHAPED_PHASE_COEFFS = (
    -0.402195258,
    -2.82324964e-05,
    1.12730609e-04,
    -0.0129986498,
)


def shaped_phase(theta, winding=SHAPED_WINDING, coeffs=SHAPED_PHASE_COEFFS):
    theta = np.asarray(theta, dtype=float)
    value = winding * theta
    for harmonic, coeff in enumerate(coeffs, start=1):
        value = value + coeff * np.sin(2.0 * harmonic * theta)
    return value


def shaped_helical_radius(
    theta,
    phi,
    beta,
    polar=0.0,
    winding=SHAPED_WINDING,
    coeffs=SHAPED_PHASE_COEFFS,
    envelope_power=1.0,
    power=4.0,
):
    """Helical ripple with a COM-cancelled phase and optional polar term.

    envelope_power = 1 recovers the Sloan sine envelope. Other powers move
    the ripple off the equator and generally shift the center of mass.
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    # Finite differences can step a hair past a pole, where sin is negative.
    envelope = np.maximum(np.sin(theta), 0.0) ** envelope_power
    phase = shaped_phase(theta, winding=winding, coeffs=coeffs)
    u = (
        1.0
        + polar * (3.0 * np.cos(theta) ** 2 - 1.0)
        + 4.0 * beta * envelope * np.cos(phi - phase)
    )
    if np.any(u <= 0.0):
        return np.full(np.broadcast(theta, phi).shape, np.nan)
    return u ** (1.0 / power)


# Pole-smooth phase whose speed is sin^3(theta) times a cosine series.
# The coefficients cancel the homogeneous center of mass. Speed vanishes at
# the poles, so the surface stays smooth there. Equatorial speed is about 4.31.
SMOOTH_PHASE_COEFFS = (
    -4.4794,
    0.0,
    1.0835,
    0.0,
    0.8145,
    0.0,
    -0.9467,
    0.0,
    -0.5125,
    0.0,
)


def _integrated_sine(multiple, theta):
    theta = np.asarray(theta, dtype=float)
    if abs(multiple) < 1e-14:
        return np.zeros_like(theta)
    return (1.0 - np.cos(multiple * theta)) / multiple


def smooth_phase(theta, coeffs=SMOOTH_PHASE_COEFFS):
    """Analytic phase with P'(theta) = sin^3(theta) * sum coeffs[k] cos(k theta)."""
    theta = np.asarray(theta, dtype=float)
    phase = np.zeros_like(theta)
    for harmonic, coeff in enumerate(coeffs):
        piece = np.zeros_like(theta)
        for amplitude, multiple in ((0.75, 1.0), (-0.25, 3.0)):
            piece = piece + amplitude * 0.5 * (
                _integrated_sine(multiple + harmonic, theta)
                + _integrated_sine(multiple - harmonic, theta)
            )
        phase = phase + coeff * piece
    return phase


def smooth_helical_radius(theta, phi, beta, polar=0.0, coeffs=SMOOTH_PHASE_COEFFS, power=4.0):
    """Helix whose phase speed vanishes at the poles.

    This is the smooth correction of the slower winding: the center of mass
    stays at the origin and the poles stay smooth. A linear winding does not.
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    envelope = np.maximum(np.sin(theta), 0.0)
    phase = smooth_phase(theta, coeffs=coeffs)
    u = (
        1.0
        + polar * (3.0 * np.cos(theta) ** 2 - 1.0)
        + 4.0 * beta * envelope * np.cos(phi - phase)
    )
    if np.any(u <= 0.0):
        return np.full(np.broadcast(theta, phi).shape, np.nan)
    return u ** (1.0 / power)


def two_harmonic_radius(theta, phi, beta, gamma, k1=5.0, k2=7.0, power=4.0):
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    u = (
        1.0
        + 4.0 * beta * np.sin(theta) * np.cos(phi - k1 * theta)
        + 4.0 * gamma * np.sin(theta) * np.cos(phi - k2 * theta)
    )
    if np.any(u <= 0.0):
        return np.full(np.broadcast(theta, phi).shape, np.nan)
    return u ** (1.0 / power)


def support_helical(theta, phi, alpha, beta, winding=5.0):
    """Support function h(n) for a helical twist of the sphere.

    h = 1 + alpha * (3/2 cos^2 theta - 1/2) + beta * sin^2(theta) * cos(phi - winding theta)

    The recovered surface is X = h n + grad_{S^2} h. Critical points of h are
    equilibria only after the homogeneous center of mass is moved to the origin.
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    return (
        1.0
        + alpha * (1.5 * np.cos(theta) ** 2 - 0.5)
        + beta * (np.sin(theta) ** 2) * np.cos(phi - winding * theta)
    )


def support_surface_points(support, theta, phi, eps=1e-5):
    h = support(theta, phi)
    ht = (support(theta + eps, phi) - support(theta - eps, phi)) / (2.0 * eps)
    hp = (support(theta, phi + eps) - support(theta, phi - eps)) / (2.0 * eps)
    er, et, ep = spherical_basis(theta, phi)
    st = np.sin(theta)
    return h[..., None] * er + ht[..., None] * et + (hp / st)[..., None] * ep


class RadialBody:
    def __init__(self, name, radius, params=None):
        self.name = name
        self.radius = radius
        self.params = dict(params or {})

    def points(self, theta, phi):
        return surface_points(self.radius, theta, phi)


def make_sloan1(beta):
    return RadialBody(
        "sloan1",
        lambda th, ph, b=beta: helical_radius(th, ph, b, sloan_phase_linear),
        {"family": "sloan1", "beta": beta, "winding": 5.0, "power": 4.0, "polar": 0.0},
    )


def make_sloan2(beta):
    return RadialBody(
        "sloan2",
        lambda th, ph, b=beta: helical_radius(th, ph, b, sloan_phase_smooth),
        {"family": "sloan2", "beta": beta, "power": 4.0, "polar": 0.0},
    )


def make_helical(beta, winding, power=4.0, polar=0.0):
    return RadialBody(
        "helical",
        lambda th, ph, b=beta, k=winding, pwr=power, a=polar: helical_radius(
            th, ph, b, lambda t, kk=k: kk * t, power=pwr, polar=a
        ),
        {
            "family": "helical",
            "beta": beta,
            "winding": winding,
            "power": power,
            "polar": polar,
        },
    )


def make_shaped_helical(beta, polar=0.0, envelope_power=1.0, winding=SHAPED_WINDING, coeffs=SHAPED_PHASE_COEFFS):
    return RadialBody(
        "shaped_helical",
        lambda th, ph, b=beta, a=polar, p=envelope_power, k=winding, c=tuple(coeffs): shaped_helical_radius(
            th, ph, b, polar=a, winding=k, coeffs=c, envelope_power=p
        ),
        {
            "family": "shaped_helical",
            "beta": beta,
            "polar": polar,
            "envelope_power": envelope_power,
            "winding": winding,
            "phase_coeffs": list(coeffs),
            "power": 4.0,
        },
    )


def make_smooth_helical(beta, polar=0.0, coeffs=SMOOTH_PHASE_COEFFS):
    return RadialBody(
        "smooth_helical",
        lambda th, ph, b=beta, a=polar, c=tuple(coeffs): smooth_helical_radius(
            th, ph, b, polar=a, coeffs=c
        ),
        {
            "family": "smooth_helical",
            "beta": beta,
            "polar": polar,
            "phase_coeffs": list(coeffs),
            "power": 4.0,
            "pole_smooth": True,
        },
    )


def make_two_harmonic(beta, gamma, k1=5.0, k2=7.0):
    return RadialBody(
        "two_harmonic",
        lambda th, ph, b=beta, g=gamma: two_harmonic_radius(th, ph, b, g, k1, k2),
        {"family": "two_harmonic", "beta": beta, "gamma": gamma, "k1": k1, "k2": k2},
    )


def make_sphere():
    return RadialBody("sphere", sphere_radius, {"family": "sphere"})


def make_ellipsoid(axes=(1.2, 1.0, 0.8)):
    return RadialBody(
        "ellipsoid",
        lambda th, ph, ax=axes: ellipsoid_radius(th, ph, ax),
        {"family": "ellipsoid", "axes": list(axes)},
    )
