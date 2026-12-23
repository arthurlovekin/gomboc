"""Analytic radial jets for the published families."""

from __future__ import annotations

import numpy as np
import sympy as sp

from analytic.bodies import (
    corrected_linear_phase_radius,
    mixed_phase_radius,
    phase_power_radius,
    sloan1_radius,
    sloan2_radius,
    sloan_radius,
    spheroid_wave_radius,
    varkonyi_domokos_radius,
    zonal_sloan_radius,
)


class RadialBody:
    def __init__(self, radius_fn, jet_fn, name):
        self._radius_fn = radius_fn
        self._jet_fn = jet_fn
        self.name = name

    def __call__(self, theta, polar):
        return self._radius_fn(theta, polar)

    def jet(self, theta, polar):
        return self._jet_fn(theta, polar)


def _lambdify_jet(radius_expr, theta, polar, parameters, values):
    rt = sp.diff(radius_expr, theta)
    rp = sp.diff(radius_expr, polar)
    jet_expr = (
        radius_expr,
        rt,
        rp,
        sp.diff(rt, theta),
        sp.diff(rp, polar),
        sp.diff(rt, polar),
    )
    raw = sp.lambdify((theta, polar, *parameters), jet_expr, modules="numpy")

    def jet(theta_value, polar_value):
        polar_value = np.asarray(polar_value, dtype=np.float64)
        polar_safe = np.clip(polar_value, 1e-8, np.pi - 1e-8)
        outputs = raw(theta_value, polar_safe, *values)
        return tuple(np.asarray(item, dtype=np.float64) for item in outputs)

    return jet


_THETA, _POLAR = sp.symbols("theta polar", real=True)


def varkonyi_domokos_body(c, d):
    c_s, d_s = sp.symbols("c d", positive=True)
    latitude = sp.pi / 2 - _POLAR
    f = sp.pi * (
        (sp.exp(latitude / (sp.pi * c_s) + 1 / (2 * c_s)) - 1) / (sp.exp(1 / c_s) - 1)
        - sp.Rational(1, 2)
    )
    fm = sp.pi * (
        (sp.exp(-latitude / (sp.pi * c_s) + 1 / (2 * c_s)) - 1) / (sp.exp(1 / c_s) - 1)
        - sp.Rational(1, 2)
    )
    f1 = sp.sin(f)
    f2 = -sp.sin(fm)
    weight = (sp.cos(_THETA) ** 2 * (1 - f1 ** 2)) / (
        sp.cos(_THETA) ** 2 * (1 - f1 ** 2) + sp.sin(_THETA) ** 2 * (1 - f2 ** 2)
    )
    radius_expr = 1 + d_s * (weight * f1 + (1 - weight) * f2)
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (c_s, d_s), (c, d))
    radius = lambda theta, polar: varkonyi_domokos_radius(theta, polar, c, d)
    return RadialBody(radius, jet, "varkonyi_domokos_2006")


def sloan_body(beta, phase_expr):
    beta_s = sp.symbols("beta", positive=True)
    phase = phase_expr(_POLAR)
    radius_expr = (1 + 4 * beta_s * sp.sin(_POLAR) * sp.cos(_THETA - phase)) ** sp.Rational(1, 4)
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (beta_s,), (beta,))
    return jet


def sloan1_body(beta):
    jet = sloan_body(beta, lambda polar: 5 * polar)
    radius = lambda theta, polar: sloan1_radius(theta, polar, beta)
    return RadialBody(radius, jet, "sloan1")


def sloan2_body(beta):
    jet = sloan_body(
        beta,
        lambda polar: sp.Rational(3, 2) * sp.pi * (sp.cos(polar) - sp.cos(polar) ** 3 / 3),
    )
    radius = lambda theta, polar: sloan2_radius(theta, polar, beta)
    return RadialBody(radius, jet, "sloan2")


def sloan_n_body(beta, n):
    jet = sloan_body(beta, lambda polar, nn=n: nn * polar)
    radius = lambda theta, polar: sloan_radius(theta, polar, beta, lambda p: n * p)
    return RadialBody(radius, jet, f"sloan_n{n}")


def _phase_expr(coeffs):
    expr = float(coeffs[0]) * _POLAR
    for index, coeff in enumerate(coeffs[1:], start=1):
        expr = expr + float(coeff) * sp.sin(2 * index * _POLAR)
    return expr


def phase_power_body(beta, coeffs, power=4.0, profile=1.0):
    coeffs = tuple(float(value) for value in coeffs)
    phase = _phase_expr(coeffs)
    wave = sp.sin(_POLAR) ** float(profile) * sp.cos(_THETA - phase)
    radius_expr = (1 + float(power) * float(beta) * wave) ** (1 / float(power))
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())
    radius = lambda theta, polar: phase_power_radius(theta, polar, beta, coeffs, power, profile)
    return RadialBody(radius, jet, "phase_power")


def corrected_linear_phase_body(beta, delta, coeffs, correction_power=2.0):
    coeffs = tuple(float(value) for value in coeffs)
    phase = _phase_expr(coeffs)
    psi = _THETA - phase
    radius_expr = (
        1
        + float(beta) * sp.sin(_POLAR) * sp.cos(psi)
        + float(delta) * sp.sin(_POLAR) ** float(correction_power) * sp.cos(2 * psi)
    )
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())
    radius = lambda theta, polar: corrected_linear_phase_radius(
        theta, polar, beta, delta, coeffs, correction_power
    )
    return RadialBody(radius, jet, "corrected_linear_phase")


def mixed_phase_body(amplitudes, windings, shifts):
    amplitudes = tuple(float(value) for value in amplitudes)
    windings = tuple(float(value) for value in windings)
    shifts = tuple(float(value) for value in shifts)
    wave = 0
    for amp, winding, shift in zip(amplitudes, windings, shifts):
        wave = wave + amp * sp.cos(_THETA - winding * _POLAR - shift)
    radius_expr = (1 + 4 * sp.sin(_POLAR) * wave) ** sp.Rational(1, 4)
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())
    radius = lambda theta, polar: mixed_phase_radius(theta, polar, amplitudes, windings, shifts)
    return RadialBody(radius, jet, "mixed_phase")


def zonal_sloan_body(beta, gamma, kind="p2", n=5.0):
    if kind == "p2":
        extra = gamma * (3 * sp.cos(_POLAR) ** 2 - 1)
    elif kind == "cos":
        extra = gamma * sp.cos(_POLAR)
    elif kind == "cos3":
        extra = gamma * (5 * sp.cos(_POLAR) ** 3 - 3 * sp.cos(_POLAR))
    else:
        raise ValueError(kind)
    wave = beta * sp.sin(_POLAR) * sp.cos(_THETA - n * _POLAR)
    radius_expr = (1 + 4 * wave + extra) ** sp.Rational(1, 4)
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())
    radius = lambda theta, polar: zonal_sloan_radius(theta, polar, beta, gamma, kind, n)
    return RadialBody(radius, jet, "zonal_sloan")


def spheroid_wave_body(axis_c, beta, n=5.0):
    base = 1 / sp.sqrt(sp.sin(_POLAR) ** 2 + sp.cos(_POLAR) ** 2 / float(axis_c) ** 2)
    wave = sp.sin(_POLAR) * sp.cos(_THETA - n * _POLAR)
    radius_expr = (base ** 4 + 4 * float(beta) * wave) ** sp.Rational(1, 4)
    jet = _lambdify_jet(radius_expr, _THETA, _POLAR, (), ())
    radius = lambda theta, polar: spheroid_wave_radius(theta, polar, axis_c, beta, n)
    return RadialBody(radius, jet, "spheroid_wave")
