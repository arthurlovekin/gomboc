import numpy as np
from bodies.varkonyi_domokos import (
    delta_r,
    f_map,
    radius,
    singular_points_are_poles_only,
)


def test_poles_and_symmetry():
    c = 0.275
    assert abs(delta_r(np.array([0.0]), np.array([0.5 * np.pi]), c)[0] - 1.0) < 1e-12
    assert abs(delta_r(np.array([0.0]), np.array([-0.5 * np.pi]), c)[0] + 1.0) < 1e-12
    # Published f maps (-pi/2, pi/2) onto itself; f(0, c) is 0 only in the c >> 1 limit.
    assert abs(f_map(np.array([-0.5 * np.pi]), c)[0] + 0.5 * np.pi) < 1e-12
    assert abs(f_map(np.array([0.5 * np.pi]), c)[0] - 0.5 * np.pi) < 1e-12
    assert abs(f_map(np.array([0.3]), 100.0)[0] - 0.3) < 1e-2
    r_n = radius(np.array([0.0]), np.array([0.5 * np.pi]), c, 5e-5)[0]
    r_s = radius(np.array([0.0]), np.array([-0.5 * np.pi]), c, 5e-5)[0]
    assert r_n > 1.0
    assert r_s < 1.0


def test_formula_outputs_are_float64_and_broadcast():
    c = 0.275
    d = 5e-5
    theta = np.array([0.0, 0.5 * np.pi], dtype=np.float64)
    phi = np.array([[0.1], [0.2]], dtype=np.float64)
    mapped = f_map(phi, c)
    delta = delta_r(theta, phi, c)
    radii = radius(theta, phi, c, d)
    assert mapped.dtype == np.float64
    assert delta.dtype == np.float64
    assert radii.dtype == np.float64
    assert delta.shape == (2, 2)
    assert radii.shape == (2, 2)
    assert np.allclose(radii, 1.0 + d * delta)


def test_delta_r_matches_published_meridian_sections():
    c = 0.275
    phi = np.array([0.2], dtype=np.float64)
    f1 = np.sin(f_map(phi, c))
    f2 = -np.sin(f_map(-phi, c))
    assert abs(delta_r(np.array([0.0]), phi, c)[0] - f1[0]) < 1e-12
    assert abs(delta_r(np.array([np.pi]), phi, c)[0] - f1[0]) < 1e-12
    assert abs(delta_r(np.array([0.5 * np.pi]), phi, c)[0] - f2[0]) < 1e-12
    assert abs(delta_r(np.array([1.5 * np.pi]), phi, c)[0] - f2[0]) < 1e-12


def test_delta_r_uses_published_blending_weight_at_intermediate_theta():
    # Meridian sections cannot see a swapped cosine ratio in a: tan(0)=0 and
    # tan(pi/2) is infinite, so a is 1 or 0 either way. An intermediate theta
    # distinguishes the published defining form from the inverted ratio.
    c = 1.0
    theta = np.array([0.25 * np.pi], dtype=np.float64)
    phi = np.array([1.0], dtype=np.float64)
    fp = f_map(phi, c)
    fm = f_map(-phi, c)
    f1 = np.sin(fp)
    f2 = -np.sin(fm)
    cos2_theta = np.cos(theta) ** 2
    sin2_theta = np.sin(theta) ** 2
    a = (cos2_theta * (1.0 - f1 ** 2)) / (
        cos2_theta * (1.0 - f1 ** 2) + sin2_theta * (1.0 - f2 ** 2)
    )
    expected = a * f1 + (1.0 - a) * f2
    tan2 = np.tan(theta) ** 2
    a_inverted = 1.0 / (1.0 + tan2 * (np.cos(fp) ** 2) / (np.cos(fm) ** 2))
    inverted = a_inverted * f1 + (1.0 - a_inverted) * f2
    assert abs(expected[0] - inverted[0]) > 1e-3
    assert abs(delta_r(theta, phi, c)[0] - expected[0]) < 1e-12


def test_delta_r_is_finite_at_tan_and_near_pole_samples():
    c = 0.275
    theta = np.array([0.5 * np.pi, 1.5 * np.pi, 0.3], dtype=np.float64)
    phi = np.array([0.0, 0.2, 0.5 * np.pi - 1e-4], dtype=np.float64)
    values = delta_r(theta, phi, c)
    assert np.all(np.isfinite(values))
    near_north = delta_r(np.array([0.3]), np.array([0.5 * np.pi - 1e-4]), c)[0]
    near_south = delta_r(np.array([0.3]), np.array([-0.5 * np.pi + 1e-4]), c)[0]
    assert near_north > 0.9
    assert near_south < -0.9


def test_singular_points_are_poles_only_at_paper_hint():
    assert singular_points_are_poles_only(0.275, 5e-5) is True
