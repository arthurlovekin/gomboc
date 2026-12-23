import numpy as np

from analytic.coefficient_search import build_mixed, mixed_parameters
from analytic.radial import mixed_helical_body, mixed_helical_radius, spherical_harmonic_body
from analytic.validator import certify


def test_mixed_family_matches_sloan2_when_corrections_vanish():
    from analytic.bodies import sloan2_radius

    theta = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    polar = np.linspace(0.2, 2.8, 9)
    theta_grid, polar_grid = np.meshgrid(theta, polar)
    mixed = mixed_helical_radius(theta_grid, polar_grid, 0.02)
    sloan = sloan2_radius(theta_grid, polar_grid, 0.02)
    assert np.max(np.abs(mixed - sloan)) < 1e-12


def test_mixed_body_can_certify_with_range_at_least_one_tenth():
    params = mixed_parameters(beta=0.0535, c2=0.022, p4=0.019)
    report = certify(build_mixed(params), "mixed_bar", params)
    assert report["certified"] is True
    assert report["counts"] == {"stable": 1, "unstable": 1, "saddle": 0, "degenerate": 0}
    assert report["radius"]["range"] >= 0.10
    assert report["solved"] is False
    assert "print tolerance is unnamed" in report["solved_blockers"]


def test_spherical_harmonic_jet_matches_radius():
    body = spherical_harmonic_body({(2, 0): 0.01, (3, 1): 0.02})
    theta = np.array([0.4, 1.7])
    polar = np.array([0.8, 1.9])
    jet = body.jet(theta, polar)
    assert np.max(np.abs(jet[0] - body(theta, polar))) < 1e-12
    assert np.all(body(theta, polar) > 0.0)


def test_mixed_jet_is_attached():
    body = mixed_helical_body(0.03, c2=0.01)
    assert callable(body.jet)
