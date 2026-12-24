import numpy as np

from analytic.search import LINEAR_PHASE_B
from analytic.split_helix_search import (
    BASE,
    INTERSECTION,
    SmoothSupport,
    intersection_body,
    intersection_radius,
)


def test_intersection_jet_matches_radius():
    body = intersection_body()
    theta = np.array([0.4, 1.7, 3.2, 3.90126])
    polar = np.array([0.8, 1.9, 2.4, 1.57080])
    jet = body.jet(theta, polar)
    radius = intersection_radius(theta, polar, INTERSECTION, BASE, LINEAR_PHASE_B)
    assert np.max(np.abs(jet[0] - radius)) < 1e-12
    assert np.max(np.abs(body(theta, polar) - radius)) < 1e-12
    assert np.all(radius > 0.0)


def test_smooth_support_is_outside_the_center():
    body = intersection_body()
    support = SmoothSupport(body, n_polar=48, n_azimuth=96)
    direction = np.array([0.2, -0.4, 0.9])
    value, theta, polar = support.support(direction)
    assert value > 0.5
    assert 0.0 <= theta < 2.0 * np.pi
    assert 0.0 < polar < np.pi
