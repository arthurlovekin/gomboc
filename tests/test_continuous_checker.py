import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from bodies.radial import (
    make_ellipsoid,
    make_helical,
    make_shaped_helical,
    make_sloan1,
    make_sloan2,
    make_smooth_helical,
    make_sphere,
    spherical_grid,
)
from eval.continuous_checker import check_body, gaussian_curvature, mass_properties
from search.sphere_normal_search import (
    make_nonsmooth_phase_correction,
    pole_curvature_spread,
)


def test_sphere_mass_and_curvature():
    volume, com = mass_properties(make_sphere().radius)
    assert abs(volume - 4.0 / 3.0 * np.pi) < 2e-3
    assert np.linalg.norm(com) < 1e-8
    theta, phi = spherical_grid(24, 48, pole_eps=0.2)
    curvature = gaussian_curvature(make_sphere().radius, theta, phi)
    assert np.max(np.abs(curvature - 1.0)) < 1e-4


def test_sphere_is_not_kept():
    report = check_body(make_sphere())
    assert report["kept"] is False
    assert report["solved"] is False
    assert "degenerate equilibrium set" in report["reasons"]


def test_ellipsoid_is_not_mono_monostatic():
    report = check_body(make_ellipsoid())
    assert report["convex"] is True
    assert report["kept"] is False
    assert report["counts"]["stable"] == 2
    assert report["counts"]["unstable"] == 2
    assert report["counts"]["saddle"] == 2


def test_sloan1_small_beta_is_kept():
    report = check_body(make_sloan1(0.02))
    assert report["com_offset"] < 1e-8
    assert report["convex"] is True
    assert report["kept"] is True
    assert report["counts"] == {"stable": 1, "unstable": 1, "saddle": 0, "degenerate": 0}
    assert 0.03 < report["radius_range"] < 0.05
    assert report["solved"] is False
    kinds = sorted(item["kind"] for item in report["equilibria"])
    assert kinds == ["stable", "unstable"]


def test_sloan1_large_beta_loses_convexity():
    report = check_body(make_sloan1(0.05))
    assert report["convex"] is False
    assert report["kept"] is False
    assert report["k_min"] < 0.0


def test_sloan2_small_beta_is_kept():
    report = check_body(make_sloan2(0.02))
    assert report["kept"] is True
    assert report["counts"]["stable"] == 1
    assert report["counts"]["unstable"] == 1
    assert abs(report["k_min"] - 0.495) < 0.02


def test_shaped_helical_raises_kept_range():
    report = check_body(make_shaped_helical(0.0398, polar=-0.026))
    assert report["com_offset"] < 1e-8
    assert report["convex"] is True
    assert report["kept"] is True
    assert report["counts"] == {"stable": 1, "unstable": 1, "saddle": 0, "degenerate": 0}
    assert report["radius_range"] > 0.074
    assert report["radius_range"] < 0.10
    assert report["solved"] is False
    smaller = check_body(make_shaped_helical(0.037, polar=-0.026))
    assert smaller["kept"] is False
    assert smaller["counts"]["stable"] + smaller["counts"]["saddle"] > 1


def test_stronger_polar_shaping_adds_equilibria():
    report = check_body(make_shaped_helical(0.0395, polar=-0.027))
    assert report["kept"] is False
    assert report["counts"]["stable"] + report["counts"]["unstable"] + report["counts"]["saddle"] > 2


def test_polar_flattening_creates_extra_equilibria():
    report = check_body(make_helical(0.02, 5.0, polar=0.05))
    assert report["convex"] is True
    assert report["kept"] is False
    assert report["counts"]["stable"] + report["counts"]["unstable"] + report["counts"]["saddle"] > 2


def test_smooth_correction_is_kept_below_range_tenth():
    report = check_body(make_smooth_helical(0.0432, polar=-0.0285))
    assert report["com_offset"] < 1e-7
    assert report["convex"] is True
    assert report["kept"] is True
    assert report["counts"] == {"stable": 1, "unstable": 1, "saddle": 0, "degenerate": 0}
    assert report["radius_range"] > 0.080
    assert report["radius_range"] < 0.10
    assert pole_curvature_spread(make_smooth_helical(0.0432, polar=-0.0285).radius) < 0.02
    theta, phi = spherical_grid(80, 160, pole_eps=0.12)
    assert float(np.min(gaussian_curvature(make_smooth_helical(0.0432, polar=-0.0285).radius, theta, phi))) > 1e-4


def test_smooth_correction_at_range_tenth_is_not_convex():
    report = check_body(make_smooth_helical(0.054, polar=-0.024))
    assert report["radius_range"] >= 0.10
    assert report["counts"]["stable"] == 1
    assert report["counts"]["unstable"] == 1
    assert report["convex"] is False
    assert report["kept"] is False


def test_nonsmooth_pole_correction_is_rejected():
    body = make_nonsmooth_phase_correction(0.036)
    assert pole_curvature_spread(body.radius) > 0.02


def test_historical_checker_untouched():
    path = os.path.join(ROOT, "eval", "gomboc_checker.py")
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert "def check_face_supports_com" in text
    assert "continuous-radial" not in text
