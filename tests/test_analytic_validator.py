import numpy as np

from analytic.bodies import sphere, spheroid
from analytic.calibrate import calibrate_vd_c
from analytic.jets import sloan1_body, sloan2_body, varkonyi_domokos_body
from analytic.proofs import sloan_radial_critical_points, varkonyi_domokos_lemma_a1
from analytic.validator import certify


def test_sphere_is_not_certified():
    report = certify(sphere, "sphere", {})
    assert report["certified"] is False
    assert report["solved"] is False


def test_spheroid_is_not_certified():
    report = certify(lambda theta, polar: spheroid(theta, polar, 1.0, 1.25), "spheroid", {})
    assert report["certified"] is False


def test_lemma_a1_holds_for_calibrated_c():
    c = calibrate_vd_c(5.0e-5)
    lemma = varkonyi_domokos_lemma_a1(c)
    assert lemma["holds"] is True


def test_2006_body_can_certify_at_small_d():
    d = 5.0e-5
    c = float(calibrate_vd_c(d))
    report = certify(
        varkonyi_domokos_body(c, d),
        "vd",
        {"c": c, "d": d},
        lemma=varkonyi_domokos_lemma_a1(c),
    )
    assert report["certified"] is True
    assert report["counts"]["stable"] == 1
    assert report["counts"]["unstable"] == 1
    assert report["radius"]["range"] < 0.10
    assert report["solved"] is False


def test_published_sloan_beta_is_only_a_candidate():
    report = certify(
        sloan1_body(0.15),
        "sloan1",
        {"beta": 0.15},
        lemma=sloan_radial_critical_points("sloan1"),
    )
    assert report["certified"] is False
    assert any("convex" in reason for reason in report["reasons"])


def test_small_sloan_beta_can_certify():
    report = certify(
        sloan2_body(0.02),
        "sloan2",
        {"beta": 0.02},
        lemma=sloan_radial_critical_points("sloan2"),
    )
    assert report["certified"] is True
    assert report["counts"] == {"stable": 1, "unstable": 1, "saddle": 0, "degenerate": 0}
    assert report["solved"] is False
