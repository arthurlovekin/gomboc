import numpy as np

from analytic.aligned_crease_search import aligned_crease_curve, crease_alignment
from analytic.split_helix_search import intersection_body, intersection_radius
from analytic.whole_body_search import (
    CLEAN_COUNT,
    CLEAN_HALF_LENGTH,
    CLEAN_POKE,
    SMOOTH_RHO_MAX,
    WHOLE_BODY_SCALE,
    alignlong_helix_share,
    beats_elegance,
    helix_radius_share,
    well_at_least_alignlong,
    whole_body_helix,
    whole_body_params,
)
from analytic.search import LINEAR_PHASE_B
from analytic.split_helix_search import BASE


def test_whole_body_jet_matches_radius():
    body = whole_body_helix()
    theta = np.array([0.4, 1.7, 3.2, 3.90126])
    polar = np.array([0.8, 1.9, 2.4, 1.57080])
    jet = body.jet(theta, polar)
    radius = intersection_radius(theta, polar, whole_body_params(), BASE, LINEAR_PHASE_B)
    assert WHOLE_BODY_SCALE == 0.99625
    assert np.max(np.abs(jet[0] - radius)) < 1e-12
    assert np.max(np.abs(body(theta, polar) - radius)) < 1e-12
    assert np.all(radius > 0.0)


def test_smooth_helix_share_is_one():
    assert helix_radius_share(0.9366, SMOOTH_RHO_MAX, SMOOTH_RHO_MAX) == 1.0
    assert alignlong_helix_share() < 0.84
    assert alignlong_helix_share() > 0.82


def test_clean_crease_beats_alignlong_elegance_on_recorded_radii():
    # Dense support-function radii of alignclean_L0.60_p0.007.
    share = helix_radius_share(0.9367472908746485, 1.0866035094880355, SMOOTH_RHO_MAX)
    assert share > alignlong_helix_share()
    assert well_at_least_alignlong(0.008219611769351843, 4.108974736916071e-05)
    assert beats_elegance(
        0.9367472908746485,
        1.0866035094880355,
        0.008219611769351843,
        4.108974736916071e-05,
    )


def test_clean_crease_follows_the_radius_ridge():
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, count=CLEAN_COUNT
    )
    alignment = crease_alignment(body, samples)
    assert alignment["contact_angle_deg"] < 1.0
    assert abs(samples[0]["poke"]) < 1e-12
    assert abs(samples[-1]["poke"]) < 1e-12
    mid = samples[len(samples) // 2]
    assert abs(mid["poke"] - CLEAN_POKE) < 1e-12
