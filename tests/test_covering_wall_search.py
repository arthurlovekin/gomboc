import numpy as np

from analytic.covering_wall_search import (
    BETA_DELTA,
    CLEAN_HALF_LENGTH,
    CLEAN_POKE,
    PHASE_C1_DELTA,
    PREVIOUS_POLISHED_RANGE,
    redistributed_base,
    redistributed_coeffs,
    redistributed_helix,
    redistributed_params,
    well_at_least_alignclean,
)
from analytic.search import LINEAR_PHASE_B
from analytic.split_helix_search import BASE, intersection_radius
from analytic.aligned_crease_search import aligned_crease_curve, crease_alignment
from analytic.covering_wall_search import crease_underlying_body


def test_redistributed_jet_matches_radius():
    body = redistributed_helix()
    theta = np.array([0.4, 1.7, 3.2, 3.90126])
    polar = np.array([0.8, 1.9, 2.4, 1.57080])
    jet = body.jet(theta, polar)
    radius = intersection_radius(
        theta, polar, redistributed_params(), redistributed_base(), redistributed_coeffs()
    )
    assert PHASE_C1_DELTA == 0.13
    assert abs(redistributed_base()["beta"] - (BASE["beta"] + BETA_DELTA)) < 1e-15
    assert abs(redistributed_coeffs()[1] - (LINEAR_PHASE_B[1] + PHASE_C1_DELTA)) < 1e-15
    assert np.max(np.abs(jet[0] - radius)) < 1e-12
    assert np.max(np.abs(body(theta, polar) - radius)) < 1e-12
    assert np.all(radius > 0.0)


def test_previous_range_bar_is_the_uniform_scale_certificate():
    assert PREVIOUS_POLISHED_RANGE == 0.13261145649197628


def test_cleaner_crease_well_gate_matches_alignclean():
    assert well_at_least_alignclean(0.008219611769351843, 4.108974736916071e-05)
    assert not well_at_least_alignclean(0.00821, 4.108974736916071e-05)
    assert CLEAN_POKE <= 0.007
    assert CLEAN_POKE == 0.0066


def test_cleaner_crease_follows_the_radius_ridge():
    body = crease_underlying_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, count=161
    )
    alignment = crease_alignment(body, samples)
    assert alignment["contact_angle_deg"] < 1.0
    assert abs(samples[0]["poke"]) < 1e-12
    assert abs(samples[-1]["poke"]) < 1e-12
    mid = samples[len(samples) // 2]
    assert abs(mid["poke"] - CLEAN_POKE) < 1e-12
