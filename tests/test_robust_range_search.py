import numpy as np

from analytic.robust_range_search import (
    CURRENT_BEST,
    _name_corrected,
    area_weighted_radius_moments,
    corrected_linear_search_body,
    current_best_body,
    harmonic_frontier_trials,
    measure_robustness,
    mixed_r4_linear_phase_body,
    passes_robustness,
    robustness_gates_from_best,
)
from analytic.mass import converged_mass_properties
from analytic.search import LINEAR_PHASE_B


def test_correction_power_two_point_five_jet_matches_radius():
    body = corrected_linear_search_body(0.059565, 0.00522, LINEAR_PHASE_B, 2.5)
    theta = np.array([0.4, 1.7, 3.2])
    polar = np.array([0.8, 1.9, 2.4])
    jet = body.jet(theta, polar)
    assert np.max(np.abs(jet[0] - body(theta, polar))) < 1e-12
    assert np.all(body(theta, polar) > 0.0)


def test_p4_and_third_harmonic_jet_matches_radius():
    body = corrected_linear_search_body(
        0.055,
        0.004,
        LINEAR_PHASE_B,
        2.5,
        delta3=0.0004,
        third_power=3.0,
        p4=-0.001,
    )
    theta = np.array([0.3, 2.2])
    polar = np.array([1.1, 1.8])
    jet = body.jet(theta, polar)
    assert np.max(np.abs(jet[0] - body(theta, polar))) < 1e-12


def test_mixed_r4_linear_phase_jet_matches_radius():
    body = mixed_r4_linear_phase_body(0.054, 0.020, p4=0.0)
    theta = np.array([0.5, 1.4])
    polar = np.array([0.9, 2.0])
    jet = body.jet(theta, polar)
    assert np.max(np.abs(jet[0] - body(theta, polar))) < 1e-12


def test_current_best_sets_the_robustness_gate():
    body = current_best_body()
    mass = converged_mass_properties(body)
    measurement = measure_robustness(body, mass["com"])
    gates = robustness_gates_from_best(measurement)
    assert measurement["counts"]["stable"] == 1
    assert measurement["counts"]["unstable"] == 1
    assert abs(gates["stable_hessian"] - 0.00245531) < 5e-7
    assert abs(gates["unstable_hessian"] - 0.00274085) < 5e-7
    assert gates["stable_height_change"] > 1.2e-5
    assert gates["unstable_height_change"] > 1.3e-5
    assert passes_robustness(measurement, gates)
    moments = area_weighted_radius_moments(body, mass["com"])
    assert moments["variance"] > 0.0
    assert CURRENT_BEST["beta"] == 0.0540


def test_third_harmonic_name_keeps_power_and_amplitude():
    name = _name_corrected(
        {
            "beta": 0.068150,
            "delta": 0.01118,
            "correction_power": 3.9,
            "delta3": 0.00172,
            "third_power": 5.0,
            "p4": -0.00790,
        }
    )
    assert name == "corrected_linear_b0.068150_d0.01118_p3.9_d3p0.00172_tp5_p4m0.0079"
    trials = harmonic_frontier_trials()
    assert any(
        row["beta"] == 0.06815
        and row["delta"] == 0.01118
        and row["delta3"] == 0.00172
        and row["p4"] == -0.00790
        and row["correction_power"] == 3.9
        and row["third_power"] == 5.0
        for row in trials
    )
