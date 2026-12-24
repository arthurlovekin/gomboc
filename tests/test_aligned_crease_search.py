import numpy as np

from analytic.aligned_crease_search import aligned_crease_curve, crease_alignment, track_radius_ridge
from analytic.split_helix_search import INTERSECTION, intersection_body
from analytic.unstable_edge_search import crease_curve


def test_aligned_crease_follows_the_radius_ridge():
    body = intersection_body()
    samples = aligned_crease_curve(body, 0.12, 0.04, fade=True, count=21)
    alignment = crease_alignment(body, samples)
    assert alignment["contact_angle_deg"] < 2.0
    assert abs(alignment["start_theta_offset_deg"]) < 0.5
    assert abs(alignment["end_theta_offset_deg"]) < 0.5
    assert abs(samples[0]["poke"]) < 1e-12
    assert abs(samples[-1]["poke"]) < 1e-12
    mid = samples[len(samples) // 2]
    assert mid["poke"] > 0.03
    ridge_theta = track_radius_ridge(body, mid["polar"], INTERSECTION["theta_u"])
    assert abs(((mid["theta"] - ridge_theta + np.pi) % (2.0 * np.pi)) - np.pi) < 1e-3


def test_sharp_aligned_crease_stays_off_the_surface_at_the_ends():
    body = intersection_body()
    samples = aligned_crease_curve(body, 0.08, 0.075, fade=False, count=21, end_weight=0.35)
    assert samples[0]["poke"] > 0.02
    assert samples[-1]["poke"] > 0.02
    assert samples[len(samples) // 2]["poke"] > samples[0]["poke"]
    alignment = crease_alignment(body, samples)
    assert alignment["contact_angle_deg"] < 2.0


def test_slope_1_15_crease_is_not_aligned_with_the_radius_ridge():
    body = intersection_body()
    samples = crease_curve(body, 1.15, 0.10, 0.04, fade=False, count=21)
    alignment = crease_alignment(body, samples)
    assert alignment["contact_angle_deg"] > 20.0
