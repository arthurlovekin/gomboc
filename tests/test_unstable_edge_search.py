import numpy as np

from analytic.split_helix_search import intersection_body
from analytic.unstable_edge_search import crease_curve, fade_weight, ridge_frame


def test_fade_weight_vanishes_at_the_ends():
    assert fade_weight(0.0, 0.3, True, 2.0) == 1.0
    assert fade_weight(0.3, 0.3, True, 2.0) == 0.0
    assert fade_weight(0.3, 0.3, False, 2.0) == 1.0
    assert 0.0 < fade_weight(0.15, 0.3, True, 2.0) < 1.0


def test_crease_samples_leave_the_surface_only_inside_the_span():
    body = intersection_body()
    samples = crease_curve(body, 1.15, 0.2, 0.04, fade=True, count=11)
    assert abs(samples[0]["poke"]) < 1e-12
    assert abs(samples[-1]["poke"]) < 1e-12
    assert samples[5]["poke"] > 0.03
    frame = ridge_frame(body, samples[5]["polar"], 1.15)
    offset = samples[5]["point"] - frame["point"]
    assert float(np.dot(offset, frame["normal"])) > 0.0
