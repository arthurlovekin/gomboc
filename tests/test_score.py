import numpy as np
from tests.score_fixtures import octahedron, passing_report


def test_fixture_octahedron_is_float64_and_report_has_resolution():
    vertices, faces = octahedron()
    assert vertices.dtype == np.float64
    assert faces.dtype == np.int32
    report = passing_report(vertices, faces)
    assert report["passed"] is True
    assert report["resolution"]["stable"] is True
    assert len(report["clustered_equilibria"]) == 2
    assert report["volume"] > 0.0
    assert np.allclose(report["com"], 0.0, atol=1e-12)
