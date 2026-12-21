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


from pathlib import Path
from eval.score import score_body
from tests.score_fixtures import octahedron, passing_report


def test_score_body_returns_required_keys():
    vertices, faces = octahedron(stretch_x=1.25)
    result = score_body(passing_report(vertices, faces), vertices, faces)
    required = {
        "certified",
        "hard_fail",
        "reasons",
        "range",
        "variance",
        "min_radius",
        "max_radius",
        "body_size",
        "height_gap",
        "solved",
        "convexity_violation",
        "equilibrium_error",
        "resolution_error",
        "mirror_symmetry",
        "rank_key",
        "S",
        "U",
        "n_saddle",
        "checksum",
    }
    assert required <= set(result)
    assert result["certified"] is True
    assert result["hard_fail"] is False
    assert result["rank_key"][0] == 1


def test_score_source_does_not_import_live_validator_or_checker():
    source = Path("eval/score.py").read_text(encoding="utf-8")
    assert "eval.validator" not in source
    assert "validate_stl" not in source
    assert "gomboc_checker" not in source
    checker = Path("eval/gomboc_checker.py").read_text(encoding="utf-8")
    assert "def check_face_supports_com" in checker


def test_range_floor_is_inclusive():
    vertices, faces = octahedron(stretch_x=1.0 / 0.9)
    result = score_body(passing_report(vertices, faces), vertices, faces)
    assert abs(result["range"] - 0.10) < 1e-12
    assert result["solved"] is True


