import numpy as np
from eval.score import body_size_from_volume, convexity_violation
from tests.score_fixtures import dented_mesh, mesh_volume_com, octahedron


def test_octahedron_convexity_violation_is_zero():
    vertices, faces = octahedron(stretch_x=1.2)
    volume, com = mesh_volume_com(vertices, faces)
    size = body_size_from_volume(volume)
    violation = convexity_violation(vertices, faces, com, size, contact_tol=1e-8)
    assert violation == 0.0


def test_dented_mesh_has_positive_convexity_violation():
    vertices, faces = dented_mesh()
    volume, com = mesh_volume_com(vertices, faces)
    size = body_size_from_volume(volume)
    violation = convexity_violation(vertices, faces, com, size, contact_tol=1e-8)
    assert violation > 0.0


from eval.score import hard_fail_reasons
from tests.score_fixtures import failing_report, passing_report


def _violation_for(vertices, faces, report):
    from eval.score import body_size_from_volume, convexity_violation, bounding_box_diagonal
    size = body_size_from_volume(report["volume"])
    tol = report["tolerances"]["contact"]
    return convexity_violation(vertices, faces, report["com"], size, tol)


def test_passing_octahedron_has_no_hard_fail_reasons():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    reasons = hard_fail_reasons(report, vertices, faces, _violation_for(vertices, faces, report))
    assert reasons == []


def test_uncertified_report_hard_fails():
    vertices, faces = octahedron(stretch_x=1.2)
    report = failing_report(vertices, faces)
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "uncertified" in reasons


def test_nonconvex_mesh_hard_fails_without_hull():
    vertices, faces = dented_mesh()
    report = passing_report(vertices, faces, convex=False, passed=False, reasons=["mesh is not convex"])
    violation = _violation_for(vertices, faces, report)
    reasons = hard_fail_reasons(report, vertices, faces, violation)
    assert "non-convex" in reasons
    assert violation > 0.0


def test_saddle_and_failed_checksum_hard_fail():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    report["clustered_equilibria"].append(
        {
            "type": "saddle",
            "mixed": False,
            "representative": vertices[2].tolist(),
            "member_count": 1,
            "height": 0.55,
            "member_indices": [0],
        }
    )
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "saddle" in reasons
    assert "checksum" in reasons


def test_degenerate_contact_on_stable_equilibrium_hard_fails():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    report["raw_contacts"][0]["degenerate"] = True
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "degenerate equilibrium contact" in reasons


def test_unstable_resolution_hard_fails():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    report["resolution"] = {
        "stable": False,
        "history": [
            {"n_polar": 64, "n_azimuth": 128, "S": 1, "U": 1},
            {"n_polar": 128, "n_azimuth": 256, "S": 2, "U": 1},
        ],
    }
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "resolution" in reasons

