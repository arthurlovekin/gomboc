import numpy as np
from eval.score import mirror_symmetry
from tests.score_fixtures import asymmetric_mesh, mesh_volume_com, octahedron


def test_octahedron_reports_mirror_symmetry():
    vertices, faces = octahedron()
    _volume, com = mesh_volume_com(vertices, faces)
    result = mirror_symmetry(vertices, com)
    assert result["detected"] is True
    assert result["plane_normal"] is not None
    assert result["max_mismatch"] <= 1e-9


def test_asymmetric_mesh_does_not_report_mirror_symmetry():
    vertices, faces = asymmetric_mesh()
    _volume, com = mesh_volume_com(vertices, faces)
    result = mirror_symmetry(vertices, com)
    assert result["detected"] is False
    assert result["plane_normal"] is None
