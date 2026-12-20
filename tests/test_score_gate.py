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
