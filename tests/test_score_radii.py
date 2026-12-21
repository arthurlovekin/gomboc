import numpy as np
from eval.score import radius_statistics
from tests.score_fixtures import mesh_volume_com, octahedron


def test_regular_octahedron_has_zero_range_and_variance():
    vertices, faces = octahedron()
    _volume, com = mesh_volume_com(vertices, faces)
    stats = radius_statistics(vertices, faces, com)
    assert stats["min_radius"] == stats["max_radius"]
    assert abs(stats["range"]) < 1e-15
    assert abs(stats["variance"]) < 1e-15


def test_stretched_octahedron_range_matches_vertex_extrema():
    vertices, faces = octahedron(stretch_x=1.25)
    _volume, com = mesh_volume_com(vertices, faces)
    stats = radius_statistics(vertices, faces, com)
    assert abs(stats["min_radius"] - 1.0) < 1e-12
    assert abs(stats["max_radius"] - 1.25) < 1e-12
    assert abs(stats["range"] - (0.25 / 1.25)) < 1e-12
    assert stats["variance"] > 0.0


def test_radii_use_com_not_origin():
    vertices, faces = octahedron(stretch_x=1.25)
    shifted = vertices + np.array([3.0, -2.0, 1.5], dtype=np.float64)
    _volume, com = mesh_volume_com(shifted, faces)
    stats = radius_statistics(shifted, faces, com)
    origin_radii = np.linalg.norm(shifted, axis=1)
    assert abs(stats["max_radius"] - 1.25) < 1e-12
    assert float(origin_radii.max()) > 2.0


def test_uniform_scale_preserves_range_and_normalized_variance():
    vertices, faces = octahedron(stretch_x=1.25)
    _volume, com = mesh_volume_com(vertices, faces)
    base = radius_statistics(vertices, faces, com)
    scaled = vertices * 4.0
    _volume2, com2 = mesh_volume_com(scaled, faces)
    scaled_stats = radius_statistics(scaled, faces, com2)
    assert abs(base["range"] - scaled_stats["range"]) < 1e-12
    assert abs(base["variance"] - scaled_stats["variance"]) < 1e-12


def test_area_weights_match_face_areas_and_normalized_variance():
    vertices, faces = octahedron(stretch_x=1.25)
    _volume, com = mesh_volume_com(vertices, faces)
    base = radius_statistics(vertices, faces, com)
    stats = radius_statistics(vertices, faces, com)
    assert abs(float(stats["weights"].sum()) - float(base["weights"].sum())) < 1e-12
    areas = 0.5 * np.linalg.norm(
        np.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]],
        ),
        axis=1,
    )
    assert abs(float(stats["weights"].sum()) - float(areas.sum())) < 1e-12
    rho = np.linalg.norm(vertices - com, axis=1)
    weights = stats["weights"]
    mean = float(np.sum(weights * rho) / np.sum(weights))
    raw_var = float(np.sum(weights * (rho - mean) ** 2) / np.sum(weights))
    expected = raw_var / (float(rho.max()) ** 2)
    assert abs(stats["variance"] - expected) < 1e-12
