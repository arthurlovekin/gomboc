import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl


def unit_sphere(theta, phi):
    return np.ones_like(theta, dtype=np.float64)


def test_sphere_mesh_is_closed_and_unit_radius(tmp_path):
    vertices, faces = mesh_radial(unit_sphere, n_polar=8, n_azimuth=16)
    assert vertices.dtype == np.float64
    assert faces.dtype == np.int32
    radii = np.linalg.norm(vertices, axis=1)
    assert np.allclose(radii, 1.0, atol=1e-12)
    assert vertices.shape[0] == 2 + 6 * 16
    assert faces.shape[0] == 2 * 16 * 6
    path = tmp_path / "sphere.stl"
    write_stl(str(path), vertices, faces)
    assert path.exists()
    assert path.stat().st_size > 0
