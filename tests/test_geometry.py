import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl
from eval.geometry import face_normals, is_convex, is_watertight_manifold, mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import cube_triangles, write_cube


def test_cube_mass_convex_watertight(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    volume, com = mass_properties(triangles)
    assert abs(volume - 8.0) < 1e-6
    assert np.allclose(com, 0.0, atol=1e-6)
    welded = weld_mesh(triangles, 1e-9)
    assert is_watertight_manifold(welded)
    assert is_convex(welded, contact_tol=1e-8)
    normals = face_normals(welded)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)


def test_open_mesh_is_not_watertight():
    triangles = cube_triangles()[:-1]
    welded = weld_mesh(triangles, 1e-9)
    assert not is_watertight_manifold(welded)
