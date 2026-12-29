import numpy as np

from eval.mesh_io import load_triangles
from eval.topology import orient_mesh, weld_mesh
from tests.helpers import write_cube


def test_cube_welds_to_8_vertices_12_faces_18_edges(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    welded = weld_mesh(load_triangles(str(path)), weld_tol=1e-9)
    assert welded.vertices.shape == (8, 3)
    assert welded.faces.shape == (12, 3)
    assert welded.edges.shape == (18, 2)


def test_orient_repairs_flipped_faces(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    triangles = load_triangles(str(path))
    triangles[0] = triangles[0][[0, 2, 1]]
    welded = weld_mesh(triangles, 1e-9)
    oriented = orient_mesh(welded)
    tri = oriented.vertices[oriented.faces]
    signed = np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0
    assert signed > 0.0
