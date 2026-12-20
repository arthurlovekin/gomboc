import numpy as np
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import write_cube


def test_cube_welds_to_8_vertices_12_faces_18_edges(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    welded = weld_mesh(triangles, weld_tol=1e-9)
    assert welded.vertices.shape == (8, 3)
    assert welded.faces.shape == (12, 3)
    assert welded.edges.shape == (18, 2)
    assert welded.edge_faces.shape == (18, 2)
    assert all(len(adj) >= 3 for adj in welded.vertex_faces)
