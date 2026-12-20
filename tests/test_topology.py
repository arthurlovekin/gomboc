import struct
from pathlib import Path

import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import cube_triangles, write_cube

ROOT = Path(__file__).resolve().parents[1]


def unit_sphere(theta, phi):
    return np.ones_like(theta, dtype=np.float64)


def test_cube_welds_to_8_vertices_12_faces_18_edges(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    welded = weld_mesh(triangles, weld_tol=1e-9)
    assert welded.vertices.shape == (8, 3)
    assert welded.faces.shape == (12, 3)
    assert welded.edges.shape == (18, 2)
    assert welded.edge_faces.shape == (18, 2)
    assert all(len(adj) >= 3 for adj in welded.vertex_faces)


def test_ascii_stl_reload_preserves_unit_sphere_float64(tmp_path):
    vertices, faces = mesh_radial(unit_sphere, n_polar=8, n_azimuth=16)
    path = tmp_path / "sphere.stl"
    write_stl(str(path), vertices, faces)
    triangles = load_triangles(str(path))
    assert triangles.shape == (faces.shape[0], 3, 3)
    assert triangles.dtype == np.float64
    radii = np.linalg.norm(triangles.reshape(-1, 3), axis=1)
    assert np.max(np.abs(radii - 1.0)) <= 1e-12


def test_existing_cube_stl_loads():
    path = ROOT / "eval" / "stl" / "Cube.stl"
    triangles = load_triangles(str(path))
    assert triangles.ndim == 3
    assert triangles.shape[1:] == (3, 3)
    assert triangles.dtype == np.float64
    assert triangles.shape[0] > 0


def test_binary_stl_with_solid_header_loads(tmp_path):
    triangles_in = cube_triangles(scale=1.0).astype(np.float32)
    path = tmp_path / "cube_binary_solid.stl"
    header = b"solid binary cube".ljust(80, b"\0")
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(struct.pack("<I", triangles_in.shape[0]))
        for tri in triangles_in:
            handle.write(np.zeros(3, dtype="<f4").tobytes())
            handle.write(np.asarray(tri, dtype="<f4").tobytes())
            handle.write(struct.pack("<H", 0))
    loaded = load_triangles(str(path))
    assert loaded.shape == (12, 3, 3)
    assert loaded.dtype == np.float64
    assert np.allclose(loaded, triangles_in.astype(np.float64))
