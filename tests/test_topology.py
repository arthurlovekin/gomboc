import struct
from pathlib import Path

import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import cube_triangles, write_cube


def _two_triangle_pair(p, q):
    a = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    return np.array(
        [
            [p, a, b],
            [q, a, b],
        ],
        dtype=np.float64,
    )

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


def test_points_closer_than_weld_tol_weld_to_one_vertex():
    weld_tol = 1e-6
    p = np.array([0.49 * weld_tol, 0.0, 0.0], dtype=np.float64)
    q = p + np.array([0.4 * weld_tol, 0.0, 0.0], dtype=np.float64)
    assert np.linalg.norm(q - p) == 0.4 * weld_tol
    welded = weld_mesh(_two_triangle_pair(p, q), weld_tol)
    assert welded.vertices.dtype == np.float64
    assert welded.vertices.shape == (3, 3)
    expected = 0.5 * (p + q)
    assert np.min(np.linalg.norm(welded.vertices - expected, axis=1)) <= 1e-15


def test_points_farther_than_weld_tol_stay_separate():
    weld_tol = 1e-6
    direction = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    direction /= np.linalg.norm(direction)
    p = np.array([-0.4, -0.4, -0.4], dtype=np.float64) * weld_tol
    q = p + 1.1 * weld_tol * direction
    assert np.isclose(np.linalg.norm(q - p), 1.1 * weld_tol)
    welded = weld_mesh(_two_triangle_pair(p, q), weld_tol)
    assert welded.vertices.dtype == np.float64
    assert welded.vertices.shape == (4, 3)
    assert np.min(np.linalg.norm(welded.vertices - p, axis=1)) <= 1e-15
    assert np.min(np.linalg.norm(welded.vertices - q, axis=1)) <= 1e-15


def test_cube_with_duplicated_face_welds_to_12_unique_faces():
    triangles = cube_triangles(scale=1.0)
    duplicated = np.concatenate([triangles, triangles[:1]], axis=0)
    welded = weld_mesh(duplicated, weld_tol=1e-9)
    assert welded.vertices.shape == (8, 3)
    assert welded.faces.shape == (12, 3)
    assert welded.edges.shape == (18, 2)
