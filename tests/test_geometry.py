from pathlib import Path

import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl
from eval.geometry import face_normals, is_convex, is_watertight_manifold, mass_properties
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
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


def _brute_force_convex(welded, contact_tol):
    normals = face_normals(welded)
    vertices = welded.vertices
    for i, face in enumerate(welded.faces):
        origin = vertices[face[0]]
        signed = (vertices - origin) @ normals[i]
        if np.any(signed > contact_tol):
            return False
    return True


def _weld_stl(path, weld_tol=None):
    triangles = load_triangles(str(path))
    if weld_tol is None:
        prelim = scaled_tolerances(triangles.reshape(-1, 3))
        weld_tol = prelim["weld"]
        welded = weld_mesh(triangles, weld_tol)
        return welded, scaled_tolerances(welded.vertices)["contact"]
    return weld_mesh(triangles, weld_tol), 1e-8


def test_convexity_matches_all_vertex_half_space_rule(tmp_path):
    cube = write_cube(tmp_path / "cube.stl")
    welded, contact_tol = _weld_stl(cube, weld_tol=1e-9)
    assert is_convex(welded, contact_tol) is True
    assert is_convex(welded, contact_tol) == _brute_force_convex(welded, contact_tol)

    dented = welded.vertices.copy()
    dented[0] *= 0.2
    dented_faces = welded.faces
    dented_mesh = weld_mesh(dented[dented_faces], 1e-9)
    dented_tol = scaled_tolerances(dented_mesh.vertices)["contact"]
    assert _brute_force_convex(dented_mesh, dented_tol) is False
    assert is_convex(dented_mesh, dented_tol) is False

    root = Path(__file__).resolve().parents[1]
    for rel in (
        "eval/stl/gomboc_binary.stl",
        "eval/stl/gomboc_binary_hull.stl",
        "eval/stl/Star.stl",
        "eval/stl/right_triangular_pyramid.stl",
    ):
        mesh, tol = _weld_stl(root / rel)
        assert is_convex(mesh, tol) == _brute_force_convex(mesh, tol)


def _unit_sphere(theta, phi):
    return np.ones_like(theta, dtype=np.float64)


def _median_seconds(fn, repeats=7):
    import time

    fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return float(np.median(samples))


def test_convexity_does_not_scale_quadratically_when_grid_doubles(tmp_path):
    times = []
    for n_polar, n_azimuth in ((32, 64), (64, 128)):
        vertices, faces = mesh_radial(_unit_sphere, n_polar=n_polar, n_azimuth=n_azimuth)
        path = tmp_path / f"sphere_{n_polar}x{n_azimuth}.stl"
        write_stl(str(path), vertices, faces)
        triangles = load_triangles(str(path))
        prelim = scaled_tolerances(triangles.reshape(-1, 3))
        welded = weld_mesh(triangles, prelim["weld"])
        contact_tol = scaled_tolerances(welded.vertices)["contact"]
        assert is_convex(welded, contact_tol)
        times.append(_median_seconds(lambda w=welded, tol=contact_tol: is_convex(w, tol)))
    ratio = times[1] / max(times[0], 1e-6)
    assert ratio < 8.0, f"convexity grew by {ratio:.2f}x when the grid doubled"


def test_shifted_cube_com_and_volume_float64():
    shift = np.array([0.1, 0.2, 0.3], dtype=np.float64)
    triangles = cube_triangles(scale=1.0) + shift
    volume, com = mass_properties(triangles)
    assert abs(volume - 8.0) < 1e-12
    assert np.linalg.norm(com - shift) < 1e-12
    assert com.dtype == np.float64
