from collections import Counter

import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl
from bodies.varkonyi_domokos import radius
from eval.geometry import is_convex, is_watertight_manifold
from eval.topology import weld_mesh


def unit_sphere(theta, phi):
    return np.ones_like(theta, dtype=np.float64)


def _undirected_edge_counts(faces):
    counts = Counter()
    for face in faces:
        i0, i1, i2 = (int(face[0]), int(face[1]), int(face[2]))
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            counts[tuple(sorted((a, b)))] += 1
    return counts


def _load_ascii_stl_triangles(path):
    corners = []
    with open(path, encoding="ascii") as handle:
        for line in handle:
            parts = line.split()
            if parts and parts[0] == "vertex":
                corners.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return np.asarray(corners, dtype=np.float64).reshape(-1, 3, 3)


def _weld_triangles(triangles, decimals=12):
    corners = np.round(triangles.reshape(-1, 3), decimals=decimals)
    unique, inverse = np.unique(corners, axis=0, return_inverse=True)
    faces = inverse.reshape(-1, 3).astype(np.int32)
    return unique.astype(np.float64), faces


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

    south = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    north = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    assert np.count_nonzero(np.linalg.norm(vertices - south, axis=1) < 1e-12) == 1
    assert np.count_nonzero(np.linalg.norm(vertices - north, axis=1) < 1e-12) == 1

    edge_counts = _undirected_edge_counts(faces)
    assert edge_counts
    assert all(count == 2 for count in edge_counts.values())

    triangles = _load_ascii_stl_triangles(path)
    welded_vertices, welded_faces = _weld_triangles(triangles)
    assert welded_vertices.shape[0] == vertices.shape[0]
    assert welded_faces.shape[0] == faces.shape[0]
    reloaded_radii = np.linalg.norm(welded_vertices, axis=1)
    assert np.allclose(reloaded_radii, 1.0, atol=1e-12)


def test_varkonyi_domokos_mesh_is_watertight_and_convex():
    def radius_fn(theta, phi):
        return radius(theta, phi, c=0.275, d=5e-5)

    vertices, faces = mesh_radial(radius_fn, n_polar=16, n_azimuth=32)
    assert vertices.dtype == np.float64
    assert faces.dtype == np.int32
    welded = weld_mesh(vertices[faces], 1e-9 * 4.0)
    assert is_watertight_manifold(welded)
    assert is_convex(welded, 1e-8 * 4.0)
