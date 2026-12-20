from dataclasses import replace

import numpy as np

from bodies.mesh_radial import write_stl
from eval.classify import classify_contacts
from eval.cluster import cluster_contacts, median_edge_length
from eval.contacts import Contact, find_contacts
from eval.geometry import mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import write_cube


def test_cube_faces_stable_vertices_unstable(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    contacts = find_contacts(welded, com, 1e-8)
    types = classify_contacts(contacts, welded, com, height_tol=1e-10)
    face_types = [t for c, t in zip(contacts, types) if c.kind == "face"]
    vertex_types = [t for c, t in zip(contacts, types) if c.kind == "vertex"]
    edge_types = [t for c, t in zip(contacts, types) if c.kind == "edge"]
    assert face_types == ["stable"] * 6
    assert vertex_types == ["unstable"] * 8
    assert edge_types == ["saddle"] * 12
    clusters = cluster_contacts(contacts, types, welded, cluster_radius=0.1, com=com, height_tol=1e-10)
    assert sum(c["type"] == "stable" for c in clusters) == 6
    assert sum(c["type"] == "unstable" for c in clusters) == 8


def test_cube_default_radius_keeps_distinct_face_edge_vertex_equilibria(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    contacts = find_contacts(welded, com, 1e-8)
    types = classify_contacts(contacts, welded, com, height_tol=1e-10)
    radius = 2.0 * median_edge_length(welded)
    clusters = cluster_contacts(
        contacts,
        types,
        welded,
        cluster_radius=radius,
        com=com,
        height_tol=1e-10,
        contact_tol=1e-8,
    )
    assert len(clusters) > 2
    assert sum(c["type"] == "stable" for c in clusters) == 6
    assert sum(c["type"] == "unstable" for c in clusters) == 8
    assert sum(c["type"] == "saddle" for c in clusters) == 12
    assert all(c["member_count"] == 1 for c in clusters)


def test_nearby_same_equilibrium_contacts_may_form_mixed_cluster(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    normal = np.array([0.0, 0.0, 1.0])
    contacts = [
        Contact("face", 0, np.array([0.0, 0.0, 1.0]), normal, False, (0,), (4, 5, 6, 7)),
        Contact("edge", 0, np.array([0.05, 0.0, 1.0]), normal, False),
        Contact("vertex", 6, np.array([0.02, 0.02, 1.0]), normal, True),
    ]
    types = ["stable", "stable", "stable"]
    clusters = cluster_contacts(
        contacts,
        types,
        welded,
        cluster_radius=0.2,
        com=com,
        height_tol=1e-10,
        contact_tol=1e-8,
    )
    assert len(clusters) == 1
    assert clusters[0]["mixed"] is True
    assert clusters[0]["member_count"] == 3


def _write_hexagonal_prism(path, radius=1.0, height=1.0):
    """Watertight hexagonal prism with triangulated hex caps and rectangular sides."""
    n = 6
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    ring = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
    half = 0.5 * float(height)
    bottom = np.column_stack([ring, np.full(n, -half)])
    top = np.column_stack([ring, np.full(n, half)])
    vertices = np.vstack([bottom, top]).astype(np.float64)
    faces = []
    for i in range(1, n - 1):
        faces.append([0, i + 1, i])
        faces.append([n, n + i, n + i + 1])
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j])
        faces.append([i, n + j, n + i])
    write_stl(str(path), vertices, np.asarray(faces, dtype=np.int32))
    return path


def _hex_prism_contacts(tmp_path):
    path = _write_hexagonal_prism(tmp_path / "hex_prism.stl", radius=1.0, height=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    contacts = find_contacts(welded, com, 1e-8)
    return welded, com, contacts


def _hex_and_side_types(contacts, types):
    hex_types = []
    side_types = []
    for contact, kind in zip(contacts, types):
        if contact.kind != "face":
            continue
        if abs(float(contact.normal[2])) > 0.9:
            hex_types.append(kind)
        else:
            side_types.append(kind)
    return hex_types, side_types


def test_hexagonal_prism_side_faces_are_saddle_when_neighbors_use_full_polygon(tmp_path):
    welded, com, contacts = _hex_prism_contacts(tmp_path)
    types = classify_contacts(contacts, welded, com, height_tol=1e-10)
    hex_types, side_types = _hex_and_side_types(contacts, types)
    assert hex_types == ["stable"] * 2
    assert side_types == ["saddle"] * 6

    # Classification must still see the full polygon through vertex_indices.
    without_face_indices = [
        replace(contact, face_indices=()) if contact.kind == "face" else contact
        for contact in contacts
    ]
    types_from_vertices = classify_contacts(
        without_face_indices, welded, com, height_tol=1e-10
    )
    hex_from_vertices, sides_from_vertices = _hex_and_side_types(
        without_face_indices, types_from_vertices
    )
    assert hex_from_vertices == ["stable"] * 2
    assert sides_from_vertices == ["saddle"] * 6


def test_hexagonal_prism_recovers_polygon_vertices_from_face_indices(tmp_path):
    welded, com, contacts = _hex_prism_contacts(tmp_path)
    without_vertex_indices = [
        replace(contact, vertex_indices=()) if contact.kind == "face" else contact
        for contact in contacts
    ]
    types = classify_contacts(without_vertex_indices, welded, com, height_tol=1e-10)
    hex_types, side_types = _hex_and_side_types(without_vertex_indices, types)
    assert hex_types == ["stable"] * 2
    assert side_types == ["saddle"] * 6
