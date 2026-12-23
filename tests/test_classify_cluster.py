from dataclasses import replace

import numpy as np

from bodies.mesh_radial import mesh_radial, write_stl
from eval.classify import _contact_vertices, classify_contacts, com_height
from eval.cluster import cluster_contacts, median_edge_length
from eval.contacts import Contact, find_contacts
from eval.geometry import mass_properties
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh
from tests.helpers import write_cube


def _unit_sphere(theta, phi):
    return np.ones_like(theta, dtype=np.float64)


def _sphere_contacts(tmp_path, n_polar=16, n_azimuth=32):
    vertices, faces = mesh_radial(_unit_sphere, n_polar=n_polar, n_azimuth=n_azimuth)
    path = tmp_path / f"sphere_{n_polar}x{n_azimuth}.stl"
    write_stl(str(path), vertices, faces)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    contacts = find_contacts(welded, com, scaled["contact"])
    types = classify_contacts(contacts, welded, com, scaled["height"])
    radius = 2.0 * median_edge_length(welded)
    return contacts, types, welded, com, scaled, radius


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


def test_sphere_mesh_nearby_mixed_contacts_form_one_cluster(tmp_path):
    contacts, types, welded, com, scaled, radius = _sphere_contacts(tmp_path)
    clusters = cluster_contacts(
        contacts,
        types,
        welded,
        cluster_radius=radius,
        com=com,
        height_tol=scaled["height"],
        contact_tol=scaled["contact"],
    )
    mixed = [cluster for cluster in clusters if cluster["mixed"]]
    assert mixed
    nearby_mixed = False
    for cluster in mixed:
        members = cluster["member_indices"]
        kinds = {contacts[i].kind for i in members}
        if len(kinds) < 2:
            continue
        representative = np.asarray(cluster["representative"], dtype=np.float64)
        if all(
            np.linalg.norm(contacts[i].point - representative) <= radius + 1e-12
            for i in members
        ):
            nearby_mixed = True
            break
    assert nearby_mixed


def test_sphere_mesh_clusters_stay_local(tmp_path):
    contacts, types, welded, com, scaled, radius = _sphere_contacts(tmp_path)
    clusters = cluster_contacts(
        contacts,
        types,
        welded,
        cluster_radius=radius,
        com=com,
        height_tol=scaled["height"],
        contact_tol=scaled["contact"],
    )
    for cluster in clusters:
        members = cluster["member_indices"]
        representative = np.asarray(cluster["representative"], dtype=np.float64)
        for i in members:
            assert np.linalg.norm(contacts[i].point - representative) <= radius + 1e-12
        for a, i in enumerate(members):
            for j in members[a + 1 :]:
                assert np.linalg.norm(contacts[i].point - contacts[j].point) <= 2.0 * radius + 1e-12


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


def _bruteforce_classify(contacts, welded, com, height_tol):
    heights = [com_height(contact, com) for contact in contacts]
    verts = [_contact_vertices(contact, welded) for contact in contacts]
    types = []
    for i, hi in enumerate(heights):
        neighbor_heights = [
            heights[j]
            for j in range(len(contacts))
            if i != j and verts[i] & verts[j]
        ]
        if not neighbor_heights:
            types.append("saddle")
            continue
        lower = all(hi <= nh + height_tol for nh in neighbor_heights)
        higher = all(hi >= nh - height_tol for nh in neighbor_heights)
        if lower and not higher:
            types.append("stable")
        elif higher and not lower:
            types.append("unstable")
        else:
            types.append("saddle")
    return types


def test_sphere_classification_matches_bruteforce_and_is_local(tmp_path):
    import time

    contacts, _types, welded, com, scaled, _radius = _sphere_contacts(
        tmp_path, n_polar=32, n_azimuth=64
    )
    expected = _bruteforce_classify(contacts, welded, com, scaled["height"])
    started = time.perf_counter()
    actual = classify_contacts(contacts, welded, com, scaled["height"])
    elapsed = time.perf_counter() - started
    assert actual == expected
    assert elapsed < 2.0


def test_clustering_does_not_scale_quadratically_when_grid_doubles(tmp_path):
    import time

    times = []
    counts = []
    for n_polar, n_azimuth in ((16, 32), (32, 64)):
        contacts, types, welded, com, scaled, radius = _sphere_contacts(
            tmp_path, n_polar=n_polar, n_azimuth=n_azimuth
        )
        started = time.perf_counter()
        clusters = cluster_contacts(
            contacts,
            types,
            welded,
            cluster_radius=radius,
            com=com,
            height_tol=scaled["height"],
            contact_tol=scaled["contact"],
        )
        times.append(time.perf_counter() - started)
        counts.append(len(clusters))
        assert clusters
    ratio = times[1] / max(times[0], 1e-6)
    assert ratio < 8.0, f"clustering grew by {ratio:.2f}x when the grid doubled"
    assert counts[1] >= counts[0]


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
