from eval.classify import classify_contacts
from eval.cluster import cluster_contacts
from eval.contacts import find_contacts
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
