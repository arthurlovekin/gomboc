from eval.contacts import find_contacts
from eval.geometry import mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import write_cube


def test_cube_has_face_edge_and_vertex_contacts(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    contacts = find_contacts(welded, com, contact_tol=1e-8)
    kinds = {c.kind for c in contacts}
    assert "face" in kinds
    assert sum(c.kind == "face" for c in contacts) == 6
    assert sum(c.kind == "vertex" for c in contacts) == 8
    assert sum(c.kind == "edge" for c in contacts) == 12
