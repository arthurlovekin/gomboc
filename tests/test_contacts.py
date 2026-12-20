import numpy as np

from eval.contacts import find_contacts
from eval.geometry import mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import write_cube


def _cube_contacts(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    contacts = find_contacts(welded, com, contact_tol=1e-8)
    return welded, contacts


def _supporting_face_vertices(contact, welded):
    """Vertices of the supporting polygon for a face contact.

    Prefer `vertex_indices` when present. Otherwise collect vertices from every
    triangle listed in `face_indices`.
    """
    vertex_indices = getattr(contact, "vertex_indices", None)
    if vertex_indices:
        return {int(i) for i in vertex_indices}
    face_indices = getattr(contact, "face_indices", None)
    if not face_indices:
        raise AssertionError(
            "face contact must expose the supporting polygon via "
            "vertex_indices or face_indices"
        )
    verts = set()
    for fi in face_indices:
        verts.update(int(v) for v in welded.faces[int(fi)])
    return verts


def test_cube_has_face_edge_and_vertex_contacts(tmp_path):
    _welded, contacts = _cube_contacts(tmp_path)
    kinds = {c.kind for c in contacts}
    assert "face" in kinds
    assert sum(c.kind == "face" for c in contacts) == 6
    assert sum(c.kind == "vertex" for c in contacts) == 8
    assert sum(c.kind == "edge" for c in contacts) == 12
    for contact in contacts:
        assert contact.kind in {"face", "edge", "vertex"}
        assert isinstance(contact.index, (int, np.integer))
        assert contact.point.shape == (3,)
        assert contact.normal.shape == (3,)
        assert isinstance(contact.degenerate, (bool, np.bool_))


def test_cube_face_contacts_expose_four_square_vertices(tmp_path):
    welded, contacts = _cube_contacts(tmp_path)
    face_contacts = [c for c in contacts if c.kind == "face"]
    assert len(face_contacts) == 6
    seen = []
    for contact in face_contacts:
        verts = _supporting_face_vertices(contact, welded)
        assert len(verts) == 4
        coords = welded.vertices[sorted(verts)]
        heights = coords @ contact.normal
        assert np.allclose(heights, heights[0], atol=1e-8)
        seen.append(frozenset(verts))
    assert len(set(seen)) == 6
