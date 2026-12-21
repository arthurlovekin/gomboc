import numpy as np

from eval.contacts import _point_in_triangle, _point_segment_distance, find_contacts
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


def _barycentric_ab(p, a, b, c):
    """Barycentric weight of vertex C, equal to the AB-edge coordinate."""
    v0 = c - a
    v1 = b - a
    v2 = p - a
    dot00 = np.dot(v0, v0)
    dot01 = np.dot(v0, v1)
    dot02 = np.dot(v0, v2)
    dot11 = np.dot(v1, v1)
    dot12 = np.dot(v1, v2)
    denom = dot00 * dot11 - dot01 * dot01
    u = (dot11 * dot02 - dot01 * dot12) / denom
    return u


def test_point_in_triangle_uses_length_tolerance_near_edge():
    # Altitude 0.2 is large versus contact_tol and small versus 1, so a
    # Euclidean offset of half contact_tol is still inside the triangle while
    # the matching barycentric coordinate exceeds contact_tol.
    a = np.array([0.0, 0.0, 0.0])
    b = np.array([0.2, 0.0, 0.0])
    c = np.array([0.0, 0.2, 0.0])
    contact_tol = 1e-8
    edge_distance = 0.5 * contact_tol
    p = np.array([0.05, edge_distance, 0.0])
    barycentric = _barycentric_ab(p, a, b, c)
    assert edge_distance <= contact_tol
    assert barycentric > contact_tol
    inside, degenerate = _point_in_triangle(p, a, b, c, contact_tol)
    assert inside
    assert degenerate


def test_cube_vertex_contacts_are_degenerate(tmp_path):
    _welded, contacts = _cube_contacts(tmp_path)
    vertex_contacts = [c for c in contacts if c.kind == "vertex"]
    assert len(vertex_contacts) == 8
    assert all(c.degenerate for c in vertex_contacts)


def _brute_force_near_group_boundary(proj, welded, members, contact_tol):
    member_set = set(members)
    for ei, (f0, f1) in enumerate(welded.edge_faces):
        in0 = int(f0) in member_set
        in1 = int(f1) in member_set
        if in0 == in1:
            continue
        ia, ib = welded.edges[ei]
        dist = _point_segment_distance(proj, welded.vertices[ia], welded.vertices[ib])
        if dist <= contact_tol:
            return True
    return False


def test_face_contact_boundary_flags_match_full_edge_scan(tmp_path):
    from bodies.mesh_radial import mesh_radial, write_stl
    from eval.contacts import _coplanar_face_groups, _near_group_boundary
    from eval.geometry import face_normals
    from eval.tolerances import scaled_tolerances

    def unit_sphere(theta, phi):
        return np.ones_like(theta, dtype=np.float64)

    vertices, faces = mesh_radial(unit_sphere, n_polar=16, n_azimuth=32)
    path = tmp_path / "sphere.stl"
    write_stl(str(path), vertices, faces)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    contact_tol = scaled_tolerances(welded.vertices)["contact"]
    normals = face_normals(welded)
    contacts = find_contacts(welded, com, contact_tol)
    face_contacts = [c for c in contacts if c.kind == "face"]
    assert face_contacts
    groups = {
        tuple(sorted(int(fi) for fi in members)): members
        for members in _coplanar_face_groups(welded, normals, contact_tol).values()
    }
    for contact in face_contacts:
        members = groups[contact.face_indices]
        expected = _brute_force_near_group_boundary(
            contact.point, welded, members, contact_tol
        )
        actual = _near_group_boundary(contact.point, welded, members, contact_tol)
        assert actual == expected
        if len(members) > 1:
            assert bool(contact.degenerate) == expected


def test_contact_finding_does_not_scale_quadratically_when_grid_doubles(tmp_path):
    import time
    from bodies.mesh_radial import mesh_radial, write_stl
    from eval.tolerances import scaled_tolerances

    def unit_sphere(theta, phi):
        return np.ones_like(theta, dtype=np.float64)

    times = []
    for n_polar, n_azimuth in ((16, 32), (32, 64)):
        vertices, faces = mesh_radial(unit_sphere, n_polar=n_polar, n_azimuth=n_azimuth)
        path = tmp_path / f"sphere_{n_polar}x{n_azimuth}.stl"
        write_stl(str(path), vertices, faces)
        triangles = load_triangles(str(path))
        _volume, com = mass_properties(triangles)
        prelim = scaled_tolerances(triangles.reshape(-1, 3))
        welded = weld_mesh(triangles, prelim["weld"])
        contact_tol = scaled_tolerances(welded.vertices)["contact"]
        started = time.perf_counter()
        contacts = find_contacts(welded, com, contact_tol)
        times.append(time.perf_counter() - started)
        assert contacts
    ratio = times[1] / max(times[0], 1e-6)
    assert ratio < 8.0, f"contact finding grew by {ratio:.2f}x when the grid doubled"


def test_cube_keeps_six_twelve_eight_and_all_vertices(tmp_path):
    welded, contacts = _cube_contacts(tmp_path)
    assert sum(c.kind == "face" for c in contacts) == 6
    assert sum(c.kind == "edge" for c in contacts) == 12
    assert sum(c.kind == "vertex" for c in contacts) == 8
    vertex_indices = {int(c.index) for c in contacts if c.kind == "vertex"}
    assert vertex_indices == set(range(welded.vertices.shape[0]))
    assert welded.vertices.shape[0] == 8
