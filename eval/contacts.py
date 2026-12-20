from dataclasses import dataclass
import numpy as np
from eval.geometry import face_normals


@dataclass
class Contact:
    kind: str
    index: int
    point: np.ndarray
    normal: np.ndarray
    degenerate: bool
    face_indices: tuple = ()
    vertex_indices: tuple = ()


def _unit(v):
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def _point_in_triangle(p, a, b, c, tol):
    v0 = c - a
    v1 = b - a
    v2 = p - a
    dot00 = np.dot(v0, v0)
    dot01 = np.dot(v0, v1)
    dot02 = np.dot(v0, v2)
    dot11 = np.dot(v1, v1)
    dot12 = np.dot(v1, v2)
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-18:
        return False, False
    u = (dot11 * dot02 - dot01 * dot12) / denom
    v = (dot00 * dot12 - dot01 * dot02) / denom
    inside = (u >= -tol) and (v >= -tol) and (u + v <= 1 + tol)
    degenerate = inside and (abs(u) <= tol or abs(v) <= tol or abs(u + v - 1) <= tol)
    return inside, degenerate


def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _union(parent, i, j):
    ri = _find(parent, i)
    rj = _find(parent, j)
    if ri != rj:
        parent[rj] = ri


def _coplanar(n0, n1, p0, p1, tol):
    if np.dot(n0, n1) <= 0.0:
        return False
    if np.linalg.norm(np.cross(n0, n1)) > tol:
        return False
    return abs(np.dot(p1 - p0, n0)) <= tol


def _point_segment_distance(p, a, b):
    ab = b - a
    length2 = np.dot(ab, ab)
    if length2 == 0.0:
        return np.linalg.norm(p - a)
    t = min(max(np.dot(p - a, ab) / length2, 0.0), 1.0)
    return np.linalg.norm(p - (a + t * ab))


def _coplanar_face_groups(welded, normals, contact_tol):
    nfaces = welded.faces.shape[0]
    parent = list(range(nfaces))
    verts = welded.vertices
    for f0, f1 in welded.edge_faces:
        if f0 < 0 or f1 < 0:
            continue
        p0 = verts[welded.faces[f0][0]]
        p1 = verts[welded.faces[f1][0]]
        if _coplanar(normals[f0], normals[f1], p0, p1, contact_tol):
            _union(parent, int(f0), int(f1))
    groups = {}
    for i in range(nfaces):
        groups.setdefault(_find(parent, i), []).append(i)
    return groups


def _near_group_boundary(proj, welded, members, contact_tol):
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


def find_contacts(welded, com, contact_tol: float):
    normals = face_normals(welded)
    verts = welded.vertices
    contacts = []

    for members in _coplanar_face_groups(welded, normals, contact_tol).values():
        i = min(members)
        n = normals[i]
        a = verts[welded.faces[i][0]]
        signed = np.dot(com - a, n)
        if signed > contact_tol:
            continue
        proj = com - signed * n
        inside = False
        triangle_degenerate = False
        for fi in members:
            fa, fb, fc = verts[welded.faces[fi]]
            hit, degenerate = _point_in_triangle(proj, fa, fb, fc, contact_tol)
            if hit:
                inside = True
                triangle_degenerate = triangle_degenerate or degenerate
        if inside:
            degenerate = _near_group_boundary(proj, welded, members, contact_tol)
            if len(members) == 1:
                degenerate = triangle_degenerate
            face_indices = tuple(sorted(int(fi) for fi in members))
            vertex_indices = tuple(sorted({
                int(v) for fi in face_indices for v in welded.faces[fi]
            }))
            contacts.append(Contact(
                "face", i, proj, n, degenerate, face_indices, vertex_indices
            ))

    for ei, (ia, ib) in enumerate(welded.edges):
        f0, f1 = welded.edge_faces[ei]
        if f0 < 0 or f1 < 0:
            continue
        a = verts[ia]
        b = verts[ib]
        edge = b - a
        length = np.linalg.norm(edge)
        u = edge / length
        t = np.dot(com - a, u)
        if t < -contact_tol or t > length + contact_tol:
            continue
        t_clamped = min(max(t, 0.0), length)
        point = a + t_clamped * u
        n0 = normals[f0]
        n1 = normals[f1]
        if np.linalg.norm(np.cross(n0, n1)) <= contact_tol:
            continue
        n0p = _unit(n0 - np.dot(n0, u) * u)
        n1p = _unit(n1 - np.dot(n1, u) * u)
        direction = point - com
        direction = direction - np.dot(direction, u) * u
        if np.linalg.norm(direction) <= contact_tol:
            continue
        d = _unit(direction)
        # d must lie in the cone of the two outward perpendicular normals
        cross01 = np.dot(np.cross(n0p, n1p), u)
        if cross01 < 0:
            n0p, n1p = n1p, n0p
        in_wedge = np.dot(np.cross(n0p, d), u) >= -contact_tol and np.dot(np.cross(d, n1p), u) >= -contact_tol
        if in_wedge:
            degenerate = t <= contact_tol or t >= length - contact_tol
            contacts.append(Contact("edge", ei, point, d, degenerate))

    for vi, incident in enumerate(welded.vertex_faces):
        if not incident:
            continue
        point = verts[vi]
        direction = point - com
        if np.linalg.norm(direction) <= contact_tol:
            continue
        d = _unit(direction)
        ns = np.stack([normals[fi] for fi in incident], axis=0)
        gram = ns @ ns.T
        rhs = ns @ d
        try:
            lambdas = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        residual = np.linalg.norm(ns.T @ lambdas - d)
        if residual <= 10 * contact_tol and np.all(lambdas >= -contact_tol):
            contacts.append(Contact("vertex", vi, point.copy(), d, False))

    return contacts
