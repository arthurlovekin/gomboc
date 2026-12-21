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


def _point_segment_distance(p, a, b):
    ab = b - a
    length2 = np.dot(ab, ab)
    if length2 == 0.0:
        return np.linalg.norm(p - a)
    t = min(max(np.dot(p - a, ab) / length2, 0.0), 1.0)
    return np.linalg.norm(p - (a + t * ab))


def _inward_edge_distance(p, a, b, normal):
    edge = b - a
    length = np.linalg.norm(edge)
    if length == 0.0:
        return -np.inf
    return float(np.dot(np.cross(edge, p - a), normal) / length)


def _point_in_triangle(p, a, b, c, tol):
    normal = np.cross(b - a, c - a)
    area2 = np.linalg.norm(normal)
    if area2 < 1e-18:
        return False, False
    n = normal / area2
    on_inward_side = (
        _inward_edge_distance(p, a, b, n) >= 0.0
        and _inward_edge_distance(p, b, c, n) >= 0.0
        and _inward_edge_distance(p, c, a, n) >= 0.0
    )
    dist_to_edge = min(
        _point_segment_distance(p, a, b),
        _point_segment_distance(p, b, c),
        _point_segment_distance(p, c, a),
    )
    inside = on_inward_side or dist_to_edge <= tol
    degenerate = inside and dist_to_edge <= tol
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


def _nnls(A, b):
    """Lawson-Hanson NNLS: minimize ||A x - b|| with x >= 0."""
    A = np.asarray(A, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    _m, n = A.shape
    x = np.zeros(n, dtype=np.float64)
    passive = np.zeros(n, dtype=bool)
    w = A.T @ b
    for _ in range(max(3 * n, 1)):
        if np.all(passive) or np.max(w[~passive]) <= 0.0:
            break
        candidates = np.flatnonzero(~passive)
        passive[candidates[np.argmax(w[candidates])]] = True
        for _inner in range(n + 2):
            idx = np.flatnonzero(passive)
            z = np.zeros(n, dtype=np.float64)
            if idx.size:
                sol, *_ = np.linalg.lstsq(A[:, idx], b, rcond=None)
                z[idx] = sol
            if idx.size and np.all(z[idx] > 0.0):
                x = z
                break
            blocking = idx[z[idx] <= 0.0]
            alpha = 1.0
            for j in blocking:
                denom = x[j] - z[j]
                if denom > 0.0:
                    alpha = min(alpha, float(x[j] / denom))
            x = x + alpha * (z - x)
            zeros = passive & (x <= 0.0)
            x[zeros] = 0.0
            passive[zeros] = False
            if not np.any(passive):
                break
        w = A.T @ (b - A @ x)
    residual = float(np.linalg.norm(A @ x - b))
    return x, residual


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


def _face_edge_map(welded):
    face_edges = [[] for _ in range(welded.faces.shape[0])]
    for ei, (f0, f1) in enumerate(welded.edge_faces):
        if int(f0) >= 0:
            face_edges[int(f0)].append(ei)
        if int(f1) >= 0:
            face_edges[int(f1)].append(ei)
    return face_edges


def _near_group_boundary(proj, welded, members, contact_tol, face_edges=None):
    member_set = set(int(m) for m in members)
    if face_edges is None:
        face_edges = _face_edge_map(welded)
    seen = set()
    for fi in members:
        for ei in face_edges[int(fi)]:
            if ei in seen:
                continue
            seen.add(ei)
            f0, f1 = welded.edge_faces[ei]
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
    face_edges = _face_edge_map(welded)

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
            degenerate = _near_group_boundary(
                proj, welded, members, contact_tol, face_edges
            )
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
        try:
            _lambdas, residual = _nnls(ns.T, d)
        except np.linalg.LinAlgError:
            continue
        if residual <= 10 * contact_tol:
            contacts.append(Contact("vertex", vi, point.copy(), d, True))

    return contacts
