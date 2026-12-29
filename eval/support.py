"""Support equilibria of a convex welded polyhedron.

A face, edge, or vertex is an equilibrium when the plane through the contact,
perpendicular to the center-of-mass direction, supports the body. Reported
points must lie on the mesh; a claim whose point is off the surface fails.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from eval.geometry import face_normals


@dataclass
class SupportEquilibrium:
    kind: str
    feature: str
    index: int
    point: np.ndarray
    merged_face_ids: tuple[int, ...] = ()


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        return v
    return v / n


def point_segment_distance(p, a, b) -> float:
    ab = b - a
    length2 = float(np.dot(ab, ab))
    if length2 == 0.0:
        return float(np.linalg.norm(p - a))
    t = min(max(float(np.dot(p - a, ab) / length2), 0.0), 1.0)
    return float(np.linalg.norm(p - (a + t * ab)))


def _inward_edge_distance(p, a, b, normal) -> float:
    edge = b - a
    length = float(np.linalg.norm(edge))
    if length == 0.0:
        return float("-inf")
    return float(np.dot(np.cross(edge, p - a), normal) / length)


def point_in_triangle(p, a, b, c, tol: float) -> bool:
    normal = np.cross(b - a, c - a)
    area2 = float(np.linalg.norm(normal))
    if area2 < 1e-18:
        return False
    n = normal / area2
    on_inward_side = (
        _inward_edge_distance(p, a, b, n) >= 0.0
        and _inward_edge_distance(p, b, c, n) >= 0.0
        and _inward_edge_distance(p, c, a, n) >= 0.0
    )
    dist_to_edge = min(
        point_segment_distance(p, a, b),
        point_segment_distance(p, b, c),
        point_segment_distance(p, c, a),
    )
    return bool(on_inward_side or dist_to_edge <= tol)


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


def coplanar_face_groups(welded, normals, contact_tol: float) -> dict[int, list[int]]:
    nfaces = welded.faces.shape[0]
    parent = list(range(nfaces))
    verts = welded.vertices
    for f0, f1 in welded.edge_faces:
        if int(f0) < 0 or int(f1) < 0:
            continue
        n0 = normals[int(f0)]
        n1 = normals[int(f1)]
        if float(np.dot(n0, n1)) <= 0.0:
            continue
        if float(np.linalg.norm(np.cross(n0, n1))) > contact_tol:
            continue
        p0 = verts[welded.faces[int(f0)][0]]
        p1 = verts[welded.faces[int(f1)][0]]
        if abs(float(np.dot(p1 - p0, n0))) <= contact_tol:
            _union(parent, int(f0), int(f1))
    groups: dict[int, list[int]] = {}
    for i in range(nfaces):
        groups.setdefault(_find(parent, i), []).append(i)
    return groups


def _point_on_merged_face(proj, welded, members, contact_tol: float) -> bool:
    verts = welded.vertices
    for fi in members:
        fa, fb, fc = verts[welded.faces[int(fi)]]
        if point_in_triangle(proj, fa, fb, fc, contact_tol):
            return True
    return False


def _outer_boundary_distance(proj, welded, members) -> float:
    member_set = {int(m) for m in members}
    best = float("inf")
    verts = welded.vertices
    for ei, (f0, f1) in enumerate(welded.edge_faces):
        in0 = int(f0) in member_set
        in1 = int(f1) in member_set
        if in0 == in1:
            continue
        ia, ib = welded.edges[ei]
        best = min(best, point_segment_distance(proj, verts[int(ia)], verts[int(ib)]))
    return best


def _stable_faces(welded, com, normals, contact_tol, boundary_tol):
    out = []
    verts = welded.vertices
    for root, members in coplanar_face_groups(welded, normals, contact_tol).items():
        members = [int(m) for m in members]
        i = min(members)
        n = normals[i]
        anchor = verts[welded.faces[i][0]]
        signed = float(np.dot(com - anchor, n))
        if signed > contact_tol:
            continue
        proj = com - signed * n
        if not _point_on_merged_face(proj, welded, members, contact_tol):
            continue
        if _outer_boundary_distance(proj, welded, members) <= boundary_tol:
            continue
        out.append(
            SupportEquilibrium(
                "stable",
                "face",
                int(root),
                proj.astype(np.float64),
                merged_face_ids=tuple(sorted(members)),
            )
        )
    return out


def _edge_wedge_ok(com, point, a, b, n0, n1, contact_tol) -> bool:
    edge = b - a
    length = float(np.linalg.norm(edge))
    if length <= contact_tol:
        return False
    u = edge / length
    n0p = _unit(n0 - np.dot(n0, u) * u)
    n1p = _unit(n1 - np.dot(n1, u) * u)
    direction = point - com
    direction = direction - np.dot(direction, u) * u
    if float(np.linalg.norm(direction)) <= contact_tol:
        return False
    d = _unit(direction)
    if float(np.dot(np.cross(n0p, n1p), u)) < 0.0:
        n0p, n1p = n1p, n0p
    return bool(
        np.dot(np.cross(n0p, d), u) >= -contact_tol
        and np.dot(np.cross(d, n1p), u) >= -contact_tol
    )


def _saddle_edges(welded, com, normals, contact_tol, boundary_tol):
    out = []
    verts = welded.vertices
    for ei, (ia, ib) in enumerate(welded.edges):
        f0, f1 = welded.edge_faces[ei]
        if int(f0) < 0 or int(f1) < 0:
            continue
        a = verts[int(ia)]
        b = verts[int(ib)]
        edge = b - a
        length = float(np.linalg.norm(edge))
        if length <= contact_tol:
            continue
        u = edge / length
        t = float(np.dot(com - a, u))
        if t <= boundary_tol or t >= length - boundary_tol:
            continue
        point = a + t * u
        n0 = normals[int(f0)]
        n1 = normals[int(f1)]
        if float(np.linalg.norm(np.cross(n0, n1))) <= contact_tol:
            continue
        if not _edge_wedge_ok(com, point, a, b, n0, n1, contact_tol):
            continue
        out.append(SupportEquilibrium("saddle", "edge", int(ei), point.astype(np.float64)))
    return out


def _unstable_vertices(welded, com, contact_tol):
    out = []
    verts = welded.vertices.astype(np.float64)
    for vi, point in enumerate(verts):
        to_v = point - com
        dist = float(np.linalg.norm(to_v))
        if dist <= contact_tol:
            continue
        normal = to_v / dist
        signed = (verts - point) @ normal
        other = np.delete(signed, vi)
        # Plane through the vertex, normal along vertex-COM. The body must lie
        # on the COM side, so every other vertex has a non-positive projection.
        if np.any(other > contact_tol):
            continue
        out.append(SupportEquilibrium("unstable", "vertex", int(vi), point.copy()))
    return out


def support_equilibria(welded, com, contact_tol: float) -> list[SupportEquilibrium]:
    boundary_tol = max(float(contact_tol), 1e-12)
    normals = face_normals(welded)
    com = np.asarray(com, dtype=np.float64)
    return (
        _stable_faces(welded, com, normals, contact_tol, boundary_tol)
        + _saddle_edges(welded, com, normals, contact_tol, boundary_tol)
        + _unstable_vertices(welded, com, contact_tol)
    )


def support_counts(equilibria: list[SupportEquilibrium]) -> dict[str, int]:
    counts = Counter(item.kind for item in equilibria)
    return {
        "S": int(counts.get("stable", 0)),
        "U": int(counts.get("unstable", 0)),
        "saddle": int(counts.get("saddle", 0)),
    }


def point_mesh_distance(welded, equilibrium: SupportEquilibrium) -> float:
    """Distance from a reported equilibrium point to its mesh feature."""
    point = np.asarray(equilibrium.point, dtype=np.float64)
    verts = welded.vertices
    if equilibrium.feature == "vertex":
        return float(np.linalg.norm(point - verts[int(equilibrium.index)]))
    if equilibrium.feature == "edge":
        ia, ib = welded.edges[int(equilibrium.index)]
        return point_segment_distance(point, verts[int(ia)], verts[int(ib)])
    normals = face_normals(welded)
    members = equilibrium.merged_face_ids or (int(equilibrium.index),)
    best = float("inf")
    for fi in members:
        face = welded.faces[int(fi)]
        a, b, c = verts[face]
        normal = normals[int(fi)]
        plane = abs(float(np.dot(point - a, normal)))
        projected = point - np.dot(point - a, normal) * normal
        if point_in_triangle(projected, a, b, c, 0.0):
            best = min(best, plane)
        else:
            edge_dist = min(
                point_segment_distance(projected, a, b),
                point_segment_distance(projected, b, c),
                point_segment_distance(projected, c, a),
            )
            best = min(best, float(np.hypot(plane, edge_dist)))
    return best


def max_point_mesh_error(welded, equilibria, contact_tol: float) -> float:
    worst = 0.0
    for equilibrium in equilibria:
        worst = max(worst, point_mesh_distance(welded, equilibrium))
    return worst


def claim_point_on_mesh(welded, point, contact_tol: float) -> bool:
    """True when `point` lies on some welded triangle within contact_tol."""
    point = np.asarray(point, dtype=np.float64)
    verts = welded.vertices
    normals = face_normals(welded)
    for fi, face in enumerate(welded.faces):
        a, b, c = verts[face]
        plane = abs(float(np.dot(point - a, normals[fi])))
        if plane > contact_tol:
            continue
        projected = point - np.dot(point - a, normals[fi]) * normals[fi]
        if point_in_triangle(projected, a, b, c, contact_tol):
            return True
    return False
