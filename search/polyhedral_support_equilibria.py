"""Convex polyhedron equilibria by geometric support tests on welded mesh.

Enumerate every coplanar-merged face, every mesh edge, and every vertex.
Do not use classify_contacts or find_contacts for the success count.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from eval.contacts import (
    _coplanar_face_groups,
    _point_in_triangle,
    _point_segment_distance,
)
from eval.geometry import face_normals


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        return v
    return v / n


@dataclass
class SupportEquilibrium:
    kind: str  # stable | unstable | saddle
    index: int
    feature: str  # face | edge | vertex
    point: np.ndarray
    merged_face_ids: tuple[int, ...] = ()


def _project_to_plane(p: np.ndarray, origin: np.ndarray, normal: np.ndarray) -> np.ndarray:
    n = _unit(normal)
    return p - np.dot(p - origin, n) * n


def _merged_face_outer_boundary_edges(welded, members: list[int]) -> list[tuple[int, int]]:
    member_set = {int(m) for m in members}
    edges_out: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    for fi in members:
        ia, ib, ic = (int(x) for x in welded.faces[int(fi)])
        for a, b in ((ia, ib), (ib, ic), (ic, ia)):
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            # Find edge index and opposite faces.
            for ei, (ea, eb) in enumerate(welded.edges):
                if {int(ea), int(eb)} != {a, b}:
                    continue
                f0, f1 = welded.edge_faces[ei]
                in0 = int(f0) in member_set
                in1 = int(f1) in member_set
                if in0 != in1:
                    edges_out.append((a, b))
                break
    return edges_out


def _dist_to_outer_boundary(
    proj: np.ndarray, welded, members: list[int], boundary_tol: float
) -> float:
    verts = welded.vertices
    best = float("inf")
    for ia, ib in _merged_face_outer_boundary_edges(welded, members):
        best = min(best, float(_point_segment_distance(proj, verts[ia], verts[ib])))
    return best


def _projection_inside_merged_face(
    proj: np.ndarray,
    welded,
    members: list[int],
    contact_tol: float,
) -> bool:
    verts = welded.vertices
    for fi in members:
        fa, fb, fc = verts[welded.faces[int(fi)]]
        hit, _deg = _point_in_triangle(proj, fa, fb, fc, contact_tol)
        if hit:
            return True
    return False


def _stable_faces(
    welded, com: np.ndarray, normals: np.ndarray, contact_tol: float, boundary_tol: float
) -> list[SupportEquilibrium]:
    out: list[SupportEquilibrium] = []
    verts = welded.vertices
    groups = _coplanar_face_groups(welded, normals, contact_tol)
    for root, members in groups.items():
        members = [int(m) for m in members]
        i = min(members)
        n = normals[i]
        anchor = verts[welded.faces[i][0]]
        signed = float(np.dot(com - anchor, n))
        if signed > contact_tol:
            continue
        proj = com - signed * n
        if not _projection_inside_merged_face(proj, welded, members, contact_tol):
            continue
        if _dist_to_outer_boundary(proj, welded, members, boundary_tol) <= boundary_tol:
            continue
        face_ids = tuple(sorted(int(f) for f in members))
        out.append(
            SupportEquilibrium(
                "stable",
                int(root),
                "face",
                proj.astype(np.float64),
                merged_face_ids=face_ids,
            )
        )
    return out


def _edge_wedge_ok(
    com: np.ndarray,
    point: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    n0: np.ndarray,
    n1: np.ndarray,
    contact_tol: float,
) -> bool:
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
    cross01 = np.dot(np.cross(n0p, n1p), u)
    if cross01 < 0.0:
        n0p, n1p = n1p, n0p
    return bool(
        np.dot(np.cross(n0p, d), u) >= -contact_tol
        and np.dot(np.cross(d, n1p), u) >= -contact_tol
    )


def _saddle_edges(
    welded, com: np.ndarray, normals: np.ndarray, contact_tol: float, boundary_tol: float
) -> list[SupportEquilibrium]:
    out: list[SupportEquilibrium] = []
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
        out.append(SupportEquilibrium("saddle", int(ei), "edge", point.astype(np.float64)))
    return out


def _unstable_vertices(
    welded, com: np.ndarray, contact_tol: float
) -> list[SupportEquilibrium]:
    """Plane through v with normal unit(v - com); body entirely on one side."""
    out: list[SupportEquilibrium] = []
    verts = welded.vertices
    for vi, point in enumerate(verts):
        to_v = point - com
        dist = float(np.linalg.norm(to_v))
        if dist <= contact_tol:
            continue
        n = to_v / dist
        # Plane normal n; COM lies at distance -dist on the inward side.
        dots = verts.astype(np.float64) - point
        signed = dots @ n
        other = np.delete(signed, vi)
        pos = np.all(other >= -contact_tol)
        neg = np.all(other <= contact_tol)
        if not (pos or neg):
            continue
        if float(signed[vi]) > contact_tol:
            continue
        out.append(
            SupportEquilibrium("unstable", int(vi), "vertex", point.copy().astype(np.float64))
        )
    return out


def support_equilibria(welded, com: np.ndarray, contact_tol: float) -> list[SupportEquilibrium]:
    """Return all face/edge/vertex equilibria under the support tests."""
    boundary_tol = max(contact_tol, 1e-9) * 4.0
    normals = face_normals(welded)
    stable = _stable_faces(welded, com, normals, contact_tol, boundary_tol)
    saddles = _saddle_edges(welded, com, normals, contact_tol, boundary_tol)
    unstable = _unstable_vertices(welded, com, contact_tol)
    return stable + saddles + unstable


def support_counts(equilibria: list[SupportEquilibrium]) -> dict[str, int]:
    c = Counter(e.kind for e in equilibria)
    return {"S": c.get("stable", 0), "U": c.get("unstable", 0), "saddle": c.get("saddle", 0)}


def poincare_hopf(counts: dict[str, int]) -> int:
    return int(counts["S"] - counts["saddle"] + counts["U"])


def max_point_mesh_error(
    welded, equilibria: list[SupportEquilibrium], contact_tol: float
) -> float:
    """Largest distance of a reported equilibrium point from the mesh surface."""
    verts = welded.vertices
    worst = 0.0
    for e in equilibria:
        p = e.point
        if e.feature == "vertex":
            d = float(np.linalg.norm(p - verts[e.index]))
        elif e.feature == "edge":
            ia, ib = welded.edges[e.index]
            d = float(_point_segment_distance(p, verts[int(ia)], verts[int(ib)]))
        else:
            d = 0.0
            if e.merged_face_ids:
                fi = int(e.merged_face_ids[0])
                n = face_normals(welded)[fi]
                anchor = verts[welded.faces[fi][0]]
                plane_dist = abs(float(np.dot(p - anchor, n)))
                d = max(d, plane_dist)
            worst = max(worst, d)
            continue
        worst = max(worst, d)
    return worst