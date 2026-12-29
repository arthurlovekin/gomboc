"""Mesh mass, normals, and convexity.

Volume and center of mass are integrated only from a welded mesh whose
faces have already been given one consistent orientation.
"""

import numpy as np


def mass_properties(triangles: np.ndarray):
    """Signed-tetrahedron volume and center of mass of an oriented triangle soup.

    Callers must pass triangles that already share one orientation. The
    validation pipeline does not use this on a raw STL: it welds and orients
    the closed mesh first, then calls `mass_properties_mesh`.
    """
    triangles = np.asarray(triangles, dtype=np.float64)
    a = triangles[:, 0]
    b = triangles[:, 1]
    c = triangles[:, 2]
    signed_volumes = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
    volume = float(np.sum(signed_volumes))
    if not np.isfinite(volume) or volume == 0.0:
        raise ValueError("could not compute volume or COM")
    tetra_coms = (a + b + c) / 4.0
    com = np.asarray(np.sum(signed_volumes[:, None] * tetra_coms, axis=0) / volume, dtype=np.float64)
    if not np.all(np.isfinite(com)):
        raise ValueError("could not compute volume or COM")
    return abs(volume), com


def mass_properties_mesh(welded) -> tuple[float, np.ndarray]:
    """Volume and center of mass of a welded, consistently oriented mesh."""
    if welded.faces.shape[0] == 0:
        raise ValueError("could not compute volume or COM")
    triangles = welded.vertices[welded.faces]
    return mass_properties(triangles)


def face_normals(welded) -> np.ndarray:
    v = welded.vertices
    f = welded.faces
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / lengths
    _volume, com = mass_properties_mesh(welded)
    inward = np.sum(normals * (com - v[f[:, 0]]), axis=1)
    normals[inward > 0] *= -1.0
    return normals


def is_watertight_manifold(welded) -> bool:
    if welded.edge_faces.shape[0] == 0:
        return False
    if np.any(welded.edge_faces < 0):
        return False
    counts = {}
    for face in welded.faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (int(min(a, b)), int(max(a, b)))
            counts[key] = counts.get(key, 0) + 1
    return all(c == 2 for c in counts.values())


def _all_pairs_convex(welded, contact_tol: float) -> bool:
    normals = face_normals(welded)
    vertices = welded.vertices
    for i, face in enumerate(welded.faces):
        origin = vertices[face[0]]
        signed = (vertices - origin) @ normals[i]
        if np.any(signed > contact_tol):
            return False
    return True


def is_convex(welded, contact_tol: float) -> bool:
    """Return True iff every vertex lies in every face half-space within contact_tol.

    On a closed 2-manifold this is equivalent to checking, at every edge, that
    the opposite vertex of each adjacent triangle stays on the inward side of
    the other face plane. Open meshes keep the all-vertex scan.
    """
    if welded.faces.shape[0] == 0:
        return True
    if welded.edge_faces.shape[0] == 0 or np.any(welded.edge_faces < 0):
        return _all_pairs_convex(welded, contact_tol)

    normals = face_normals(welded)
    vertices = welded.vertices
    faces = welded.faces
    edges = welded.edges
    f0 = welded.edge_faces[:, 0]
    f1 = welded.edge_faces[:, 1]
    ia = edges[:, 0]
    ib = edges[:, 1]
    opp0 = faces[f0].sum(axis=1, dtype=np.int64) - ia - ib
    opp1 = faces[f1].sum(axis=1, dtype=np.int64) - ia - ib
    signed1 = np.einsum("ij,ij->i", vertices[opp1] - vertices[faces[f0, 0]], normals[f0])
    signed0 = np.einsum("ij,ij->i", vertices[opp0] - vertices[faces[f1, 0]], normals[f1])
    return not (np.any(signed1 > contact_tol) or np.any(signed0 > contact_tol))
