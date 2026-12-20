import numpy as np


def mass_properties(triangles: np.ndarray):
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


def face_normals(welded) -> np.ndarray:
    v = welded.vertices
    f = welded.faces
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / lengths
    volume_sign, com = mass_properties(v[f])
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


def is_convex(welded, contact_tol: float) -> bool:
    normals = face_normals(welded)
    v = welded.vertices
    for i, face in enumerate(welded.faces):
        origin = v[face[0]]
        signed = (v - origin) @ normals[i]
        if np.any(signed > contact_tol):
            return False
    return True
