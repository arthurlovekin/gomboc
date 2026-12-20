import numpy as np
from stl import mesh as stl_mesh


def mass_properties(triangles: np.ndarray):
    data = np.zeros(triangles.shape[0], dtype=stl_mesh.Mesh.dtype)
    data["vectors"] = triangles
    volume, cog, _inertia = stl_mesh.Mesh(data, remove_empty_areas=False).get_mass_properties()
    volume = float(volume)
    com = np.asarray(cog, dtype=np.float64)
    if not np.isfinite(volume) or volume == 0.0 or not np.all(np.isfinite(com)):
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
