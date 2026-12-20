from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class WeldedMesh:
    vertices: np.ndarray
    faces: np.ndarray
    edges: np.ndarray
    edge_faces: np.ndarray
    vertex_faces: list
    face_neighbors: list


def weld_mesh(triangles: np.ndarray, weld_tol: float) -> WeldedMesh:
    raw = triangles.reshape(-1, 3)
    keys = np.round(raw / weld_tol).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    vertices = np.zeros((unique_keys.shape[0], 3), dtype=np.float64)
    counts = np.zeros(unique_keys.shape[0], dtype=np.int64)
    for i, idx in enumerate(inverse):
        vertices[idx] += raw[i]
        counts[idx] += 1
    vertices /= counts[:, None]

    faces = inverse.reshape(-1, 3).astype(np.int32)
    areas = np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                    vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    if np.any(areas <= weld_tol * weld_tol):
        raise ValueError("degenerate faces after welding")

    edge_map = {}
    for fi, face in enumerate(faces):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edge_map.setdefault(key, []).append(fi)

    edges = []
    edge_faces = []
    for key, adj in edge_map.items():
        edges.append(key)
        if len(adj) == 1:
            edge_faces.append([adj[0], -1])
        else:
            edge_faces.append(adj[:2] if len(adj) == 2 else [adj[0], adj[1]])

    vertex_faces = [[] for _ in range(vertices.shape[0])]
    for fi, face in enumerate(faces):
        for vi in face:
            vertex_faces[int(vi)].append(fi)

    face_neighbors = [[] for _ in range(faces.shape[0])]
    for adj in edge_map.values():
        if len(adj) == 2:
            face_neighbors[adj[0]].append(adj[1])
            face_neighbors[adj[1]].append(adj[0])

    return WeldedMesh(
        vertices=vertices,
        faces=faces,
        edges=np.asarray(edges, dtype=np.int32),
        edge_faces=np.asarray(edge_faces, dtype=np.int32),
        vertex_faces=vertex_faces,
        face_neighbors=face_neighbors,
    )
