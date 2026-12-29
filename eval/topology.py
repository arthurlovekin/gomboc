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


def _find(parent: list[int], i: int) -> int:
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def _union(parent: list[int], i: int, j: int) -> None:
    ri = _find(parent, i)
    rj = _find(parent, j)
    if ri != rj:
        parent[rj] = ri


def _cluster_vertices(raw: np.ndarray, weld_tol: float) -> tuple[np.ndarray, np.ndarray]:
    n = raw.shape[0]
    parent = list(range(n))
    if weld_tol > 0.0:
        cell = float(weld_tol)
        keys = np.floor(raw / cell).astype(np.int64)
        buckets: dict[tuple[int, int, int], list[int]] = {}
        for i, key in enumerate(keys):
            buckets.setdefault((int(key[0]), int(key[1]), int(key[2])), []).append(i)
        tol2 = float(weld_tol) * float(weld_tol)
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ]
        for i, key in enumerate(keys):
            kx, ky, kz = int(key[0]), int(key[1]), int(key[2])
            for dx, dy, dz in offsets:
                bucket = buckets.get((kx + dx, ky + dy, kz + dz))
                if bucket is None:
                    continue
                for j in bucket:
                    if j <= i:
                        continue
                    delta = raw[i] - raw[j]
                    if float(np.dot(delta, delta)) <= tol2:
                        _union(parent, i, j)
    else:
        exact: dict[tuple[float, float, float], int] = {}
        for i, point in enumerate(raw):
            key = (float(point[0]), float(point[1]), float(point[2]))
            previous = exact.get(key)
            if previous is None:
                exact[key] = i
            else:
                _union(parent, previous, i)

    root_to_index: dict[int, int] = {}
    inverse = np.empty(n, dtype=np.int32)
    clusters: list[list[int]] = []
    for i in range(n):
        root = _find(parent, i)
        index = root_to_index.get(root)
        if index is None:
            index = len(clusters)
            root_to_index[root] = index
            clusters.append([])
        inverse[i] = index
        clusters[index].append(i)

    vertices = np.zeros((len(clusters), 3), dtype=np.float64)
    for index, members in enumerate(clusters):
        vertices[index] = raw[members].mean(axis=0)
    return vertices, inverse


def _canonical_oriented(face: np.ndarray | tuple[int, int, int]) -> tuple[int, int, int]:
    a, b, c = int(face[0]), int(face[1]), int(face[2])
    if a <= b and a <= c:
        return (a, b, c)
    if b <= a and b <= c:
        return (b, c, a)
    return (c, a, b)


def _directed_edges(face: tuple[int, int, int]) -> tuple[tuple[int, int], ...]:
    a, b, c = face
    return ((a, b), (b, c), (c, a))


def _orientation_compatible(
    face: tuple[int, int, int], directed: set[tuple[int, int]]
) -> bool:
    return all(edge not in directed for edge in _directed_edges(face))


def _unique_faces(faces: np.ndarray) -> np.ndarray:
    groups: dict[tuple[int, int, int], dict[tuple[int, int, int], list[tuple[int, int, int]]]] = {}
    order: list[tuple[int, int, int]] = []
    for face in faces:
        oriented = _canonical_oriented(face)
        key = tuple(sorted(oriented))
        if key not in groups:
            groups[key] = {}
            order.append(key)
        groups[key].setdefault(oriented, []).append(oriented)

    decided: list[tuple[int, int, int]] = []
    pending: list[tuple[int, int, int]] = []
    for key in order:
        orientations = groups[key]
        if len(orientations) == 1:
            decided.append(next(iter(orientations)))
        elif len(orientations) == 2:
            pending.append(key)
        else:
            raise ValueError("ambiguous face orientation")

    directed: set[tuple[int, int]] = set()
    for face in decided:
        directed.update(_directed_edges(face))

    unresolved = pending
    while unresolved:
        next_unresolved: list[tuple[int, int, int]] = []
        progressed = False
        for key in unresolved:
            candidates = list(groups[key])
            compatible = [
                face for face in candidates if _orientation_compatible(face, directed)
            ]
            if len(compatible) == 1:
                chosen = compatible[0]
                decided.append(chosen)
                directed.update(_directed_edges(chosen))
                progressed = True
            elif len(compatible) == 0:
                raise ValueError("ambiguous face orientation")
            else:
                next_unresolved.append(key)
        if not progressed:
            raise ValueError("ambiguous face orientation")
        unresolved = next_unresolved

    if not decided:
        return np.zeros((0, 3), dtype=np.int32)
    return np.asarray(decided, dtype=np.int32)


def weld_mesh(triangles: np.ndarray, weld_tol: float) -> WeldedMesh:
    raw = np.asarray(triangles, dtype=np.float64).reshape(-1, 3)
    vertices, inverse = _cluster_vertices(raw, float(weld_tol))

    faces = inverse.reshape(-1, 3).astype(np.int32)
    faces = _unique_faces(faces)
    areas = np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                    vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    if np.any(areas <= weld_tol * weld_tol):
        raise ValueError("degenerate faces after welding")
    return assemble_mesh(vertices, faces)


def assemble_mesh(vertices: np.ndarray, faces: np.ndarray) -> WeldedMesh:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    edge_map = {}
    for fi, face in enumerate(faces):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edge_map.setdefault(key, []).append(fi)

    edges = []
    edge_faces = []
    for key, adj in edge_map.items():
        if len(adj) > 2:
            raise ValueError("non-manifold edge")
        edges.append(key)
        if len(adj) == 1:
            edge_faces.append([adj[0], -1])
        else:
            edge_faces.append([adj[0], adj[1]])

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
        edges=np.asarray(edges, dtype=np.int32).reshape(-1, 2),
        edge_faces=np.asarray(edge_faces, dtype=np.int32).reshape(-1, 2),
        vertex_faces=vertex_faces,
        face_neighbors=face_neighbors,
    )


def _directed_edge_map(faces: np.ndarray) -> dict[tuple[int, int], list[tuple[int, int, int]]]:
    directed: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    for fi, face in enumerate(faces):
        a, b, c = int(face[0]), int(face[1]), int(face[2])
        for start, end in ((a, b), (b, c), (c, a)):
            key = (min(start, end), max(start, end))
            directed.setdefault(key, []).append((fi, start, end))
    return directed


def orient_mesh(welded: WeldedMesh) -> WeldedMesh:
    """Flip welded faces so neighboring triangles share opposite edge directions.

    The returned mesh is consistently oriented and has positive signed volume.
    Mixed STL winding is repaired here, before volume or center of mass.
    """
    faces = np.asarray(welded.faces, dtype=np.int32).copy()
    if faces.shape[0] == 0:
        raise ValueError("mesh has no faces")
    if welded.edge_faces.shape[0] == 0 or np.any(welded.edge_faces < 0):
        raise ValueError("mesh is not a closed manifold")

    directed = _directed_edge_map(faces)
    flip = np.zeros(faces.shape[0], dtype=bool)
    seen = np.zeros(faces.shape[0], dtype=bool)
    for start in range(faces.shape[0]):
        if seen[start]:
            continue
        seen[start] = True
        stack = [start]
        while stack:
            fi = stack.pop()
            face = faces[fi]
            if flip[fi]:
                face = face[[0, 2, 1]]
            a, b, c = int(face[0]), int(face[1]), int(face[2])
            for u, v in ((a, b), (b, c), (c, a)):
                key = (min(u, v), max(u, v))
                partners = directed[key]
                if len(partners) != 2:
                    raise ValueError("mesh is not a closed manifold")
                for other, ou, ov in partners:
                    if other == fi:
                        continue
                    # Neighbor must end opposite to this face's directed edge.
                    required_flip = (ou, ov) == (u, v)
                    if seen[other]:
                        if bool(flip[other]) != required_flip:
                            raise ValueError("mesh orientation is inconsistent")
                    else:
                        flip[other] = required_flip
                        seen[other] = True
                        stack.append(other)

    faces[flip] = faces[flip][:, [0, 2, 1]]
    vertices = welded.vertices
    signed = _signed_volume(vertices, faces)
    if signed < 0.0:
        faces = faces[:, [0, 2, 1]]
        signed = -signed
    if not np.isfinite(signed) or signed == 0.0:
        raise ValueError("could not orient mesh")
    return assemble_mesh(vertices, faces)


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    tri = vertices[faces]
    return float(np.sum(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0)
