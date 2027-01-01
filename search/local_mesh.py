"""Local edits of a polyhedral mesh. The rest of the mesh stays fixed."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from search.even_sample import hull_mesh


MOVE_NAMES = (
    "translate_vertex_xyz",
    "translate_vertex_face_plane",
    "translate_vertex_face_normal",
    "slide_vertex_along_edge",
    "tilt_face_about_edge",
    "translate_edge",
    "translate_face",
    "rotate_face_about_edge",
    "rotate_face_about_center",
    "merge_coplanar_faces",
    "split_face",
    "rebuild_region_hull",
)


def copy_mesh(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.array(vertices, dtype=np.float64, copy=True), np.array(faces, dtype=np.int32, copy=True)


def face_normal(vertices: np.ndarray, face: np.ndarray) -> np.ndarray:
    tri = vertices[face]
    normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
    length = float(np.linalg.norm(normal))
    if length <= 0.0:
        return np.zeros(3, dtype=np.float64)
    return normal / length


def adjacency(faces: np.ndarray) -> dict[int, set[int]]:
    neighbors: dict[int, set[int]] = defaultdict(set)
    for face in faces:
        a, b, c = (int(face[0]), int(face[1]), int(face[2]))
        neighbors[a].update((b, c))
        neighbors[b].update((a, c))
        neighbors[c].update((a, b))
    return neighbors


def incident_faces(faces: np.ndarray, vertex: int) -> list[int]:
    return [i for i, face in enumerate(faces) if vertex in (int(face[0]), int(face[1]), int(face[2]))]


def unique_edges(faces: np.ndarray) -> list[tuple[int, int]]:
    edges = set()
    for face in faces:
        a, b, c = int(face[0]), int(face[1]), int(face[2])
        edges.add((min(a, b), max(a, b)))
        edges.add((min(b, c), max(b, c)))
        edges.add((min(c, a), max(c, a)))
    return sorted(edges)


def _rotate(point: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    length = float(np.linalg.norm(axis))
    if length <= 0.0:
        return point.copy()
    axis = axis / length
    rel = point - origin
    cos_a = float(np.cos(angle))
    sin_a = float(np.sin(angle))
    return origin + rel * cos_a + np.cross(axis, rel) * sin_a + axis * float(np.dot(axis, rel)) * (1.0 - cos_a)


def _valid_faces(vertices: np.ndarray, faces: np.ndarray) -> bool:
    if vertices.shape[0] < 4 or faces.shape[0] < 4:
        return False
    for face in faces:
        if len(set(int(i) for i in face)) < 3:
            return False
        if float(np.linalg.norm(np.cross(vertices[face[1]] - vertices[face[0]], vertices[face[2]] - vertices[face[0]]))) < 1e-14:
            return False
    return True


def translate_vertices(vertices: np.ndarray, indices, delta: np.ndarray) -> np.ndarray:
    out = np.array(vertices, dtype=np.float64, copy=True)
    out[np.asarray(list(indices), dtype=np.int32)] += np.asarray(delta, dtype=np.float64)
    return out


def apply_move(
    vertices: np.ndarray,
    faces: np.ndarray,
    name: str,
    rng: np.random.Generator,
    step: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    vertices, faces = copy_mesh(vertices, faces)
    if name == "translate_vertex_xyz":
        vi = int(rng.integers(0, vertices.shape[0]))
        delta = rng.normal(size=3)
        delta = step * delta / max(float(np.linalg.norm(delta)), 1e-15)
        return translate_vertices(vertices, [vi], delta), faces
    if name == "translate_vertex_face_plane":
        fi = int(rng.integers(0, faces.shape[0]))
        face = faces[fi]
        vi = int(face[int(rng.integers(0, 3))])
        normal = face_normal(vertices, face)
        tangent = rng.normal(size=3)
        tangent = tangent - float(np.dot(tangent, normal)) * normal
        length = float(np.linalg.norm(tangent))
        if length <= 1e-15:
            return None
        return translate_vertices(vertices, [vi], step * tangent / length), faces
    if name == "translate_vertex_face_normal":
        fi = int(rng.integers(0, faces.shape[0]))
        face = faces[fi]
        vi = int(face[int(rng.integers(0, 3))])
        normal = face_normal(vertices, face)
        if float(np.linalg.norm(normal)) <= 0.0:
            return None
        sign = 1.0 if rng.random() < 0.5 else -1.0
        return translate_vertices(vertices, [vi], sign * step * normal), faces
    if name == "slide_vertex_along_edge":
        edges = unique_edges(faces)
        ia, ib = edges[int(rng.integers(0, len(edges)))]
        direction = vertices[ib] - vertices[ia]
        length = float(np.linalg.norm(direction))
        if length <= 1e-15:
            return None
        vi = ia if rng.random() < 0.5 else ib
        sign = 1.0 if rng.random() < 0.5 else -1.0
        return translate_vertices(vertices, [vi], sign * step * direction / length), faces
    if name in ("tilt_face_about_edge", "rotate_face_about_edge"):
        fi = int(rng.integers(0, faces.shape[0]))
        face = faces[fi]
        edge_i = int(rng.integers(0, 3))
        ia = int(face[edge_i])
        ib = int(face[(edge_i + 1) % 3])
        ic = int(face[(edge_i + 2) % 3])
        axis = vertices[ib] - vertices[ia]
        angle = step if name == "rotate_face_about_edge" else 0.6 * step
        if rng.random() < 0.5:
            angle = -angle
        vertices[ic] = _rotate(vertices[ic], vertices[ia], axis, angle)
        return vertices, faces
    if name == "translate_edge":
        edges = unique_edges(faces)
        ia, ib = edges[int(rng.integers(0, len(edges)))]
        delta = rng.normal(size=3)
        delta = step * delta / max(float(np.linalg.norm(delta)), 1e-15)
        return translate_vertices(vertices, [ia, ib], delta), faces
    if name == "translate_face":
        fi = int(rng.integers(0, faces.shape[0]))
        delta = rng.normal(size=3)
        delta = step * delta / max(float(np.linalg.norm(delta)), 1e-15)
        return translate_vertices(vertices, faces[fi], delta), faces
    if name == "rotate_face_about_center":
        fi = int(rng.integers(0, faces.shape[0]))
        face = faces[fi]
        normal = face_normal(vertices, face)
        if float(np.linalg.norm(normal)) <= 0.0:
            return None
        center = vertices[face].mean(axis=0)
        angle = step if rng.random() < 0.5 else -step
        for vi in face:
            vertices[int(vi)] = _rotate(vertices[int(vi)], center, normal, angle)
        return vertices, faces
    if name == "merge_coplanar_faces":
        return _merge_nearly_coplanar(vertices, faces)
    if name == "split_face":
        return _split_face(vertices, faces, rng)
    if name == "rebuild_region_hull":
        return _rebuild_region_hull(vertices, faces, rng)
    raise ValueError(f"unknown move {name}")


def _merge_nearly_coplanar(vertices: np.ndarray, faces: np.ndarray):
    best = None
    best_dot = 0.0
    edge_map: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi, face in enumerate(faces):
        a, b, c = int(face[0]), int(face[1]), int(face[2])
        for i, j in ((a, b), (b, c), (c, a)):
            edge_map[(min(i, j), max(i, j))].append(fi)
    normals = [face_normal(vertices, face) for face in faces]
    for pair in edge_map.values():
        if len(pair) != 2:
            continue
        f0, f1 = pair
        dot = abs(float(np.dot(normals[f0], normals[f1])))
        if dot > best_dot:
            best_dot = dot
            best = (f0, f1)
    if best is None or best_dot < 0.98:
        return None
    f0, f1 = best
    ids = sorted(set(int(i) for i in faces[f0]) | set(int(i) for i in faces[f1]))
    normal = normals[f0] + np.sign(float(np.dot(normals[f0], normals[f1])) or 1.0) * normals[f1]
    length = float(np.linalg.norm(normal))
    if length <= 0.0:
        return None
    normal = normal / length
    origin = vertices[ids].mean(axis=0)
    for vi in ids:
        vertices[vi] = vertices[vi] - float(np.dot(vertices[vi] - origin, normal)) * normal
    return vertices, faces


def _split_face(vertices: np.ndarray, faces: np.ndarray, rng: np.random.Generator):
    fi = int(rng.integers(0, faces.shape[0]))
    face = faces[fi]
    centroid = vertices[face].mean(axis=0)
    new_index = vertices.shape[0]
    vertices = np.vstack([vertices, centroid])
    a, b, c = (int(face[0]), int(face[1]), int(face[2]))
    new_faces = [row for i, row in enumerate(faces) if i != fi]
    new_faces.extend(([a, b, new_index], [b, c, new_index], [c, a, new_index]))
    faces = np.asarray(new_faces, dtype=np.int32)
    if not _valid_faces(vertices, faces):
        return None
    return vertices, faces


def _rebuild_region_hull(vertices: np.ndarray, faces: np.ndarray, rng: np.random.Generator):
    fi = int(rng.integers(0, faces.shape[0]))
    region = set(int(i) for i in faces[fi])
    neigh = adjacency(faces)
    for vi in list(region):
        region.update(neigh[vi])
    # Rebuild the convex hull of the whole vertex set after the local edit.
    # Interior points of the region drop out; the scored body is that hull.
    try:
        return hull_mesh(vertices)
    except Exception:
        return None


def apply_focused_move(
    vertices: np.ndarray,
    faces: np.ndarray,
    rng: np.random.Generator,
    step: float,
    focus: dict,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Move an extra stable face, extra unstable vertex, or saddle edge."""
    vertices, faces = copy_mesh(vertices, faces)
    kinds = []
    if focus.get("stable_faces"):
        kinds.append("stable")
    if focus.get("unstable_vertices"):
        kinds.append("unstable")
    if focus.get("saddle_edges"):
        kinds.append("saddle")
    if not kinds:
        return None
    kind = kinds[int(rng.integers(0, len(kinds)))]
    if kind == "unstable":
        choices = list(focus["unstable_vertices"])
        vi = int(choices[int(rng.integers(0, len(choices)))])
        if vi < 0 or vi >= vertices.shape[0]:
            return None
        direction = vertices[vi] - vertices.mean(axis=0)
        length = float(np.linalg.norm(direction))
        if length <= 1e-15:
            delta = rng.normal(size=3)
            delta = step * delta / max(float(np.linalg.norm(delta)), 1e-15)
        else:
            # Pull the extra unstable vertex inward or sideways so it can join the target.
            sign = -1.0 if rng.random() < 0.7 else 1.0
            delta = sign * step * direction / length
            if rng.random() < 0.5:
                tangent = rng.normal(size=3)
                tangent = tangent - float(np.dot(tangent, direction / length)) * (direction / length)
                tlen = float(np.linalg.norm(tangent))
                if tlen > 1e-15:
                    delta = delta + 0.5 * step * tangent / tlen
        return translate_vertices(vertices, [vi], delta), faces
    if kind == "stable":
        choices = [fi for fi in focus["stable_faces"] if 0 <= int(fi) < faces.shape[0]]
        if not choices:
            return None
        fi = int(choices[int(rng.integers(0, len(choices)))])
        face = faces[fi]
        if rng.random() < 0.5:
            delta = rng.normal(size=3)
            delta = step * delta / max(float(np.linalg.norm(delta)), 1e-15)
            return translate_vertices(vertices, face, delta), faces
        edge_i = int(rng.integers(0, 3))
        ia = int(face[edge_i])
        ib = int(face[(edge_i + 1) % 3])
        ic = int(face[(edge_i + 2) % 3])
        axis = vertices[ib] - vertices[ia]
        angle = 0.6 * step if rng.random() < 0.5 else -0.6 * step
        vertices[ic] = _rotate(vertices[ic], vertices[ia], axis, angle)
        return vertices, faces
    edges = list(focus["saddle_edges"])
    ia, ib = edges[int(rng.integers(0, len(edges)))]
    ia, ib = int(ia), int(ib)
    if ia >= vertices.shape[0] or ib >= vertices.shape[0]:
        return None
    delta = rng.normal(size=3)
    delta = step * delta / max(float(np.linalg.norm(delta)), 1e-15)
    return translate_vertices(vertices, [ia, ib], delta), faces


def apply_paired_move(
    vertices: np.ndarray,
    faces: np.ndarray,
    name: str,
    rng: np.random.Generator,
    step: float,
    partner_of: dict[int, int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Apply a move and the same displacement on rotational partners."""
    result = apply_move(vertices, faces, name, rng, step)
    if result is None:
        return None
    new_vertices, new_faces = result
    if new_vertices.shape != vertices.shape:
        return new_vertices, new_faces
    delta = new_vertices - vertices
    paired = np.array(vertices, dtype=np.float64, copy=True)
    moved = np.where(np.linalg.norm(delta, axis=1) > 0.0)[0]
    for vi in moved:
        paired[int(vi)] = vertices[int(vi)] + delta[int(vi)]
        partner = partner_of.get(int(vi))
        if partner is not None and partner != int(vi):
            paired[int(partner)] = vertices[int(partner)] + delta[int(vi)]
    return paired, new_faces


def detect_rotational_partners(vertices: np.ndarray, tol: float = 1e-6) -> dict[int, int] | None:
    """Return a vertex pairing if a nontrivial rotation maps the start onto itself."""
    vertices = np.asarray(vertices, dtype=np.float64)
    center = vertices.mean(axis=0)
    rel = vertices - center
    radii = np.linalg.norm(rel, axis=1)
    if vertices.shape[0] < 6:
        return None
    axes = []
    cov = rel.T @ rel
    _evals, evecs = np.linalg.eigh(cov)
    axes.extend(evecs[:, i] for i in range(3))
    for vertex in rel:
        if float(np.linalg.norm(vertex)) > 1e-12:
            axes.append(vertex / np.linalg.norm(vertex))
    for axis in axes:
        axis = np.asarray(axis, dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-15)
        for order in (2, 3, 4, 5):
            angle = 2.0 * np.pi / order
            partner = {}
            used = set()
            ok = True
            for i, point in enumerate(rel):
                image = _rotate(point, np.zeros(3), axis, angle)
                dist = np.linalg.norm(rel - image, axis=1)
                j = int(np.argmin(dist))
                if dist[j] > tol * max(1.0, float(radii[i])) or j in used:
                    ok = False
                    break
                partner[i] = j
                used.add(j)
            if ok and any(partner[i] != i for i in partner):
                return partner
    return None


def unused_region_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    used: set[int],
) -> list[int]:
    unused = [i for i in range(vertices.shape[0]) if i not in used]
    if unused:
        return unused
    return list(range(vertices.shape[0]))


def repair_center_of_mass(
    vertices: np.ndarray,
    faces: np.ndarray,
    current_com: np.ndarray,
    remembered_com: np.ndarray,
    used_vertices: set[int],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Move the easiest unused vertex so the center of mass returns toward the remembered point."""
    shift = np.asarray(remembered_com, dtype=np.float64) - np.asarray(current_com, dtype=np.float64)
    if float(np.linalg.norm(shift)) <= 1e-12:
        return None
    unused = unused_region_vertices(vertices, faces, used_vertices)
    neigh = adjacency(faces)
    best_index = None
    best_weight = -1.0
    for vi in unused:
        weight = float(len(neigh[vi]))
        if weight > best_weight:
            best_weight = weight
            best_index = vi
    if best_index is None:
        return None
    # A vertex displacement shifts COM by roughly (incident share) of that displacement.
    # The easiest unused region is the unused vertex with the largest 1-ring, so the
    # required vertex step stays smallest.
    scale = max(best_weight, 1.0) / max(float(vertices.shape[0]), 1.0)
    delta = shift / max(scale, 0.05)
    step = float(np.linalg.norm(delta))
    if step > 0.08:
        delta = delta * (0.08 / step)
    return translate_vertices(vertices, [best_index], delta), np.array(faces, dtype=np.int32, copy=True)
