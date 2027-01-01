"""Split the extra equilibria of a finished local-search mesh.

The start shape is kept. Extra stable faces, extra unstable vertices, and
saddle edges are split so the coplanar-merged face count lands near 700.
The target stable face and the target unstable vertex are left unsplit.
"""

from __future__ import annotations

import numpy as np

from eval.geometry import face_normals, mass_properties_mesh
from eval.mesh_io import load_triangles
from eval.support import _outer_boundary_distance, coplanar_face_groups, support_equilibria
from eval.validator import prepare_mesh
from search.even_sample import hull_mesh

TARGET_MERGED_FACES = 700
FACE_BAND = (650, 750)
SPLIT_OFFSET = 2.0e-4


def prepared_mesh_from_stl(path: str):
    welded, scaled = prepare_mesh(load_triangles(path))
    return welded, scaled


def support_margin(welded, equilibrium) -> float:
    members = list(equilibrium.merged_face_ids) or [equilibrium.index]
    return float(_outer_boundary_distance(equilibrium.point, welded, members))


def choose_target_equilibria(welded, com, equilibria, normals) -> dict:
    """Target stable face: largest support margin, placed on the bottom.

    Target unstable vertex: the highest unstable vertex in that orientation.
    """
    stable = [item for item in equilibria if item.kind == "stable"]
    unstable = [item for item in equilibria if item.kind == "unstable"]
    if not stable or not unstable:
        raise ValueError("need at least one stable face and one unstable vertex")
    target_stable = max(stable, key=lambda item: support_margin(welded, item))
    face_ids = list(target_stable.merged_face_ids) or [target_stable.index]
    normal = normals[int(min(face_ids))]
    up = -normal / max(float(np.linalg.norm(normal)), 1e-15)
    target_unstable = max(
        unstable,
        key=lambda item: float(np.dot(welded.vertices[int(item.index)] - com, up)),
    )
    return {
        "stable_index": int(target_stable.index),
        "stable_point": np.asarray(target_stable.point, dtype=np.float64),
        "stable_face_ids": tuple(int(i) for i in face_ids),
        "stable_margin": support_margin(welded, target_stable),
        "unstable_index": int(target_unstable.index),
        "unstable_point": np.asarray(welded.vertices[int(target_unstable.index)], dtype=np.float64),
        "up": up,
    }


def _merged_count(vertices, faces, contact_tol) -> int:
    import tempfile
    from pathlib import Path

    from bodies.mesh_radial import write_stl

    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "refined.stl")
        write_stl(path, vertices, faces)
        welded, scaled = prepare_mesh(load_triangles(path))
        groups = coplanar_face_groups(welded, face_normals(welded), scaled["contact"])
        return int(len(groups))


def _outward(point: np.ndarray, center: np.ndarray) -> np.ndarray:
    direction = point - center
    length = float(np.linalg.norm(direction))
    if length <= 1e-15:
        return np.array([0.0, 0.0, 1.0])
    return direction / length


def split_problematic_features(
    vertices: np.ndarray,
    faces: np.ndarray,
    welded,
    equilibria,
    targets: dict,
    *,
    offset: float = SPLIT_OFFSET,
    saddle_splits: int = 2,
    extra_stable_edge: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Insert points on extra stable faces, extra unstable vertices, and saddles."""
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    normals = face_normals(welded)
    center = vertices.mean(axis=0)
    target_faces = set(int(i) for i in targets["stable_face_ids"])
    target_unstable = int(targets["unstable_index"])
    added = []

    for item in equilibria:
        if item.kind != "stable":
            continue
        members = [int(i) for i in (item.merged_face_ids or (item.index,))]
        if set(members) <= target_faces:
            continue
        points = np.vstack([vertices[faces[fi]] for fi in members])
        centroid = points.mean(axis=0)
        normal = normals[members[0]]
        added.append(centroid + offset * normal)
        if extra_stable_edge:
            face = faces[members[0]]
            midpoint = 0.5 * (vertices[int(face[0])] + vertices[int(face[1])])
            added.append(midpoint + offset * normal)

    for item in equilibria:
        if item.kind != "unstable":
            continue
        if int(item.index) == target_unstable:
            continue
        point = vertices[int(item.index)]
        added.append(point + offset * _outward(point, center))

    for item in equilibria:
        if item.kind != "saddle":
            continue
        ia, ib = (int(v) for v in welded.edges[int(item.index)])
        fractions = (0.5,) if saddle_splits <= 1 else (1.0 / 3.0, 2.0 / 3.0)
        if saddle_splits >= 3:
            fractions = (0.25, 0.5, 0.75)
        for fraction in fractions:
            point = (1.0 - fraction) * vertices[ia] + fraction * vertices[ib]
            added.append(point + offset * _outward(point, center))

    if not added:
        return vertices.copy(), faces.copy()
    cloud = np.vstack([vertices, np.asarray(added, dtype=np.float64)])
    return hull_mesh(cloud)


def refine_finished_mesh(path: str, target_faces: int = TARGET_MERGED_FACES) -> dict:
    """Weld, orient, score the start, then split extra equilibria toward target_faces."""
    welded, scaled = prepared_mesh_from_stl(path)
    _volume, com = mass_properties_mesh(welded)
    normals = face_normals(welded)
    equilibria = support_equilibria(welded, com, scaled["contact"])
    targets = choose_target_equilibria(welded, com, equilibria, normals)

    candidates = []
    for saddle_splits, extra_edge in ((1, False), (2, False), (2, True), (3, False), (3, True)):
        refined_vertices, refined_faces = split_problematic_features(
            welded.vertices,
            welded.faces,
            welded,
            equilibria,
            targets,
            saddle_splits=saddle_splits,
            extra_stable_edge=extra_edge,
        )
        merged = _merged_count(refined_vertices, refined_faces, scaled["contact"])
        candidates.append((abs(merged - target_faces), merged, refined_vertices, refined_faces, saddle_splits, extra_edge))
        if FACE_BAND[0] <= merged <= FACE_BAND[1] and saddle_splits == 2 and not extra_edge:
            break

    _gap, merged, refined_vertices, refined_faces, saddle_splits, extra_edge = min(candidates, key=lambda row: row[0])
    return {
        "vertices": refined_vertices,
        "faces": refined_faces,
        "merged_faces": merged,
        "targets": targets,
        "start_equilibria": equilibria,
        "saddle_splits": saddle_splits,
        "extra_stable_edge": extra_edge,
        "com": com,
    }
