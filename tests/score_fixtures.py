from __future__ import annotations

import copy
import numpy as np


def mesh_volume_com(vertices: np.ndarray, faces: np.ndarray):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    volume = 0.0
    com = np.zeros(3, dtype=np.float64)
    for face in faces:
        a, b, c = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        tet = float(np.dot(a, np.cross(b, c))) / 6.0
        volume += tet
        com += tet * (a + b + c) / 4.0
    if volume < 0.0:
        volume = -volume
        com = -com
    if volume == 0.0:
        raise ValueError("zero volume")
    com /= volume
    return float(volume), com.astype(np.float64)


def octahedron(stretch_x: float = 1.0):
    sx = float(stretch_x)
    vertices = np.array(
        [
            [sx, 0.0, 0.0],
            [-sx, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def dented_mesh():
    vertices, faces = octahedron()
    dent = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    vertices = np.vstack([vertices, dent])
    new_faces = []
    for face in faces:
        if [int(face[0]), int(face[1]), int(face[2])] == [0, 2, 4]:
            new_faces.extend([[0, 2, 6], [2, 4, 6], [4, 0, 6]])
        else:
            new_faces.append([int(face[0]), int(face[1]), int(face[2])])
    return vertices, np.asarray(new_faces, dtype=np.int32)


def asymmetric_mesh():
    vertices, faces = octahedron(stretch_x=1.2)
    vertices = vertices.copy()
    vertices[2] = np.array([0.15, 1.0, 0.05], dtype=np.float64)
    return vertices, faces


def _base_report(vertices, faces, passed: bool):
    volume, com = mesh_volume_com(vertices, faces)
    vertices = np.asarray(vertices, dtype=np.float64)
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    diag = float(np.linalg.norm(extent))
    stable_point = vertices[1]
    unstable_point = vertices[0]
    report = {
        "path": "fixture",
        "passed": bool(passed),
        "reasons": [] if passed else ["fixture fail"],
        "convex": True,
        "watertight": True,
        "volume": volume,
        "com": com.tolist(),
        "raw_contacts": [
            {
                "kind": "vertex",
                "index": 1,
                "point": stable_point.tolist(),
                "degenerate": False,
                "type": "stable",
            },
            {
                "kind": "vertex",
                "index": 0,
                "point": unstable_point.tolist(),
                "degenerate": False,
                "type": "unstable",
            },
        ],
        "clustered_equilibria": [
            {
                "type": "stable",
                "mixed": False,
                "representative": stable_point.tolist(),
                "member_count": 1,
                "height": 0.40,
                "member_indices": [0],
            },
            {
                "type": "unstable",
                "mixed": False,
                "representative": unstable_point.tolist(),
                "member_count": 1,
                "height": 0.70,
                "member_indices": [1],
            },
        ],
        "tolerances": {
            "weld": 1e-9 * diag,
            "contact": 1e-8 * diag,
            "height": 1e-10 * diag,
            "cluster_scale": 2.0,
            "cluster_radius": 0.1,
        },
        "warnings": [],
        "resolution": {
            "stable": True,
            "history": [
                {"n_polar": 64, "n_azimuth": 128, "S": 1, "U": 1},
                {"n_polar": 128, "n_azimuth": 256, "S": 1, "U": 1},
                {"n_polar": 256, "n_azimuth": 512, "S": 1, "U": 1},
            ],
        },
    }
    return report


def passing_report(vertices, faces, **overrides):
    report = _base_report(vertices, faces, passed=True)
    report.update(copy.deepcopy(overrides))
    return report


def failing_report(vertices, faces, **overrides):
    report = _base_report(vertices, faces, passed=False)
    report.update(copy.deepcopy(overrides))
    return report
