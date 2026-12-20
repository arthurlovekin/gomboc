from __future__ import annotations

import numpy as np


def face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    cross = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    return 0.5 * np.linalg.norm(cross, axis=1)


def vertex_area_weights(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    weights = np.zeros(vertices.shape[0], dtype=np.float64)
    areas = face_areas(vertices, faces)
    for face, area in zip(faces, areas):
        share = float(area) / 3.0
        weights[int(face[0])] += share
        weights[int(face[1])] += share
        weights[int(face[2])] += share
    return weights


def com_radii(vertices: np.ndarray, com: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64).reshape(3)
    return np.linalg.norm(vertices - com, axis=1)


def radius_statistics(vertices: np.ndarray, faces: np.ndarray, com: np.ndarray) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    weights = vertex_area_weights(vertices, faces)
    radii = com_radii(vertices, com)
    mask = weights > 0.0
    if not np.any(mask):
        raise ValueError("mesh has no positive-area vertices")
    used_r = radii[mask]
    used_w = weights[mask]
    min_radius = float(used_r.min())
    max_radius = float(used_r.max())
    if max_radius <= 0.0:
        raise ValueError("max radius is zero")
    mean = float(np.sum(used_w * used_r) / np.sum(used_w))
    raw_var = float(np.sum(used_w * (used_r - mean) ** 2) / np.sum(used_w))
    return {
        "min_radius": min_radius,
        "max_radius": max_radius,
        "range": (max_radius - min_radius) / max_radius,
        "variance": raw_var / (max_radius ** 2),
        "weights": weights,
        "radii": radii,
    }
