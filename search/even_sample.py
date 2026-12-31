"""Even polyhedral samples of a previously verified smooth gömböc.

The default start is an icosahedral triangulation of the certified covering-wall
helix. That body is smooth and already verified. The irregular 318-face and
324-face crease hulls are not used as starts.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull

# Covering-wall certified smooth body
# cross_helix_s0.99625_c1p0.130_b0.071882_p4m0.0079
_PHASE = np.array(
    [2.48362049, -0.64244872, 0.35893107, 0.25649812, 0.01688372, -0.01932349],
    dtype=np.float64,
)
_BETA = 0.071882
_DELTA = 0.01118
_CORRECTION_POWER = 3.9
_DELTA3 = 0.00172
_THIRD_POWER = 5.0
_P4 = -0.0079
_SCALE = 0.99625
_THETA_U = 3.90126
_POLAR_U = 1.5708
_RIDGES = (
    (0.0027, 1.15, 1, 4),
    (0.0027, -1.15, 1, 4),
    (0.0005, 0.0, 1, 5),
)

START_BODY_NAME = "cross_helix_s0.99625_c1p0.130_b0.071882_p4m0.0079"


def _harmonic_phase(polar: np.ndarray) -> np.ndarray:
    phase = _PHASE[0] * polar
    for index, coeff in enumerate(_PHASE[1:], start=1):
        phase = phase + coeff * np.sin(2.0 * index * polar)
    return phase


def _legendre_p4(polar: np.ndarray) -> np.ndarray:
    x = np.cos(polar)
    return (35.0 * x**4 - 30.0 * x**2 + 3.0) / 8.0


def verified_smooth_radius(theta, polar) -> np.ndarray:
    """Radius of the certified covering-wall helix. Polar is colatitude from +z."""
    polar = np.asarray(polar, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    psi = theta - _harmonic_phase(polar)
    sine = np.sin(polar)
    helical = (
        _BETA * sine * np.cos(psi)
        + _DELTA * np.power(sine, _CORRECTION_POWER) * np.cos(2.0 * psi)
        + _DELTA3 * np.power(sine, _THIRD_POWER) * np.cos(3.0 * psi)
    )
    radius = 1.0 + _SCALE * helical + _P4 * _legendre_p4(polar)
    for amp, slope, harmonic, power in _RIDGES:
        ridge = _THETA_U + slope * (polar - _POLAR_U)
        radius = radius + amp * np.power(sine, power) * np.cos(harmonic * (theta - ridge))
    return np.asarray(radius, dtype=np.float64)


def icosahedron() -> tuple[np.ndarray, np.ndarray]:
    t = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array(
        [
            [-1.0, t, 0.0],
            [1.0, t, 0.0],
            [-1.0, -t, 0.0],
            [1.0, -t, 0.0],
            [0.0, -1.0, t],
            [0.0, 1.0, t],
            [0.0, -1.0, -t],
            [0.0, 1.0, -t],
            [t, 0.0, -1.0],
            [t, 0.0, 1.0],
            [-t, 0.0, -1.0],
            [-t, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    faces = np.array(
        [
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ],
        dtype=np.int32,
    )
    return verts, faces


def subdivide_icosahedron(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    if subdivisions < 0:
        raise ValueError("subdivisions must be >= 0")
    vertices, faces = icosahedron()
    for _ in range(int(subdivisions)):
        vertices, faces = _subdivide_once(vertices, faces)
    return vertices, faces


def _subdivide_once(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    verts = [row.copy() for row in vertices]
    midpoint: dict[tuple[int, int], int] = {}

    def mid(i: int, j: int) -> int:
        key = (i, j) if i < j else (j, i)
        found = midpoint.get(key)
        if found is not None:
            return found
        point = vertices[i] + vertices[j]
        point = point / np.linalg.norm(point)
        index = len(verts)
        verts.append(point)
        midpoint[key] = index
        return index

    new_faces = []
    for a, b, c in faces:
        ab = mid(int(a), int(b))
        bc = mid(int(b), int(c))
        ca = mid(int(c), int(a))
        new_faces.extend(
            (
                [int(a), ab, ca],
                [int(b), bc, ab],
                [int(c), ca, bc],
                [ab, bc, ca],
            )
        )
    return np.asarray(verts, dtype=np.float64), np.asarray(new_faces, dtype=np.int32)


def directions_to_angles(directions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    directions = np.asarray(directions, dtype=np.float64)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    unit = directions / np.maximum(norms, 1e-15)
    polar = np.arccos(np.clip(unit[:, 2], -1.0, 1.0))
    theta = np.arctan2(unit[:, 1], unit[:, 0])
    return theta, polar


def sample_points_on_body(directions: np.ndarray, radius_fn=verified_smooth_radius) -> np.ndarray:
    theta, polar = directions_to_angles(directions)
    radius = np.asarray(radius_fn(theta, polar), dtype=np.float64)
    unit = np.asarray(directions, dtype=np.float64)
    unit = unit / np.linalg.norm(unit, axis=1, keepdims=True)
    return radius[:, None] * unit


def hull_mesh(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    hull = ConvexHull(points)
    used = np.unique(hull.simplices)
    remap = -np.ones(points.shape[0], dtype=np.int32)
    remap[used] = np.arange(used.shape[0], dtype=np.int32)
    vertices = points[used]
    faces = remap[np.asarray(hull.simplices, dtype=np.int32)]
    center = vertices.mean(axis=0)
    oriented = []
    for face in faces:
        tri = vertices[face]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if float(np.dot(normal, tri.mean(axis=0) - center)) < 0.0:
            face = face[[0, 2, 1]]
        oriented.append(face)
    return vertices, np.asarray(oriented, dtype=np.int32)


def even_sample_verified_body(subdivisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Coarse even triangulation of the certified smooth helix."""
    directions, _faces = subdivide_icosahedron(subdivisions)
    points = sample_points_on_body(directions)
    return hull_mesh(points)


def edge_length_cv(vertices: np.ndarray, faces: np.ndarray) -> float:
    edges = set()
    for a, b, c in faces:
        for i, j in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            edges.add((min(i, j), max(i, j)))
    lengths = np.array(
        [float(np.linalg.norm(vertices[i] - vertices[j])) for i, j in edges],
        dtype=np.float64,
    )
    mean = float(lengths.mean())
    if mean <= 0.0:
        return float("inf")
    return float(lengths.std() / mean)
