from __future__ import annotations

import numpy as np
from stl import mesh


def mesh_radial(radius_fn, n_polar: int, n_azimuth: int):
    if n_polar < 3 or n_azimuth < 3:
        raise ValueError("n_polar and n_azimuth must be at least 3")

    phi = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_polar, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False, dtype=np.float64)

    south = np.array([[0.0, 0.0, -float(radius_fn(np.array([0.0]), np.array([-0.5 * np.pi]))[0])]], dtype=np.float64)
    north = np.array([[0.0, 0.0, float(radius_fn(np.array([0.0]), np.array([0.5 * np.pi]))[0])]], dtype=np.float64)

    rings = []
    for p in phi[1:-1]:
        th = theta
        ph = np.full_like(th, p)
        r = np.asarray(radius_fn(th, ph), dtype=np.float64)
        x = r * np.cos(p) * np.cos(th)
        y = r * np.cos(p) * np.sin(th)
        z = r * np.sin(p) * np.ones_like(th)
        rings.append(np.column_stack([x, y, z]))

    vertices = np.vstack([south, *rings, north]).astype(np.float64)
    south_i = 0
    north_i = vertices.shape[0] - 1
    n_rings = n_polar - 2

    faces = []
    for j in range(n_azimuth):
        a = 1 + j
        b = 1 + (j + 1) % n_azimuth
        faces.append([south_i, b, a])
    for i in range(n_rings - 1):
        base0 = 1 + i * n_azimuth
        base1 = 1 + (i + 1) * n_azimuth
        for j in range(n_azimuth):
            a = base0 + j
            b = base0 + (j + 1) % n_azimuth
            c = base1 + j
            d = base1 + (j + 1) % n_azimuth
            faces.append([a, b, d])
            faces.append([a, d, c])
    last = 1 + (n_rings - 1) * n_azimuth
    for j in range(n_azimuth):
        a = last + j
        b = last + (j + 1) % n_azimuth
        faces.append([north_i, a, b])

    return vertices, np.asarray(faces, dtype=np.int32)


def write_stl(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    data = np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype)
    for i, face in enumerate(faces):
        data["vectors"][i] = vertices[face]
    mesh.Mesh(data, remove_empty_areas=False).save(path)
