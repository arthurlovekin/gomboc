import numpy as np
from stl import mesh


def load_triangles(path: str) -> np.ndarray:
    loaded = mesh.Mesh.from_file(path)
    triangles = np.asarray(loaded.vectors, dtype=np.float64)
    if triangles.size == 0:
        raise ValueError("empty mesh")
    return triangles
