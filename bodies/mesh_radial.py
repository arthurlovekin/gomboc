from __future__ import annotations

import numpy as np


def _omitted_on_inward_side(vertices, i0, i1, i2, omitted) -> bool:
    p0 = vertices[i0]
    normal = np.cross(vertices[i1] - p0, vertices[i2] - p0)
    return float(np.dot(normal, vertices[omitted] - p0)) <= 0.0


def _quad_split_is_locally_convex(vertices, tri0, omit0, tri1, omit1) -> bool:
    return _omitted_on_inward_side(vertices, *tri0, omit0) and _omitted_on_inward_side(
        vertices, *tri1, omit1
    )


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
            # Current diagonal a-d: [a, b, d] omits c, [a, d, c] omits b.
            # Other diagonal b-c: [a, b, c] omits d, [b, d, c] omits a.
            # Both windings stay outward, matching the pole fans.
            current_ok = _quad_split_is_locally_convex(
                vertices, (a, b, d), c, (a, d, c), b
            )
            other_ok = _quad_split_is_locally_convex(
                vertices, (a, b, c), d, (b, d, c), a
            )
            if current_ok or not other_ok:
                faces.append([a, b, d])
                faces.append([a, d, c])
            else:
                faces.append([a, b, c])
                faces.append([b, d, c])
    last = 1 + (n_rings - 1) * n_azimuth
    for j in range(n_azimuth):
        a = last + j
        b = last + (j + 1) % n_azimuth
        faces.append([north_i, a, b])

    return vertices, np.asarray(faces, dtype=np.int32)


def write_stl(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    # ASCII STL can carry float64 text; numpy-stl Mesh.dtype stores float32
    # and its ASCII writer formats vertices with {:f} (6 decimal places).
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces)
    with open(path, "w", encoding="ascii", newline="\n") as handle:
        handle.write("solid mesh\n")
        for face in faces:
            tri = vertices[np.asarray(face, dtype=np.int32)]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            length = float(np.linalg.norm(normal))
            if length > 0.0:
                normal = normal / length
            handle.write(
                "facet normal {:.17g} {:.17g} {:.17g}\n".format(
                    float(normal[0]), float(normal[1]), float(normal[2])
                )
            )
            handle.write("  outer loop\n")
            for vertex in tri:
                handle.write(
                    "    vertex {:.17g} {:.17g} {:.17g}\n".format(
                        float(vertex[0]), float(vertex[1]), float(vertex[2])
                    )
                )
            handle.write("  endloop\n")
            handle.write("endfacet\n")
        handle.write("endsolid mesh\n")
