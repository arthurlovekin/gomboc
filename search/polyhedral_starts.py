"""Half-plane starts taken from known analytical or crease meshes.

The source mesh is only a shape hint. The search scores the half-plane
approximation with the current checker. A source mesh is not a certificate.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from eval.mesh_io import load_triangles
from search.halfplane import fibonacci_directions, keep_planes_active, normalize_planes

STORE_MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")

KNOWN_MESHES = (
    {
        "name": "crease_318",
        "kind": "crease",
        "path": STORE_MEDIA / "certified-318.stl",
    },
    {
        "name": "crease_364",
        "kind": "crease",
        "path": STORE_MEDIA / "certified-364.stl",
    },
    {
        "name": "analytical_mixed",
        "kind": "analytical",
        "path": STORE_MEDIA / "mixed_b0.0538_c20.023_p40.0195.stl",
    },
)

_PLANE_CACHE: dict[str, tuple[np.ndarray, np.ndarray]] = {}


def mesh_support_planes(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Convex-hull face planes of a mesh, with the hull centroid at the origin."""
    key = str(Path(path).resolve())
    cached = _PLANE_CACHE.get(key)
    if cached is not None:
        return cached
    triangles = load_triangles(str(path))
    vertices = np.unique(np.round(np.asarray(triangles, dtype=np.float64).reshape(-1, 3), 8), axis=0)
    try:
        hull = ConvexHull(vertices)
    except QhullError as exc:
        raise ValueError(f"convex hull failed for {path}: {exc}") from exc
    hull_vertices = vertices[hull.vertices]
    interior = hull_vertices.mean(axis=0)
    normals = []
    offsets = []
    for simplex in hull.simplices:
        tri = vertices[simplex]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        length = float(np.linalg.norm(normal))
        if length <= 1e-15:
            continue
        normal = normal / length
        if float(np.dot(normal, tri.mean(axis=0) - interior)) < 0.0:
            normal = -normal
        normals.append(normal)
        offsets.append(float(np.dot(normal, tri[0] - interior)))
    if len(normals) < 4:
        raise ValueError(f"mesh hull has too few faces: {path}")
    unit, scaled = normalize_planes(np.asarray(normals), np.asarray(offsets))
    # Merge coplanar duplicates with a hashed key. A nested scan is too slow
    # on a dense analytical mesh.
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    for index, (normal, offset) in enumerate(zip(unit, scaled)):
        if offset <= 1e-6:
            continue
        key = (
            int(round(float(normal[0]) * 200.0)),
            int(round(float(normal[1]) * 200.0)),
            int(round(float(normal[2]) * 200.0)),
            int(round(float(offset) * 200.0)),
        )
        buckets.setdefault(key, []).append(index)
    keep_n = []
    keep_d = []
    for members in buckets.values():
        normal = unit[members].mean(axis=0)
        length = float(np.linalg.norm(normal))
        if length <= 1e-15:
            continue
        keep_n.append(normal / length)
        keep_d.append(float(np.mean(scaled[members])))
    planes = (np.asarray(keep_n, dtype=np.float64), np.asarray(keep_d, dtype=np.float64))
    _PLANE_CACHE[key] = planes
    return planes


def approximate_planes(
    source_normals: np.ndarray,
    source_offsets: np.ndarray,
    n_planes: int,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Reduce or extend a plane set to `n_planes`, then keep those planes active."""
    rng = np.random.default_rng() if rng is None else rng
    n_planes = max(int(n_planes), 6)
    source_normals, source_offsets = normalize_planes(source_normals, source_offsets)
    if source_normals.shape[0] == n_planes:
        normals, offsets = source_normals, source_offsets
    elif source_normals.shape[0] > n_planes:
        directions = fibonacci_directions(n_planes)
        # Spin the bins so two starts from the same mesh are not identical.
        axis = rng.normal(size=3)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-15)
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        directions = _rotate(directions, axis, angle)
        bins: list[list[int]] = [[] for _ in range(n_planes)]
        assign = np.argmax(source_normals @ directions.T, axis=1)
        for index, bucket in enumerate(assign):
            bins[int(bucket)].append(index)
        normals = []
        offsets = []
        for bucket, direction in zip(bins, directions):
            if bucket:
                normal = source_normals[bucket].mean(axis=0)
                length = float(np.linalg.norm(normal))
                normal = direction if length <= 1e-15 else normal / length
                offset = float(np.max(source_offsets[bucket]))
            else:
                normal = direction
                offset = float(np.max(source_offsets))
            normals.append(normal)
            offsets.append(max(offset, 1e-3))
        normals, offsets = normalize_planes(np.asarray(normals), np.asarray(offsets))
    else:
        extra = n_planes - source_normals.shape[0]
        extra_n = fibonacci_directions(extra)
        extra_n = extra_n + rng.normal(scale=0.04, size=extra_n.shape)
        extra_n, _ = normalize_planes(extra_n, np.ones(extra))
        # Start outside the source hull. keep_planes_active then cuts a face.
        extra_d = np.full(extra, float(np.max(source_offsets)) * 1.5 + 0.5, dtype=np.float64)
        normals = np.vstack([source_normals, extra_n])
        offsets = np.concatenate([source_offsets, extra_d])
        normals, offsets = normalize_planes(normals, offsets)
    scale = float(np.median(offsets))
    if scale > 0.0:
        offsets = offsets / scale
    normals = normals + rng.normal(scale=0.015, size=normals.shape)
    normals, offsets = normalize_planes(normals, offsets)
    return keep_planes_active(normals, offsets)


def known_mesh_starts(n_planes: int, rng: np.random.Generator) -> list[tuple[str, np.ndarray, np.ndarray]]:
    starts = []
    for spec in KNOWN_MESHES:
        path = Path(spec["path"])
        if not path.is_file():
            continue
        try:
            source_n, source_d = mesh_support_planes(path)
            normals, offsets = approximate_planes(source_n, source_d, n_planes, rng=rng)
        except Exception:
            continue
        starts.append((str(spec["name"]), normals, offsets))
    return starts


def _rotate(vectors: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-15)
    vectors = np.asarray(vectors, dtype=np.float64)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    cross = np.cross(axis, vectors)
    dot = vectors @ axis
    return vectors * cos_a + cross * sin_a + np.outer(dot, axis) * (1.0 - cos_a)
