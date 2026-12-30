"""Half-plane intersection to a welded-ready triangle mesh.

A candidate solid is the set of points that satisfy every inequality
`n_i · x <= d_i`. The checker scores the hull mesh of that intersection.
A redundant plane does not add a face.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError

MIN_OFFSET = 1e-4
MIN_VERTICES = 4


def normalize_planes(normals: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    normals = np.asarray(normals, dtype=np.float64)
    offsets = np.asarray(offsets, dtype=np.float64).reshape(-1)
    if normals.ndim != 2 or normals.shape[1] != 3:
        raise ValueError("normals must have shape (n, 3)")
    if offsets.shape[0] != normals.shape[0]:
        raise ValueError("one offset per normal")
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    if np.any(lengths <= 1e-15):
        raise ValueError("plane normal has zero length")
    unit = normals / lengths
    scaled = offsets / lengths.reshape(-1)
    return unit, scaled


def planes_from_vector(x: np.ndarray, n_planes: int) -> tuple[np.ndarray, np.ndarray]:
    """Unpack `[n0x, n0y, n0z, ..., d0, d1, ...]` into unit normals and offsets."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    expected = 4 * int(n_planes)
    if x.size != expected:
        raise ValueError(f"expected {expected} parameters, got {x.size}")
    normals = x[: 3 * n_planes].reshape(n_planes, 3)
    offsets = x[3 * n_planes :]
    return normalize_planes(normals, offsets)


def vector_from_planes(normals: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    unit, scaled = normalize_planes(normals, offsets)
    return np.concatenate([unit.reshape(-1), scaled.reshape(-1)])


def _orient_hull_faces(vertices: np.ndarray, faces: np.ndarray, interior: np.ndarray) -> np.ndarray:
    oriented = []
    for face in faces:
        tri = vertices[face]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if float(np.dot(normal, tri.mean(axis=0) - interior)) < 0.0:
            face = face[[0, 2, 1]]
        oriented.append(face)
    return np.asarray(oriented, dtype=np.int32)


def halfplane_intersection(
    normals: np.ndarray,
    offsets: np.ndarray,
    interior: np.ndarray | None = None,
) -> np.ndarray:
    """Return intersection vertices, or raise ValueError if the solid is not usable."""
    unit, scaled = normalize_planes(normals, offsets)
    if interior is None:
        interior = np.zeros(3, dtype=np.float64)
    else:
        interior = np.asarray(interior, dtype=np.float64).reshape(3)
    slack = scaled - unit @ interior
    if np.any(slack <= MIN_OFFSET):
        raise ValueError("interior point is not strictly inside every half-plane")
    halfspaces = np.column_stack([unit, -(unit @ interior + slack)])
    try:
        with np.errstate(divide="ignore", invalid="ignore"):
            intersection = HalfspaceIntersection(halfspaces, interior)
    except (QhullError, ValueError) as exc:
        raise ValueError(f"half-plane intersection failed: {exc}") from exc
    vertices = np.asarray(intersection.intersections, dtype=np.float64)
    if vertices.shape[0] < MIN_VERTICES:
        raise ValueError("intersection has fewer than 4 vertices")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("intersection vertices are not finite")
    extent = float(np.max(np.linalg.norm(vertices - interior, axis=1)))
    if not np.isfinite(extent) or extent > 25.0:
        raise ValueError("intersection is unbounded or extremely elongated")
    return vertices


def halfplane_mesh(
    normals: np.ndarray,
    offsets: np.ndarray,
    interior: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the convex hull of a bounded half-plane intersection."""
    if interior is None:
        interior = np.zeros(3, dtype=np.float64)
    else:
        interior = np.asarray(interior, dtype=np.float64).reshape(3)
    vertices = halfplane_intersection(normals, offsets, interior)
    try:
        hull = ConvexHull(vertices)
    except QhullError as exc:
        raise ValueError(f"convex hull failed: {exc}") from exc
    if float(hull.volume) <= 0.0:
        raise ValueError("intersection has empty interior")
    used = np.unique(hull.simplices)
    if used.size < MIN_VERTICES:
        raise ValueError("hull has fewer than 4 vertices")
    faces = _orient_hull_faces(vertices, np.asarray(hull.simplices, dtype=np.int32), interior)
    return vertices, faces


def active_plane_mask(
    vertices: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
    tol: float = 1e-8,
) -> np.ndarray:
    """True for planes that contain at least three hull vertices."""
    unit, scaled = normalize_planes(normals, offsets)
    vertices = np.asarray(vertices, dtype=np.float64)
    hits = np.abs(vertices @ unit.T - scaled) <= tol
    return hits.sum(axis=0) >= 3


def support_offset(vertices: np.ndarray, normal: np.ndarray) -> float:
    unit = np.asarray(normal, dtype=np.float64)
    unit = unit / max(float(np.linalg.norm(unit)), 1e-15)
    return float(np.max(np.asarray(vertices, dtype=np.float64) @ unit))


def activate_planes(
    normals: np.ndarray,
    offsets: np.ndarray,
    cut: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Pull separated planes inward until they cut a face of the current hull.

    A strictly separated plane does not change the solid. Setting its offset
    just inside the current support makes it an active face, which is how the
    search reaches a scheduled merged-face count.
    """
    unit, scaled = normalize_planes(normals, offsets)
    try:
        vertices = halfplane_intersection(unit, scaled)
    except ValueError:
        return unit, scaled
    scaled = scaled.copy()
    for _ in range(3):
        changed = False
        for i in range(unit.shape[0]):
            support = support_offset(vertices, unit[i])
            if scaled[i] > support + 1e-9:
                scaled[i] = max(MIN_OFFSET * 10.0, support - abs(cut) * max(support, 1e-3))
                changed = True
        if not changed:
            break
        try:
            vertices = halfplane_intersection(unit, scaled)
        except ValueError:
            return unit, scaled
    return unit, scaled


def _pull_separated(
    normals: np.ndarray,
    offsets: np.ndarray,
    cut: float,
    rounds: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pull separated planes in with a small cut, keeping the best active set."""
    unit = np.asarray(normals, dtype=np.float64).copy()
    scaled = np.asarray(offsets, dtype=np.float64).copy()
    best_active = -1
    best = (unit.copy(), scaled.copy())
    vertices = None
    mask = None
    for _ in range(max(1, int(rounds))):
        vertices = halfplane_intersection(unit, scaled)
        mask = active_plane_mask(vertices, unit, scaled)
        active = int(mask.sum())
        if active > best_active:
            best_active = active
            best = (unit.copy(), scaled.copy())
        nxt = scaled.copy()
        changed = 0
        for i in range(unit.shape[0]):
            support = support_offset(vertices, unit[i])
            if nxt[i] > support + 1e-9:
                nxt[i] = max(MIN_OFFSET * 10.0, support - abs(cut) * max(support, 1e-3))
                changed += 1
        if changed == 0:
            break
        scaled = nxt
    unit, scaled = best
    vertices = halfplane_intersection(unit, scaled)
    mask = active_plane_mask(vertices, unit, scaled)
    return unit, scaled, vertices, mask


def _gap_directions(active_normals: np.ndarray, count: int) -> np.ndarray:
    """Directions that are not already used by an active face."""
    count = int(count)
    samples = fibonacci_directions(max(64, 4 * count))
    # A second interleaved set fills gaps the first lattice leaves open.
    extra = fibonacci_directions(max(64, 4 * count))
    extra = extra[:, [1, 2, 0]]
    samples = np.vstack([samples, extra])
    if active_normals.size == 0:
        return samples[:count]
    score = np.min(1.0 - np.abs(samples @ np.asarray(active_normals, dtype=np.float64).T), axis=1)
    order = np.argsort(-score)
    chosen = []
    for index in order:
        direction = samples[int(index)]
        if chosen and max(abs(float(np.dot(direction, prev))) for prev in chosen) > 0.98:
            continue
        chosen.append(direction)
        if len(chosen) == count:
            break
    while len(chosen) < count:
        chosen.append(samples[len(chosen) % samples.shape[0]])
    return np.asarray(chosen, dtype=np.float64)


def keep_planes_active(
    normals: np.ndarray,
    offsets: np.ndarray,
    cut: float = 1e-4,
    rounds: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep every requested plane on the hull.

    A large inward cut knocks neighboring faces off the hull, so separated
    planes are pulled in with a small cut. A plane that still does not support
    a face is replaced by a direction in a gap between the current faces.
    """
    unit, scaled = normalize_planes(normals, offsets)
    try:
        unit, scaled, vertices, mask = _pull_separated(unit, scaled, cut=cut)
    except ValueError:
        return activate_planes(normals, offsets)
    best_active = int(mask.sum())
    best = (unit.copy(), scaled.copy())
    for _ in range(max(1, int(rounds))):
        if best_active == unit.shape[0]:
            break
        inactive = np.flatnonzero(~mask)
        directions = _gap_directions(unit[mask], int(inactive.size))
        trial_n = unit.copy()
        trial_d = scaled.copy()
        for direction, index in zip(directions, inactive):
            index = int(index)
            trial_n[index] = direction
            support = support_offset(vertices, direction)
            trial_d[index] = max(MIN_OFFSET * 10.0, support - abs(cut) * max(support, 1e-3))
        try:
            trial_n, trial_d, vertices_trial, mask_trial = _pull_separated(trial_n, trial_d, cut=cut)
        except ValueError:
            cut *= 0.5
            continue
        active = int(mask_trial.sum())
        if active > best_active:
            unit, scaled, vertices, mask = trial_n, trial_d, vertices_trial, mask_trial
            best_active = active
            best = (unit.copy(), scaled.copy())
        else:
            cut *= 0.5
    return best


def drop_redundant_planes(
    normals: np.ndarray,
    offsets: np.ndarray,
    vertices: np.ndarray,
    tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    mask = active_plane_mask(vertices, normals, offsets, tol=tol)
    if int(mask.sum()) < 4:
        return np.asarray(normals, dtype=np.float64), np.asarray(offsets, dtype=np.float64)
    return np.asarray(normals, dtype=np.float64)[mask], np.asarray(offsets, dtype=np.float64)[mask]


def cube_planes(half_extent: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    s = float(half_extent)
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    offsets = np.full(6, s, dtype=np.float64)
    return normals, offsets


def tetrahedron_planes() -> tuple[np.ndarray, np.ndarray]:
    normals = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0, -1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
        ],
        dtype=np.float64,
    )
    offsets = np.ones(4, dtype=np.float64)
    return normals, offsets


def fibonacci_directions(n: int) -> np.ndarray:
    n = int(n)
    if n < 1:
        raise ValueError("need at least one direction")
    i = np.arange(n, dtype=np.float64)
    golden = np.pi * (3.0 - np.sqrt(5.0))
    z = 1.0 - 2.0 * (i + 0.5) / n
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = golden * i
    return np.column_stack([radius * np.cos(theta), radius * np.sin(theta), z])


def spherical_planes(n_planes: int, radius: float = 1.0, jitter: float = 0.0, rng=None) -> tuple[np.ndarray, np.ndarray]:
    normals = fibonacci_directions(n_planes)
    if jitter > 0.0:
        rng = np.random.default_rng() if rng is None else rng
        normals = normals + rng.normal(scale=jitter, size=normals.shape)
    offsets = np.full(n_planes, float(radius), dtype=np.float64)
    return normalize_planes(normals, offsets)


def stretched_planes(
    n_planes: int,
    stretch: np.ndarray | None = None,
    rng=None,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng() if rng is None else rng
    normals, offsets = spherical_planes(n_planes, radius=1.0, jitter=0.08, rng=rng)
    if stretch is None:
        stretch = np.array([1.8, 0.7, 0.55], dtype=np.float64)
    stretch = np.asarray(stretch, dtype=np.float64).reshape(3)
    # Stretch the dual support: a longer axis needs a larger offset along that axis.
    warped = normals * stretch
    return normalize_planes(warped, offsets)


def random_planes(
    n_planes: int,
    rng=None,
    offset_low: float = 0.55,
    offset_high: float = 1.45,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng() if rng is None else rng
    normals = rng.normal(size=(n_planes, 3))
    offsets = rng.uniform(offset_low, offset_high, size=n_planes)
    return normalize_planes(normals, offsets)
