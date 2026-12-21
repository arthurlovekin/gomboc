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
    share = areas / 3.0
    np.add.at(weights, faces.reshape(-1), np.repeat(share, 3))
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


def bounding_box_diagonal(vertices: np.ndarray) -> float:
    vertices = np.asarray(vertices, dtype=np.float64)
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    return float(np.linalg.norm(extent))


def body_size_from_volume(volume: float) -> float:
    volume = float(volume)
    if volume <= 0.0:
        raise ValueError("volume must be positive")
    return float(volume ** (1.0 / 3.0))


def outward_face_normals(vertices: np.ndarray, faces: np.ndarray, com: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    com = np.asarray(com, dtype=np.float64).reshape(3)
    normals = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths == 0.0, 1.0, lengths)
    normals = normals / lengths
    inward = np.sum(normals * (com - vertices[faces[:, 0]]), axis=1)
    normals[inward > 0.0] *= -1.0
    return normals.astype(np.float64)


def _convexity_roundoff(vertices: np.ndarray) -> float:
    scale = 1.0
    if vertices.size:
        scale = max(
            scale,
            float(np.max(np.abs(vertices))),
            bounding_box_diagonal(vertices),
        )
    return 256.0 * float(np.finfo(np.float64).eps) * scale * scale


def _approx_face_maxima(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    chunk: int = 256,
) -> np.ndarray:
    maxima = np.empty(faces.shape[0], dtype=np.float64)
    for start in range(0, faces.shape[0], chunk):
        stop = min(start + chunk, faces.shape[0])
        face_normals = normals[start:stop]
        origins = vertices[faces[start:stop, 0]]
        dots = vertices @ face_normals.T
        offsets = np.sum(origins * face_normals, axis=1)
        maxima[start:stop] = np.max(dots, axis=0) - offsets
    return maxima


def _exact_face_max_out(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray,
    face_index: int,
) -> float:
    origin = vertices[int(faces[face_index, 0])]
    signed = (vertices - origin) @ normals[face_index]
    return float(np.max(signed))


def convexity_violation(
    vertices: np.ndarray,
    faces: np.ndarray,
    com: np.ndarray,
    body_size: float,
    contact_tol: float,
) -> float:
    if body_size <= 0.0:
        return 1e9
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    normals = outward_face_normals(vertices, faces, com)
    eps = _convexity_roundoff(vertices)
    approx = _approx_face_maxima(vertices, faces, normals)
    approx_max = float(np.max(approx)) if approx.size else 0.0
    if approx_max + eps <= float(contact_tol):
        return 0.0
    max_out = 0.0
    for face_index in np.argsort(-approx):
        if float(approx[int(face_index)]) + eps < max_out:
            break
        local = _exact_face_max_out(vertices, faces, normals, int(face_index))
        if local > max_out:
            max_out = local
    if max_out <= float(contact_tol):
        return 0.0
    return float(max_out) / float(body_size)


def _counts(report: dict) -> tuple[int, int, int]:
    clusters = report.get("clustered_equilibria") or []
    stable = sum(1 for c in clusters if c.get("type") == "stable")
    unstable = sum(1 for c in clusters if c.get("type") == "unstable")
    saddle = sum(1 for c in clusters if c.get("type") == "saddle")
    return int(stable), int(unstable), int(saddle)


def _checksum(stable: int, saddle: int, unstable: int) -> int:
    return int(stable) - int(saddle) + int(unstable)


def _contact_tol(report: dict, vertices: np.ndarray) -> float:
    tolerances = report.get("tolerances") or {}
    if tolerances.get("contact") is not None:
        return float(tolerances["contact"])
    return 1e-8 * bounding_box_diagonal(vertices)


def _equilibria_degenerate(report: dict) -> bool:
    clusters = report.get("clustered_equilibria") or []
    raw = report.get("raw_contacts") or []
    required = [c for c in clusters if c.get("type") in ("stable", "unstable")]
    if len(required) != 2:
        return False
    for cluster in required:
        indices = cluster.get("member_indices")
        if indices is None:
            return True
        for idx in indices:
            if int(idx) < 0 or int(idx) >= len(raw):
                return True
            if bool(raw[int(idx)].get("degenerate")):
                return True
    return False


def hard_fail_reasons(report, vertices, faces, violation: float, radius_stats_ok=None) -> list[str]:
    reasons = []
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    volume = report.get("volume")
    com = report.get("com")
    if (
        vertices.size == 0
        or faces.size == 0
        or com is None
        or volume is None
        or float(volume) <= 0.0
    ):
        reasons.append("unusable mesh or report")
        return reasons
    if report.get("passed") is not True:
        reasons.append("uncertified")
    if report.get("watertight") is not True:
        reasons.append("not watertight")
    if report.get("convex") is not True or float(violation) > 0.0:
        reasons.append("non-convex")
    clusters = report.get("clustered_equilibria")
    if not clusters:
        reasons.append("equilibrium counts")
        stable = unstable = saddle = 0
    else:
        stable, unstable, saddle = _counts(report)
        if stable != 1 or unstable != 1 or saddle != 0:
            reasons.append("equilibrium counts")
    checksum = _checksum(stable, saddle, unstable)
    if checksum != 2:
        reasons.append("checksum")
    if saddle > 0:
        reasons.append("saddle")
    if _equilibria_degenerate(report):
        reasons.append("degenerate equilibrium contact")
    resolution = report.get("resolution")
    if not isinstance(resolution, dict) or resolution.get("stable") is not True:
        reasons.append("resolution")
    if radius_stats_ok is None:
        try:
            radius_statistics(vertices, faces, com)
        except Exception:
            reasons.append("radius statistics")
    elif not radius_stats_ok:
        reasons.append("radius statistics")
    return reasons


def residual_components(report: dict, violation: float) -> dict:
    clusters = report.get("clustered_equilibria")
    if not clusters:
        equilibrium_error = 2.0
    else:
        stable, unstable, saddle = _counts(report)
        equilibrium_error = float(abs(stable - 1) + abs(unstable - 1) + saddle)
    resolution = report.get("resolution")
    if not isinstance(resolution, dict) or resolution.get("stable") is not True:
        history = []
        if isinstance(resolution, dict):
            history = list(resolution.get("history") or [])
        if not history:
            resolution_error = 1.0
        else:
            last = history[-1]
            resolution_error = 1.0
            for row in history:
                resolution_error += abs(int(row.get("S", 0)) - int(last.get("S", 0)))
                resolution_error += abs(int(row.get("U", 0)) - int(last.get("U", 0)))
    else:
        resolution_error = 0.0
    return {
        "convexity_violation": float(violation),
        "equilibrium_error": float(equilibrium_error),
        "resolution_error": float(resolution_error),
    }


def _build_kdtree(vertices: np.ndarray, indices: np.ndarray, depth: int = 0, leaf: int = 16):
    if indices.shape[0] <= leaf:
        return ("leaf", np.asarray(indices, dtype=np.int32))
    axis = depth % 3
    order = np.argsort(vertices[indices, axis], kind="mergesort")
    ordered = np.asarray(indices, dtype=np.int32)[order]
    mid = ordered.shape[0] // 2
    split = float(vertices[int(ordered[mid]), axis])
    return (
        "node",
        axis,
        split,
        _build_kdtree(vertices, ordered[:mid], depth + 1, leaf),
        _build_kdtree(vertices, ordered[mid:], depth + 1, leaf),
    )


def _nearest_kdtree(vertices: np.ndarray, point: np.ndarray, node, best: float) -> float:
    kind = node[0]
    if kind == "leaf":
        dist = float(np.min(np.linalg.norm(vertices[node[1]] - point, axis=1)))
        return dist if dist < best else best
    axis = node[1]
    diff = float(point[axis]) - node[2]
    first, second = (node[3], node[4]) if diff <= 0.0 else (node[4], node[3])
    best = _nearest_kdtree(vertices, point, first, best)
    if abs(diff) <= best:
        best = _nearest_kdtree(vertices, point, second, best)
    return best


def _reflection_mismatch(
    vertices: np.ndarray,
    reflected: np.ndarray,
    tree,
    abort_above: float | None,
) -> float | None:
    mismatch = 0.0
    for point in reflected:
        dist = _nearest_kdtree(vertices, point, tree, np.inf)
        if dist > mismatch:
            mismatch = dist
        if abort_above is not None and mismatch > abort_above:
            return None
    return mismatch


def mirror_symmetry(vertices: np.ndarray, com: np.ndarray) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64).reshape(3)
    diag = bounding_box_diagonal(vertices)
    tol = 1e-6 * diag
    centered = vertices - com
    cov = centered.T @ centered
    _evals, evecs = np.linalg.eigh(cov)
    candidates = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]
    for i in range(3):
        candidates.append(np.asarray(evecs[:, i], dtype=np.float64))

    tree = _build_kdtree(vertices, np.arange(vertices.shape[0], dtype=np.int32))
    best_mismatch = None
    best_normal = None
    for raw in candidates:
        norm = float(np.linalg.norm(raw))
        if norm == 0.0:
            continue
        normal = raw / norm
        offsets = centered @ normal
        reflected = vertices - 2.0 * offsets[:, None] * normal[None, :]
        mismatch = _reflection_mismatch(vertices, reflected, tree, best_mismatch)
        if mismatch is None:
            continue
        if best_mismatch is None or mismatch < best_mismatch:
            best_mismatch = mismatch
            best_normal = normal
        if best_mismatch == 0.0:
            break

    detected = best_mismatch is not None and best_mismatch <= tol
    return {
        "detected": bool(detected),
        "plane_normal": best_normal.tolist() if detected else None,
        "max_mismatch": float(best_mismatch if best_mismatch is not None else 1e9),
    }


def _height_gap(report: dict):
    clusters = report.get("clustered_equilibria") or []
    stable = [c for c in clusters if c.get("type") == "stable"]
    unstable = [c for c in clusters if c.get("type") == "unstable"]
    if len(stable) != 1 or len(unstable) != 1:
        return None
    if stable[0].get("height") is None or unstable[0].get("height") is None:
        return None
    return abs(float(unstable[0]["height"]) - float(stable[0]["height"]))


def score_body(report: dict, vertices, faces) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    com = report.get("com")
    volume = report.get("volume")
    body_size = None
    stats = None
    radius_stats_ok = None
    violation = 1e9
    mirror = {
        "detected": False,
        "plane_normal": None,
        "max_mismatch": 1e9,
    }
    if com is not None and vertices.size:
        com_arr = np.asarray(com, dtype=np.float64).reshape(3)
        try:
            mirror = mirror_symmetry(vertices, com_arr)
        except Exception:
            pass
        if volume is not None and float(volume) > 0.0 and faces.size:
            body_size = body_size_from_volume(float(volume))
            violation = convexity_violation(
                vertices,
                faces,
                com_arr,
                body_size,
                _contact_tol(report, vertices),
            )
            try:
                stats = radius_statistics(vertices, faces, com_arr)
                radius_stats_ok = True
            except Exception:
                stats = None
                radius_stats_ok = False

    reasons = hard_fail_reasons(report, vertices, faces, violation, radius_stats_ok)
    residual = residual_components(report, violation)
    clusters = report.get("clustered_equilibria") or []
    if clusters:
        stable, unstable, saddle = _counts(report)
        checksum = _checksum(stable, saddle, unstable)
    else:
        stable = unstable = saddle = 0
        checksum = None
    certified = len(reasons) == 0
    height_gap = _height_gap(report)
    range_value = None if stats is None else float(stats["range"])
    variance_value = None if stats is None else float(stats["variance"])
    height_bar = None if body_size is None else 0.01 * body_size
    solved = bool(
        certified
        and range_value is not None
        and range_value >= 0.10
        and height_gap is not None
        and height_bar is not None
        and (
            height_gap >= height_bar
            or abs(height_gap - height_bar) <= 1e-12 * max(abs(height_bar), 1.0)
        )
    )
    if certified:
        rank_key = (1, range_value, variance_value)
    else:
        rank_key = (
            0,
            -residual["convexity_violation"],
            -residual["equilibrium_error"],
            -residual["resolution_error"],
        )
    return {
        "certified": certified,
        "hard_fail": not certified,
        "reasons": reasons,
        "range": range_value,
        "variance": variance_value,
        "min_radius": None if stats is None else float(stats["min_radius"]),
        "max_radius": None if stats is None else float(stats["max_radius"]),
        "body_size": body_size,
        "height_gap": height_gap,
        "solved": solved,
        "convexity_violation": residual["convexity_violation"],
        "equilibrium_error": residual["equilibrium_error"],
        "resolution_error": residual["resolution_error"],
        "mirror_symmetry": mirror,
        "rank_key": rank_key,
        "S": int(stable),
        "U": int(unstable),
        "n_saddle": int(saddle),
        "checksum": checksum,
    }


def ranks_above(left: dict, right: dict) -> bool:
    return tuple(left["rank_key"]) > tuple(right["rank_key"])





