"""Score a half-plane mesh with the develop polyhedral checker.

The certificate is `eval.validator.validate_stl`. Face count is the number of
coplanar-merged groups after `prepare_mesh`. Radius range comes from
`eval.score.score_mesh` and the validation center of mass.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bodies.mesh_radial import write_stl
from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.score import RANGE_BAR, score_mesh
from eval.support import (
    _outer_boundary_distance,
    _point_on_merged_face,
    coplanar_face_groups,
)
from eval.validator import prepare_mesh, validate_stl
from search.halfplane import active_plane_mask, halfplane_intersection, halfplane_mesh, keep_planes_active

MIN_VERTICES = 7
MIN_MERGED_FACES = 6
MIN_TRIANGLES = 10
INVALID_COST = 1.0e12


def shape_class(score: dict | None) -> str:
    if not score or score.get("range") is None:
        return "unknown"
    spread = float(score["range"])
    if spread >= 0.40:
        return "spiky"
    if spread <= 0.22:
        return "spherical"
    return "intermediate"


def merged_face_count(path: str) -> dict:
    triangles = load_triangles(path)
    welded, scaled = prepare_mesh(triangles)
    normals = face_normals(welded)
    groups = coplanar_face_groups(welded, normals, scaled["contact"])
    return {
        "merged_faces": int(len(groups)),
        "triangles": int(welded.faces.shape[0]),
        "vertices": int(welded.vertices.shape[0]),
        "welded_vertices": welded.vertices,
        "bbox_aspect": float(
            np.max(welded.vertices.max(axis=0) - welded.vertices.min(axis=0))
            / max(float(np.min(welded.vertices.max(axis=0) - welded.vertices.min(axis=0))), 1e-12)
        ),
    }


def write_mesh(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    write_stl(path, vertices, faces)


def evaluate_mesh_file(path: str) -> dict:
    report = validate_stl(path)
    geometry = None
    score = None
    try:
        geometry = merged_face_count(path)
    except Exception:
        geometry = None
    if report.get("com") is not None and geometry is not None:
        score = score_mesh(report, geometry["welded_vertices"])
    counts = report.get("support_counts") or {"S": 0, "U": 0, "saddle": 0}
    merged = None if geometry is None else geometry["merged_faces"]
    triangles = None if geometry is None else geometry["triangles"]
    vertices = None if geometry is None else geometry["vertices"]
    certified = bool(
        report.get("passed")
        and score is not None
        and score.get("certified")
        and float(score.get("range") or 0.0) >= RANGE_BAR
    )
    return {
        "path": path,
        "report": report,
        "score": score,
        "passed": bool(report.get("passed")),
        "certified": certified,
        "support_counts": {
            "S": int(counts.get("S", 0)),
            "U": int(counts.get("U", 0)),
            "saddle": int(counts.get("saddle", 0)),
        },
        "range": None if score is None else float(score["range"]),
        "meets_bar": False if score is None else bool(score["meets_bar"]),
        "merged_faces": merged,
        "triangles": triangles,
        "vertices": vertices,
        "welded_vertices": None if geometry is None else geometry["welded_vertices"],
        "bbox_aspect": None if geometry is None else geometry.get("bbox_aspect"),
        "shape_class": shape_class(score),
        "reasons": list(report.get("reasons") or []),
    }


def below_search_floor(result: dict) -> bool:
    vertices = result.get("vertices")
    faces = result.get("merged_faces")
    triangles = result.get("triangles")
    if vertices is None or faces is None or triangles is None:
        return True
    return vertices < MIN_VERTICES or faces < MIN_MERGED_FACES or triangles < MIN_TRIANGLES


def compactness_penalty(result: dict) -> float:
    """Reject needle intersections whose vertices fly far from the interior point."""
    report = result.get("report") or {}
    score = result.get("score") or {}
    max_radius = score.get("max_radius")
    min_radius = score.get("min_radius")
    if max_radius is None or min_radius is None:
        return 0.0
    penalty = 0.0
    if float(max_radius) > 8.0:
        penalty += 2.0e4 * (float(max_radius) - 8.0)
    if float(min_radius) > 0.0 and float(max_radius) / float(min_radius) > 20.0:
        penalty += 1.0e4
    volume = report.get("volume")
    if volume is not None and float(volume) < 1.0e-4:
        penalty += 1.0e4
    return float(penalty)


def support_error(counts: dict | None) -> int:
    counts = counts or {}
    return (
        abs(int(counts.get("S", 0)) - 1)
        + abs(int(counts.get("U", 0)) - 1)
        + int(counts.get("saddle", 0))
    )


def continuous_margins(path: str, report: dict) -> dict:
    """Margins that keep moving after the integer support counts stall.

    A stable-face margin is how far the center-of-mass foot sits inside the
    face. An unstable-vertex margin is how far the body stays inside that
    vertex plane. A saddle margin is how far the edge foot sits from an
    endpoint. These numbers guide the search. They do not certify a body.
    """
    empty = {
        "stable_margin": None,
        "unstable_margin": None,
        "saddle_margin": None,
        "margin_cost": 8.0,
    }
    if report.get("com") is None:
        return empty
    try:
        welded, scaled = prepare_mesh(load_triangles(path))
    except Exception:
        return empty
    com = np.asarray(report["com"], dtype=np.float64)
    contact = float(scaled["contact"])
    boundary = max(contact, 1e-12)
    normals = face_normals(welded)
    verts = welded.vertices.astype(np.float64)
    radii = np.linalg.norm(verts - com, axis=1)
    scale = max(float(radii.max()), 1e-9)

    stable_margins = []
    face_deficits = []
    for _root, members in coplanar_face_groups(welded, normals, contact).items():
        members = [int(m) for m in members]
        normal = normals[members[0]]
        anchor = verts[welded.faces[members[0]][0]]
        signed = float(np.dot(com - anchor, normal))
        proj = com - signed * normal
        on_face = _point_on_merged_face(proj, welded, members, contact)
        edge_dist = _outer_boundary_distance(proj, welded, members)
        if on_face and edge_dist > boundary and signed <= contact:
            stable_margins.append(float(edge_dist) / scale)
        else:
            deficit = 0.0 if on_face else float(edge_dist)
            if signed > contact:
                deficit += float(signed)
            face_deficits.append(deficit / scale)
    if len(stable_margins) >= 2:
        # The weakest extra stable face is the one closest to leaving the count.
        stable_cost = float(min(sorted(stable_margins)[:-1]))
    elif len(stable_margins) == 1:
        stable_cost = 0.0
    else:
        stable_cost = 1.0 + (min(face_deficits) if face_deficits else 1.0)

    overflows = []
    for index, point in enumerate(verts):
        to_v = point - com
        dist = float(np.linalg.norm(to_v))
        if dist <= contact:
            continue
        direction = to_v / dist
        signed = (verts - point) @ direction
        other = np.delete(signed, index)
        overflows.append(float(np.max(other)) / scale)
    unstable_slacks = [max(0.0, -value) for value in overflows if value <= contact / scale]
    if len(unstable_slacks) >= 2:
        unstable_cost = float(min(sorted(unstable_slacks)[:-1]))
    elif len(unstable_slacks) == 1:
        unstable_cost = 0.0
    else:
        unstable_cost = 1.0 + (min(overflows) if overflows else 1.0)

    saddle_margins = []
    for equilibrium in report.get("equilibria") or []:
        if equilibrium.get("kind") != "saddle":
            continue
        edge_index = int(equilibrium["index"])
        ia, ib = welded.edges[edge_index]
        a = verts[int(ia)]
        b = verts[int(ib)]
        foot = np.asarray(equilibrium["point"], dtype=np.float64)
        saddle_margins.append(
            min(float(np.linalg.norm(foot - a)), float(np.linalg.norm(foot - b))) / scale
        )
    if saddle_margins:
        saddle_cost = float(min(saddle_margins))
    else:
        saddle_cost = 0.0

    margin_cost = stable_cost + unstable_cost + saddle_cost
    return {
        "stable_margin": None if not stable_margins else float(min(stable_margins)),
        "unstable_margin": None if not unstable_slacks else float(min(unstable_slacks)),
        "saddle_margin": None if not saddle_margins else float(min(saddle_margins)),
        "margin_cost": float(margin_cost),
    }


def plate_penalty(result: dict) -> float:
    """Penalize the elongated plates that stalled at S=2, U=2, saddle=2."""
    vertices = result.get("welded_vertices")
    if vertices is None:
        return 0.0
    vertices = np.asarray(vertices, dtype=np.float64)
    if vertices.size == 0:
        return 0.0
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    shortest = float(np.min(extent))
    longest = float(np.max(extent))
    if shortest <= 1e-12:
        return 2.0e4
    aspect = longest / shortest
    penalty = 0.0
    if aspect > 2.2:
        penalty += 350.0 * (aspect - 2.2)
    counts = result.get("support_counts") or {}
    if (
        int(counts.get("S", 0)) == 2
        and int(counts.get("U", 0)) == 2
        and int(counts.get("saddle", 0)) == 2
        and aspect > 2.5
    ):
        penalty += 1800.0
    return float(penalty)


def uncertified_residual(result: dict, target_faces: int | None = None) -> float:
    """Search hint. Support counts outrank the face-count gap. It does not certify a body."""
    if result.get("merged_faces") is None:
        return INVALID_COST
    report = result.get("report") or {}
    cost = 0.0
    # A failed convexity or watertight check must stay worse than any
    # convex watertight body, including one with many extra equilibria.
    if not report.get("watertight"):
        cost += 2.0e10
    if not report.get("convex"):
        cost += 1.0e10
    if below_search_floor(result):
        cost += 2.0e6
    counts = result.get("support_counts") or {}
    # One support-count step is larger than any margin, face gap, or plate term.
    cost += 1.0e6 * support_error(counts)
    margin_cost = result.get("margin_cost")
    if margin_cost is None:
        cost += 4.0e4
    else:
        cost += 2.0e4 * min(float(margin_cost), 8.0)
    if target_faces is not None:
        cost += 20.0 * abs(int(result["merged_faces"]) - int(target_faces))
    cost += plate_penalty(result)
    spread = result.get("range")
    if spread is None:
        cost += 50.0
    else:
        cost += 40.0 * max(0.0, RANGE_BAR - float(spread))
    cost += compactness_penalty(result)
    return float(cost)


def stage_b_cost(result: dict) -> float:
    if not result.get("passed"):
        return INVALID_COST + uncertified_residual(result)
    spread = result.get("range")
    if spread is None:
        return INVALID_COST
    return float(-spread)


def evaluate_planes(
    normals: np.ndarray,
    offsets: np.ndarray,
    path: str,
    target_faces: int | None = None,
) -> dict:
    try:
        normals, offsets = keep_planes_active(normals, offsets)
        vertices, faces = halfplane_mesh(normals, offsets)
        write_mesh(path, vertices, faces)
    except Exception as exc:
        return {
            "path": path,
            "report": {"passed": False, "reasons": [str(exc)], "convex": None, "watertight": None},
            "score": None,
            "passed": False,
            "certified": False,
            "support_counts": {"S": 0, "U": 0, "saddle": 0},
            "range": None,
            "meets_bar": False,
            "merged_faces": None,
            "triangles": None,
            "vertices": None,
            "shape_class": "unknown",
            "reasons": [str(exc)],
            "residual": INVALID_COST,
            "margin_cost": None,
            "active_planes": 0,
            "error": str(exc),
        }
    result = evaluate_mesh_file(path)
    margins = continuous_margins(path, result.get("report") or {})
    result.update(margins)
    result["residual"] = uncertified_residual(result, target_faces=target_faces)
    result["n_planes"] = int(np.asarray(normals).shape[0])
    try:
        hull_vertices = halfplane_intersection(normals, offsets)
        result["active_planes"] = int(np.sum(active_plane_mask(hull_vertices, normals, offsets)))
    except Exception:
        result["active_planes"] = None
    result["normals"] = np.asarray(normals, dtype=np.float64)
    result["offsets"] = np.asarray(offsets, dtype=np.float64)
    return result


def public_result(result: dict) -> dict:
    report = result.get("report") or {}
    score = result.get("score") or {}
    return {
        "passed": bool(result.get("passed")),
        "certified": bool(result.get("certified")),
        "support_counts": result.get("support_counts"),
        "range": result.get("range"),
        "meets_bar": result.get("meets_bar"),
        "merged_faces": result.get("merged_faces"),
        "triangles": result.get("triangles"),
        "vertices": result.get("vertices"),
        "shape_class": result.get("shape_class"),
        "reasons": result.get("reasons"),
        "residual": result.get("residual"),
        "margin_cost": result.get("margin_cost"),
        "stable_margin": result.get("stable_margin"),
        "unstable_margin": result.get("unstable_margin"),
        "saddle_margin": result.get("saddle_margin"),
        "bbox_aspect": result.get("bbox_aspect"),
        "n_planes": result.get("n_planes"),
        "active_planes": result.get("active_planes"),
        "volume": report.get("volume"),
        "com": report.get("com"),
        "score": {
            "min_radius": score.get("min_radius"),
            "max_radius": score.get("max_radius"),
            "range": score.get("range"),
            "meets_bar": score.get("meets_bar"),
            "certified": score.get("certified"),
        }
        if score
        else None,
        "validator": {
            "passed": report.get("passed"),
            "convex": report.get("convex"),
            "watertight": report.get("watertight"),
            "oriented": report.get("oriented"),
            "volume": report.get("volume"),
            "com": report.get("com"),
            "support_counts": report.get("support_counts"),
            "reasons": report.get("reasons"),
            "equilibria": report.get("equilibria"),
        },
    }


def archive_certified(result: dict, archive_dir: Path, stem: str, planes: dict | None = None) -> Path:
    if not result.get("certified"):
        raise ValueError("only a certified body with range at least 0.10 may be archived")
    archive_dir.mkdir(parents=True, exist_ok=True)
    stl_path = archive_dir / f"{stem}.stl"
    json_path = archive_dir / f"{stem}.json"
    source = Path(result["path"])
    stl_path.write_bytes(source.read_bytes())
    payload = public_result(result)
    payload["stl"] = str(stl_path)
    payload["planes"] = planes
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return stl_path
