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
from eval.support import coplanar_face_groups
from eval.validator import prepare_mesh, validate_stl
from search.halfplane import activate_planes, halfplane_mesh

MIN_VERTICES = 7
MIN_MERGED_FACES = 6
MIN_TRIANGLES = 10
INVALID_COST = 1.0e6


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


def uncertified_residual(result: dict, target_faces: int | None = None) -> float:
    """Search hint. It does not certify a body."""
    if result.get("merged_faces") is None:
        return INVALID_COST
    report = result.get("report") or {}
    cost = 0.0
    if not report.get("watertight"):
        cost += 1.0e5
    if not report.get("convex"):
        cost += 5.0e4
    counts = result.get("support_counts") or {}
    cost += 1000.0 * abs(int(counts.get("S", 0)) - 1)
    cost += 1000.0 * abs(int(counts.get("U", 0)) - 1)
    cost += 1500.0 * int(counts.get("saddle", 0))
    spread = result.get("range")
    if spread is None:
        cost += 200.0
    else:
        cost += 200.0 * max(0.0, RANGE_BAR - float(spread))
    if target_faces is not None:
        cost += 800.0 * abs(int(result["merged_faces"]) - int(target_faces))
    if below_search_floor(result):
        cost += 5000.0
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
        normals, offsets = activate_planes(normals, offsets)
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
            "error": str(exc),
        }
    result = evaluate_mesh_file(path)
    result["residual"] = uncertified_residual(result, target_faces=target_faces)
    result["n_planes"] = int(np.asarray(normals).shape[0])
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
