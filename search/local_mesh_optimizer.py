"""Local polyhedral gömböc optimizer.

Start from a coarse even sample of a previously verified smooth gömböc.
Change one vertex, edge, or face at a time. After a local change the center
of mass can move and break other equilibria; remember the previous center of
mass and repair it on the easiest unused region.

Score only with the current checker after weld and orientation:
`eval.validator.validate_stl`. A certificate also needs COM radius range at
least 0.10. Face count is the coplanar-merged count.
`support_function_edge_hull` is not a certificate.
`eval/gomboc_checker.py` is not used.

This entry point does not start the full search. Use `--short-test` for a
few iterations on a small even sample.
"""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from bodies.mesh_radial import write_stl
from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.score import RANGE_BAR, score_mesh
from eval.support import coplanar_face_groups
from eval.validator import prepare_mesh, validate_stl
from search.even_sample import START_BODY_NAME, even_sample_verified_body
from search.local_mesh import (
    MOVE_NAMES,
    apply_move,
    apply_paired_move,
    copy_mesh,
    detect_rotational_partners,
    incident_faces,
    repair_center_of_mass,
)

RANGE_SUCCESS = 0.10


def merged_face_count(path: str) -> int:
    welded, scaled = prepare_mesh(load_triangles(path))
    groups = coplanar_face_groups(welded, face_normals(welded), scaled["contact"])
    return int(len(groups))


def evaluate_mesh(vertices: np.ndarray, faces: np.ndarray, path: str) -> dict:
    write_stl(path, vertices, faces)
    report = validate_stl(path)
    counts = report.get("support_counts") or {"S": 0, "U": 0, "saddle": 0}
    merged = None
    radius = None
    welded_vertices = None
    try:
        welded, _scaled = prepare_mesh(load_triangles(path))
        welded_vertices = welded.vertices
        merged = merged_face_count(path)
    except Exception:
        merged = None
    if report.get("com") is not None and welded_vertices is not None:
        try:
            radius = score_mesh(report, welded_vertices)
        except Exception:
            radius = None
    convex = bool(report.get("convex"))
    watertight = bool(report.get("watertight"))
    passed = bool(report.get("passed"))
    range_value = None if radius is None else float(radius["range"])
    certified = bool(
        passed
        and convex
        and watertight
        and counts.get("S") == 1
        and counts.get("U") == 1
        and counts.get("saddle") == 0
        and range_value is not None
        and range_value >= RANGE_SUCCESS
    )
    return {
        "report": report,
        "score": radius,
        "merged_faces": merged,
        "S": int(counts.get("S") or 0),
        "U": int(counts.get("U") or 0),
        "saddle": int(counts.get("saddle") or 0),
        "range": range_value,
        "com": None if report.get("com") is None else np.asarray(report["com"], dtype=np.float64),
        "convex": convex,
        "watertight": watertight,
        "passed": passed,
        "certified": certified,
        "equilibria": report.get("equilibria") or [],
    }


def residual(evaluation: dict) -> float:
    if not evaluation.get("convex") or not evaluation.get("watertight"):
        return 1.0e6
    counts = (
        1000.0 * abs(evaluation["S"] - 1)
        + 1000.0 * abs(evaluation["U"] - 1)
        + 1500.0 * float(evaluation["saddle"])
    )
    range_value = evaluation.get("range")
    if range_value is None:
        range_gap = 1.0
    else:
        range_gap = max(0.0, RANGE_BAR - float(range_value))
    return counts + 50.0 * range_gap


def ranks_better(candidate: dict, incumbent: dict) -> bool:
    if candidate.get("certified") and not incumbent.get("certified"):
        return True
    if incumbent.get("certified") and not candidate.get("certified"):
        return False
    if candidate.get("certified") and incumbent.get("certified"):
        return float(candidate.get("range") or 0.0) > float(incumbent.get("range") or 0.0)
    cand_residual = residual(candidate)
    inc_residual = residual(incumbent)
    if cand_residual < inc_residual - 1e-12:
        return True
    if abs(cand_residual - inc_residual) <= 1e-12:
        return float(candidate.get("range") or 0.0) > float(incumbent.get("range") or 0.0) + 1e-12
    return False


def used_equilibrium_vertices(vertices: np.ndarray, faces: np.ndarray, evaluation: dict) -> set[int]:
    used: set[int] = set()
    for item in evaluation.get("equilibria") or []:
        kind = item.get("kind")
        if kind == "unstable" and item.get("feature") == "vertex":
            used.add(int(item["index"]))
        elif kind == "stable":
            for fi in item.get("merged_face_ids") or []:
                if 0 <= int(fi) < faces.shape[0]:
                    used.update(int(v) for v in faces[int(fi)])
        point = item.get("point")
        if point is None:
            continue
        point = np.asarray(point, dtype=np.float64)
        dist = np.linalg.norm(vertices - point, axis=1)
        used.add(int(np.argmin(dist)))
    return used


def format_status(status: dict) -> str:
    elapsed = status["elapsed"]
    range_value = status["radius_range"]
    range_text = "none" if range_value is None else f"{range_value:.6f}"
    faces = status["merged_faces"]
    faces_text = "none" if faces is None else str(faces)
    accepted = "yes" if status["accepted"] else "no"
    return (
        f"iter={status['iteration']} elapsed={elapsed:.3f}s "
        f"faces={faces_text} S={status['S']} U={status['U']} "
        f"saddle={status['saddle']} range={range_text} accepted={accepted}"
    )


def write_status(path: str | Path, status: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "iteration": status["iteration"],
        "elapsed": status["elapsed"],
        "merged_faces": status["merged_faces"],
        "S": status["S"],
        "U": status["U"],
        "saddle": status["saddle"],
        "radius_range": status["radius_range"],
        "accepted": status["accepted"],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _status_from(iteration: int, started: float, evaluation: dict, accepted: bool) -> dict:
    return {
        "iteration": iteration,
        "elapsed": time.monotonic() - started,
        "merged_faces": evaluation.get("merged_faces"),
        "S": evaluation.get("S"),
        "U": evaluation.get("U"),
        "saddle": evaluation.get("saddle"),
        "radius_range": evaluation.get("range"),
        "accepted": bool(accepted),
    }


def optimize(
    iterations: int,
    *,
    subdivisions: int = 1,
    seed: int = 1,
    step: float = 0.02,
    status_json: str | Path | None = None,
    stl_out: str | Path | None = None,
    vertices: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    print_status: bool = True,
) -> dict:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    rng = np.random.default_rng(seed)
    if vertices is None or faces is None:
        vertices, faces = even_sample_verified_body(subdivisions)
    vertices, faces = copy_mesh(vertices, faces)
    partners = detect_rotational_partners(vertices)
    use_paired = partners is not None

    started = time.monotonic()
    history = []
    checker_calls = 0

    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "candidate.stl")
        current = evaluate_mesh(vertices, faces, path)
        checker_calls += 1
        remembered_com = None if current["com"] is None else current["com"].copy()
        status = _status_from(0, started, current, accepted=False)
        if print_status:
            print(format_status(status), flush=True)
        if status_json is not None:
            write_status(status_json, status)
        history.append(status)

        for iteration in range(1, iterations + 1):
            accepted = False
            name = MOVE_NAMES[(iteration - 1) % len(MOVE_NAMES)]
            if use_paired:
                proposal = apply_paired_move(vertices, faces, name, rng, step, partners)
            else:
                proposal = apply_move(vertices, faces, name, rng, step)
            candidate_eval = None
            cand_vertices = vertices
            cand_faces = faces
            if proposal is not None:
                cand_vertices, cand_faces = proposal
                candidate_eval = evaluate_mesh(cand_vertices, cand_faces, path)
                checker_calls += 1
                broke = (
                    current.get("com") is not None
                    and candidate_eval.get("com") is not None
                    and (
                        candidate_eval["S"] != current["S"]
                        or candidate_eval["U"] != current["U"]
                        or candidate_eval["saddle"] != current["saddle"]
                    )
                )
                if broke and remembered_com is not None:
                    used = used_equilibrium_vertices(cand_vertices, cand_faces, candidate_eval)
                    repaired = repair_center_of_mass(
                        cand_vertices,
                        cand_faces,
                        candidate_eval["com"],
                        remembered_com,
                        used,
                    )
                    if repaired is not None:
                        repair_eval = evaluate_mesh(repaired[0], repaired[1], path)
                        checker_calls += 1
                        if ranks_better(repair_eval, candidate_eval) or ranks_better(repair_eval, current):
                            cand_vertices, cand_faces = repaired
                            candidate_eval = repair_eval
                if candidate_eval is not None and ranks_better(candidate_eval, current):
                    vertices, faces = cand_vertices, cand_faces
                    current = candidate_eval
                    accepted = True
                    if current.get("com") is not None:
                        remembered_com = current["com"].copy()
                    partners = detect_rotational_partners(vertices) if use_paired else None
                    use_paired = partners is not None
            status = _status_from(iteration, started, current, accepted=accepted)
            if print_status:
                print(format_status(status), flush=True)
            if status_json is not None:
                write_status(status_json, status)
            history.append(status)

        if stl_out is not None:
            write_stl(str(stl_out), vertices, faces)

    return {
        "start_body": START_BODY_NAME,
        "subdivisions": subdivisions,
        "iterations": iterations,
        "paired_moves": bool(detect_rotational_partners(even_sample_verified_body(subdivisions)[0])),
        "checker_calls": checker_calls,
        "final": history[-1],
        "history": history,
        "certified": bool(current.get("certified")),
        "vertices": vertices,
        "faces": faces,
    }


def short_test(status_json: str | Path | None = None, iterations: int = 4) -> dict:
    """A few iterations on a small even sample. Does not start the full search."""
    return optimize(
        iterations,
        subdivisions=0,
        seed=7,
        step=0.015,
        status_json=status_json,
        print_status=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Local polyhedral gömböc optimizer.")
    parser.add_argument("--short-test", action="store_true", help="Run a few iterations on a small even sample.")
    parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--subdivisions", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--step", type=float, default=0.015)
    parser.add_argument("--status-json", default=None)
    parser.add_argument("--stl-out", default=None)
    args = parser.parse_args()
    if args.short_test or args.iterations is None:
        result = short_test(status_json=args.status_json, iterations=args.iterations or 4)
    else:
        result = optimize(
            args.iterations,
            subdivisions=args.subdivisions,
            seed=args.seed,
            step=args.step,
            status_json=args.status_json,
            stl_out=args.stl_out,
        )
    summary = {
        "start_body": result["start_body"],
        "iterations": result["iterations"],
        "checker_calls": result["checker_calls"],
        "certified": result["certified"],
        "final": result["final"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
