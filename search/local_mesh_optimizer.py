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

A finished mesh can be refined in place: extra stable faces, extra unstable
vertices, and saddle edges are split until the merged face count is near 700.
The search then keeps one target stable face and one target unstable vertex.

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
from search.even_sample import START_BODY_NAME, even_sample_verified_body, hull_mesh
from search.local_mesh import (
    MOVE_NAMES,
    apply_focused_move,
    apply_move,
    apply_paired_move,
    copy_mesh,
    detect_rotational_partners,
    incident_faces,
    repair_center_of_mass,
)
from search.refine_mesh import FACE_BAND, TARGET_MERGED_FACES, choose_target_equilibria, refine_finished_mesh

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


def consolidation_cost(evaluation: dict, targets: dict | None) -> float:
    """Spread of the non-target stable faces and unstable vertices around the two targets."""
    if not targets:
        return 0.0
    equilibria = evaluation.get("equilibria") or []
    stable_point = targets.get("stable_point")
    unstable_point = targets.get("unstable_point")
    cost = 0.0
    if stable_point is not None:
        stable_point = np.asarray(stable_point, dtype=np.float64)
        distances = []
        for item in equilibria:
            if item.get("kind") != "stable" or item.get("point") is None:
                continue
            distances.append(float(np.linalg.norm(np.asarray(item["point"], dtype=np.float64) - stable_point)))
        if distances:
            nearest = min(range(len(distances)), key=lambda i: distances[i])
            cost += sum(distance for i, distance in enumerate(distances) if i != nearest)
    if unstable_point is not None:
        unstable_point = np.asarray(unstable_point, dtype=np.float64)
        distances = []
        for item in equilibria:
            if item.get("kind") != "unstable" or item.get("point") is None:
                continue
            distances.append(float(np.linalg.norm(np.asarray(item["point"], dtype=np.float64) - unstable_point)))
        if distances:
            nearest = min(range(len(distances)), key=lambda i: distances[i])
            cost += sum(distance for i, distance in enumerate(distances) if i != nearest)
    return float(cost)


def within_face_band(evaluation: dict, face_band: tuple[int, int] | None) -> bool:
    if face_band is None:
        return True
    merged = evaluation.get("merged_faces")
    if merged is None:
        return False
    return int(face_band[0]) <= int(merged) <= int(face_band[1])


def ranks_better(candidate: dict, incumbent: dict, targets: dict | None = None) -> bool:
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
    if cand_residual > inc_residual + 1e-12:
        return False
    cand_spread = consolidation_cost(candidate, targets)
    inc_spread = consolidation_cost(incumbent, targets)
    if cand_spread < inc_spread - 1e-9:
        return True
    if cand_spread > inc_spread + 1e-9:
        return False
    return float(candidate.get("range") or 0.0) > float(incumbent.get("range") or 0.0) + 1e-12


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
    stable = status.get("target_stable")
    unstable = status.get("target_unstable")
    stable_text = "none" if stable is None else str(stable)
    unstable_text = "none" if unstable is None else str(unstable)
    return (
        f"iter={status['iteration']} elapsed={elapsed:.3f}s "
        f"faces={faces_text} S={status['S']} U={status['U']} "
        f"saddle={status['saddle']} range={range_text} "
        f"target_stable={stable_text} target_unstable={unstable_text} accepted={accepted}"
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
        "target_stable": status.get("target_stable"),
        "target_unstable": status.get("target_unstable"),
        "accepted": status["accepted"],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _status_from(iteration: int, started: float, evaluation: dict, accepted: bool, targets: dict | None = None) -> dict:
    matched = match_targets(evaluation, targets) if targets else {}
    return {
        "iteration": iteration,
        "elapsed": time.monotonic() - started,
        "merged_faces": evaluation.get("merged_faces"),
        "S": evaluation.get("S"),
        "U": evaluation.get("U"),
        "saddle": evaluation.get("saddle"),
        "radius_range": evaluation.get("range"),
        "target_stable": matched.get("stable_index"),
        "target_unstable": matched.get("unstable_index"),
        "accepted": bool(accepted),
    }


def match_targets(evaluation: dict, targets: dict | None) -> dict:
    """Keep the designated target points, and report the current nearest features."""
    if not targets:
        return {}
    equilibria = evaluation.get("equilibria") or []
    stable_point = np.asarray(targets["stable_point"], dtype=np.float64)
    unstable_point = np.asarray(targets["unstable_point"], dtype=np.float64)
    stable_index = None
    unstable_index = None
    best_stable = None
    best_unstable = None
    for item in equilibria:
        point = item.get("point")
        if point is None:
            continue
        point = np.asarray(point, dtype=np.float64)
        if item.get("kind") == "stable":
            distance = float(np.linalg.norm(point - stable_point))
            if best_stable is None or distance < best_stable:
                best_stable = distance
                stable_index = int(item["index"])
        elif item.get("kind") == "unstable":
            distance = float(np.linalg.norm(point - unstable_point))
            if best_unstable is None or distance < best_unstable:
                best_unstable = distance
                unstable_index = int(item["index"])
    return {"stable_index": stable_index, "unstable_index": unstable_index}


def designate_targets(path: str) -> dict | None:
    """Choose targets from a welded, oriented mesh. Volume and COM come after that."""
    from eval.geometry import face_normals, mass_properties_mesh
    from eval.support import support_equilibria
    from eval.validator import prepare_mesh

    try:
        welded, scaled = prepare_mesh(load_triangles(path))
    except Exception:
        return None
    _volume, com = mass_properties_mesh(welded)
    equilibria = support_equilibria(welded, com, scaled["contact"])
    try:
        return choose_target_equilibria(welded, com, equilibria, face_normals(welded))
    except ValueError:
        return None


def focus_from_evaluation(evaluation: dict, targets: dict | None, faces: np.ndarray) -> dict:
    matched = match_targets(evaluation, targets)
    stable_faces = []
    unstable_vertices = []
    saddle_edges = []
    for item in evaluation.get("equilibria") or []:
        kind = item.get("kind")
        if kind == "stable" and int(item["index"]) != matched.get("stable_index"):
            ids = item.get("merged_face_ids") or [item["index"]]
            stable_faces.extend(int(i) for i in ids if 0 <= int(i) < faces.shape[0])
        elif kind == "unstable" and int(item["index"]) != matched.get("unstable_index"):
            unstable_vertices.append(int(item["index"]))
        elif kind == "saddle":
            saddle_edges.append(int(item["index"]))
    # Saddle indices are edge indices on the welded mesh. Resolve them later if needed.
    return {
        "stable_faces": stable_faces,
        "unstable_vertices": unstable_vertices,
        "saddle_indices": saddle_edges,
        "saddle_edges": [],
    }


def resolve_saddle_edges(path: str, saddle_indices: list[int]) -> list[tuple[int, int]]:
    from eval.validator import prepare_mesh

    try:
        welded, _scaled = prepare_mesh(load_triangles(path))
    except Exception:
        return []
    edges = []
    for index in saddle_indices:
        if 0 <= int(index) < welded.edges.shape[0]:
            ia, ib = welded.edges[int(index)]
            edges.append((int(ia), int(ib)))
    return edges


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
    start_stl: str | Path | None = None,
    refine: bool = False,
    target_faces: int = TARGET_MERGED_FACES,
    face_band: tuple[int, int] | None = None,
) -> dict:
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    rng = np.random.default_rng(seed)
    start_body = START_BODY_NAME
    start_targets = None
    if start_stl is not None:
        start_body = str(start_stl)
        if refine:
            refined = refine_finished_mesh(str(start_stl), target_faces=target_faces)
            vertices, faces = refined["vertices"], refined["faces"]
            # Targets are chosen on the finished mesh before the split.
            start_targets = refined["targets"]
            if face_band is None:
                face_band = FACE_BAND
        else:
            welded, _scaled = prepare_mesh(load_triangles(str(start_stl)))
            vertices, faces = welded.vertices, welded.faces
    elif vertices is None or faces is None:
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
        targets = start_targets if start_stl is not None and refine else designate_targets(path)
        remembered_com = None if current["com"] is None else current["com"].copy()
        status = _status_from(0, started, current, accepted=False, targets=targets)
        best_vertices, best_faces = copy_mesh(vertices, faces)
        best_eval = current
        if stl_out is not None:
            write_stl(str(stl_out), best_vertices, best_faces)
        if print_status:
            print(format_status(status), flush=True)
        if status_json is not None:
            write_status(status_json, status)
        history.append(status)

        for iteration in range(1, iterations + 1):
            accepted = False
            name = MOVE_NAMES[(iteration - 1) % len(MOVE_NAMES)]
            proposal = None
            if targets is not None and rng.random() < 0.75:
                write_stl(path, vertices, faces)
                focus = focus_from_evaluation(current, targets, faces)
                focus["saddle_edges"] = resolve_saddle_edges(path, focus["saddle_indices"])
                proposal = apply_focused_move(vertices, faces, rng, step, focus)
            if proposal is None:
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
                if not candidate_eval.get("convex") or not candidate_eval.get("watertight"):
                    try:
                        hull_vertices, hull_faces = hull_mesh(cand_vertices)
                    except Exception:
                        hull_vertices, hull_faces = None, None
                    if hull_vertices is not None:
                        hull_eval = evaluate_mesh(hull_vertices, hull_faces, path)
                        checker_calls += 1
                        if (
                            hull_eval.get("convex")
                            and hull_eval.get("watertight")
                            and within_face_band(hull_eval, face_band)
                        ):
                            cand_vertices, cand_faces = hull_vertices, hull_faces
                            candidate_eval = hull_eval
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
                        if within_face_band(repair_eval, face_band) and (
                            ranks_better(repair_eval, candidate_eval, targets) or ranks_better(repair_eval, current, targets)
                        ):
                            cand_vertices, cand_faces = repaired
                            candidate_eval = repair_eval
                if (
                    candidate_eval is not None
                    and within_face_band(candidate_eval, face_band)
                    and ranks_better(candidate_eval, current, targets)
                ):
                    vertices, faces = cand_vertices, cand_faces
                    current = candidate_eval
                    accepted = True
                    if current.get("com") is not None:
                        remembered_com = current["com"].copy()
                    if targets is not None:
                        matched = match_targets(current, targets)
                        # Follow the same two rests as the mesh moves.
                        for item in current.get("equilibria") or []:
                            if item.get("kind") == "stable" and int(item["index"]) == matched.get("stable_index"):
                                targets["stable_point"] = np.asarray(item["point"], dtype=np.float64)
                            if item.get("kind") == "unstable" and int(item["index"]) == matched.get("unstable_index"):
                                targets["unstable_point"] = np.asarray(item["point"], dtype=np.float64)
                    partners = detect_rotational_partners(vertices) if use_paired else None
                    use_paired = partners is not None
                    if ranks_better(current, best_eval, targets) or current is best_eval:
                        best_vertices, best_faces = copy_mesh(vertices, faces)
                        best_eval = current
                        if stl_out is not None:
                            write_stl(str(stl_out), best_vertices, best_faces)
            status = _status_from(iteration, started, current, accepted=accepted, targets=targets)
            if print_status:
                print(format_status(status), flush=True)
            if status_json is not None:
                write_status(status_json, status)
            history.append(status)

        if stl_out is not None:
            write_stl(str(stl_out), best_vertices, best_faces)

    return {
        "start_body": start_body,
        "subdivisions": subdivisions,
        "iterations": iterations,
        "paired_moves": bool(use_paired),
        "checker_calls": checker_calls,
        "final": history[-1],
        "history": history,
        "certified": bool(current.get("certified")),
        "vertices": vertices,
        "faces": faces,
        "targets": None
        if targets is None
        else {
            "stable_index": match_targets(current, targets).get("stable_index"),
            "unstable_index": match_targets(current, targets).get("unstable_index"),
        },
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
    parser.add_argument("--start-stl", default=None)
    parser.add_argument("--refine", action="store_true")
    parser.add_argument("--target-faces", type=int, default=TARGET_MERGED_FACES)
    args = parser.parse_args()
    if args.short_test or (args.iterations is None and args.start_stl is None):
        result = short_test(status_json=args.status_json, iterations=args.iterations or 4)
    else:
        if args.iterations is None:
            raise SystemExit("full search requires --iterations")
        result = optimize(
            args.iterations,
            subdivisions=args.subdivisions,
            seed=args.seed,
            step=args.step,
            status_json=args.status_json,
            stl_out=args.stl_out,
            start_stl=args.start_stl,
            refine=args.refine,
            target_faces=args.target_faces,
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
