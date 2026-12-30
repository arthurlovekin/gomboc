"""Polyhedral gömböc search over intersecting half-planes.

`python -m search.polyhedral_controls`
`python -m search.polyhedral_search --schedule`

Every candidate is scored by `eval.validator.validate_stl` after the mesh is
written. A body is archived only when that report passes and the center-of-mass
radius range is at least 0.10. Face count is the coplanar-merged count.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from search.halfplane import (
    planes_from_vector,
    random_planes,
    spherical_planes,
    stretched_planes,
    vector_from_planes,
)
from search.polyhedral_controls import run_controls
from search.polyhedral_eval import (
    INVALID_COST,
    archive_certified,
    evaluate_mesh_file,
    evaluate_planes,
    public_result,
    stage_b_cost,
    support_error,
    uncertified_residual,
)
from search.polyhedral_starts import known_mesh_starts

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "polyhedral_search"

SCREEN_COUNTS = (8, 10, 12)
HIGH_CAP = 48
RAISE_CAPS = (64, 80, 96)
ABOVE_96 = (112, 128, 144, 160, 176, 192)
# 192 + 16, continuing until the count is past 1000.
TO_1008 = tuple(range(208, 1009, 16))
MIDDLE_COUNTS = (40, 32, 24, 16)
FLOOR_COUNTS = (6, 7, 9, 11)


def _budget_for(face_count: int, screen: bool) -> dict:
    """Trial budget grows with the plane-parameter count, especially above 48 faces."""
    face_count = int(face_count)
    parameters = 4 * max(face_count, 6)
    if screen or face_count <= 12:
        budget = {"random_trials": 1600, "population": 28, "generations": 36, "starts": 2, "local": 200}
    elif face_count <= 24:
        budget = {"random_trials": 800, "population": 24, "generations": 24, "starts": 2, "local": 120}
    elif face_count <= 48:
        budget = {"random_trials": 400, "population": 20, "generations": 20, "starts": 2, "local": 80}
    else:
        # The previous high-cap budget was the smallest one. Scale it with face count,
        # and keep the population modest so a full pass through 1008 can finish.
        scale = (face_count / 48.0) ** 0.5
        budget = {
            "random_trials": min(420, int(round(200 * scale))),
            "population": 12,
            "generations": min(14, int(round(8 * scale))),
            "starts": 1,
            "local": min(36, int(round(28 * scale))),
        }
    budget["plane_parameters"] = parameters
    return budget


def _eval_job(payload: tuple) -> dict:
    normals, offsets, path, target = payload
    return evaluate_planes(np.asarray(normals), np.asarray(offsets), path, target_faces=target)


class SearchState:
    def __init__(self, out_dir: Path, workers: int = 4):
        self.out_dir = out_dir
        self.work_dir = out_dir / "work"
        self.archive_dir = out_dir / "archive"
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.workers = max(1, int(workers))
        self.pool = None if self.workers == 1 else ProcessPoolExecutor(max_workers=self.workers)
        self.eval_index = 0
        self.certified: list[dict] = []
        self.counts_tried: list[dict] = []
        self.best_by_count: dict[int, dict] = {}
        self.best_support_by_count: dict[int, dict] = {}
        self.log_path = out_dir / "improved-candidates.jsonl"
        self.log_handle = self.log_path.open("w", encoding="utf-8")

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)
            self.pool = None
        if self.log_handle is not None:
            self.log_handle.close()
            self.log_handle = None

    def next_path(self) -> str:
        self.eval_index += 1
        return str(self.work_dir / f"cand_{self.eval_index}.stl")

    def remember(self, face_target: int, result: dict, meta: dict) -> None:
        row = public_result(result)
        row.update({k: v for k, v in meta.items() if k != "planes"})
        previous = self.best_by_count.get(face_target)
        better = previous is None or float(result.get("residual") or INVALID_COST) < float(
            previous.get("residual") or INVALID_COST
        )
        if result.get("certified"):
            better = True
        if better:
            stored = dict(row)
            if result.get("normals") is not None:
                stored["planes"] = {
                    "normals": np.asarray(result["normals"]).tolist(),
                    "offsets": np.asarray(result["offsets"]).tolist(),
                }
            self.best_by_count[face_target] = stored
        support_row = {
            "support_counts": row.get("support_counts"),
            "support_error": support_error(row.get("support_counts")),
            "merged_faces": row.get("merged_faces"),
            "range": row.get("range"),
            "passed": row.get("passed"),
            "residual": row.get("residual"),
            "method": meta.get("method"),
        }
        previous_support = self.best_support_by_count.get(face_target)
        report = result.get("report") or {}
        usable = (
            result.get("merged_faces") is not None
            and bool(report.get("convex"))
            and bool(report.get("watertight"))
        )
        if usable and (
            previous_support is None or support_row["support_error"] < previous_support["support_error"]
        ):
            self.best_support_by_count[face_target] = support_row
        if result.get("certified"):
            already = any(
                item.get("merged_faces") == result.get("merged_faces")
                and item.get("range") == result.get("range")
                and item.get("support_counts") == result.get("support_counts")
                for item in self.certified
            )
            if already:
                return
            stem = (
                f"certified_{result['merged_faces']}mf_"
                f"{result['shape_class']}_{len(self.certified) + 1}"
            )
            planes = None
            if result.get("normals") is not None:
                planes = {
                    "normals": np.asarray(result["normals"]).tolist(),
                    "offsets": np.asarray(result["offsets"]).tolist(),
                }
            stl = archive_certified(result, self.archive_dir, stem, planes=planes)
            archived = {**row, "stl": str(stl), "stem": stem, "target_faces": face_target}
            self.certified.append(archived)
            print("CERTIFIED", json.dumps({k: archived[k] for k in archived if k != "validator"}), flush=True)

    def evaluate_many(self, candidates: list[tuple[np.ndarray, np.ndarray]], target: int, meta: dict) -> list[dict]:
        jobs = []
        for normals, offsets in candidates:
            jobs.append((np.asarray(normals), np.asarray(offsets), self.next_path(), target))
        if self.pool is None or len(jobs) == 1:
            results = [_eval_job(job) for job in jobs]
        else:
            results = list(self.pool.map(_eval_job, jobs, chunksize=1))
        for result in results:
            self.log_candidate(target, result, meta)
            self.remember(target, result, meta)
        return results

    def log_candidate(self, face_target: int, result: dict, meta: dict) -> None:
        counts = result.get("support_counts") or {}
        row = {
            "target_faces": face_target,
            "method": meta.get("method"),
            "start": meta.get("start"),
            "S": int(counts.get("S", 0)),
            "U": int(counts.get("U", 0)),
            "saddle": int(counts.get("saddle", 0)),
            "merged_faces": result.get("merged_faces"),
            "active_planes": result.get("active_planes"),
            "n_planes": result.get("n_planes"),
            "range": result.get("range"),
            "passed": bool(result.get("passed")),
            "residual": result.get("residual"),
            "margin_cost": result.get("margin_cost"),
        }
        self.log_handle.write(json.dumps(row) + "\n")
        self.log_handle.flush()


def _sample_planes(n_planes: int, kind: str, rng: np.random.Generator):
    if kind == "spherical":
        normals, offsets = spherical_planes(n_planes, jitter=0.10, rng=rng)
        offsets = offsets * rng.uniform(0.78, 1.28, size=n_planes)
        return normals, offsets
    if kind == "spiky":
        normals, offsets = stretched_planes(n_planes, rng=rng)
        offsets = np.asarray(offsets, dtype=np.float64).copy()
        offsets[int(rng.integers(0, n_planes))] *= float(rng.uniform(1.15, 1.85))
        return normals, offsets
    return random_planes(n_planes, rng=rng)


def known_screen(state: SearchState, target: int, seed: int) -> dict | None:
    rng = np.random.default_rng(seed)
    best = None
    for name, normals, offsets in known_mesh_starts(max(target, 6), rng):
        results = state.evaluate_many(
            [(normals, offsets)],
            target,
            {"method": "known_mesh", "start": name, "target_faces": target},
        )
        result = results[0]
        if best is None or result["residual"] < best["residual"]:
            best = result
        if result.get("certified"):
            return best
    return best


def random_screen(state: SearchState, target: int, trials: int, seed: int) -> dict | None:
    rng = np.random.default_rng(seed)
    kinds = ("spherical", "spiky", "random")
    candidates = []
    for trial in range(trials):
        kind = kinds[trial % len(kinds)]
        extra = int(rng.integers(0, 3))
        n_planes = max(target + extra, 6)
        candidates.append(_sample_planes(n_planes, kind, rng))
    results = state.evaluate_many(candidates, target, {"method": "random", "target_faces": target})
    best = None
    for result in results:
        if best is None or result["residual"] < best["residual"]:
            best = result
        if result.get("certified"):
            return best
    return best


def _clip_vector(x: np.ndarray, bounds: list[tuple[float, float]]) -> np.ndarray:
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    return np.minimum(np.maximum(x, lo), hi)


def differential_evolution_search(
    state: SearchState,
    target: int,
    x0: np.ndarray,
    n_planes: int,
    population: int,
    generations: int,
    seed: int,
    stage: str,
) -> dict | None:
    rng = np.random.default_rng(seed)
    bounds = [(-1.8, 1.8)] * (3 * n_planes) + [(0.25, 2.4)] * n_planes
    dim = len(bounds)
    lo = np.array([b[0] for b in bounds])
    hi = np.array([b[1] for b in bounds])
    pop = lo + (hi - lo) * rng.random((population, dim))
    pop[0] = _clip_vector(np.asarray(x0, dtype=np.float64), bounds)

    def score_population(vectors: np.ndarray) -> list[dict]:
        candidates = []
        for vector in vectors:
            try:
                candidates.append(planes_from_vector(vector, n_planes))
            except Exception:
                candidates.append((np.zeros((n_planes, 3)), np.zeros(n_planes)))
        return state.evaluate_many(
            candidates,
            target,
            {"method": "differential_evolution", "stage": stage, "target_faces": target},
        )

    evaluated = score_population(pop)
    members = list(evaluated)
    scores = np.asarray(
        [stage_b_cost(result) if stage == "B" else float(result.get("residual") or INVALID_COST) for result in members],
        dtype=np.float64,
    )
    best = members[int(np.argmin(scores))]

    for _generation in range(generations):
        if best.get("certified") and stage == "A":
            break
        trials = []
        for i in range(population):
            choices = [j for j in range(population) if j != i]
            a, b, c = rng.choice(choices, size=3, replace=False)
            mutant = _clip_vector(pop[a] + 0.7 * (pop[b] - pop[c]), bounds)
            cross = rng.random(dim) < 0.85
            if not np.any(cross):
                cross[int(rng.integers(0, dim))] = True
            trials.append(np.where(cross, mutant, pop[i]))
        trial_results = score_population(np.asarray(trials))
        for i, result in enumerate(trial_results):
            value = stage_b_cost(result) if stage == "B" else float(result.get("residual") or INVALID_COST)
            if value <= scores[i]:
                pop[i] = trials[i]
                scores[i] = value
                members[i] = result
        best = members[int(np.argmin(scores))]
    return best


def local_refine(state: SearchState, target: int, best: dict, steps: int, seed: int, stage: str) -> dict:
    if best is None or best.get("normals") is None:
        return best
    rng = np.random.default_rng(seed)
    n_planes = int(np.asarray(best["normals"]).shape[0])
    current = vector_from_planes(best["normals"], best["offsets"])
    bounds = [(-1.8, 1.8)] * (3 * n_planes) + [(0.25, 2.4)] * n_planes
    current_score = stage_b_cost(best) if stage == "B" else float(best.get("residual") or INVALID_COST)
    scale = 0.18
    batch = []
    for step in range(steps):
        noise = rng.normal(scale=scale, size=current.shape)
        batch.append(_clip_vector(current + noise, bounds))
        if len(batch) == state.workers or step == steps - 1:
            candidates = [planes_from_vector(vec, n_planes) for vec in batch]
            results = state.evaluate_many(
                candidates,
                target,
                {"method": "local", "stage": stage, "target_faces": target},
            )
            for result in results:
                value = stage_b_cost(result) if stage == "B" else float(result.get("residual") or INVALID_COST)
                if stage == "B" and not result.get("passed"):
                    continue
                if value < current_score:
                    current_score = value
                    current = vector_from_planes(result["normals"], result["offsets"])
                    best = result
            batch = []
            scale *= 0.97
    return best


def optimize_count(state: SearchState, target: int, seed: int, screen: bool) -> dict:
    budget = _budget_for(target, screen=screen)
    t0 = time.perf_counter()
    best = known_screen(state, target, seed + 3)
    random_best = random_screen(state, target, budget["random_trials"], seed)
    if random_best is not None and (best is None or random_best["residual"] < best["residual"]):
        best = random_best
    kinds = ("spherical", "spiky")[: budget["starts"]]
    for index, kind in enumerate(kinds):
        if best is not None and best.get("certified"):
            break
        if best is not None and best.get("normals") is not None:
            n_planes = int(np.asarray(best["normals"]).shape[0])
            x0 = vector_from_planes(best["normals"], best["offsets"])
        else:
            normals, offsets = _sample_planes(target + 2, kind, np.random.default_rng(seed + index))
            n_planes = int(normals.shape[0])
            x0 = vector_from_planes(normals, offsets)
        de_best = differential_evolution_search(
            state,
            target,
            x0,
            n_planes,
            population=budget["population"],
            generations=budget["generations"],
            seed=seed + 31 * (index + 1),
            stage="A",
        )
        if de_best is not None and (best is None or de_best["residual"] < best["residual"]):
            best = de_best
        if best is not None:
            best = local_refine(state, target, best, budget["local"], seed + 101 + index, stage="A")

    if best is not None and best.get("certified"):
        ranged = differential_evolution_search(
            state,
            target,
            vector_from_planes(best["normals"], best["offsets"]),
            int(np.asarray(best["normals"]).shape[0]),
            population=max(8, budget["population"] // 2),
            generations=6,
            seed=seed + 7,
            stage="B",
        )
        if ranged is not None and ranged.get("passed") and (ranged.get("range") or 0) >= (best.get("range") or 0):
            best = ranged
        best = local_refine(state, target, best, budget["local"], seed + 303, stage="B")

    elapsed = time.perf_counter() - t0
    summary = {
        "target_faces": target,
        "screen": screen,
        "elapsed_s": elapsed,
        "evaluations": state.eval_index,
        "best": None if best is None else public_result(best) | {"target_faces": target},
        "certified_here": [row for row in state.certified if row.get("target_faces") == target],
    }
    state.counts_tried.append(summary)
    return summary


def uncertified_order() -> list[tuple[int, bool]]:
    order = [(count, True) for count in SCREEN_COUNTS]
    order.append((HIGH_CAP, False))
    order.extend((count, False) for count in RAISE_CAPS)
    order.extend((count, False) for count in MIDDLE_COUNTS)
    order.extend((count, True) for count in FLOOR_COUNTS)
    return order


def descent_targets(face_count: int) -> list[int]:
    """Lower the upper bound after a certificate: by 4 faces above 16, then by 1."""
    face_count = int(face_count)
    rebuilt = []
    if face_count <= 16:
        nxt = face_count - 1
    else:
        nxt = face_count - 4
    while nxt >= 6:
        rebuilt.append(nxt)
        if nxt > 16:
            nxt -= 4
            if nxt < 16:
                nxt = 16
        else:
            nxt -= 1
    return rebuilt


def lowest_certified_faces(state: SearchState) -> int | None:
    faces = [int(row["merged_faces"]) for row in state.certified if row.get("merged_faces") is not None]
    return min(faces) if faces else None


def write_status(state: SearchState, path: Path, extra: dict | None = None) -> None:
    payload = {
        "certified": state.certified,
        "lowest_certified_merged_faces": lowest_certified_faces(state),
        "counts_tried": state.counts_tried,
        "best_by_count": {str(k): v for k, v in state.best_by_count.items()},
        "best_support_by_count": {str(k): v for k, v in state.best_support_by_count.items()},
        "evaluations": state.eval_index,
        "candidate_log": str(state.log_path),
    }
    if extra:
        payload.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


def run_schedule(out_dir: Path, seed: int = 17, max_counts: int | None = None, workers: int = 4) -> dict:
    controls = run_controls()
    if not controls["ok"]:
        raise SystemExit("controls failed; search did not start")
    state = SearchState(out_dir, workers=workers)
    write_status(state, out_dir / "status.json", extra={"controls": controls, "phase": "controls_ok"})
    print("controls ok", flush=True)
    try:
        return _run_schedule_body(state, out_dir, seed, max_counts, controls)
    finally:
        state.close()


def _run_schedule_body(state, out_dir, seed, max_counts, controls) -> dict:

    certified_mode = False
    pending = uncertified_order()
    tried = set()
    steps = 0
    while pending:
        target, screen = pending.pop(0)
        if target in tried:
            continue
        if max_counts is not None and steps >= max_counts:
            break
        print(f"search merged-face target {target} screen={screen}", flush=True)
        summary = optimize_count(state, target, seed=seed + target, screen=screen)
        tried.add(target)
        steps += 1
        write_status(
            state,
            out_dir / "status.json",
            extra={"controls": controls, "phase": "search", "last_target": target},
        )
        print(
            json.dumps(
                {
                    "target": target,
                    "best_residual": None if summary["best"] is None else summary["best"].get("residual"),
                    "best_counts": None if summary["best"] is None else summary["best"].get("support_counts"),
                    "best_faces": None if summary["best"] is None else summary["best"].get("merged_faces"),
                    "elapsed_s": summary["elapsed_s"],
                    "certified": lowest_certified_faces(state),
                }
            ),
            flush=True,
        )
        lowest = lowest_certified_faces(state)
        if lowest is not None:
            certified_mode = True
            pending = [(count, count <= 16) for count in descent_targets(lowest) if count not in tried]
            print(f"certificate at {lowest} faces; descent {[c for c, _ in pending]}", flush=True)
        _ = certified_mode

        # Plan: if one descent count misses, try one fresh start at that same count.
        if certified_mode and not summary["certified_here"]:
            print(f"fresh start at missed descent count {target}", flush=True)
            retry = optimize_count(state, target, seed=seed + 1000 + target, screen=screen)
            state.counts_tried.append(retry)

    phase = "certified" if state.certified else "no_certificate"
    result = {
        "controls": controls,
        "certified": state.certified,
        "lowest_certified_merged_faces": lowest_certified_faces(state),
        "counts_tried": [
            {
                "target_faces": row["target_faces"],
                "elapsed_s": row["elapsed_s"],
                "best_faces": None if row["best"] is None else row["best"].get("merged_faces"),
                "best_counts": None if row["best"] is None else row["best"].get("support_counts"),
                "best_range": None if row["best"] is None else row["best"].get("range"),
                "best_residual": None if row["best"] is None else row["best"].get("residual"),
                "best_passed": None if row["best"] is None else row["best"].get("passed"),
            }
            for row in state.counts_tried
        ],
        "evaluations": state.eval_index,
        "phase": phase,
    }
    write_status(state, out_dir / "status.json", extra=result)
    return result


def _count_rows(state: SearchState) -> list[dict]:
    return [
        {
            "target_faces": row["target_faces"],
            "elapsed_s": row["elapsed_s"],
            "best_faces": None if row["best"] is None else row["best"].get("merged_faces"),
            "best_counts": None if row["best"] is None else row["best"].get("support_counts"),
            "best_range": None if row["best"] is None else row["best"].get("range"),
            "best_residual": None if row["best"] is None else row["best"].get("residual"),
            "best_passed": None if row["best"] is None else row["best"].get("passed"),
        }
        for row in state.counts_tried
    ]


def _clear_work(state: SearchState) -> None:
    if not state.work_dir.exists():
        return
    for path in state.work_dir.glob("cand_*.stl"):
        path.unlink()


def run_raise_cap(
    out_dir: Path,
    counts: tuple[int, ...],
    stop_at: int,
    status_name: str,
    summary_name: str,
    seed: int = 17,
    workers: int = 4,
) -> dict:
    """Raise the uncertified cap in the given order, stopping at stop_at or a certificate."""
    controls = run_controls()
    if not controls["ok"]:
        raise SystemExit("controls failed; search did not start")
    state = SearchState(out_dir, workers=workers)
    print("controls ok", flush=True)
    certified_mode = False
    try:
        pending = list(counts)
        tried = set()
        while pending:
            target = pending.pop(0)
            if target in tried:
                continue
            print(f"search merged-face target {target} screen=False", flush=True)
            summary = optimize_count(state, target, seed=seed + target, screen=False)
            tried.add(target)
            _clear_work(state)
            write_status(
                state,
                out_dir / status_name,
                extra={"controls": controls, "phase": "raise_cap", "last_target": target},
            )
            print(
                json.dumps(
                    {
                        "target": target,
                        "best_residual": None if summary["best"] is None else summary["best"].get("residual"),
                        "best_counts": None if summary["best"] is None else summary["best"].get("support_counts"),
                        "best_faces": None if summary["best"] is None else summary["best"].get("merged_faces"),
                        "best_range": None if summary["best"] is None else summary["best"].get("range"),
                        "elapsed_s": summary["elapsed_s"],
                        "certified": lowest_certified_faces(state),
                    }
                ),
                flush=True,
            )
            lowest = lowest_certified_faces(state)
            if lowest is not None:
                certified_mode = True
                pending = [count for count in descent_targets(lowest) if count not in tried]
                print(f"certificate at {lowest} faces; descent {pending}", flush=True)
            elif target == stop_at and not certified_mode:
                break
            # Plan: if one descent count misses, try one fresh start at that same count.
            if certified_mode and not summary["certified_here"]:
                print(f"fresh start at missed descent count {target}", flush=True)
                optimize_count(state, target, seed=seed + 1000 + target, screen=target <= 16)
                _clear_work(state)
        result = {
            "controls_ok": True,
            "certified": state.certified,
            "lowest_certified_merged_faces": lowest_certified_faces(state),
            "counts_tried": _count_rows(state),
            "evaluations": state.eval_index,
            "phase": "certified" if state.certified else "no_certificate",
            "stop_at": stop_at,
        }
        write_status(state, out_dir / status_name, extra=result)
        (out_dir / summary_name).write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        state.close()


def run_above_96(out_dir: Path, seed: int = 17, workers: int = 4) -> dict:
    """Raise the uncertified cap above 96 in steps of 16, stopping at 192 or a certificate."""
    return run_raise_cap(
        out_dir,
        ABOVE_96,
        192,
        "raise-cap-status.json",
        "raise-cap-summary.json",
        seed=seed,
        workers=workers,
    )


def run_to_1008(out_dir: Path, seed: int = 17, workers: int = 4) -> dict:
    """Raise the uncertified cap above 192 in steps of 16, stopping at 1008 or a certificate."""
    return run_raise_cap(
        out_dir,
        TO_1008,
        1008,
        "to-1008-status.json",
        "to-1008-summary.json",
        seed=seed,
        workers=workers,
    )


def improved_order() -> list[tuple[int, bool]]:
    order = uncertified_order()
    order.extend((count, False) for count in ABOVE_96)
    order.extend((count, False) for count in TO_1008)
    return order


def run_improved(out_dir: Path, seed: int = 17, workers: int = 4) -> dict:
    """Run the improved schedule through 1008 faces, or stop at a certificate and descend."""
    controls = run_controls()
    if not controls["ok"]:
        raise SystemExit("controls failed; search did not start")
    state = SearchState(out_dir, workers=workers)
    print("controls ok", flush=True)
    certified_mode = False
    try:
        pending = improved_order()
        tried = set()
        while pending:
            target, screen = pending.pop(0)
            if target in tried:
                continue
            print(f"search merged-face target {target} screen={screen}", flush=True)
            summary = optimize_count(state, target, seed=seed + target, screen=screen)
            tried.add(target)
            _clear_work(state)
            write_status(
                state,
                out_dir / "improved-status.json",
                extra={"controls": controls, "phase": "improved", "last_target": target},
            )
            best_support = state.best_support_by_count.get(target)
            print(
                json.dumps(
                    {
                        "target": target,
                        "best_residual": None if summary["best"] is None else summary["best"].get("residual"),
                        "best_counts": None if summary["best"] is None else summary["best"].get("support_counts"),
                        "best_support": None if best_support is None else best_support.get("support_counts"),
                        "best_faces": None if summary["best"] is None else summary["best"].get("merged_faces"),
                        "best_range": None if summary["best"] is None else summary["best"].get("range"),
                        "elapsed_s": summary["elapsed_s"],
                        "certified": lowest_certified_faces(state),
                    }
                ),
                flush=True,
            )
            lowest = lowest_certified_faces(state)
            if lowest is not None:
                certified_mode = True
                pending = [(count, count <= 16) for count in descent_targets(lowest) if count not in tried]
                print(f"certificate at {lowest} faces; descent {[c for c, _ in pending]}", flush=True)
            if certified_mode and not summary["certified_here"]:
                print(f"fresh start at missed descent count {target}", flush=True)
                optimize_count(state, target, seed=seed + 1000 + target, screen=target <= 16)
                _clear_work(state)
        result = {
            "controls_ok": True,
            "certified": state.certified,
            "lowest_certified_merged_faces": lowest_certified_faces(state),
            "counts_tried": _count_rows(state),
            "best_support_by_count": {str(k): v for k, v in state.best_support_by_count.items()},
            "evaluations": state.eval_index,
            "phase": "certified" if state.certified else "no_certificate",
            "candidate_log": str(state.log_path),
        }
        write_status(state, out_dir / "improved-status.json", extra=result)
        (out_dir / "improved-summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
    finally:
        state.close()


def main():
    parser = argparse.ArgumentParser(description="Search polyhedral gömböcs.")
    parser.add_argument("--schedule", action="store_true")
    parser.add_argument("--raise-cap", action="store_true")
    parser.add_argument("--raise-to-1008", action="store_true")
    parser.add_argument("--improved", action="store_true")
    parser.add_argument("--faces", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--max-counts", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--check", help="Score one STL with the current checker")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(public_result(evaluate_mesh_file(args.check)), indent=2))
        return
    out_dir = Path(args.out)
    if args.faces is not None:
        controls = run_controls()
        if not controls["ok"]:
            raise SystemExit("controls failed; search did not start")
        state = SearchState(out_dir, workers=args.workers)
        try:
            summary = optimize_count(state, args.faces, seed=args.seed, screen=args.faces <= 12)
            write_status(state, out_dir / "status.json", extra={"controls": controls, "last": summary})
            print(json.dumps(summary, indent=2, default=str))
        finally:
            state.close()
        return
    if args.raise_cap:
        result = run_above_96(out_dir, seed=args.seed, workers=args.workers)
        print(json.dumps({k: result[k] for k in ("phase", "lowest_certified_merged_faces", "evaluations")}, indent=2))
        return
    if args.raise_to_1008:
        result = run_to_1008(out_dir, seed=args.seed, workers=args.workers)
        print(json.dumps({k: result[k] for k in ("phase", "lowest_certified_merged_faces", "evaluations")}, indent=2))
        return
    if args.improved:
        result = run_improved(out_dir, seed=args.seed, workers=args.workers)
        print(json.dumps({k: result[k] for k in ("phase", "lowest_certified_merged_faces", "evaluations")}, indent=2))
        return
    result = run_schedule(out_dir, seed=args.seed, max_counts=args.max_counts, workers=args.workers)
    print(json.dumps({k: result[k] for k in ("phase", "lowest_certified_merged_faces", "evaluations")}, indent=2))


if __name__ == "__main__":
    main()
