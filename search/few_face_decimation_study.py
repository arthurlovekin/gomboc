"""Decimate certified print STLs and re-run eval.validator.

Run from repo root: python3 -m search.few_face_decimation_study
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import trimesh

from eval.mesh_io import load_triangles
from eval.validator import validate_stl

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_decimation"
CERT_ROOT = Path(__file__).resolve().parents[1] / "analytic" / "certified"

FACE_TARGETS = [
    None,
    200_000,
    100_000,
    50_000,
    25_000,
    12_800,
    6_400,
    3_200,
    1_600,
    800,
    400,
    200,
    150,
    100,
]


def mesh_counts(path: Path) -> tuple[int, int]:
    tris = load_triangles(str(path))
    verts = np.unique(tris.reshape(-1, 3), axis=0)
    return int(len(verts)), int(len(tris))


def load_cert_meta(stem: str) -> dict:
    for path in CERT_ROOT.rglob(stem + ".json"):
        return json.loads(path.read_text(encoding="utf-8"))
    json_path = MEDIA / (stem + ".json")
    if json_path.is_file():
        return json.loads(json_path.read_text(encoding="utf-8"))
    return {}


def robustness_from_cert(meta: dict) -> dict:
    out = {"checker": meta.get("checker") or meta.get("validator") or "analytic.validator.certify"}
    if meta.get("certified"):
        rob = meta.get("robustness") or {}
        wells = rob.get("wells") or {}
        stable = wells.get("stable") or {}
        polished = rob.get("polished_radius") or meta.get("radius") or {}
        out["range"] = polished.get("range") or meta.get("radius", {}).get("range")
        out["hessian"] = stable.get("smaller_abs_hessian")
        out["height_0_10"] = stable.get("height_change_distance_0_10")
    elif meta.get("accepted"):
        well = meta.get("stable_well") or {}
        rad = meta.get("radius") or {}
        out["range"] = rad.get("range")
        out["hessian"] = well.get("smaller_abs_hessian")
        out["height_0_10"] = well.get("height_change_distance_0_10")
    return out


def equilibrium_counts(report: dict) -> dict:
    clusters = report.get("clustered_equilibria") or []
    return {
        "S": sum(c["type"] == "stable" for c in clusters),
        "U": sum(c["type"] == "unstable" for c in clusters),
        "saddle": sum(c["type"] == "saddle" for c in clusters),
    }


def decimate_to_faces(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
    current = int(len(mesh.faces))
    if current <= target_faces:
        return mesh.copy()
    reduction = 1.0 - float(target_faces) / float(current)
    reduction = min(max(reduction, 0.001), 0.999)
    simplified = mesh.simplify_quadric_decimation(reduction)
    if simplified is None or len(simplified.faces) == 0:
        raise RuntimeError("decimation returned empty mesh")
    return simplified


def study_stl(stl_path: Path) -> dict:
    stem = stl_path.stem
    meta = load_cert_meta(stem)
    rob = robustness_from_cert(meta)
    v0, f0 = mesh_counts(stl_path)
    base_mesh = trimesh.load(str(stl_path), process=True)
    if not isinstance(base_mesh, trimesh.Trimesh):
        base_mesh = base_mesh.dump(concatenate=True)

    rows = []
    lowest_pass = None
    for target in FACE_TARGETS:
        t0 = time.perf_counter()
        if target is None:
            work_path = stl_path
            nf, nv = f0, v0
        else:
            if target >= len(base_mesh.faces):
                simp = base_mesh
            else:
                simp = decimate_to_faces(base_mesh, target)
            work_dir = OUT / stem
            work_dir.mkdir(parents=True, exist_ok=True)
            work_path = work_dir / f"f{len(simp.faces)}.stl"
            simp.export(str(work_path))
            nv = int(len(simp.vertices))
            nf = int(len(simp.faces))
        report = validate_stl(str(work_path))
        counts = equilibrium_counts(report)
        elapsed = time.perf_counter() - t0
        row = {
            "target_faces": target,
            "faces": nf,
            "vertices": nv,
            "passed": bool(report["passed"]),
            "counts": counts,
            "reasons": report.get("reasons") or [],
            "warnings": report.get("warnings") or [],
            "path": str(work_path) if target is not None else str(stl_path),
            "elapsed_s": elapsed,
        }
        rows.append(row)
        if report["passed"] and lowest_pass is None:
            lowest_pass = row
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"{stem}: target={target} faces={nf} {status} S={counts['S']} U={counts['U']} "
            f"sad={counts['saddle']} reasons={row['reasons'][:1]}",
            flush=True,
        )
        if target is not None and nf <= 100 and not report["passed"]:
            break

    return {
        "name": stem,
        "source_stl": str(stl_path),
        "baseline": {"vertices": v0, "faces": f0},
        "robustness": rob,
        "analytic_certified": bool(meta.get("certified")),
        "edge_accepted": bool(meta.get("accepted")),
        "lowest_mesh_pass": lowest_pass,
        "series": rows,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    stls = sorted(MEDIA.glob("*.stl"))
    results = []
    for stl_path in stls:
        print(f"\n### {stl_path.name}", flush=True)
        try:
            results.append(study_stl(stl_path))
        except Exception as exc:
            print(f"ERROR {stl_path.name}: {exc}", flush=True)
            results.append({"name": stl_path.stem, "error": str(exc)})
    summary_path = OUT / "decimation_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nWrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()