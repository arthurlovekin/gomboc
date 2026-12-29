"""Negative controls that must fail before the polyhedral search starts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from eval.mesh_io import load_triangles
from eval.score import score_mesh
from eval.validator import prepare_mesh, validate_stl
from search.polyhedral_eval import merged_face_count

ROOT = Path(__file__).resolve().parents[1]
STORE_MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")

CONTROLS = [
    {
        "name": "cube",
        "path": ROOT / "eval" / "stl" / "Cube.stl",
        "merged_faces": 6,
        "counts": {"S": 6, "U": 8, "saddle": 12},
    },
    {
        "name": "right_triangular_pyramid",
        "path": ROOT / "eval" / "stl" / "right_triangular_pyramid.stl",
        "merged_faces": None,
        "counts": {"S": 4, "U": 4, "saddle": 6},
    },
    {
        "name": "withdrawn_9mf",
        "path": ROOT / "eval" / "stl" / "poly_strict_gomboc_9mf.stl",
        "merged_faces": 9,
        "counts": {"S": 8, "U": 10, "saddle": 16},
    },
    {
        "name": "withdrawn_lowest_8mf",
        "path": STORE_MEDIA / "poly-lowest-8mf.stl",
        "merged_faces": 8,
        "counts": {"S": 5, "U": 8, "saddle": 11},
    },
    {
        "name": "withdrawn_spiky_8mf",
        "path": STORE_MEDIA / "poly-spiky-8mf.stl",
        "merged_faces": 8,
        "counts": {"S": 5, "U": 3, "saddle": 6},
    },
    {
        "name": "withdrawn_round_9mf",
        "path": STORE_MEDIA / "poly-round-9mf.stl",
        "merged_faces": 9,
        "counts": {"S": 6, "U": 7, "saddle": 11},
    },
]


def run_control(spec: dict) -> dict:
    path = Path(spec["path"])
    row = {
        "name": spec["name"],
        "path": str(path),
        "exists": path.is_file(),
        "ok": False,
    }
    if not path.is_file():
        row["error"] = "missing control mesh"
        return row
    report = validate_stl(str(path))
    geometry = merged_face_count(str(path))
    score = None
    if report.get("com") is not None:
        welded, _scaled = prepare_mesh(load_triangles(str(path)))
        score = score_mesh(report, welded.vertices)
    counts = report.get("support_counts") or {}
    expected = spec["counts"]
    counts_ok = (
        int(counts.get("S", -1)) == expected["S"]
        and int(counts.get("U", -1)) == expected["U"]
        and int(counts.get("saddle", -1)) == expected["saddle"]
    )
    faces_ok = spec["merged_faces"] is None or geometry["merged_faces"] == spec["merged_faces"]
    failed = report.get("passed") is False
    row.update(
        {
            "passed": bool(report.get("passed")),
            "support_counts": {
                "S": int(counts.get("S", 0)),
                "U": int(counts.get("U", 0)),
                "saddle": int(counts.get("saddle", 0)),
            },
            "merged_faces": geometry["merged_faces"],
            "triangles": geometry["triangles"],
            "vertices": geometry["vertices"],
            "range": None if score is None else float(score["range"]),
            "certified": False if score is None else bool(score.get("certified")),
            "reasons": report.get("reasons"),
            "ok": bool(failed and counts_ok and faces_ok),
        }
    )
    return row


def run_controls() -> dict:
    rows = [run_control(spec) for spec in CONTROLS]
    return {
        "ok": all(row["ok"] for row in rows),
        "controls": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Run polyhedral checker controls.")
    parser.add_argument("--json")
    args = parser.parse_args()
    result = run_controls()
    print(json.dumps(result, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=2), encoding="utf-8")
    raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
