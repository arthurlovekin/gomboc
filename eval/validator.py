"""Mesh certification pipeline.

Entry point: `validate_stl(path)` or `python -m eval.validator mesh.stl`.

The pipeline loads the STL, welds coincident vertices, orients the closed
mesh, and only then computes volume and center of mass. Equilibria are
support tests on coplanar-merged faces, edges, and vertices. A reported
contact fails when its point is not on the mesh.

`passed` is true only for a convex watertight body with exactly one stable
support, one unstable support, and no saddle. The historical script
`eval/gomboc_checker.py` is unchanged and is not this certificate.
"""

from __future__ import annotations

import argparse

import numpy as np

from eval.geometry import is_convex, is_watertight_manifold, mass_properties_mesh
from eval.mesh_io import load_triangles
from eval.report import summarize, write_json
from eval.support import (
    claim_point_on_mesh,
    max_point_mesh_error,
    support_counts,
    support_equilibria,
)
from eval.tolerances import Tolerances, scaled_tolerances
from eval.topology import orient_mesh, weld_mesh


def _empty_report(path, reason):
    return {
        "path": path,
        "passed": False,
        "reasons": [reason],
        "convex": None,
        "watertight": None,
        "oriented": None,
        "volume": None,
        "com": None,
        "support_counts": {"S": 0, "U": 0, "saddle": 0},
        "equilibria": [],
        "max_equilibrium_mesh_error": None,
        "tolerances": None,
        "warnings": [],
    }


def prepare_mesh(triangles: np.ndarray, tolerances: Tolerances | None = None):
    """Weld, orient, and return the mesh with scaled tolerances.

    Volume and center of mass are not computed here. Callers that need them
    must use the oriented mesh.
    """
    prelim = scaled_tolerances(np.asarray(triangles, dtype=np.float64).reshape(-1, 3), tolerances)
    welded = weld_mesh(triangles, prelim["weld"])
    if not is_watertight_manifold(welded):
        raise ValueError("mesh is not watertight or not 2-manifold")
    oriented = orient_mesh(welded)
    scaled = scaled_tolerances(oriented.vertices, tolerances)
    return oriented, scaled


def validate_stl(path: str, tolerances: Tolerances | None = None) -> dict:
    try:
        triangles = load_triangles(path)
    except Exception as exc:
        return _empty_report(path, f"unreadable mesh: {exc}")

    try:
        welded, scaled = prepare_mesh(triangles, tolerances)
    except Exception as exc:
        return _empty_report(path, f"mesh preparation failed: {exc}")

    try:
        volume, com = mass_properties_mesh(welded)
        watertight = is_watertight_manifold(welded)
        convex = is_convex(welded, scaled["contact"])
        reasons = []
        warnings = []
        if not watertight:
            reasons.append("mesh is not watertight or not 2-manifold")
        if not convex:
            reasons.append("mesh is not convex")

        equilibria = []
        counts = {"S": 0, "U": 0, "saddle": 0}
        mesh_error = None
        if watertight and convex:
            found = support_equilibria(welded, com, scaled["contact"])
            off_mesh = [
                item
                for item in found
                if not claim_point_on_mesh(welded, item.point, scaled["contact"])
            ]
            mesh_error = max_point_mesh_error(welded, found, scaled["contact"])
            if off_mesh or (mesh_error is not None and mesh_error > scaled["contact"]):
                reasons.append("equilibrium point is not on the mesh")
            counts = support_counts(found)
            equilibria = [
                {
                    "kind": item.kind,
                    "feature": item.feature,
                    "index": int(item.index),
                    "point": item.point.tolist(),
                    "merged_face_ids": list(item.merged_face_ids),
                }
                for item in found
            ]
            if not (counts["S"] == 1 and counts["U"] == 1 and counts["saddle"] == 0):
                reasons.append(
                    "support counts are "
                    f"S={counts['S']} U={counts['U']} saddle={counts['saddle']}, "
                    "need S=1 U=1 saddle=0"
                )
            checksum = counts["S"] - counts["saddle"] + counts["U"]
            if checksum != 2:
                reasons.append(f"Poincare-Hopf checksum S - saddles + U = {checksum}, expected 2")

        return {
            "path": path,
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "convex": convex,
            "watertight": watertight,
            "oriented": True,
            "volume": float(volume),
            "com": com.tolist(),
            "support_counts": counts,
            "equilibria": equilibria,
            "max_equilibrium_mesh_error": mesh_error,
            "tolerances": {
                "weld": scaled["weld"],
                "contact": scaled["contact"],
                "height": scaled["height"],
            },
            "warnings": warnings,
        }
    except Exception as exc:
        return _empty_report(path, f"validation failed: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Certify a closed mesh.")
    parser.add_argument("stl_path")
    parser.add_argument("--json")
    args = parser.parse_args()
    report = validate_stl(args.stl_path)
    print(summarize(report))
    if args.json:
        write_json(args.json, report)


if __name__ == "__main__":
    main()
