"""Fit certified passing gömböc STLs to measured commercial mesh curves.

Reference curves come from ``eval.commercial_curves`` on
``eval/stl/gomboc_binary.stl`` and ``gomboc_binary_hull.stl``. ``solved`` stays
false.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.commercial_curves import curve_distance, measure_mesh_curves

ROOT = Path(__file__).resolve().parents[1]
CERT_ROOT = ROOT / "analytic" / "certified"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
OUT = CERT_ROOT / "popularized" / "mesh_fit_results.json"
REF_PATH = CERT_ROOT / "popularized" / "mesh_reference_curves.json"


def _certified_range(name: str) -> float | None:
    for path in CERT_ROOT.rglob(name + ".json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        rad = data.get("radius") or data.get("robustness", {}).get("polished_radius")
        if isinstance(rad, dict) and "range" in rad:
            return float(rad["range"])
        if "robustness" in data:
            pr = data["robustness"].get("polished_radius", {})
            if "range" in pr:
                return float(pr["range"])
    return None


def _passing_names():
    names = set()
    for path in CERT_ROOT.rglob("*.json"):
        if path.name in {"summary.json", "mesh_reference_curves.json", "mesh_fit_results.json"}:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if data.get("accepted") is True:
            names.add(path.stem)
        if data.get("certified") is True:
            names.add(path.stem)
    return sorted(names)


def _stl_path(name: str) -> Path | None:
    for base in (MEDIA, ROOT / "gomboc_stl"):
        candidate = base / (name + ".stl")
        if candidate.exists():
            return candidate
    return None


def main():
    if not REF_PATH.exists():
        from eval.commercial_curves import main as measure_main

        measure_main()
    references = json.loads(REF_PATH.read_text(encoding="utf-8"))
    rows = []
    for name in _passing_names():
        stl = _stl_path(name)
        if stl is None:
            continue
        measured = measure_mesh_curves(stl)
        row = {"name": name, "stl": str(stl), "certified_range": _certified_range(name)}
        for ref_key in ("gomboc_binary.stl", "gomboc_binary_hull.stl"):
            row[ref_key] = curve_distance(references[ref_key], measured)
        rows.append(row)
    def _rank(ref_key: str, metric: str):
        return sorted(rows, key=lambda r: r[ref_key][metric])

    significant = [r for r in rows if r["certified_range"] is None or r["certified_range"] >= 0.10]

    def _rank_rows(ref_key: str, metric: str, pool):
        return sorted(pool, key=lambda r: r[ref_key][metric])

    summary = {"references": REF_PATH.as_posix(), "fits": rows, "rankings": {}}
    for ref_key in ("gomboc_binary.stl", "gomboc_binary_hull.stl"):
        summary["rankings"][ref_key] = {
            "combined_rmse_all": [_rank_rows(ref_key, "combined_rmse", rows)[i]["name"] for i in range(min(5, len(rows)))],
            "combined_rmse_significant_range": [
                _rank_rows(ref_key, "combined_rmse", significant)[i]["name"] for i in range(min(5, len(significant)))
            ],
            "silhouette_rmse_significant_range": [
                _rank_rows(ref_key, "silhouette_rmse", significant)[i]["name"]
                for i in range(min(5, len(significant)))
            ],
        }
        pool = significant if significant else rows
        summary["rankings"][ref_key]["best_combined_significant"] = _rank_rows(ref_key, "combined_rmse", pool)[0]["name"]
        summary["rankings"][ref_key]["best_silhouette_significant"] = _rank_rows(ref_key, "silhouette_rmse", pool)[0]["name"]
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["rankings"], indent=2))


if __name__ == "__main__":
    main()