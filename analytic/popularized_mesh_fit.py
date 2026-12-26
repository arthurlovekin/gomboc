"""Fit certified passing gömböc STLs to measured commercial mesh curves.

Reference curves use the commercial geometry frame from ``eval.commercial_curves``.
``combined_rmse`` is reported only when crest extraction resolved on **both**
reference and candidate. ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.commercial_curves import commercial_reference_frame, curve_distance, measure_mesh_curves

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
        if isinstance(data.get("radius"), dict) and "range" in data["radius"]:
            return float(data["radius"]["range"])
        pr = data.get("robustness", {}).get("polished_radius", {})
        if isinstance(pr, dict) and "range" in pr:
            return float(pr["range"])
    return None


def _passing_names():
    names = set()
    skip = {"summary.json", "mesh_reference_curves.json", "mesh_fit_results.json"}
    for path in CERT_ROOT.rglob("*.json"):
        if path.name in skip:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if data.get("accepted") is True or data.get("certified") is True:
            names.add(path.stem)
    return sorted(names)


def _stl_path(name: str) -> Path | None:
    for base in (MEDIA, ROOT / "gomboc_stl"):
        candidate = base / (name + ".stl")
        if candidate.exists():
            return candidate
    return None


def _rank(pool, ref_key: str, metric: str):
    usable = [row for row in pool if row[ref_key].get(metric) is not None]
    return sorted(usable, key=lambda r: r[ref_key][metric])


def main():
    if not REF_PATH.exists():
        from eval.commercial_curves import main as measure_main

        measure_main()
    references = json.loads(REF_PATH.read_text(encoding="utf-8"))
    rot, orient_meta, seed_theta = commercial_reference_frame(ROOT)
    hull_locus = references["gomboc_binary_hull.stl"]["crest_path"]["samples"]
    rows = []
    for name in _passing_names():
        stl = _stl_path(name)
        if stl is None:
            continue
        measured = measure_mesh_curves(
            stl,
            rot=rot,
            orient_meta=orient_meta,
            crest_seed_theta=seed_theta,
            crest_theta_locus=hull_locus,
        )
        row = {
            "name": name,
            "stl": str(stl),
            "certified_range": _certified_range(name),
            "crest_resolved": measured["crest_path"].get("resolved"),
        }
        for ref_key in ("gomboc_binary.stl", "gomboc_binary_hull.stl"):
            row[ref_key] = curve_distance(references[ref_key], measured)
        rows.append(row)

    significant = [r for r in rows if r["certified_range"] is None or r["certified_range"] >= 0.10]
    summary = {"references": REF_PATH.as_posix(), "fits": rows, "rankings": {}}
    for ref_key in ("gomboc_binary.stl", "gomboc_binary_hull.stl"):
        comb_pool = _rank(significant, ref_key, "combined_rmse")
        sil_pool = _rank(significant, ref_key, "silhouette_rmse")
        summary["rankings"][ref_key] = {
            "reference_crest_resolved": references[ref_key]["crest_path"].get("resolved"),
            "candidates_with_crest_and_combined_scored": len(comb_pool),
            "best_silhouette_significant": sil_pool[0]["name"] if sil_pool else None,
            "best_combined_significant": comb_pool[0]["name"] if comb_pool else None,
            "best_combined_significant_value": comb_pool[0][ref_key]["combined_rmse"] if comb_pool else None,
            "silhouette_top5": [sil_pool[i]["name"] for i in range(min(5, len(sil_pool)))],
            "combined_top5": [comb_pool[i]["name"] for i in range(min(5, len(comb_pool)))],
        }
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["rankings"], indent=2))


if __name__ == "__main__":
    main()