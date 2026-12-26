import json
from pathlib import Path

import numpy as np

from eval.commercial_curves import measure_mesh_curves

ROOT = Path(__file__).resolve().parents[1]


def test_gomboc_binary_curves_have_crest_and_split_features():
    data = measure_mesh_curves(ROOT / "eval" / "stl" / "gomboc_binary.stl", surface_count=24_000)
    assert data["crest_path"]["resolved"]
    assert len(data["crest_path"]["samples"]) >= 12
    assert data["crest_path"]["apex"]["polar"] < np.deg2rad(35)
    assert data["crest_path"]["apex"]["rho"] > 0.99
    assert data["orientation"]["claims_stable_or_unstable_axis"] is False
    assert data["orientation"]["equilibrium_audit_binary"]["unique_stable_and_unstable"] is False
    cls = data["crest_path"]["classification"]
    assert cls["kind"] in {"helix", "helical_trend", "mostly_planar_ridge", "neither", "insufficient"}
    assert len(data["side_profile"]) > 50
    assert len(data["plan_outline"]["polar_samples"]) > 50


def test_mesh_fit_results_exists_after_popularized_mesh_fit():
    path = ROOT / "analytic" / "certified" / "popularized" / "mesh_fit_results.json"
    if not path.exists():
        from analytic.popularized_mesh_fit import main

        main()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "rankings" in payload
    rankings = payload["rankings"]["gomboc_binary.stl"]
    assert rankings["best_silhouette_significant"]
    assert "best_combined_significant" in rankings