import json
from pathlib import Path

from eval.commercial_curves import measure_mesh_curves

ROOT = Path(__file__).resolve().parents[1]


def test_gomboc_binary_curves_have_crest_and_split_features():
    data = measure_mesh_curves(ROOT / "eval" / "stl" / "gomboc_binary.stl", surface_count=8_000)
    assert len(data["crest_path"]["samples"]) > 40
    assert data["crest_path"]["apex"]["rho"] > 0.99
    assert data["split"]["sharp_junction"] is not None
    assert data["split"]["sharp_junction"]["sharp_edge_degree"] >= 3
    assert len(data["side_profile"]) > 50
    assert len(data["plan_outline"]["polar_samples"]) > 50


def test_mesh_fit_results_exists_after_popularized_mesh_fit():
    path = ROOT / "analytic" / "certified" / "popularized" / "mesh_fit_results.json"
    if not path.exists():
        from analytic.popularized_mesh_fit import main

        main()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "rankings" in payload
    assert payload["rankings"]["gomboc_binary.stl"]["best_combined"]