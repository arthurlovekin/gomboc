import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CERT = ROOT / "analytic" / "certified" / "popularized"
SUMMARY = CERT / "summary.json"
ALIGNSPLIT = CERT / "alignsplit_L0.12_p0.04.json"


@pytest.fixture(scope="module", autouse=True)
def _ensure_popularized_certificates():
    if SUMMARY.exists() and ALIGNSPLIT.exists():
        return
    from analytic.popularized_shape_run import main

    main()


def test_popularized_summary_lists_construction_and_whole_body_matches():
    data = json.loads(SUMMARY.read_text(encoding="utf-8"))
    assert data["solved"] is False
    construction = data["construction_match"]
    assert construction["checker"] == "support_function_edge_hull"
    assert construction["range"] >= 0.10
    assert construction["stable_hessian"] >= 0.004947272880806503
    assert construction["stable_height_change"] >= 2.4755698698197826e-05
    assert construction["finder_counts"] == {"stable": 1, "unstable": 0, "saddle": 0, "degenerate": 0}
    assert data["whole_body_smooth"]["range"] >= 0.10
    assert data["whole_body_crease"]["helix_share"] > 0.95


def test_aligned_split_certificate_has_silhouette_comparison():
    report = json.loads(ALIGNSPLIT.read_text(encoding="utf-8"))
    assert report["accepted"] is True
    cmp = report["popularized_comparison"]
    assert cmp["side_silhouette_rmse_hull_vs_binary"] < 0.15
    assert cmp["side_silhouette_rmse_vs_binary"] < 0.45