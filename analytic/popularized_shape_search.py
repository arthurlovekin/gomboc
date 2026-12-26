"""Grid search for edged bodies that mimic the popularized four-branch layout.

Keeps the main crease on the tracked radius ridge and varies branch poke.
``solved`` stays false until a physical print confirms rollback.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import INTERSECTION, intersection_body, surface_cloud
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull
from analytic.whole_body_search import helix_radius_share

from analytic.aligned_crease_run import _branches  # noqa: PLC2701 — shared branch layout


def _grid():
    body = intersection_body()
    cloud = surface_cloud(body, n_polar=100, n_azimuth=200)
    rows = []
    main_half = 0.16
    main_poke = 0.070
    main = aligned_crease_curve(body, main_half, main_poke, fade=True, count=41)
    for branch_length in (0.10, 0.12, 0.14, 0.16):
        for branch_poke in (0.025, 0.030, 0.035, 0.040, 0.045):
            branches = _branches(body, branch_length, branch_poke)
            name = "popsplit_bl{}_bp{}".format(branch_length, branch_poke)
            anchors = anchors_from_samples(main)
            for branch in branches:
                anchors.extend(np.asarray(point, dtype=np.float64) for point in branch)
            report = check_edge_hull(
                body,
                anchors,
                main,
                name,
                "popularized_aligned_split",
                True,
                branches=branches,
                cloud=cloud,
                n_polar=100,
                n_azimuth=200,
            )
            rad = report["radius"]
            share = helix_radius_share(rad["rho_min"], rad["rho_max"]) if report["accepted"] else None
            rows.append(
                {
                    "name": name,
                    "branch_length": branch_length,
                    "branch_poke": branch_poke,
                    "accepted": report["accepted"],
                    "range": None if not report["accepted"] else rad["range"],
                    "helix_share": share,
                    "hessian": None
                    if report["stable_well"] is None
                    else report["stable_well"]["smaller_abs_hessian"],
                    "height": None
                    if report["stable_well"] is None
                    else report["stable_well"]["height_change_distance_0_10"],
                    "reasons": report["reasons"],
                }
            )
            print(json.dumps(rows[-1]), flush=True)
    accepted = [r for r in rows if r["accepted"]]
    accepted.sort(key=lambda r: (-(r["helix_share"] or 0), -(r["range"] or 0)))
    Path("analytic/popularized_shape_search_summary.json").write_text(
        json.dumps({"accepted": accepted, "all": rows}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    _grid()