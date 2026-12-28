"""Archive the sparse convex-hull gömböc (fewest faces found in this study).

The hull uses a 28x56 surface cloud plus the standard aligned-clean crease on
``alignclean_L0.60_p0.007``. It is accepted only by ``support_function_edge_hull``.
The discrete mesh validator still reports extra clustered equilibria along the
crease; the analytic edge checker remains the certificate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.aligned_crease_search import aligned_crease_curve, crease_alignment
from analytic.split_helix_search import intersection_body, surface_cloud
from analytic.unstable_edge_search import (
    anchors_from_samples,
    check_edge_hull,
    write_certificate,
    write_edge_stl,
)
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE

NAME = "alignclean_sparse_L0.60_p0.007_28x56"
N_POLAR = 28
N_AZIMUTH = 56
CERT_DIR = Path(__file__).resolve().parents[1] / "analytic" / "certified" / "few_face"


def build_report():
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    dense = surface_cloud(body, n_polar=N_POLAR, n_azimuth=N_AZIMUTH)
    report = check_edge_hull(
        body,
        anchors,
        samples,
        NAME,
        "aligned_clean",
        True,
        cloud=dense,
        n_polar=N_POLAR,
        n_azimuth=N_AZIMUTH,
    )
    report["hull_cloud"] = {"n_polar": N_POLAR, "n_azimuth": N_AZIMUTH}
    report["parameters"] = {
        "half_length": CLEAN_HALF_LENGTH,
        "poke": CLEAN_POKE,
        "fade": True,
        "power": 2.0,
        "count": CLEAN_COUNT,
        "parent": "alignclean_L0.60_p0.007",
        "notes": (
            "Convex hull of a 28x56 smooth surface cloud plus crease anchors. "
            "Fewest face count found that still passes support_function_edge_hull "
            "for this crease family in the Dec 2026 few-face study."
        ),
    }
    report["alignment"] = crease_alignment(body, samples)
    return report, body, np.vstack((dense, np.asarray(anchors))), samples


def main():
    report, body, points, _samples = build_report()
    if not report["accepted"]:
        print("REJECT", report.get("reasons"), flush=True)
        return 1
    stable = report["exposed_smooth_equilibria"][0]
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERT_DIR / f"{NAME}.json"
    stl_path = CERT_DIR / f"{NAME}.stl"
    write_certificate(report, cert_path)
    meta = write_edge_stl(points, body, stable, stl_path)
    summary = {
        "name": NAME,
        "certificate": str(cert_path),
        "stl": str(stl_path),
        "hull_triangles": meta["n_triangles"],
        "range": report["radius"]["range"],
        "hessian": report["stable_well"]["smaller_abs_hessian"],
        "height_0_10": report["stable_well"]["height_change_distance_0_10"],
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())