"""Archive crease-anchor-only edge hull (no surface cloud points)."""

from __future__ import annotations

import numpy as np
from pathlib import Path
from scipy.spatial import ConvexHull

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body
from analytic.unstable_edge_search import anchors_from_samples, write_certificate, write_edge_stl
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE
from search.few_face_adaptive_cloud_search import evaluate_cloud
from search.few_face_certified_render import contact_points, render_view, rotate_contacts
from search.few_face_polar_crease_push import coplanar_counts_from_hull_points
from eval.mesh_io import load_triangles

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
CERT = Path(__file__).resolve().parents[1] / "analytic" / "certified" / "few_face"
TAG = "26x53_anchors_only_L0.60_p0.007"


def main():
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    cloud = np.zeros((0, 3))
    row = evaluate_cloud(body, samples, anchors, cloud, TAG)
    report = row["report"]
    points = row["points"]
    assert report["accepted"], row
    name = report["name"]
    CERT.mkdir(parents=True, exist_ok=True)
    write_certificate(report, CERT / f"{name}.json")
    stable_eq = report["exposed_smooth_equilibria"][0]
    stl_path = CERT / f"{name}.stl"
    write_edge_stl(points, body, stable_eq, stl_path)
    nf = row["faces"]
    MEDIA.mkdir(parents=True, exist_ok=True)
    out_stl = MEDIA / f"certified-{nf}.stl"
    out_stl.write_bytes(stl_path.read_bytes())
    stable_raw, unstable_raw, _ = contact_points(report, body)
    stable_r, unstable_r, _ = rotate_contacts(stable_raw, unstable_raw, body, stable_eq)
    tris = load_triangles(str(out_stl))
    title = (
        f"{name}\nsupport_function_edge_hull accepted=True faces={nf} "
        f"range={report['radius']['range']:.5f}"
    )
    render_view(tris, stable_r, unstable_r, MEDIA / f"certified-{nf}.png", elev=22, azim=-48, title=title, show_both=True)
    render_view(
        tris, stable_r, unstable_r, MEDIA / f"certified-{nf}-back.png", elev=16, azim=142, title=title, show_both=True
    )
    counts = coplanar_counts_from_hull_points(points, ConvexHull(points))
    print(
        {
            "accepted": report["accepted"],
            "faces": nf,
            "vertices": int(len(np.unique(points, axis=0))),
            "range": report["radius"]["range"],
            "face_counts": counts,
            "stl": str(out_stl),
        }
    )


if __name__ == "__main__":
    main()