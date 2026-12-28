"""Archive and render one adaptive-cloud certified hull."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull, write_certificate, write_edge_stl
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE
from search.few_face_adaptive_cloud_search import evaluate_cloud
from search.few_face_polar_crease_push import build_cloud as polar_build_cloud
from search.few_face_certified_render import contact_points, render_view, rotate_contacts
from eval.mesh_io import load_triangles
from scipy.spatial import ConvexHull
from search.few_face_polar_crease_push import coplanar_counts_from_hull_points

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
CERT = Path(__file__).resolve().parents[1] / "analytic" / "certified" / "few_face"


def build(
    theta_margin: float,
    cp: int,
    ca: int,
    polar_drop: int = 0,
    cap_depth: int = 99,
    cap_azimuth: int = 53,
    cap_polar_stride: int = 1,
    mid_azimuth_stride: int = 1,
    mid_polar_stride: int = 1,
):
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    cloud = polar_build_cloud(
        body,
        samples,
        theta_margin=theta_margin,
        cp=cp,
        ca=ca,
        polar_drop=polar_drop,
        cap_depth=cap_depth,
        cap_azimuth=cap_azimuth,
        cap_polar_stride=cap_polar_stride,
        mid_azimuth_stride=mid_azimuth_stride,
        mid_polar_stride=mid_polar_stride,
    )
    tag = (
        f"26x53_adaptive_tm{theta_margin}_cp{cp}_ca{ca}_d{polar_drop}"
        f"_cap{cap_depth}a{cap_azimuth}_cps{cap_polar_stride}_m{mid_azimuth_stride}_mp{mid_polar_stride}"
    )
    row = evaluate_cloud(body, samples, anchors, cloud, tag)
    return body, row


def main():
    tm, cp, ca, polar_drop, cap_depth, cap_azimuth = (0.46, 6, 6, 2, 7, 4)
    cap_polar_stride, mid_azimuth_stride, mid_polar_stride = (2, 2, 1)
    if len(sys.argv) >= 4:
        tm, cp, ca = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    if len(sys.argv) >= 5:
        polar_drop = int(sys.argv[4])
    if len(sys.argv) >= 6:
        cap_depth = int(sys.argv[5])
    if len(sys.argv) >= 7:
        cap_azimuth = int(sys.argv[6])
    if len(sys.argv) >= 8:
        cap_polar_stride = int(sys.argv[7])
    if len(sys.argv) >= 9:
        mid_azimuth_stride = int(sys.argv[8])
    if len(sys.argv) >= 10:
        mid_polar_stride = int(sys.argv[9])
    body, row = build(
        tm,
        cp,
        ca,
        polar_drop,
        cap_depth,
        cap_azimuth,
        cap_polar_stride,
        mid_azimuth_stride,
        mid_polar_stride,
    )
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
    stable_raw, unstable_raw, _meta = contact_points(report, body)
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
    print(
        {
            "accepted": report["accepted"],
            "faces": nf,
            "raw_triangles_stl": len(tris),
            "range": report["radius"]["range"],
            "theta_margin": tm,
            "crease_polar_stride": cp,
            "crease_azimuth_stride": ca,
            "polar_rows_dropped_each_cap": polar_drop,
            "cap_depth_rows": cap_depth,
            "cap_azimuth_bins": cap_azimuth,
            "face_counts": coplanar_counts_from_hull_points(points, ConvexHull(points)),
            "stl": str(out_stl),
        }
    )


if __name__ == "__main__":
    main()