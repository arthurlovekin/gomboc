"""Search sparser alignclean crease clouds for accepted support_function_edge_hull."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.aligned_crease_search import aligned_crease_curve, crease_alignment
from analytic.split_helix_search import intersection_body, surface_cloud
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull, write_edge_stl
from analytic.coords import surface_derivatives
from analytic.unstable_edge_search import resting_rotation_from_stable
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE
from search.few_face_sparse_run import NAME as BASE_NAME

OUT = Path(__file__).resolve().parents[1] / "results/few_face_candidates"
CERT = Path(__file__).resolve().parents[1] / "analytic/certified/few_face"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def hull_faces(body, cloud, anchors, samples, n_polar, n_azimuth):
    report = check_edge_hull(
        body,
        anchors,
        samples,
        f"alignclean_sparse_L0.60_p0.007_{n_polar}x{n_azimuth}",
        "aligned_clean",
        True,
        cloud=cloud,
        n_polar=n_polar,
        n_azimuth=n_azimuth,
    )
    points = np.vstack((cloud, np.asarray(anchors)))
    hull = ConvexHull(points)
    return report, len(hull.simplices), points


def search_grids(polar_list: list[int]) -> list[dict]:
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    rows = []
    for n_polar in polar_list:
        n_azimuth = 2 * n_polar
        cloud = surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth)
        report, nf, _points = hull_faces(body, cloud, anchors, samples, n_polar, n_azimuth)
        row = {
            "n_polar": n_polar,
            "n_azimuth": n_azimuth,
            "faces": nf,
            "accepted": bool(report["accepted"]),
            "range": float(report["radius"]["range"]),
            "reasons": report.get("reasons") or [],
            "finder_counts": report.get("finder_counts"),
        }
        rows.append(row)
        print(row, flush=True)
    return rows


def archive_if_better(report, body, points, stable_eq, name: str, faces: int) -> Path | None:
    if not report["accepted"]:
        return None
    CERT.mkdir(parents=True, exist_ok=True)
    json_path = CERT / f"{name}.json"
    stl_path = CERT / f"{name}.stl"
    from analytic.unstable_edge_search import write_certificate

    write_certificate(report, json_path)
    write_edge_stl(points, body, stable_eq, stl_path)
    media_stl = MEDIA / "certified-sparse.stl"
    media_stl.write_bytes(stl_path.read_bytes())
    return stl_path


def main():
    # Dense search below 28x56, then extend if needed
    polar_list = list(range(27, 19, -1)) + [26, 24, 22, 20]
    polar_list = sorted(set(polar_list), reverse=True)
    rows = search_grids(polar_list)
    accepted = [r for r in rows if r["accepted"]]
    best = min(accepted, key=lambda r: r["faces"]) if accepted else None
    summary = {"searched": rows, "best_accepted": best}
    if best:
        body = intersection_body()
        samples = aligned_crease_curve(
            body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
        )
        anchors = anchors_from_samples(samples)
        np_ = best["n_polar"]
        na = best["n_azimuth"]
        cloud = surface_cloud(body, n_polar=np_, n_azimuth=na)
        report, nf, points = hull_faces(body, cloud, anchors, samples, np_, na)
        stable_eq = report["exposed_smooth_equilibria"][0]
        name = f"alignclean_sparse_L0.60_p0.007_{np_}x{na}"
        archive_if_better(report, body, points, stable_eq, name, nf)
        summary["archived"] = name
        summary["recheck_faces"] = nf
        summary["recheck_accepted"] = report["accepted"]
        summary["recheck_range"] = report["radius"]["range"]

    out = OUT.parent / "few_face_polyhedra" / "sparse_lower_search.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()