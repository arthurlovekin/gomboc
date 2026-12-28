"""Fewer crease vertices via aligned_crease_curve count and alternate ridge families."""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull
from analytic.whole_body_search import CLEAN_HALF_LENGTH, CLEAN_POKE
from eval.contacts import _coplanar_face_groups
from eval.geometry import face_normals
from eval.tolerances import scaled_tolerances
from search.few_face_polar_crease_push import build_cloud

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
RANGE_MIN = 0.10
FACE_RECORD = 364
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def _merged_faces(points) -> int:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 4:
        return 0
    hull = ConvexHull(pts)
    tris = pts[hull.simplices]
    prelim = scaled_tolerances(pts.reshape(-1, 3))
    from eval.topology import weld_mesh

    welded = weld_mesh(tris, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    normals = face_normals(welded)
    groups = _coplanar_face_groups(welded, normals, scaled["contact"])
    return int(len(groups))


def _trial(job: dict) -> dict:
    body = intersection_body()
    samples = aligned_crease_curve(
        body,
        job["half"],
        job["poke"],
        fade=job["fade"],
        power=job.get("power", 2.0),
        count=job["count"],
        end_weight=job.get("end_weight", 1.0),
    )
    anchors = anchors_from_samples(samples)
    tag = job["tag"]
    if job.get("cloud_mode") == "adaptive364":
        cloud = build_cloud(
            body,
            samples,
            theta_margin=0.45,
            cp=7,
            ca=7,
            polar_drop=4,
            cap_depth=9,
            cap_azimuth=3,
            cap_polar_stride=3,
            mid_azimuth_stride=3,
            mid_polar_stride=1,
        )
        n_polar, n_azimuth = 26, 53
    elif job.get("cloud_mode") == "empty":
        cloud = np.zeros((0, 3))
        n_polar, n_azimuth = 26, 53
    else:
        from analytic.split_helix_search import surface_cloud

        n_polar, n_azimuth = job.get("grid", (26, 53))
        cloud = surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth)
    name = f"few_vertex_{tag}"
    report = check_edge_hull(
        body,
        anchors,
        samples,
        name,
        job["pattern"],
        job["fade"],
        cloud=cloud,
        n_polar=n_polar,
        n_azimuth=n_azimuth,
    )
    points = (
        np.vstack((cloud, np.asarray(anchors, dtype=np.float64)))
        if len(cloud)
        else np.asarray(anchors, dtype=np.float64)
    )
    faces = _merged_faces(points)
    return {
        "tag": tag,
        "pattern": job["pattern"],
        "count": job["count"],
        "half": job["half"],
        "poke": job["poke"],
        "fade": job["fade"],
        "end_weight": job.get("end_weight", 1.0),
        "cloud_mode": job.get("cloud_mode", "grid"),
        "anchors": len(anchors),
        "faces": faces,
        "accepted": bool(report["accepted"]),
        "range": float(report["radius"]["range"]),
        "reasons": report.get("reasons") or [],
        "qual": bool(report["accepted"] and report["radius"]["range"] >= RANGE_MIN),
        "faces_below_record": faces < FACE_RECORD,
    }


def build_jobs() -> list[dict]:
    jobs = []
    for count in (41, 61, 81, 101, 121, 141, 161):
        jobs.append(
            {
                "tag": f"clean_c{count}_anchors",
                "pattern": "aligned_clean",
                "half": CLEAN_HALF_LENGTH,
                "poke": CLEAN_POKE,
                "fade": True,
                "count": count,
                "cloud_mode": "empty",
            }
        )
        jobs.append(
            {
                "tag": f"clean_c{count}_adapt",
                "pattern": "aligned_clean",
                "half": CLEAN_HALF_LENGTH,
                "poke": CLEAN_POKE,
                "fade": True,
                "count": count,
                "cloud_mode": "adaptive364",
            }
        )
    # Alternate families (aligned_crease_run ladders), lower sample counts
    fade_specs = [
        ("alignfade", "aligned_fade", 0.12, 0.105, True, 41),
        ("alignfade", "aligned_fade", 0.16, 0.090, True, 41),
        ("alignfade", "aligned_fade", 0.12, 0.105, True, 61),
        ("alignsharp", "aligned_sharp", 0.08, 0.075, False, 41),
        ("alignsharp", "aligned_sharp", 0.10, 0.065, False, 41),
        ("alignsharp_ew", "aligned_sharp", 0.08, 0.075, False, 41),
        ("alignlong", "aligned_longfade", 0.55, 0.055, True, 81),
        ("alignlong", "aligned_longfade", 0.40, 0.040, True, 61),
    ]
    for key, pattern, half, poke, fade, count in fade_specs:
        ew = 0.55 if key == "alignsharp_ew" else 1.0
        jobs.append(
            {
                "tag": f"{key}_c{count}_anch",
                "pattern": pattern,
                "half": half,
                "poke": poke,
                "fade": fade,
                "count": count,
                "end_weight": ew,
                "cloud_mode": "empty",
            }
        )
    return jobs


def main():
    jobs = build_jobs()
    results = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(_trial, j): j for j in jobs}
        for fut in as_completed(futs):
            row = fut.result()
            results.append(row)
            mark = " *** QUAL BELOW 364" if row["qual"] and row["faces"] < FACE_RECORD else (" QUAL" if row["qual"] else "")
            print(row["tag"], row["faces"], round(row["range"], 5), row["accepted"], mark, flush=True)

    qual = [r for r in results if r["qual"]]
    qual_below = [r for r in qual if r["faces"] < FACE_RECORD]
    best = min(qual_below, key=lambda r: r["faces"], default=None)
    summary = {
        "range_min": RANGE_MIN,
        "face_record": FACE_RECORD,
        "jobs": len(jobs),
        "qualified": qual,
        "qualified_below_364": qual_below,
        "best_below_364": best,
        "anchor_subsample_note": (
            "Stride subsampling kept full crease_samples for tent/separated-unstable scans but dropped "
            "hull anchors, so crease contacts no longer coincide with hull vertices: separated unstable "
            "contacts, foreign unstable anchors, or tent extra maxima — see check_edge_hull reasons."
        ),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "crease_vertex_search.json"
    path.write_text(json.dumps({"summary": summary, "results": results}, indent=2))
    print(json.dumps({"best": best, "n_qual_below": len(qual_below)}, indent=2))


if __name__ == "__main__":
    main()