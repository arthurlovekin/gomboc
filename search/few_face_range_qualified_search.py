"""Search adaptive crease clouds: accepted + radius range >= min, minimize faces."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body
from analytic.unstable_edge_search import anchors_from_samples
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE
from search.few_face_adaptive_cloud_search import evaluate_cloud
from search.few_face_polar_crease_push import build_cloud, coplanar_counts_from_hull_points, trial

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
RANGE_MIN = 0.10
FACE_RECORD = 364


def hull_faces_only(body, samples, anchors, **kwargs) -> int:
    kw = dict(kwargs)
    if "cps" in kw:
        kw["cap_polar_stride"] = kw.pop("cps")
    if "mid" in kw:
        kw["mid_azimuth_stride"] = kw.pop("mid")
    cloud = build_cloud(body, samples, **kw)
    points = np.vstack([anchors, cloud]) if len(cloud) else anchors
    hull = ConvexHull(points)
    c = coplanar_counts_from_hull_points(points, hull)
    return int(c["coplanar_merged_eval_tol"])


def main():
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)

    candidates = []
    for polar_drop in range(2, 7):
        for cap_depth in range(6, 12):
            for cap_azimuth in (2, 3, 4):
                for cps in (1, 2, 3, 4):
                    for mid in (1, 2, 3, 4):
                        for mps in (1, 2):
                            for cp, ca in ((6, 6), (6, 7), (7, 7), (7, 8), (8, 8), (8, 9)):
                                for tm in (0.40, 0.42, 0.44, 0.45, 0.46, 0.48):
                                    kw = dict(
                                        theta_margin=tm,
                                        cp=cp,
                                        ca=ca,
                                        polar_drop=polar_drop,
                                        cap_depth=cap_depth,
                                        cap_azimuth=cap_azimuth,
                                        cap_polar_stride=cps,
                                        mid_azimuth_stride=mid,
                                        mid_polar_stride=mps,
                                    )
                                    try:
                                        nf = hull_faces_only(body, samples, anchors, **kw)
                                    except Exception:
                                        continue
                                    if nf < FACE_RECORD:
                                        candidates.append((nf, kw))

    candidates.sort(key=lambda x: x[0])
    seen = set()
    uniq = []
    for nf, kw in candidates:
        key = tuple(sorted(kw.items()))
        if key in seen:
            continue
        seen.add(key)
        uniq.append((nf, kw))
    print(f"candidates below {FACE_RECORD}: {len(uniq)}", flush=True)
    for nf, kw in uniq[:30]:
        print("  hull", nf, kw, flush=True)

    certified = []
    for nf, kw in uniq:
        row = trial(body, samples, anchors, **kw)
        r = row.get("range", 0.0)
        ok = row["accepted"] and r >= RANGE_MIN
        print(
            f"trial faces={row['faces']} range={r:.5f} acc={row['accepted']} kw={kw}",
            flush=True,
        )
        if ok:
            certified.append(row)
            if row["faces"] < FACE_RECORD:
                print("NEW_RECORD", row, flush=True)

    best = min(
        (c for c in certified if c["faces"] < FACE_RECORD),
        key=lambda c: c["faces"],
        default=None,
    )
    summary = {
        "range_min": RANGE_MIN,
        "face_record_before": FACE_RECORD,
        "candidates_below_faces": len(uniq),
        "certified_below_with_range": [
            {k: c[k] for k in c if k != "report"}
            for c in certified
            if c["faces"] < FACE_RECORD
        ],
        "best_new": best,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "range_qualified_search.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()