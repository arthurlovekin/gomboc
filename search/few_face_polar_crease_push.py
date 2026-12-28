"""Push adaptive crease hull below 1490: coarse polar caps + coarser helix band."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE
from eval.contacts import _coplanar_face_groups
from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh
from search.few_face_adaptive_cloud_search import NP, NA, crease_band_masks, evaluate_cloud

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
RECORD = 1490


def coplanar_counts_from_hull_points(points: np.ndarray, hull: ConvexHull, *, tight_factor: float = 10.0) -> dict:
    """Face counts on the hull triangulation (rotated export uses same simplices)."""
    tris = points[hull.simplices]
    prelim = scaled_tolerances(points.reshape(-1, 3))
    welded = weld_mesh(tris, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    normals = face_normals(welded)
    loose = scaled["contact"]
    groups_loose = _coplanar_face_groups(welded, normals, loose)
    tight = loose * tight_factor
    groups_tight = _coplanar_face_groups(welded, normals, tight)
    return {
        "raw_triangles": int(len(hull.simplices)),
        "coplanar_merged_eval_tol": int(len(groups_loose)),
        "coplanar_merged_tight_tol": int(len(groups_tight)),
        "tight_tol": float(tight),
    }


def build_cloud(
    body,
    samples,
    *,
    theta_margin: float,
    cp: int,
    ca: int,
    polar_drop: int,
    cap_depth: int,
    cap_azimuth: int,
    cap_polar_stride: int = 1,
    mid_azimuth_stride: int = 1,
    mid_polar_stride: int = 1,
) -> np.ndarray:
    crease = crease_band_masks(NP, NA, samples, theta_margin=theta_margin)
    ps = np.ones(NP, dtype=int)
    for ip in range(NP):
        if crease[ip].any():
            ps[ip] = cp
    az = np.ones(NA, dtype=int)
    for it in range(NA):
        if crease[:, it].any():
            az[it] = ca

    polar_all = np.linspace(0.0, np.pi, NP)
    theta_all = np.linspace(0.0, 2.0 * np.pi, NA, endpoint=False)
    cap_step = max(1, NA // max(cap_azimuth, 1))
    keep = []
    for ip, p in enumerate(polar_all):
        if polar_drop and (ip < polar_drop or ip >= NP - polar_drop):
            continue
        in_cap = ip < cap_depth or ip >= NP - cap_depth
        if in_cap and cap_polar_stride > 1:
            cap_ip = ip if ip < cap_depth else (NP - 1 - ip)
            if cap_ip % cap_polar_stride != 0:
                continue
        if not in_cap and mid_polar_stride > 1 and not crease[ip].any():
            if ip % mid_polar_stride != 0:
                continue
        ps_i = int(ps[ip])
        for it, t in enumerate(theta_all):
            if in_cap:
                if it % cap_step != 0:
                    continue
            elif mid_azimuth_stride > 1 and not crease[ip, it]:
                if it % mid_azimuth_stride != 0:
                    continue
            if crease[ip, it] and (ip % ps_i or it % int(az[it])):
                continue
            keep.append((p, t))
    p_arr = np.array([k[0] for k in keep])
    t_arr = np.array([k[1] for k in keep])
    radius = np.asarray(body(t_arr, p_arr), dtype=np.float64)
    return np.stack(
        (
            radius * np.sin(p_arr) * np.cos(t_arr),
            radius * np.sin(p_arr) * np.sin(t_arr),
            radius * np.cos(p_arr),
        ),
        axis=-1,
    )


def trial(body, samples, anchors, **kwargs) -> dict:
    cloud = build_cloud(body, samples, **kwargs)
    mid = kwargs.get("mid_azimuth_stride", 1)
    cps = kwargs.get("cap_polar_stride", 1)
    mps = kwargs.get("mid_polar_stride", 1)
    tag = (
        f"p26x53_tm{kwargs['theta_margin']}_cp{kwargs['cp']}_ca{kwargs['ca']}"
        f"_d{kwargs['polar_drop']}_cap{kwargs['cap_depth']}a{kwargs['cap_azimuth']}"
        f"_cps{cps}_m{mid}_mp{mps}"
    )
    row = evaluate_cloud(body, samples, anchors, cloud, tag)
    points = row["points"]
    hull = ConvexHull(points)
    counts = coplanar_counts_from_hull_points(points, hull)
    return {**{k: row[k] for k in row if k not in ("report", "points")}, **counts}


def main():
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    trials = []
    best = None
    for polar_drop in (2, 3, 4):
        for cap_depth in (3, 4, 5, 6):
            for cap_azimuth in (4, 6, 8, 10, 12):
                for tm in (0.45, 0.48, 0.5, 0.52, 0.55):
                    for cp in (6, 7, 8):
                        for ca in (6, 7, 8):
                            row = trial(
                                body,
                                samples,
                                anchors,
                                theta_margin=tm,
                                cp=cp,
                                ca=ca,
                                polar_drop=polar_drop,
                                cap_depth=cap_depth,
                                cap_azimuth=cap_azimuth,
                            )
                            slim = {k: row[k] for k in row}
                            trials.append(slim)
                            if row["accepted"] and row["faces"] < RECORD:
                                print("BELOW", slim, flush=True)
                                if best is None or row["faces"] < best["faces"]:
                                    best = slim
                            if row["accepted"] and row["faces"] < 1300:
                                print("LOW", slim, flush=True)

    summary = {
        "record_before": RECORD,
        "best_below_record": best,
        "accepted_below_count": sum(1 for t in trials if t["accepted"] and t["faces"] < RECORD),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "polar_crease_push.json"
    path.write_text(json.dumps({"summary": summary, "trials": trials}, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()