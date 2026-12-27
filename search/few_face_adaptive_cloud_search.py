"""Coarser surface clouds near poles and crease; recheck support_function_edge_hull.

Baseline grid matches the 2840-face record (26 polar × 53 azimuth). Regions:
  - pole caps: low/high polar rows on the parameter grid
  - crease band: grid cells near the aligned crease (theta, polar) samples

Each trial drops subset of points in those regions (stride / offset). Acceptance
is only via ``check_edge_hull`` on the constructed cloud + full crease anchors.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
NP, NA = 26, 53
RECORD = 2840


def crease_band_masks(n_polar: int, n_azimuth: int, samples, *, polar_margin: float = 0.11, theta_margin: float = 0.55):
    polar_axis = np.linspace(0.0, np.pi, n_polar)
    theta_axis = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    crease_polar = np.array([float(s["polar"] if isinstance(s, dict) else 0) for s in samples])
    crease_theta = np.array([float(s["theta"] if isinstance(s, dict) else 0) for s in samples])
    p_lo, p_hi = crease_polar.min() - polar_margin, crease_polar.max() + polar_margin
    band = np.zeros((n_polar, n_azimuth), dtype=bool)
    for ip, p in enumerate(polar_axis):
        if p < p_lo or p > p_hi:
            continue
        for it, t in enumerate(theta_axis):
            dtheta = np.abs((crease_theta - t + np.pi) % (2 * np.pi) - np.pi)
            if np.min(dtheta) <= theta_margin:
                band[ip, it] = True
    return band


def pole_cap_mask(n_polar: int, n_cap: int) -> np.ndarray:
    mask = np.zeros(n_polar, dtype=bool)
    mask[:n_cap] = True
    mask[-n_cap:] = True
    return mask


def masked_cloud(
    body,
    n_polar: int,
    n_azimuth: int,
    *,
    polar_stride: np.ndarray,
    azimuth_stride: np.ndarray,
    region_mask: np.ndarray,
) -> np.ndarray:
    """Full grid; in region_mask cells use strides (per polar row / azimuth col)."""
    polar = np.linspace(0.0, np.pi, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    keep = []
    for ip, p in enumerate(polar):
        ps = int(polar_stride[ip])
        for it, t in enumerate(theta):
            if region_mask[ip, it]:
                as_ = int(azimuth_stride[it])
                if ip % ps != 0 or it % as_ != 0:
                    continue
            keep.append((p, t))
    if not keep:
        return np.zeros((0, 3))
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


def evaluate_cloud(body, samples, anchors, cloud, tag: str) -> dict:
    name = f"alignclean_adaptive_L0.60_p0.007_{tag}"
    report = check_edge_hull(
        body,
        anchors,
        samples,
        name,
        "aligned_clean",
        True,
        cloud=cloud,
        n_polar=NP,
        n_azimuth=NA,
    )
    points = np.vstack((cloud, np.asarray(anchors)))
    nf = int(len(ConvexHull(points).simplices))
    return {
        "tag": tag,
        "cloud_points": int(len(cloud)),
        "faces": nf,
        "accepted": bool(report["accepted"]),
        "range": float(report["radius"]["range"]),
        "reasons": (report.get("reasons") or [])[:3],
        "report": report,
        "points": points,
    }


def main():
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    crease = crease_band_masks(NP, NA, samples)
    pole = pole_cap_mask(NP, 3)
    region = crease.copy()
    for ip in range(NP):
        if pole[ip]:
            region[ip, :] = True
    # left/right "poles" in theta: rows near polar caps often cluster at azimuth extremes in render — also coarse entire cap rows
    trials = []
    for pole_stride in (2, 3):
        for crease_p in (2, 3):
            for crease_a in (2, 3):
                for cap in (2, 3, 4):
                    pole_m = pole_cap_mask(NP, cap)
                    reg = crease.copy()
                    for ip in range(NP):
                        if pole_m[ip]:
                            reg[ip, :] = True
                    ps = np.ones(NP, dtype=int)
                    ps[pole_m] = pole_stride
                    reg_crease_only = crease & ~np.outer(pole_m, np.ones(NA, dtype=bool))
                    for ip in range(NP):
                        if reg_crease_only[ip].any():
                            ps[ip] = max(ps[ip], crease_p)
                    az = np.ones(NA, dtype=int)
                    for it in range(NA):
                        if reg[:, it].any():
                            az[it] = max(az[it], crease_a)
                    tag = f"p{cap}_ps{pole_stride}_cp{crease_p}_ca{crease_a}"
                    cloud = masked_cloud(body, NP, NA, polar_stride=ps, azimuth_stride=az, region_mask=reg)
                    row = evaluate_cloud(body, samples, anchors, cloud, tag)
                    slim = {k: row[k] for k in row if k not in ("report", "points")}
                    trials.append(slim)
                    if slim["accepted"] and slim["faces"] < RECORD:
                        print("NEW RECORD", slim, flush=True)

    # Crease-only coarse (poles unchanged)
    for crease_p in (2, 3, 4):
        for crease_a in (2, 3):
            ps = np.ones(NP, dtype=int)
            ps[crease.any(axis=1)] = crease_p
            az = np.ones(NA, dtype=int)
            for it in range(NA):
                if crease[:, it].any():
                    az[it] = crease_a
            tag = f"creaseonly_cp{crease_p}_ca{crease_a}"
            cloud = masked_cloud(body, NP, NA, polar_stride=ps, azimuth_stride=az, region_mask=crease)
            row = evaluate_cloud(body, samples, anchors, cloud, tag)
            slim = {k: row[k] for k in row if k not in ("report", "points")}
            trials.append(slim)

    # Pole-only coarse
    for cap in (2, 3, 4, 5):
        for pole_stride in (2, 3, 4):
            pole_m = pole_cap_mask(NP, cap)
            reg = np.outer(pole_m, np.ones(NA, dtype=bool))
            ps = np.ones(NP, dtype=int)
            ps[pole_m] = pole_stride
            az = np.ones(NA, dtype=int)
            tag = f"poleonly_c{cap}_s{pole_stride}"
            cloud = masked_cloud(body, NP, NA, polar_stride=ps, azimuth_stride=az, region_mask=reg)
            row = evaluate_cloud(body, samples, anchors, cloud, tag)
            slim = {k: row[k] for k in row if k not in ("report", "points")}
            trials.append(slim)

    accepted = [t for t in trials if t["accepted"]]
    best = min(accepted, key=lambda t: t["faces"]) if accepted else None
    baseline = evaluate_cloud(
        body,
        samples,
        anchors,
        masked_cloud(
            body,
            NP,
            NA,
            polar_stride=np.ones(NP, dtype=int),
            azimuth_stride=np.ones(NA, dtype=int),
            region_mask=np.zeros((NP, NA), dtype=bool),
        ),
        "baseline_26x53",
    )
    summary = {
        "baseline_faces": baseline["faces"],
        "record_before": RECORD,
        "best_accepted": {k: best[k] for k in best} if best else None,
        "trials": trials,
        "pole_crease_coarse_any_accepted_below_baseline": bool(best and best["faces"] < RECORD),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "adaptive_cloud_search.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({"best": summary["best_accepted"], "baseline": summary["baseline_faces"]}, indent=2))


if __name__ == "__main__":
    main()