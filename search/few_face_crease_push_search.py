"""Push certified alignclean crease hulls below the current face record.

Tries uneven surface clouds, strided subsampling, sparser crease curves, and
anchor decimation. Every candidate is rechecked with ``support_function_edge_hull``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body, surface_cloud
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull, write_certificate, write_edge_stl
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"
CERT = Path(__file__).resolve().parents[1] / "analytic" / "certified" / "few_face"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
RECORD_FACES = 2994


def structured_cloud(body, n_polar: int, n_azimuth: int, *, p_step: int = 1, a_step: int = 1, p_off: int = 0, a_off: int = 0) -> np.ndarray:
    polar = np.linspace(0.0, np.pi, n_polar)[p_off::p_step]
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)[a_off::a_step]
    theta_grid, polar_grid = np.meshgrid(theta, polar, indexing="xy")
    radius = np.asarray(body(theta_grid, polar_grid), dtype=np.float64)
    points = np.stack(
        (
            radius * np.sin(polar_grid) * np.cos(theta_grid),
            radius * np.sin(polar_grid) * np.sin(theta_grid),
            radius * np.cos(polar_grid),
        ),
        axis=-1,
    )
    return points.reshape(-1, 3)


def evaluate(
    body,
    samples,
    anchors,
    cloud: np.ndarray,
    tag: str,
    n_polar: int,
    n_azimuth: int,
) -> dict:
    name = f"alignclean_sparse_L0.60_p0.007_{tag}"
    report = check_edge_hull(
        body,
        anchors,
        samples,
        name,
        "aligned_clean",
        True,
        cloud=cloud,
        n_polar=n_polar,
        n_azimuth=n_azimuth,
    )
    points = np.vstack((cloud, np.asarray(anchors)))
    hull = ConvexHull(points)
    return {
        "tag": tag,
        "name": name,
        "n_polar": n_polar,
        "n_azimuth": n_azimuth,
        "cloud_points": int(len(cloud)),
        "anchor_points": int(len(anchors)),
        "crease_count": int(len(samples)),
        "faces": int(len(hull.simplices)),
        "accepted": bool(report["accepted"]),
        "range": float(report["radius"]["range"]),
        "reasons": report.get("reasons") or [],
        "finder_counts": report.get("finder_counts"),
        "_report": report,
        "_points": points,
    }


def archive_winner(row: dict, body) -> None:
    report = row.pop("_report")
    points = row.pop("_points")
    CERT.mkdir(parents=True, exist_ok=True)
    name = row["name"]
    json_path = CERT / f"{name}.json"
    stl_path = CERT / f"{name}.stl"
    write_certificate(report, json_path)
    stable_eq = report["exposed_smooth_equilibria"][0]
    write_edge_stl(points, body, stable_eq, stl_path)
    faces = row["faces"]
    for stem in (f"certified-{faces}", "certified-sparse"):
        MEDIA.joinpath(f"{stem}.stl").write_bytes(stl_path.read_bytes())


def main():
    body = intersection_body()
    rows: list[dict] = []

    # --- Uneven rectangular clouds (not only azimuth = 2 * polar) ---
    grid_pairs = []
    for np_ in (27, 26, 25):
        for na in range(48, 61, 2):
            grid_pairs.append((np_, na))
    for np_ in (24, 28):
        for na in (52, 54, 56):
            grid_pairs.append((np_, na))

    base_samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    base_anchors = anchors_from_samples(base_samples)

    for np_, na in sorted(set(grid_pairs), key=lambda t: (t[0] * t[1], t[0], t[1])):
        cloud = surface_cloud(body, n_polar=np_, n_azimuth=na)
        row = evaluate(body, base_samples, base_anchors, cloud, f"{np_}x{na}", np_, na)
        slim = {k: v for k, v in row.items() if not k.startswith("_")}
        rows.append(slim)
        print(slim, flush=True)
        if row["accepted"] and row["faces"] < RECORD_FACES:
            archive_winner(row, body)
            break

    # --- Strided subsampling on a parent 28x56 cloud ---
    parent_p, parent_a = 28, 56
    for p_step, a_step in ((1, 2), (2, 1), (2, 2), (1, 3), (3, 2)):
        for p_off in (0, 1):
            for a_off in (0, 1):
                cloud = structured_cloud(body, parent_p, parent_a, p_step=p_step, a_step=a_step, p_off=p_off, a_off=a_off)
                if len(cloud) < 400:
                    continue
                tag = f"s{parent_p}x{parent_a}_p{p_step}a{a_step}_o{p_off}{a_off}"
                row = evaluate(body, base_samples, base_anchors, cloud, tag, parent_p, parent_a)
                rows.append({k: v for k, v in row.items() if not k.startswith("_")})
                if row["accepted"]:
                    print("ACCEPT strided", row, flush=True)
                if row["accepted"] and row["faces"] < RECORD_FACES:
                    archive_winner(row, body)
                    break

    # --- Sparser crease curves (fewer anchors in hull) ---
    for count in (240, 200, 120, 80):
        samples = aligned_crease_curve(
            body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=count
        )
        anchors = anchors_from_samples(samples)
        for np_, na in ((27, 54), (26, 54), (27, 52), (28, 52)):
            cloud = surface_cloud(body, n_polar=np_, n_azimuth=na)
            tag = f"c{count}_{np_}x{na}"
            row = evaluate(body, samples, anchors, cloud, tag, np_, na)
            rows.append({k: v for k, v in row.items() if not k.startswith("_")})
            if row["accepted"]:
                print("ACCEPT crease", row, flush=True)
            if row["accepted"] and row["faces"] < RECORD_FACES:
                archive_winner(row, body)
                break

    # --- Anchor decimation on standard crease (full samples for tent scan) ---
    for stride in (2, 3, 4):
        anchors = [base_anchors[i] for i in range(0, len(base_anchors), stride)]
        for np_, na in ((27, 54), (26, 54)):
            cloud = surface_cloud(body, n_polar=np_, n_azimuth=na)
            tag = f"anchor{stride}_{np_}x{na}"
            row = evaluate(body, base_samples, anchors, cloud, tag, np_, na)
            rows.append({k: v for k, v in row.items() if not k.startswith("_")})
            if row["accepted"]:
                print("ACCEPT anchor", row, flush=True)
            if row["accepted"] and row["faces"] < RECORD_FACES:
                archive_winner(row, body)
                break

    accepted = [r for r in rows if r["accepted"]]
    best = min(accepted, key=lambda r: r["faces"]) if accepted else None
    summary = {
        "record_faces_before": RECORD_FACES,
        "candidates": len(rows),
        "accepted_count": len(accepted),
        "best_accepted": best,
        "new_record": bool(best and best["faces"] < RECORD_FACES),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "crease_push_search.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()