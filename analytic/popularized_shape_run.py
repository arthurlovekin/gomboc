"""Certify the closest passing bodies to the popularized piecewise layout.

The edged match is the aligned four-branch split on the helical radius ridge.
The whole-body match is the redistributed smooth cross helix plus the long
aligned clean crease. Writes certificates under ``certified/popularized`` and
artifacts under the project store ``media/``. ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.aligned_crease_run import _branches
from analytic.aligned_crease_search import aligned_crease_curve, crease_alignment
from analytic.coords import surface_derivatives
from analytic.covering_wall_search import REDIST_NAME, certify_redistributed_helix
from analytic.robust_range_search import write_print_stl, write_radius_png
from analytic.split_helix_search import INTERSECTION, intersection_body, surface_cloud, write_certificate
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull, write_edge_png, write_edge_stl
from analytic.whole_body_search import CLEAN_HALF_LENGTH, CLEAN_NAME, CLEAN_POKE, EDGE_CHECKER, SMOOTH_CHECKER, helix_radius_share
from analytic.covering_wall_search import CLEAN_COUNT, crease_underlying_body, well_at_least_alignclean

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
CERT_DIR = Path(__file__).resolve().parent / "certified" / "popularized"
ROOT = Path(__file__).resolve().parents[1]

ALIGNSPLIT_NAME = "alignsplit_L0.12_p0.04"
MAIN_HALF = 0.16
MAIN_POKE = 0.070
BRANCH_LENGTH = 0.12
BRANCH_POKE = 0.04


def _silhouette_rmse(ref_pts, cand_pts, axis=0, n_bins=150):
    def envelope(pts):
        other = [1, 2] if axis == 0 else ([0, 2] if axis == 1 else [0, 1])
        a, b = other
        y, z = pts[:, a], pts[:, b]
        zs = np.linspace(z.min(), z.max(), n_bins)
        width = []
        for z0 in zs:
            mask = np.abs(z - z0) < (z.max() - z.min()) / n_bins * 1.5
            if np.any(mask):
                width.append((z0, y[mask].max() - y[mask].min()))
        return np.array(width)

    p1 = envelope(ref_pts)
    p2 = envelope(cand_pts)
    zmin = max(p1[:, 0].min(), p2[:, 0].min())
    zmax = min(p1[:, 0].max(), p2[:, 0].max())
    zgrid = np.linspace(zmin, zmax, n_bins)
    w1 = np.interp(zgrid, p1[:, 0], p1[:, 1])
    w2 = np.interp(zgrid, p2[:, 0], p2[:, 1])
    return float(np.sqrt(np.mean((w1 - w2) ** 2)))


def _center_unit_scale(path):
    from eval.geometry import mass_properties
    from eval.mesh_io import load_triangles

    tris = load_triangles(str(path))
    _, com = mass_properties(tris)
    pts = tris.reshape(-1, 3) - com
    pts /= np.linalg.norm(pts, axis=1).max()
    return pts


def commercial_silhouette_baseline():
    ref = _center_unit_scale(ROOT / "eval/stl/gomboc_binary.stl")
    hull = _center_unit_scale(ROOT / "eval/stl/gomboc_binary_hull.stl")
    return {
        "reference_mesh": "eval/stl/gomboc_binary.stl",
        "convex_hull_mesh": "eval/stl/gomboc_binary_hull.stl",
        "side_silhouette_rmse_hull_vs_binary": _silhouette_rmse(ref, hull),
    }


def keep_aligned_split():
    body = intersection_body()
    main = aligned_crease_curve(body, MAIN_HALF, MAIN_POKE, fade=True, count=41)
    branches = _branches(body, BRANCH_LENGTH, BRANCH_POKE)
    anchors = anchors_from_samples(main)
    for branch in branches:
        anchors.extend(np.asarray(point, dtype=np.float64) for point in branch)
    dense = surface_cloud(body, n_polar=200, n_azimuth=400)
    report = check_edge_hull(
        body,
        anchors,
        main,
        ALIGNSPLIT_NAME,
        "popularized_aligned_split",
        True,
        branches=branches,
        cloud=dense,
        n_polar=200,
        n_azimuth=400,
    )
    if not report["accepted"]:
        raise RuntimeError("aligned split rejected: {}".format(report["reasons"]))
    share = helix_radius_share(report["radius"]["rho_min"], report["radius"]["rho_max"])
    report["helix_share"] = share
    report["alignment"] = crease_alignment(body, main)
    report["parameters"] = {
        "follows": "radius ridge through the unstable contact",
        "main_half_length": MAIN_HALF,
        "main_poke": MAIN_POKE,
        "branch_length": BRANCH_LENGTH,
        "branch_poke": BRANCH_POKE,
        "polar_branch_roots": [
            INTERSECTION["polar_u"] - 0.10,
            INTERSECTION["polar_u"] + 0.10,
        ],
        "branch_direction": "ridge binormal, four exposed branches",
    }
    report["popularized_comparison"] = commercial_silhouette_baseline()
    stl_pts = _center_unit_scale(MEDIA / (ALIGNSPLIT_NAME + ".stl")) if (MEDIA / (ALIGNSPLIT_NAME + ".stl")).exists() else None
    if stl_pts is None:
        stable = report["exposed_smooth_equilibria"][0]
        stable_point = np.asarray(
            surface_derivatives(body, stable["theta"], stable["polar"])["x"], dtype=np.float64
        ).reshape(3)
        unstable_point = np.asarray(report["crease_contact"]["point"], dtype=np.float64)
        points = np.vstack((dense, np.asarray(anchors, dtype=np.float64)))
        MEDIA.mkdir(parents=True, exist_ok=True)
        write_edge_stl(points, body, stable, MEDIA / (ALIGNSPLIT_NAME + ".stl"))
        plot_cloud = surface_cloud(body, n_polar=72, n_azimuth=144)
        write_edge_png(
            plot_cloud,
            anchors,
            np.asarray(report["com"], dtype=np.float64),
            stable_point,
            unstable_point,
            MEDIA / (ALIGNSPLIT_NAME + ".png"),
            ALIGNSPLIT_NAME,
        )
        stl_pts = _center_unit_scale(MEDIA / (ALIGNSPLIT_NAME + ".stl"))
    ref = _center_unit_scale(ROOT / "eval/stl/gomboc_binary.stl")
    report["popularized_comparison"]["side_silhouette_rmse_vs_binary"] = _silhouette_rmse(ref, stl_pts)
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert_repo = CERT_DIR / (ALIGNSPLIT_NAME + ".json")
    cert_media = MEDIA / (ALIGNSPLIT_NAME + ".json")
    write_certificate(report, cert_repo)
    write_certificate(report, cert_media)
    return report


def keep_whole_body_smooth():
    report, body = certify_redistributed_helix()
    if report.get("checker") != SMOOTH_CHECKER or not report.get("certified"):
        raise RuntimeError("redistributed helix not certified")
    polished = report["robustness"]["polished_radius"]
    well = report["robustness"]["wells"]["stable"]
    stable = next(item for item in report["equilibria"] if item["kind"] == "stable")
    com = np.asarray(report["com"], dtype=np.float64)
    MEDIA.mkdir(parents=True, exist_ok=True)
    cert_repo = CERT_DIR / (REDIST_NAME + ".json")
    cert_media = MEDIA / (REDIST_NAME + ".json")
    write_certificate(report, cert_repo)
    write_certificate(report, cert_media)
    write_print_stl(body, com, stable, MEDIA / (REDIST_NAME + ".stl"))
    write_radius_png(body, com, report["equilibria"], MEDIA / (REDIST_NAME + ".png"), REDIST_NAME)
    ref = _center_unit_scale(ROOT / "eval/stl/gomboc_binary.stl")
    cand = _center_unit_scale(MEDIA / (REDIST_NAME + ".stl"))
    report["popularized_comparison"] = {
        **commercial_silhouette_baseline(),
        "side_silhouette_rmse_vs_binary": _silhouette_rmse(ref, cand),
        "helix_share": 1.0,
    }
    write_certificate(report, cert_repo)
    write_certificate(report, cert_media)
    return {
        "name": REDIST_NAME,
        "checker": SMOOTH_CHECKER,
        "range": polished["range"],
        "hessian": well["smaller_abs_hessian"],
        "height": well["height_change_distance_0_10"],
        "silhouette_rmse": report["popularized_comparison"]["side_silhouette_rmse_vs_binary"],
    }


def keep_clean_crease():
    body = crease_underlying_body()
    samples = aligned_crease_curve(body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT)
    anchors = anchors_from_samples(samples)
    dense = surface_cloud(body, n_polar=200, n_azimuth=400)
    report = check_edge_hull(
        body,
        anchors,
        samples,
        CLEAN_NAME,
        "popularized_clean_crease",
        True,
        cloud=dense,
        n_polar=200,
        n_azimuth=400,
    )
    if not report["accepted"]:
        raise RuntimeError("clean crease rejected")
    well = report["stable_well"]
    if not well_at_least_alignclean(well["smaller_abs_hessian"], well["height_change_distance_0_10"]):
        raise RuntimeError("clean crease well too shallow")
    share = helix_radius_share(report["radius"]["rho_min"], report["radius"]["rho_max"])
    report["helix_share"] = share
    report["alignment"] = crease_alignment(body, samples)
    stable = report["exposed_smooth_equilibria"][0]
    stable_point = np.asarray(
        surface_derivatives(body, stable["theta"], stable["polar"])["x"], dtype=np.float64
    ).reshape(3)
    unstable_point = np.asarray(report["crease_contact"]["point"], dtype=np.float64)
    points = np.vstack((dense, np.asarray(anchors, dtype=np.float64)))
    MEDIA.mkdir(parents=True, exist_ok=True)
    cert_repo = CERT_DIR / (CLEAN_NAME + ".json")
    cert_media = MEDIA / (CLEAN_NAME + ".json")
    write_edge_stl(points, body, stable, MEDIA / (CLEAN_NAME + ".stl"))
    plot_cloud = surface_cloud(body, n_polar=72, n_azimuth=144)
    write_edge_png(
        plot_cloud,
        anchors,
        np.asarray(report["com"], dtype=np.float64),
        stable_point,
        unstable_point,
        MEDIA / (CLEAN_NAME + ".png"),
        CLEAN_NAME,
    )
    ref = _center_unit_scale(ROOT / "eval/stl/gomboc_binary.stl")
    cand = _center_unit_scale(MEDIA / (CLEAN_NAME + ".stl"))
    report["popularized_comparison"] = {
        **commercial_silhouette_baseline(),
        "side_silhouette_rmse_vs_binary": _silhouette_rmse(ref, cand),
    }
    write_certificate(report, cert_repo)
    write_certificate(report, cert_media)
    return {
        "name": CLEAN_NAME,
        "checker": EDGE_CHECKER,
        "range": report["radius"]["range"],
        "hessian": well["smaller_abs_hessian"],
        "height": well["height_change_distance_0_10"],
        "helix_share": share,
        "silhouette_rmse": report["popularized_comparison"]["side_silhouette_rmse_vs_binary"],
    }


def main():
    split_report = keep_aligned_split()
    summary = {
        "solved": False,
        "construction_match": {
            "name": ALIGNSPLIT_NAME,
            "checker": split_report["checker"],
            "range": split_report["radius"]["range"],
            "stable_hessian": split_report["stable_well"]["smaller_abs_hessian"],
            "stable_height_change": split_report["stable_well"]["height_change_distance_0_10"],
            "finder_counts": split_report["finder_counts"],
            "helix_share": split_report["helix_share"],
            "silhouette_rmse": split_report["popularized_comparison"]["side_silhouette_rmse_vs_binary"],
            "certificate": str(CERT_DIR / (ALIGNSPLIT_NAME + ".json")),
            "stl": str(MEDIA / (ALIGNSPLIT_NAME + ".stl")),
            "plot": str(MEDIA / (ALIGNSPLIT_NAME + ".png")),
        },
        "whole_body_smooth": keep_whole_body_smooth(),
        "whole_body_crease": keep_clean_crease(),
        "search": str(ROOT / "analytic/popularized_shape_search_summary.json"),
    }
    fit_path = CERT_DIR / "mesh_fit_results.json"
    if not fit_path.exists():
        from analytic.popularized_mesh_fit import main as fit_main

        fit_main()
    summary["mesh_fit"] = str(fit_path)
    if fit_path.exists():
        summary["mesh_fit_rankings"] = json.loads(fit_path.read_text(encoding="utf-8")).get("rankings", {})
    out = CERT_DIR / "summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()