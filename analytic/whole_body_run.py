"""Keep a whole-body helix or a cleaner aligned crease.

Writes a certificate, a stable-side-down STL, and a radius plot only for a
body that clears the checker and beats the elegance reference. A smooth body
is named with ``analytic.validator.certify``. An edged body is named with
``support_function_edge_hull``. ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.aligned_crease_search import aligned_crease_curve, crease_alignment
from analytic.coords import surface_derivatives
from analytic.robust_range_search import write_print_stl, write_radius_png
from analytic.split_helix_search import intersection_body, surface_cloud, write_certificate
from analytic.unstable_edge_search import (
    anchors_from_samples,
    check_edge_hull,
    write_edge_png,
    write_edge_stl,
)
from analytic.whole_body_search import (
    CLEAN_COUNT,
    CLEAN_HALF_LENGTH,
    CLEAN_NAME,
    CLEAN_POKE,
    EDGE_CHECKER,
    SMOOTH_CHECKER,
    SMOOTH_RHO_MAX,
    WHOLE_BODY_NAME,
    beats_elegance,
    certify_whole_body_helix,
    helix_radius_share,
)


MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
CERT_DIR = Path(__file__).resolve().parent / "certified" / "whole_body"


def _write_json(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_certificate(report, path)
    return str(path)


def keep_smooth():
    report, body = certify_whole_body_helix()
    if not report.get("certified"):
        print("SMOOTH REJECT", report.get("reasons"), flush=True)
        return None
    polished = report["robustness"]["polished_radius"]
    well = report["robustness"]["wells"]["stable"]
    if not beats_elegance(
        polished["rho_min"],
        polished["rho_max"],
        well["smaller_abs_hessian"],
        well["height_change_distance_0_10"],
        smooth_rho_max=polished["rho_max"],
    ):
        print("SMOOTH DOES NOT BEAT ELEGANCE", flush=True)
        return None
    stable = next(item for item in report["equilibria"] if item["kind"] == "stable")
    com = np.asarray(report["com"], dtype=np.float64)
    MEDIA.mkdir(parents=True, exist_ok=True)
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert = MEDIA / (WHOLE_BODY_NAME + ".json")
    stl = MEDIA / (WHOLE_BODY_NAME + ".stl")
    png = MEDIA / (WHOLE_BODY_NAME + ".png")
    _write_json(report, cert)
    _write_json(report, CERT_DIR / (WHOLE_BODY_NAME + ".json"))
    write_print_stl(body, com, stable, stl)
    write_radius_png(body, com, report["equilibria"], png, WHOLE_BODY_NAME)
    kept = {
        "name": WHOLE_BODY_NAME,
        "checker": SMOOTH_CHECKER,
        "range": polished["range"],
        "hessian": well["smaller_abs_hessian"],
        "height": well["height_change_distance_0_10"],
        "helix_share": 1.0,
        "certificate": str(cert),
        "stl": str(stl),
        "plot": str(png),
    }
    print("KEPT", json.dumps(kept), flush=True)
    return kept


def keep_clean_crease():
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    dense = surface_cloud(body, n_polar=200, n_azimuth=400)
    report = check_edge_hull(
        body,
        anchors,
        samples,
        CLEAN_NAME,
        "aligned_clean",
        True,
        cloud=dense,
        n_polar=200,
        n_azimuth=400,
    )
    if report["checker"] != EDGE_CHECKER:
        raise RuntimeError("edged body checker drifted")
    if not report["accepted"]:
        print("CREASE REJECT", report["reasons"], flush=True)
        return None
    well = report["stable_well"]
    share = helix_radius_share(
        report["radius"]["rho_min"], report["radius"]["rho_max"], SMOOTH_RHO_MAX
    )
    report["alignment"] = crease_alignment(body, samples)
    report["helix_share"] = share
    report["smooth_rho_max"] = SMOOTH_RHO_MAX
    report["parameters"] = {
        "half_length": CLEAN_HALF_LENGTH,
        "poke": CLEAN_POKE,
        "fade": True,
        "power": 2.0,
        "count": CLEAN_COUNT,
        "follows": "radius ridge through the unstable contact",
    }
    if not beats_elegance(
        report["radius"]["rho_min"],
        report["radius"]["rho_max"],
        well["smaller_abs_hessian"],
        well["height_change_distance_0_10"],
    ):
        print("CREASE DOES NOT BEAT ELEGANCE", flush=True)
        return None
    stable = report["exposed_smooth_equilibria"][0]
    stable_point = np.asarray(
        surface_derivatives(body, stable["theta"], stable["polar"])["x"], dtype=np.float64
    ).reshape(3)
    unstable_point = np.asarray(report["crease_contact"]["point"], dtype=np.float64)
    points = np.vstack((dense, np.asarray(anchors, dtype=np.float64)))
    MEDIA.mkdir(parents=True, exist_ok=True)
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert = MEDIA / (CLEAN_NAME + ".json")
    stl = MEDIA / (CLEAN_NAME + ".stl")
    png = MEDIA / (CLEAN_NAME + ".png")
    _write_json(report, cert)
    _write_json(report, CERT_DIR / (CLEAN_NAME + ".json"))
    write_edge_stl(points, body, stable, stl)
    plot_cloud = surface_cloud(body, n_polar=72, n_azimuth=144)
    write_edge_png(
        plot_cloud,
        anchors,
        np.asarray(report["com"], dtype=np.float64),
        stable_point,
        unstable_point,
        png,
        CLEAN_NAME,
    )
    kept = {
        "name": CLEAN_NAME,
        "checker": EDGE_CHECKER,
        "range": report["radius"]["range"],
        "hessian": well["smaller_abs_hessian"],
        "height": well["height_change_distance_0_10"],
        "helix_share": share,
        "certificate": str(cert),
        "stl": str(stl),
        "plot": str(png),
        "alignment": report["alignment"],
    }
    print("KEPT", json.dumps(kept, default=str), flush=True)
    return kept


def main():
    summary = {"smooth": keep_smooth(), "crease": keep_clean_crease(), "solved": False}
    print("SUMMARY", json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    main()
