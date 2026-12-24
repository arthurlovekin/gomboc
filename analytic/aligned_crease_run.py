"""Search creases that follow the helical radius ridge.

Writes a certificate, a stable-side-down STL, and a radius plot only for a
body the support-function checker accepts. ``solved`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.aligned_crease_search import aligned_branch_curve, aligned_crease_curve, crease_alignment
from analytic.coords import surface_derivatives
from analytic.split_helix_search import INTERSECTION, intersection_body, surface_cloud
from analytic.unstable_edge_search import (
    anchors_from_samples,
    check_edge_hull,
    write_certificate,
    write_edge_png,
    write_edge_stl,
)


MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")


def _evaluate(body, cloud, samples, name, pattern, fade, branches=None):
    anchors = anchors_from_samples(samples)
    if branches:
        for branch in branches:
            anchors.extend(np.asarray(point, dtype=np.float64) for point in branch)
    report = check_edge_hull(
        body,
        anchors,
        samples,
        name,
        pattern,
        fade,
        branches=branches,
        cloud=cloud,
        n_polar=100,
        n_azimuth=200,
    )
    well = report["stable_well"]
    row = {
        "name": name,
        "pattern": pattern,
        "accepted": report["accepted"],
        "range": report["radius"]["range"],
        "reasons": report["reasons"],
        "hessian": None if well is None else well["smaller_abs_hessian"],
        "height": None if well is None else well["height_change_distance_0_10"],
        "alignment": crease_alignment(body, samples),
    }
    print(json.dumps(row), flush=True)
    return report, {"samples": samples, "branches": branches, "anchors": anchors}


def _consider(best, report, payload):
    if not report["accepted"]:
        return best
    if best is None or report["radius"]["range"] > best["report"]["radius"]["range"]:
        return {"report": report, "payload": payload}
    return best


def _branches(body, branch_length, branch_poke):
    branches = []
    polar_u = INTERSECTION["polar_u"]
    for polar in (polar_u - 0.10, polar_u + 0.10):
        for side in (-1.0, 1.0):
            branches.append(
                aligned_branch_curve(body, polar, side, branch_length, branch_poke, fade=True, count=15)
            )
    return branches


def main():
    body = intersection_body()
    cloud = surface_cloud(body, n_polar=100, n_azimuth=200)
    best = {
        "aligned_fade": None,
        "aligned_sharp": None,
        "aligned_longfade": None,
        "aligned_split": None,
    }
    for half in (0.08, 0.12, 0.16, 0.22):
        for poke in (0.080, 0.090, 0.100, 0.105, 0.110, 0.115):
            name = "alignfade_L{}_p{}".format(half, poke)
            samples = aligned_crease_curve(body, half, poke, fade=True, count=41)
            report, payload = _evaluate(body, cloud, samples, name, "aligned_fade", True)
            best["aligned_fade"] = _consider(best["aligned_fade"], report, payload)

    for half in (0.06, 0.08, 0.10, 0.14):
        for poke in (0.035, 0.045, 0.055, 0.065, 0.075):
            name = "alignsharp_L{}_p{}".format(half, poke)
            samples = aligned_crease_curve(body, half, poke, fade=False, count=41)
            report, payload = _evaluate(body, cloud, samples, name, "aligned_sharp", False)
            best["aligned_sharp"] = _consider(best["aligned_sharp"], report, payload)

    for half in (0.08, 0.12, 0.18):
        for poke in (0.045, 0.060, 0.075):
            for end_weight in (0.35, 0.55, 0.75):
                name = "alignsharp_L{}_p{}_e{}".format(half, poke, end_weight)
                samples = aligned_crease_curve(
                    body, half, poke, fade=False, count=41, end_weight=end_weight
                )
                report, payload = _evaluate(body, cloud, samples, name, "aligned_sharp", False)
                best["aligned_sharp"] = _consider(best["aligned_sharp"], report, payload)

    for half in (0.40, 0.55, 0.70):
        for poke in (0.030, 0.040, 0.050, 0.060):
            name = "alignlong_L{}_p{}".format(half, poke)
            samples = aligned_crease_curve(body, half, poke, fade=True, count=121)
            report, payload = _evaluate(body, cloud, samples, name, "aligned_longfade", True)
            best["aligned_longfade"] = _consider(best["aligned_longfade"], report, payload)

    main_samples = aligned_crease_curve(body, 0.16, 0.070, fade=True, count=41)
    for branch_length in (0.12, 0.16):
        for branch_poke in (0.040, 0.050, 0.060):
            branches = _branches(body, branch_length, branch_poke)
            name = "alignsplit_L{}_p{}".format(branch_length, branch_poke)
            report, payload = _evaluate(
                body, cloud, main_samples, name, "aligned_split", True, branches=branches
            )
            best["aligned_split"] = _consider(best["aligned_split"], report, payload)

    summary = {"kept": {}}
    dense = surface_cloud(body, n_polar=200, n_azimuth=400)
    for pattern, item in best.items():
        if item is None:
            summary["kept"][pattern] = None
            continue
        report = item["report"]
        payload = item["payload"]
        final = check_edge_hull(
            body,
            payload["anchors"],
            payload["samples"],
            report["name"],
            pattern,
            report["fade"],
            branches=payload["branches"],
            cloud=dense,
            n_polar=200,
            n_azimuth=400,
        )
        if not final["accepted"]:
            summary["kept"][pattern] = {"name": report["name"], "final_rejected": final["reasons"]}
            print("FINAL REJECT", report["name"], final["reasons"], flush=True)
            continue
        final["alignment"] = crease_alignment(body, payload["samples"])
        final["parameters"] = {
            "follows": "radius ridge through the unstable contact",
            "half_length_or_branch": report["name"],
            "fade": final["fade"],
        }
        stable = final["exposed_smooth_equilibria"][0]
        stable_point = np.asarray(
            surface_derivatives(body, stable["theta"], stable["polar"])["x"], dtype=np.float64
        ).reshape(3)
        unstable_point = np.asarray(final["crease_contact"]["point"], dtype=np.float64)
        points = np.vstack((dense, np.asarray(payload["anchors"], dtype=np.float64)))
        stem = final["name"]
        cert = MEDIA / (stem + ".json")
        stl = MEDIA / (stem + ".stl")
        png = MEDIA / (stem + ".png")
        write_certificate(final, cert)
        write_edge_stl(points, body, stable, stl)
        plot_cloud = surface_cloud(body, n_polar=72, n_azimuth=144)
        write_edge_png(
            plot_cloud,
            payload["anchors"],
            np.asarray(final["com"], dtype=np.float64),
            stable_point,
            unstable_point,
            png,
            stem,
        )
        summary["kept"][pattern] = {
            "name": stem,
            "range": final["radius"]["range"],
            "certificate": str(cert),
            "stl": str(stl),
            "plot": str(png),
            "well": final["stable_well"],
            "alignment": final["alignment"],
            "checker": final["checker"],
        }
        print("KEPT", json.dumps(summary["kept"][pattern], default=str), flush=True)
    print("SUMMARY", json.dumps(summary, default=str), flush=True)


if __name__ == "__main__":
    main()
