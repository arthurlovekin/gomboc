"""Overnight edge search. Writes only the kept certificates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.coords import surface_derivatives
from analytic.split_helix_search import intersection_body, surface_cloud
from analytic.unstable_edge_search import (
    anchors_from_samples,
    branch_curve,
    check_edge_hull,
    crease_curve,
    write_certificate,
    write_edge_png,
    write_edge_stl,
)


MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
LOG = Path("/tmp/unstable_edge_search_log.jsonl")


def _record(row):
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def _consider(best, report, payload):
    if not report["accepted"]:
        return best
    if best is None or report["radius"]["range"] > best["report"]["radius"]["range"]:
        return {"report": report, "payload": payload}
    return best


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
        n_polar=140,
        n_azimuth=280,
    )
    _record(
        {
            "name": name,
            "pattern": pattern,
            "accepted": report["accepted"],
            "range": report["radius"]["range"],
            "reasons": report["reasons"],
            "fade": fade,
            "well": None
            if report["stable_well"] is None
            else {
                "hessian": report["stable_well"]["smaller_abs_hessian"],
                "height": report["stable_well"]["height_change_distance_0_10"],
            },
            "split": None if report["split"] is None else report["split"]["exposed_branch_count"],
        }
    )
    return report, {"samples": samples, "branches": branches, "anchors": anchors}


def main():
    if LOG.exists():
        LOG.unlink()
    body = intersection_body()
    cloud = surface_cloud(body, n_polar=140, n_azimuth=280)
    best = {
        "fade_unstable": None,
        "fade_toward_stable": None,
        "sharp_full": None,
        "four_edge_split": None,
    }
    closest_split = None

    # Pattern 1: short crease through the unstable lump, fading at the ends.
    for slope in (1.15, -1.15, 0.0):
        for half in (0.08, 0.12, 0.16, 0.22):
            for poke in (0.08, 0.095, 0.105, 0.112, 0.118, 0.119, 0.120, 0.121):
                name = "fade_s{}_L{}_p{}".format(slope, half, poke)
                samples = crease_curve(body, slope, half, poke, fade=True, count=41)
                report, payload = _evaluate(body, cloud, samples, name, "fade_unstable", True)
                best["fade_unstable"] = _consider(best["fade_unstable"], report, payload)

    # Pattern 2a: crease runs farther and fades toward the stable side.
    for slope in (1.15, -1.15):
        for half in (0.55, 0.80, 1.05, 1.25):
            for poke in (0.045, 0.055, 0.065, 0.072):
                name = "longfade_s{}_L{}_p{}".format(slope, half, poke)
                samples = crease_curve(body, slope, half, poke, fade=True, count=61)
                report, payload = _evaluate(body, cloud, samples, name, "fade_toward_stable", True)
                best["fade_toward_stable"] = _consider(best["fade_toward_stable"], report, payload)

    # Pattern 2b: crease stays sharp across its span.
    for slope in (1.15, 0.0):
        for half in (0.10, 0.18, 0.28, 0.40):
            for poke in (0.05, 0.065, 0.075, 0.085):
                name = "sharp_s{}_L{}_p{}".format(slope, half, poke)
                samples = crease_curve(body, slope, half, poke, fade=False, count=41)
                report, payload = _evaluate(body, cloud, samples, name, "sharp_full", False)
                best["sharp_full"] = _consider(best["sharp_full"], report, payload)

    # Pattern 3: four branches off a main crease through the unstable contact.
    main = crease_curve(body, 1.15, 0.18, 0.08, fade=True, count=41)
    for branch_length in (0.16, 0.26):
        for branch_poke in (0.06, 0.065, 0.07, 0.09):
            branches = []
            for polar in (INTERSECTION_POLAR - 0.10, INTERSECTION_POLAR + 0.10):
                for side in (-1.0, 1.0):
                    branches.append(
                        branch_curve(body, polar, 1.15, side, branch_length, branch_poke, fade=True, count=15)
                    )
            name = "split_L{}_p{}".format(branch_length, branch_poke)
            report, payload = _evaluate(
                body, cloud, main, name, "four_edge_split", True, branches=branches
            )
            exposed = 0 if report["split"] is None else report["split"]["exposed_branch_count"]
            if closest_split is None or exposed > closest_split["exposed"] or (
                exposed == closest_split["exposed"] and report["radius"]["range"] > closest_split["range"]
            ):
                closest_split = {
                    "name": name,
                    "accepted": report["accepted"],
                    "exposed": exposed,
                    "range": report["radius"]["range"],
                    "reasons": report["reasons"],
                    "split": report["split"],
                }
            best["four_edge_split"] = _consider(best["four_edge_split"], report, payload)

    summary = {"closest_split": closest_split, "kept": {}}
    for pattern, item in best.items():
        if item is None:
            summary["kept"][pattern] = None
            continue
        report = item["report"]
        payload = item["payload"]
        # Final certificate on a denser cloud.
        dense = surface_cloud(body, n_polar=200, n_azimuth=400)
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
            continue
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
            "fade": final["fade"],
            "split": final["split"],
            "checker": final["checker"],
        }
    Path("/tmp/unstable_edge_search_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print("SUMMARY", json.dumps(summary, default=str), flush=True)


INTERSECTION_POLAR = 1.57080


if __name__ == "__main__":
    main()
