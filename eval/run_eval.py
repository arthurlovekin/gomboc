from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from bodies.calibrate import calibrate_parameters
from bodies.mesh_radial import mesh_radial, write_stl
from bodies.varkonyi_domokos import radius, singular_points_are_poles_only
from eval.report import summarize, write_json
from eval.validator import validate_stl

ROOT = Path(__file__).resolve().parents[1]


def _write_cube(path, scale=1.0):
    s = float(scale)
    vertices = np.array([
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    write_stl(str(path), vertices, faces)
    return path


def _write_radial(path, radius_fn, n_polar, n_azimuth):
    vertices, faces = mesh_radial(radius_fn, n_polar, n_azimuth)
    write_stl(str(path), vertices, faces)
    return path


def evaluate_controls(work_dir, n_polar=64, n_azimuth=128):
    work = Path(work_dir)
    cube_path = _write_cube(work / "cube.stl")
    sphere_path = _write_radial(work / "sphere.stl", lambda th, ph: np.ones_like(th), n_polar, n_azimuth)
    pyramid = validate_stl(str(ROOT / "eval/stl/right_triangular_pyramid.stl"))
    sphere = validate_stl(str(sphere_path))
    sphere["resolution"] = {"n_polar": n_polar, "n_azimuth": n_azimuth}
    return {
        "cube": validate_stl(str(cube_path)),
        "pyramid": pyramid,
        "sphere": sphere,
    }


def _counts(report):
    clusters = report.get("clustered_equilibria") or []
    s = sum(c["type"] == "stable" for c in clusters)
    u = sum(c["type"] == "unstable" for c in clusters)
    return s, u


def evaluate_reconstructed(work_dir):
    work = Path(work_dir)
    n_polar, n_azimuth = 64, 128
    history = []
    prev = None
    stable_pair = None
    while True:
        started = time.perf_counter()
        calib = calibrate_parameters(n_polar, n_azimuth)

        def radius_fn(theta, phi, c=calib["c"], d=calib["d"]):
            return radius(theta, phi, c, d)

        stl_path = _write_radial(work / f"vd_{n_polar}_{n_azimuth}.stl", radius_fn, n_polar, n_azimuth)
        report = validate_stl(str(stl_path))
        report["resolution"] = {"n_polar": n_polar, "n_azimuth": n_azimuth}
        poles_only = singular_points_are_poles_only(calib["c"], calib["d"], n_polar, n_azimuth)
        counts = _counts(report)
        elapsed_s = time.perf_counter() - started
        history.append({
            "n_polar": n_polar,
            "n_azimuth": n_azimuth,
            "calib": calib,
            "counts": counts,
            "passed": report["passed"],
            "singular_points_are_poles_only": poles_only,
            "elapsed_s": elapsed_s,
        })
        print(
            f"reconstructed {n_polar}x{n_azimuth}: S={counts[0]} U={counts[1]} "
            f"passed={report['passed']} elapsed_s={elapsed_s:.1f}",
            flush=True,
        )
        if prev is not None and counts == prev:
            if stable_pair == counts:
                return {"passed": report["passed"], "history": history, "report": report, "calib": calib}
            stable_pair = counts
        else:
            stable_pair = None
        prev = counts
        if n_polar >= 512:
            return {
                "passed": False,
                "reason": "resolution sweep did not stabilize",
                "history": history,
                "report": report,
                "calib": calib,
            }
        n_polar *= 2
        n_azimuth *= 2


def main():
    reports = ROOT / "eval/reports"
    reports.mkdir(exist_ok=True)
    work = ROOT / "bodies/stl"
    work.mkdir(exist_ok=True)
    print("evaluating controls", flush=True)
    controls = evaluate_controls(work)
    print("evaluating reconstructed body", flush=True)
    reconstructed = evaluate_reconstructed(work)
    print("measuring STL fixtures", flush=True)
    measured = {
        "gomboc_binary": validate_stl(str(ROOT / "eval/stl/gomboc_binary.stl")),
        "gomboc_binary_hull": validate_stl(str(ROOT / "eval/stl/gomboc_binary_hull.stl")),
        "failed_attempt": validate_stl(str(ROOT / "eval/stl/failed_gomboc_attempt.stl")),
    }
    summary = {
        "controls": {k: {"passed": v["passed"], "reasons": v["reasons"]} for k, v in controls.items()},
        "reconstructed": reconstructed,
        "measured": {k: {"passed": v["passed"], "reasons": v["reasons"]} for k, v in measured.items()},
        "investigation_order": [
            "formula implementation",
            "COM centering",
            "mesh resolution",
            "welding and topology",
            "equilibrium tolerances",
        ],
    }
    write_json(str(reports / "summary.json"), summary)
    lines = []
    for name, report in controls.items():
        lines.append(summarize(report))
        write_json(str(reports / f"{name}.json"), report)
        (reports / f"{name}.txt").write_text(summarize(report), encoding="utf-8")
    recon_report = reconstructed.get("report") or {"passed": False, "reasons": [reconstructed.get("reason", "missing report")]}
    lines.append(summarize(recon_report))
    write_json(str(reports / "reconstructed.json"), recon_report)
    (reports / "reconstructed.txt").write_text(summarize(recon_report), encoding="utf-8")
    for name, report in measured.items():
        lines.append(summarize(report))
        write_json(str(reports / f"{name}.json"), report)
        (reports / f"{name}.txt").write_text(summarize(report), encoding="utf-8")
    (reports / "summary.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print("\n\n".join(lines))


if __name__ == "__main__":
    main()
