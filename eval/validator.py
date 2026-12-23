from __future__ import annotations

import argparse
from eval.cluster import cluster_contacts, median_edge_length
from eval.classify import classify_contacts
from eval.contacts import find_contacts
from eval.geometry import is_convex, is_watertight_manifold, mass_properties
from eval.mesh_io import load_triangles
from eval.report import summarize, write_json
from eval.tolerances import Tolerances, scaled_tolerances
from eval.topology import weld_mesh


def _empty_report(path, reason):
    return {
        "path": path,
        "passed": False,
        "reasons": [reason],
        "convex": None,
        "watertight": None,
        "volume": None,
        "com": None,
        "raw_contacts": [],
        "clustered_equilibria": [],
        "tolerances": None,
        "warnings": [],
    }


def validate_stl(path: str, tolerances: Tolerances | None = None) -> dict:
    try:
        triangles = load_triangles(path)
    except Exception as exc:
        return _empty_report(path, f"unreadable mesh: {exc}")

    try:
        volume, com = mass_properties(triangles)
    except Exception as exc:
        report = _empty_report(path, f"COM/volume failed: {exc}")
        return report

    prelim = scaled_tolerances(triangles.reshape(-1, 3), tolerances)
    try:
        welded = weld_mesh(triangles, prelim["weld"])
    except Exception as exc:
        report = _empty_report(path, f"welding failed: {exc}")
        report["volume"] = volume
        report["com"] = com.tolist()
        return report

    try:
        scaled = scaled_tolerances(welded.vertices, tolerances)
        watertight = is_watertight_manifold(welded)
        convex = is_convex(welded, scaled["contact"])
        reasons = []
        warnings = []
        if not watertight:
            reasons.append("mesh is not watertight or not 2-manifold")
        if not convex:
            reasons.append("mesh is not convex")

        raw_contacts = []
        clusters = []
        if watertight and convex:
            contacts = find_contacts(welded, com, scaled["contact"])
            types = classify_contacts(contacts, welded, com, scaled["height"])
            radius = scaled["cluster_scale"] * median_edge_length(welded)
            clusters = cluster_contacts(
                contacts,
                types,
                welded,
                radius,
                com,
                scaled["height"],
                scaled["contact"],
            )
            raw_contacts = [
                {
                    "kind": c.kind,
                    "index": int(c.index),
                    "point": c.point.tolist(),
                    "degenerate": bool(c.degenerate),
                    "type": t,
                }
                for c, t in zip(contacts, types)
            ]
            n_stable = sum(c["type"] == "stable" for c in clusters)
            n_unstable = sum(c["type"] == "unstable" for c in clusters)
            n_saddle = sum(c["type"] == "saddle" for c in clusters)
            if not (n_stable == 1 and n_unstable == 1):
                reasons.append(
                    f"clustered equilibria are S={n_stable} U={n_unstable}, need S=1 U=1"
                )
            if n_stable - n_saddle + n_unstable != 2:
                warnings.append(
                    f"Poincare-Hopf checksum S - saddles + U = {n_stable - n_saddle + n_unstable}, expected 2"
                )
            scaled["cluster_radius"] = radius

        report = {
            "path": path,
            "passed": len(reasons) == 0,
            "reasons": reasons,
            "convex": convex,
            "watertight": watertight,
            "volume": volume,
            "com": com.tolist(),
            "raw_contacts": raw_contacts,
            "clustered_equilibria": clusters,
            "tolerances": {
                "weld": scaled["weld"],
                "contact": scaled["contact"],
                "height": scaled["height"],
                "cluster_scale": scaled["cluster_scale"],
                "cluster_radius": scaled.get("cluster_radius"),
            },
            "warnings": warnings,
        }
        return report
    except Exception as exc:
        report = _empty_report(path, f"validation failed: {exc}")
        report["volume"] = volume
        report["com"] = com.tolist()
        return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stl_path")
    parser.add_argument("--json")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    report = validate_stl(args.stl_path)
    print(summarize(report))
    if args.json:
        write_json(args.json, report)
    if args.plot:
        _plot(args.stl_path, report)


def _plot(stl_path, report):
    import plotly.graph_objects as go
    from eval.mesh_io import load_triangles
    try:
        triangles = load_triangles(stl_path)
    except Exception:
        return
    verts = triangles.reshape(-1, 3)
    fig = go.Figure(data=[go.Scatter3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], mode="markers")])
    fig.show()


if __name__ == "__main__":
    main()
