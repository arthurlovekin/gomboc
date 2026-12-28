"""Try coarse convex hulls and radial meshes for few-face gömböc candidates."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from analytic.radial import mixed_helical_body
from analytic.robust_range_search import corrected_linear_search_body, write_print_stl
from analytic.split_helix_search import (
    VERTEX_POKE,
    check_vertex_hull,
    intersection_body,
)
from analytic.unstable_edge_search import (
    anchors_from_samples,
    check_edge_hull,
    write_edge_stl,
)
from analytic.aligned_crease_search import aligned_crease_curve
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE, whole_body_helix
from bodies.mesh_radial import mesh_radial, write_stl
from eval.validator import validate_stl

OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_candidates"
MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
CERT = Path(__file__).resolve().parents[1] / "analytic" / "certified"


def _counts(report):
    clusters = report.get("clustered_equilibria") or []
    return {
        "passed": report["passed"],
        "S": sum(c["type"] == "stable" for c in clusters),
        "U": sum(c["type"] == "unstable" for c in clusters),
        "saddle": sum(c["type"] == "saddle" for c in clusters),
        "reasons": report.get("reasons") or [],
    }


def try_vertex_hull_grids():
    body = intersection_body()
    rows = []
    for n_polar in (48, 64, 80, 96, 120, 160, 200):
        n_azimuth = 2 * n_polar
        report = check_vertex_hull(body, poke=VERTEX_POKE, n_polar=n_polar, n_azimuth=n_azimuth)
        rows.append(
            {
                "n_polar": n_polar,
                "n_azimuth": n_azimuth,
                "accepted": report["accepted"],
                "range": report["radius"]["range"],
                "hessian": report["stable_well"]["smaller_abs_hessian"],
                "height_0_10": report["stable_well"]["height_change_distance_0_10"],
                "reasons": report.get("reasons"),
            }
        )
        print(f"vertex hull cloud {n_polar}x{n_azimuth}: accepted={report['accepted']} range={report['radius']['range']:.5f}")
    return rows


def export_vertex_hull_stl(n_polar=96, n_azimuth=192):
    from analytic.split_helix_search import apex_from_unstable, surface_cloud
    from scipy.spatial import ConvexHull

    body = intersection_body()
    report = check_vertex_hull(body, poke=VERTEX_POKE, n_polar=n_polar, n_azimuth=n_azimuth)
    if not report["accepted"]:
        return None
    apex, _, _, _ = apex_from_unstable(body, VERTEX_POKE)
    points = np.vstack((surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth), apex))
    hull = ConvexHull(points)
    stable = report["exposed_smooth_equilibria"][0]
    from analytic.unstable_edge_search import resting_rotation_from_stable

    rotation = resting_rotation_from_stable(body, stable)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"cross_helix_vertex_hull_{n_polar}x{n_azimuth}.stl"
    interior = points[hull.vertices].mean(axis=0)
    with path.open("w", encoding="utf-8") as handle:
        handle.write(f"solid {path.stem}\n")
        for simplex in hull.simplices:
            order = list(simplex)
            tri = np.stack([rotation @ points[i] for i in order])
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            if float(np.dot(normal, tri.mean(axis=0) - rotation @ interior)) < 0.0:
                order = [order[0], order[2], order[1]]
                tri = np.stack([rotation @ points[i] for i in order])
                normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            nlen = float(np.linalg.norm(normal))
            if nlen > 0:
                normal /= nlen
            handle.write(f"  facet normal {normal[0]:.16e} {normal[1]:.16e} {normal[2]:.16e}\n")
            handle.write("    outer loop\n")
            for v in tri:
                handle.write(f"      vertex {v[0]:.16e} {v[1]:.16e} {v[2]:.16e}\n")
            handle.write("    endloop\n")
            handle.write("  endfacet\n")
        handle.write(f"endsolid {path.stem}\n")
    mesh_report = _counts(validate_stl(str(path)))
    return {
        "name": path.stem,
        "path": str(path),
        "hull_faces": int(len(hull.simplices)),
        "checker_report": {
            "accepted": report["accepted"],
            "range": report["radius"]["range"],
            "hessian": report["stable_well"]["smaller_abs_hessian"],
        },
        "mesh_validator": mesh_report,
    }


def try_clean_crease_sparse_clouds():
    body = intersection_body()
    rows = []
    for n_polar in (40, 60, 80, 100, 120, 160, 200):
        n_azimuth = 2 * n_polar
        samples = aligned_crease_curve(
            body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
        )
        anchors = anchors_from_samples(samples)
        dense = surface_cloud_from_body(body, n_polar, n_azimuth)
        report = check_edge_hull(
            body,
            anchors,
            samples,
            f"sparse_{n_polar}",
            "aligned_clean",
            True,
            cloud=dense,
            n_polar=n_polar,
            n_azimuth=n_azimuth,
        )
        rows.append(
            {
                "n_polar": n_polar,
                "accepted": report["accepted"],
                "range": report["radius"]["range"],
                "hessian": report["stable_well"]["smaller_abs_hessian"],
            }
        )
        print(
            f"crease sparse {n_polar}: accepted={report['accepted']} range={report['radius']['range']:.5f}"
        )
    return rows


def surface_cloud_from_body(body, n_polar, n_azimuth):
    from analytic.split_helix_search import surface_cloud

    return surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth)


def try_radial_mesh_series():
    import json as js

    path = CERT / "radial_coefficients" / "mixed_b0.0538_c20.023_p40.0195.json"
    params = js.loads(path.read_text())["parameters"]
    body = mixed_helical_body(**{k: params[k] for k in ("beta", "c2", "p4", "p6", "env2")})
    rows = []
    OUT.mkdir(parents=True, exist_ok=True)
    for n_polar in range(64, 257, 16):
        n_azimuth = 2 * n_polar
        stl = OUT / f"mixed0538_mesh_{n_polar}x{n_azimuth}.stl"
        verts, faces = mesh_radial(body, n_polar, n_azimuth)
        write_stl(str(stl), verts, faces)
        report = validate_stl(str(stl))
        row = {"n_polar": n_polar, "faces": len(faces), "vertices": len(verts), **_counts(report)}
        rows.append(row)
        print(f"mixed mesh {n_polar}x{n_azimuth}: pass={row['passed']} S={row['S']} U={row['U']} faces={len(faces)}")
        if row["passed"]:
            break
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "vertex_hull_grids": try_vertex_hull_grids(),
        "vertex_hull_export": export_vertex_hull_stl(96, 192),
        "crease_sparse": try_clean_crease_sparse_clouds(),
        "mixed_radial": try_radial_mesh_series(),
    }
    (OUT / "hull_search_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Wrote", OUT / "hull_search_summary.json")


if __name__ == "__main__":
    main()