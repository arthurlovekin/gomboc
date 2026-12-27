"""Triangle vs coplanar-merged face counts on certified crease hull STLs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from eval.contacts import _coplanar_face_groups
from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh

from analytic.aligned_crease_search import aligned_crease_curve
from analytic.split_helix_search import intersection_body, surface_cloud
from analytic.unstable_edge_search import anchors_from_samples, check_edge_hull
from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE


def mesh_face_counts(stl_path: Path) -> dict:
    triangles = load_triangles(str(stl_path))
    prelim = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    tol = scaled["contact"]
    normals = face_normals(welded)
    groups = _coplanar_face_groups(welded, normals, tol)
    n_tri = int(welded.faces.shape[0])
    n_merged = int(len(groups))
    # polygon vertices per merged face (for reporting)
    poly_sizes = []
    for members in groups.values():
        verts = set(int(v) for fi in members for v in welded.faces[int(fi)])
        poly_sizes.append(len(verts))
    return {
        "path": str(stl_path),
        "raw_triangles": n_tri,
        "coplanar_merged_faces": n_merged,
        "merged_face_vertex_counts_min_max": [int(min(poly_sizes)), int(max(poly_sizes))] if poly_sizes else [0, 0],
        "weld_tol": float(scaled["weld"]),
        "contact_tol": float(tol),
    }


def hull_constructor_triangles(n_polar: int, n_azimuth: int) -> dict:
    body = intersection_body()
    samples = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    anchors = anchors_from_samples(samples)
    cloud = surface_cloud(body, n_polar=n_polar, n_azimuth=n_azimuth)
    name = f"alignclean_sparse_L0.60_p0.007_{n_polar}x{n_azimuth}"
    report = check_edge_hull(
        body, anchors, samples, name, "aligned_clean", True, cloud=cloud, n_polar=n_polar, n_azimuth=n_azimuth
    )
    points = np.vstack((cloud, anchors))
    nf = int(len(ConvexHull(points).simplices))
    return {
        "grid": f"{n_polar}x{n_azimuth}",
        "convex_hull_simplices": nf,
        "support_function_edge_hull_accepted": bool(report["accepted"]),
        "range": float(report["radius"]["range"]),
    }


def main():
    media = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
    stls = [
        media / "certified-2840.stl",
        media / "certified-2994.stl",
        media / "certified-3202.stl",
    ]
    rows = [mesh_face_counts(p) for p in stls if p.is_file()]
    rows.append({"note": "constructor counts", **hull_constructor_triangles(26, 53)})
    out = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra" / "hull_face_counts.json"
    out.write_text(json.dumps(rows, indent=2))
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()