"""Audit support_function_edge_hull vs mesh equilibria on few-face hull STLs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.coords import surface_derivatives
from analytic.unstable_edge_search import _unit
from eval.contacts import _coplanar_face_groups
from eval.geometry import face_normals
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh
from eval.validator import validate_stl

MEDIA = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media")
CERT = Path(__file__).resolve().parents[1] / "analytic" / "certified" / "few_face"
OUT = Path(__file__).resolve().parents[1] / "results" / "few_face_polyhedra"


def merged_face_count(stl_path: Path) -> dict:
    tris = load_triangles(str(stl_path))
    prelim = scaled_tolerances(tris.reshape(-1, 3))
    welded = weld_mesh(tris, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    normals = face_normals(welded)
    groups = _coplanar_face_groups(welded, normals, scaled["contact"])
    return {
        "raw_triangles": int(welded.faces.shape[0]),
        "coplanar_merged_faces": int(len(groups)),
        "vertices": int(len(welded.vertices)),
    }


def cluster_counts(clusters: list) -> dict:
    out = {"stable": 0, "unstable": 0, "saddle": 0, "other": 0}
    for c in clusters:
        k = getattr(c, "type", None) or c.get("type")
        if k in out:
            out[k] += 1
        else:
            out["other"] += 1
    return out


def mesh_equilibria(stl_path: Path) -> dict:
    report = validate_stl(str(stl_path))
    clusters = report.get("clustered_equilibria") or []
    counts = cluster_counts(clusters)
    return {
        "passed": report.get("passed"),
        "convex": report.get("convex"),
        "reasons": report.get("reasons"),
        "S": counts["stable"],
        "U": counts["unstable"],
        "saddle": counts["saddle"],
        "cluster_detail": [
            {"type": getattr(c, "type", c.get("type")), "members": getattr(c, "member_count", None)}
            for c in clusters
        ],
    }


def stable_on_hull(cert_json: Path, stl_path: Path) -> dict:
    cert = json.loads(cert_json.read_text())
    tris = load_triangles(str(stl_path))
    verts = np.unique(tris.reshape(-1, 3), axis=0)
    com = np.asarray(cert["com"], dtype=np.float64)
    body_label = cert.get("pattern", "aligned_clean")
    from analytic.split_helix_search import intersection_body

    body = intersection_body()
    stable = cert["exposed_smooth_equilibria"][0]
    frame = surface_derivatives(body, stable["theta"], stable["polar"])
    smooth_pt = np.asarray(frame["x"], dtype=np.float64)
    outward = _unit(frame["normal"])
    # Resting orientation used for STL export: stable normal maps to -z.
    from analytic.unstable_edge_search import resting_rotation_from_stable

    rot = resting_rotation_from_stable(body, stable)
    stable_rest = rot @ smooth_pt
    verts_rest = (rot @ (verts - com).T).T + (rot @ com)
    com_rest = rot @ com
    # Support height along outward (up in rest frame ≈ -z for stable side down)
    direction_rest = rot @ outward
    hull_support = float(np.max(verts_rest @ direction_rest))
    smooth_support = float(np.dot(smooth_pt, direction_rest))
    gap = smooth_support - hull_support
    dist_to_nearest_vertex = float(np.min(np.linalg.norm(verts_rest - stable_rest, axis=1)))
    return {
        "checker": cert.get("checker"),
        "support_function_edge_hull_accepted": cert.get("accepted"),
        "finder_counts_smooth_exposed": cert.get("finder_counts"),
        "stable_contact_smooth": cert.get("stable_contact_smooth"),
        "stable_neighborhood_support_gap": cert.get("stable_neighborhood_support_gap"),
        "smooth_stable_point": smooth_pt.tolist(),
        "hull_vertex_count": int(len(verts)),
        "support_along_stable_normal_smooth_minus_hull_max_dot": float(gap),
        "note_gap": "Negative gap: smooth stable lies outside hull support (shell interior to smooth body at stable pole).",
        "min_distance_smooth_point_to_hull_vertex_rest_frame": dist_to_nearest_vertex,
    }


def mono_monostatic_verdict(mesh: dict) -> str:
    if not mesh.get("convex"):
        return "Not a convex polyhedron equilibrium test (mesh not convex)."
    s, u, sa = mesh["S"], mesh["U"], mesh["saddle"]
    if s == 1 and u == 1 and sa == 0:
        return "Yes: mesh clustered equilibria S=1, U=1, saddle=0."
    return f"No: mesh gives S={s}, U={u}, saddle={sa} (clustered eval.validator)."


def main():
    cases = [
        ("3202", MEDIA / "certified-3202.stl", None),
        ("364", MEDIA / "certified-364.stl", CERT / "alignclean_adaptive_L0.60_p0.007_26x53_adaptive_tm0.45_cp7_ca7_d4_cap9a3_cps3_m2_mp1.json"),
        ("318", MEDIA / "certified-318.stl", CERT / "alignclean_adaptive_L0.60_p0.007_26x53_anchors_only_L0.60_p0.007.json"),
    ]
    rows = []
    for label, stl, cert in cases:
        if not stl.is_file():
            rows.append({"label": label, "error": f"missing {stl}"})
            continue
        row = {
            "label": label,
            "stl": str(stl),
            **merged_face_count(stl),
            "mesh_equilibria": mesh_equilibria(stl),
            "mono_monostatic_polyhedron": None,
        }
        row["mono_monostatic_polyhedron"] = mono_monostatic_verdict(row["mesh_equilibria"])
        if cert and cert.is_file():
            row["edge_checker_audit"] = stable_on_hull(cert, stl)
        rows.append(row)

    summary = {
        "what_support_function_edge_hull_tests": (
            "Convex hull of a dense smooth-surface cloud plus exterior crease anchor points. "
            "Acceptance uses HullSupport (smooth radial body + anchor support max), not the STL mesh. "
            "Requires: exactly one exposed smooth stable equilibrium; crease contact a single separated "
            "unstable anchor maximum; no foreign unstable anchors or crease endpoints; tent scan clean; "
            "stable well / neighborhood-rise floors unless stable sits on crease. "
            "finder_counts count exposed smooth-body equilibria from Gauss map, not mesh vertex clusters."
        ),
        "render_stable_marker": (
            "Views plot the smooth-body stable point from surface_derivatives(exposed_smooth_equilibria[0]), "
            "rotated stable-side-down. That point need not be a hull vertex; anchor-only shells leave a gap "
            "between the smooth stable and the thin crease hull."
        ),
        "hulls": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "hull_checker_audit.json"
    path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()