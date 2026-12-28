"""Polyhedron gömböc check via geometric support tests on welded mesh."""

from __future__ import annotations

import numpy as np

from eval.contacts import _coplanar_face_groups
from eval.geometry import face_normals, is_convex, is_watertight_manifold, mass_properties_welded
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh

from search.polyhedral_support_equilibria import (
    max_point_mesh_error,
    poincare_hopf,
    support_counts,
    support_equilibria,
)


def merged_face_count(welded, contact_tol: float) -> int:
    normals = face_normals(welded)
    return len(_coplanar_face_groups(welded, normals, contact_tol))


def com_radius_range(vertices: np.ndarray, com: np.ndarray) -> float:
    rho = np.linalg.norm(vertices - com, axis=1)
    rmax = float(rho.max())
    return float((rho.max() - rho.min()) / rmax) if rmax > 0 else 0.0


def exact_polyhedral_report(stl_path: str, *, range_min: float = 0.10) -> dict:
    """Support-test equilibrium counts on coplanar-merged face mesh."""
    tris = load_triangles(stl_path)
    prelim = scaled_tolerances(tris.reshape(-1, 3))
    welded = weld_mesh(tris, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    tol = scaled["contact"]
    watertight = is_watertight_manifold(welded)
    convex = is_convex(welded, tol)
    volume, com = mass_properties_welded(welded)
    com = np.asarray(com, dtype=np.float64)

    equilibria = []
    counts = {"S": 0, "U": 0, "saddle": 0}
    mesh_err = 0.0
    ph = 0
    if watertight and convex:
        equilibria = support_equilibria(welded, com, tol)
        counts = support_counts(equilibria)
        mesh_err = max_point_mesh_error(welded, equilibria, tol)
        ph = poincare_hopf(counts)

    per_contact = [
        {
            "kind": e.feature,
            "index": int(e.index),
            "classified": e.kind,
            "point": e.point.tolist(),
            "merged_face_ids": list(e.merged_face_ids) if e.merged_face_ids else [],
        }
        for e in equilibria
    ]

    raw_faces = int(welded.faces.shape[0])
    merged = merged_face_count(welded, tol)
    rng = com_radius_range(welded.vertices, com)

    com_clearance = 0.0
    if equilibria:
        stable_rows = [e for e in equilibria if e.kind == "stable"]
        if stable_rows and watertight:
            row = stable_rows[0]
            face_i = int(min(row.merged_face_ids)) if row.merged_face_ids else int(row.index)
            n_out = face_normals(welded)[face_i]
            stable_pt = row.point
            com_clearance = float(-np.dot(com - stable_pt, n_out))

    strict = bool(
        convex
        and watertight
        and counts["S"] == 1
        and counts["U"] == 1
        and counts["saddle"] == 0
        and ph == 2
        and mesh_err <= max(tol, 1e-9) * 8.0
        and rng >= range_min
        and com_clearance >= max(tol * 8.0, 1e-6)
    )

    return {
        "path": stl_path,
        "watertight": watertight,
        "convex": convex,
        "volume": float(volume),
        "com": com.tolist(),
        "raw_triangles": raw_faces,
        "coplanar_merged_faces": merged,
        "range": rng,
        "support_counts": counts,
        "exact_classified": counts,
        "poincare_hopf_S_minus_saddle_plus_U": ph,
        "max_equilibrium_mesh_error": mesh_err,
        "n_equilibria": len(equilibria),
        "per_equilibrium": per_contact,
        "strict_poly_gomboc": strict,
        "success_test": (
            "Geometric support enumeration on welded convex mesh with COM from "
            "mass_properties_welded (per-face outward orientation). Each coplanar-merged "
            "face, edge, and vertex tested as documented in polyhedral_support_equilibria. "
            "No classify_contacts or find_contacts."
        ),
        "com_source": "mass_properties_welded",
        "com_clearance_above_stable_face": com_clearance,
    }


def why_validator_passed_with_saddle(stl_path: str) -> str:
    from eval.validator import validate_stl

    rep = validate_stl(stl_path)
    clusters = rep.get("clustered_equilibria") or []
    n_sa = sum(c["type"] == "saddle" for c in clusters)
    reasons = rep.get("reasons") or []
    return (
        "eval.validator passed checks only n_stable==1 and n_unstable==1 on "
        "cluster_contacts() output; saddle cluster count is not in reasons (only a "
        f"Poincaré–Hopf warning). This mesh has cluster saddle={n_sa}. Reasons={reasons!r}."
    )