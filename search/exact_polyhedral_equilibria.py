"""Exact polyhedron equilibria on merged-face mesh contacts (no cluster merging)."""

from __future__ import annotations

from collections import Counter

import numpy as np

from eval.classify import classify_contacts
from eval.contacts import _coplanar_face_groups, find_contacts
from eval.geometry import face_normals, is_convex, is_watertight_manifold, mass_properties
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh


def blocking_degenerate(contact) -> bool:
    """True if degeneracy should block counting this equilibrium.

    Vertex contacts are always flagged degenerate in find_contacts (NNLS
    formulation); the unique unstable vertex equilibrium still counts.
    """
    if contact.kind == "vertex":
        return False
    return bool(contact.degenerate)


def kinematic_type(contact) -> str:
    return {"face": "stable", "vertex": "unstable", "edge": "saddle"}[contact.kind]


def merged_face_count(welded, contact_tol: float) -> int:
    normals = face_normals(welded)
    return len(_coplanar_face_groups(welded, normals, contact_tol))


def com_radius_range(vertices: np.ndarray, com: np.ndarray) -> float:
    rho = np.linalg.norm(vertices - com, axis=1)
    rmax = float(rho.max())
    return float((rho.max() - rho.min()) / rmax) if rmax > 0 else 0.0


def exact_polyhedral_report(stl_path: str, *, range_min: float = 0.10) -> dict:
    """Per-contact classification on coplanar-merged faces (find_contacts)."""
    tris = load_triangles(stl_path)
    prelim = scaled_tolerances(tris.reshape(-1, 3))
    welded = weld_mesh(tris, prelim["weld"])
    scaled = scaled_tolerances(welded.vertices)
    tol = scaled["contact"]
    watertight = is_watertight_manifold(welded)
    convex = is_convex(welded, tol)
    volume, com = mass_properties(tris)
    com = np.asarray(com, dtype=np.float64)

    contacts = []
    types = []
    if watertight and convex:
        contacts = find_contacts(welded, com, tol)
        types = classify_contacts(contacts, welded, com, scaled["height"])

    active = [
        (c, types[i])
        for i, c in enumerate(contacts)
        if not blocking_degenerate(c)
    ]
    classified = Counter(t for _, t in active)
    kinematic = Counter(kinematic_type(c) for c, _ in active)

    blocking_deg = [
        {
            "kind": c.kind,
            "index": int(c.index),
            "classified": types[i],
            "degenerate": True,
            "point": c.point.tolist(),
            "face_indices": list(c.face_indices) if c.face_indices else [],
        }
        for i, c in enumerate(contacts)
        if blocking_degenerate(c)
    ]

    per_contact = [
        {
            "kind": c.kind,
            "index": int(c.index),
            "classified": t,
            "kinematic": kinematic_type(c),
            "degenerate_flag": bool(c.degenerate),
            "blocking_degenerate": blocking_degenerate(c),
            "point": c.point.tolist(),
        }
        for c, t in zip(contacts, types)
    ]

    raw_faces = int(welded.faces.shape[0])
    merged = merged_face_count(welded, tol)
    rng = com_radius_range(welded.vertices, com)

    S = classified.get("stable", 0)
    U = classified.get("unstable", 0)
    Sa = classified.get("saddle", 0)

    strict = bool(
        convex
        and watertight
        and S == 1
        and U == 1
        and Sa == 0
        and len(blocking_deg) == 0
        and rng >= range_min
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
        "exact_classified": {"S": S, "U": U, "saddle": Sa},
        "kinematic_on_active_contacts": {
            "S": kinematic.get("stable", 0),
            "U": kinematic.get("unstable", 0),
            "saddle": kinematic.get("saddle", 0),
        },
        "n_contacts_total": len(contacts),
        "n_active_contacts": len(active),
        "blocking_degenerate_contacts": blocking_deg,
        "per_contact": per_contact,
        "strict_poly_gomboc": strict,
        "success_test": (
            "classify_contacts on each find_contacts equilibrium (merged coplanar faces); "
            "count S/U/saddle without cluster_contacts merging. "
            "blocking_degenerate excludes only face/edge contacts flagged degenerate."
        ),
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