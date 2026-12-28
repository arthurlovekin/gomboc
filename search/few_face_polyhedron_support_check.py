"""Checker outputs for trial-37 polyhedron: mesh, repo hull checkers, vertex support function."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from analytic.split_helix_search import check_vertex_hull, intersection_body, exposed_smooth_equilibria
from analytic.unstable_edge_search import check_edge_hull, neighbor_height_changes
from eval.validator import validate_stl
from search.few_face_polyhedron_search import counts
from search.few_face_eighty_work import regenerate_eighty_face

OUT = Path(__file__).resolve().parents[1] / "results/few_face_polyhedra"


def _unit(v):
    v = np.asarray(v, dtype=np.float64).reshape(3)
    return v / max(np.linalg.norm(v), 1e-15)


class VertexHullSupport:
    """Convex hull support h(u)=max_v v·u implemented on the hull vertex set."""

    def __init__(self, vertices: np.ndarray):
        self.vertices = np.asarray(vertices, dtype=np.float64)

    def height(self, direction, com):
        d = _unit(direction)
        value = float(np.max(self.vertices @ d))
        return value - float(np.dot(d, com)), "vertex"


def cluster_directions(directions, heights, kinds, min_dot=0.92):
    """Greedy clustering of equilibrium directions."""
    used = [False] * len(directions)
    clusters = []
    for i in range(len(directions)):
        if used[i]:
            continue
        group = [i]
        used[i] = True
        for j in range(i + 1, len(directions)):
            if used[j]:
                continue
            if float(np.dot(directions[i], directions[j])) >= min_dot:
                group.append(j)
                used[j] = True
        kinds_g = [kinds[k] for k in group]
        clusters.append(
            {
                "type": max(set(kinds_g), key=kinds_g.count),
                "member_count": len(group),
                "height": float(np.mean([heights[k] for k in group])),
            }
        )
    return clusters


def vertex_support_equilibria(vertices: np.ndarray, com: np.ndarray, n_polar=72, n_azimuth=144):
    """Critical directions of h(u)=max_v v·u - u·com (vertex support); local extrema only."""
    support = VertexHullSupport(vertices)
    polars = np.linspace(0.06, np.pi - 0.06, n_polar)
    thetas = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    grid = []
    for polar in polars:
        for theta in thetas:
            d = np.array(
                [np.sin(polar) * np.cos(theta), np.sin(polar) * np.sin(theta), np.cos(polar)]
            )
            h, _ = support.height(d, com)
            grid.append((_unit(d), float(h)))
    directions = []
    heights = []
    kinds = []
    n_theta = len(thetas)
    for idx, (d, h0) in enumerate(grid):
        i = idx // n_theta
        j = idx % n_theta
        neighbors = []
        for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ii, jj = i + di, (j + dj) % n_theta
            if 0 <= ii < len(polars):
                neighbors.append(grid[ii * n_theta + jj][1])
        if not neighbors:
            continue
        if h0 > max(neighbors) + 1e-7:
            check = neighbor_height_changes(support, com + d, com, angle=0.06, count=20)
            d = _unit(check["direction"])
            if check["all_neighbors_lower"]:
                kind = "stable"
            elif check["all_neighbors_higher"]:
                kind = "unstable"
            else:
                kind = "saddle"
            directions.append(d)
            heights.append(check["height"])
            kinds.append(kind)
        elif h0 < min(neighbors) - 1e-7:
            check = neighbor_height_changes(support, com + d, com, angle=0.06, count=20)
            d = _unit(check["direction"])
            if check["all_neighbors_lower"]:
                kind = "stable"
            elif check["all_neighbors_higher"]:
                kind = "unstable"
            else:
                kind = "saddle"
            directions.append(d)
            heights.append(check["height"])
            kinds.append(kind)

    clusters = cluster_directions(directions, heights, kinds, min_dot=0.96)
    return {
        "checker": "vertex_set_support_function",
        "sample_directions": len(directions),
        "S": sum(c["type"] == "stable" for c in clusters),
        "U": sum(c["type"] == "unstable" for c in clusters),
        "saddle": sum(c["type"] == "saddle" for c in clusters),
        "clustered": clusters,
    }


def try_edge_hull_checker(vertices: np.ndarray):
    body = intersection_body()
    anchors = [vertices[0], vertices[1]]
    from analytic.aligned_crease_search import aligned_crease_curve
    from analytic.whole_body_search import CLEAN_COUNT, CLEAN_HALF_LENGTH, CLEAN_POKE

    crease = aligned_crease_curve(
        body, CLEAN_HALF_LENGTH, CLEAN_POKE, fade=True, power=2.0, count=CLEAN_COUNT
    )
    report = check_edge_hull(
        body,
        anchors,
        crease,
        "trial37_polyhedron",
        "aligned_clean",
        True,
        cloud=vertices,
        n_polar=28,
        n_azimuth=56,
    )
    return {
        "checker": report.get("checker"),
        "accepted": report.get("accepted"),
        "reasons": report.get("reasons"),
        "exposed_smooth_count": len(report.get("exposed_smooth_equilibria") or []),
        "finder_counts": report.get("finder_counts"),
        "note": "Hull cloud replaced with trial-37 vertices; crease/anchors still from analytic template — not a valid polyhedron certificate path",
    }


def try_vertex_hull_checker():
    body = intersection_body()
    report = check_vertex_hull(body, poke=0.129, n_polar=48, n_azimuth=96)
    return {
        "checker": report.get("checker"),
        "accepted": report.get("accepted"),
        "reasons": report.get("reasons"),
        "note": "check_vertex_hull always builds helix apex hull; inputs are only body poke/grid, not trial-37 polyhedron",
        "exposed_smooth_count": len(report.get("exposed_smooth_equilibria") or []),
    }


def main():
    stl_path, bundle = regenerate_eighty_face()
    stl = str(stl_path)
    mesh_report = validate_stl(stl)
    mesh_counts = counts(mesh_report)
    com = np.asarray(mesh_report["com"], dtype=np.float64)

    rng = np.random.default_rng(8040)
    import search.few_face_polyhedron_search as mod

    for trial in range(38):
        nv = int(rng.integers(24, 121))
        mod.RNG = rng
        if trial < 37:
            from search.few_face_polyhedron_search import random_asymmetric_hull

            random_asymmetric_hull(nv)
            continue
        verts, _, _ = mod.random_asymmetric_hull(nv)
        break

    summary = {
        "mesh_eval_validator": {**mesh_counts, "passed": mesh_report.get("passed"), "reasons": mesh_report.get("reasons")},
        "support_function_edge_hull": try_edge_hull_checker(verts),
        "support_function_vertex_hull": try_vertex_hull_checker(),
        "vertex_set_support_function": vertex_support_equilibria(verts, com),
        "why_not_repo_checkers": (
            "support_function_edge_hull pairs a smooth intersecting-helix body with a crease curve and "
            "HullSupport(body, anchors, cloud); it is not defined for an arbitrary convex polyhedron. "
            "support_function_vertex_hull builds the published helix vertex-poke hull from the same analytic body."
        ),
    }
    out = OUT / "polyhedron_support_check.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()