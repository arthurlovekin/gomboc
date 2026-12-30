from pathlib import Path

import numpy as np

from search.halfplane import (
    activate_planes,
    active_plane_mask,
    cube_planes,
    drop_redundant_planes,
    halfplane_intersection,
    halfplane_mesh,
    keep_planes_active,
    spherical_planes,
    tetrahedron_planes,
)
from search.polyhedral_controls import run_controls
from search.polyhedral_eval import (
    evaluate_mesh_file,
    evaluate_planes,
    merged_face_count,
    uncertified_residual,
)
from search.polyhedral_search import TO_1008, _budget_for, descent_targets, improved_order, uncertified_order
from search.polyhedral_starts import known_mesh_starts, mesh_support_planes

ROOT = Path(__file__).resolve().parents[1]


def test_cube_halfplanes_have_six_merged_faces(tmp_path):
    normals, offsets = cube_planes()
    vertices, faces = halfplane_mesh(normals, offsets)
    path = tmp_path / "cube.stl"
    from bodies.mesh_radial import write_stl

    write_stl(str(path), vertices, faces)
    geometry = merged_face_count(str(path))
    assert geometry["merged_faces"] == 6
    assert geometry["triangles"] == 12
    result = evaluate_mesh_file(str(path))
    assert result["passed"] is False
    assert result["support_counts"] == {"S": 6, "U": 8, "saddle": 12}


def test_redundant_plane_does_not_change_the_cube(tmp_path):
    normals, offsets = cube_planes()
    extra_n = np.vstack([normals, [[1.0, 0.0, 0.0]]])
    extra_d = np.concatenate([offsets, [2.0]])
    vertices, _faces = halfplane_mesh(extra_n, extra_d)
    kept_n, kept_d = drop_redundant_planes(extra_n, extra_d, vertices)
    assert kept_n.shape[0] == 6
    # The search now pulls an inactive plane onto the hull or replaces it.
    active_n, active_d = keep_planes_active(extra_n, extra_d)
    active_vertices = halfplane_intersection(active_n, active_d)
    assert bool(np.all(active_plane_mask(active_vertices, active_n, active_d)))
    result = evaluate_planes(extra_n, extra_d, str(tmp_path / "cube_extra.stl"))
    assert result["passed"] is False
    assert result["active_planes"] == result["n_planes"]


def test_tetrahedron_is_below_the_search_floor(tmp_path):
    normals, offsets = tetrahedron_planes()
    result = evaluate_planes(normals, offsets, str(tmp_path / "tet.stl"))
    assert result["vertices"] == 4
    assert result["merged_faces"] == 4
    assert result["passed"] is False


def test_activate_planes_turns_a_separated_cube_plane_into_a_cut():
    normals, offsets = cube_planes()
    extra_n = np.vstack([normals, [[1.0, 1.0, 0.0]]])
    extra_d = np.concatenate([offsets, [4.0]])
    active_n, active_d = activate_planes(extra_n, extra_d, cut=0.05)
    vertices, faces = halfplane_mesh(active_n, active_d)
    assert vertices.shape[0] >= 8
    assert faces.shape[0] >= 12


def test_spherical_planes_make_a_bounded_mesh():
    normals, offsets = spherical_planes(12, jitter=0.04, rng=np.random.default_rng(3))
    vertices, faces = halfplane_mesh(normals, offsets)
    assert vertices.shape[0] >= 7
    assert faces.shape[0] >= 10


def test_controls_fail_as_the_plan_requires():
    result = run_controls()
    assert result["ok"] is True
    names = {row["name"]: row for row in result["controls"]}
    assert names["cube"]["support_counts"] == {"S": 6, "U": 8, "saddle": 12}
    assert names["right_triangular_pyramid"]["support_counts"] == {"S": 4, "U": 4, "saddle": 6}
    assert names["withdrawn_9mf"]["support_counts"] == {"S": 8, "U": 10, "saddle": 16}
    assert names["withdrawn_9mf"]["passed"] is False
    assert names["withdrawn_lowest_8mf"]["passed"] is False


def test_face_schedule_order():
    order = [count for count, _screen in uncertified_order()]
    assert order[:3] == [8, 10, 12]
    assert order[3] == 48
    assert order[4:7] == [64, 80, 96]
    assert descent_targets(48)[:4] == [44, 40, 36, 32]
    assert descent_targets(48)[-1] == 6
    assert 16 in descent_targets(48)
    assert descent_targets(12)[0] == 11
    assert TO_1008[0] == 208
    assert TO_1008[-1] == 1008
    assert all(b - a == 16 for a, b in zip(TO_1008, TO_1008[1:]))
    assert descent_targets(400)[0] == 396
    order = [count for count, _screen in improved_order()]
    assert order[-1] == 1008
    assert max(order) > 1000


def test_support_counts_outrank_the_face_gap():
    closer_support = {
        "merged_faces": 20,
        "report": {"watertight": True, "convex": True},
        "support_counts": {"S": 1, "U": 2, "saddle": 1},
        "range": 0.4,
        "vertices": 20,
        "triangles": 36,
        "margin_cost": 0.2,
    }
    closer_faces = {
        "merged_faces": 48,
        "report": {"watertight": True, "convex": True},
        "support_counts": {"S": 4, "U": 6, "saddle": 8},
        "range": 0.4,
        "vertices": 40,
        "triangles": 80,
        "margin_cost": 0.2,
    }
    assert uncertified_residual(closer_support, 48) < uncertified_residual(closer_faces, 48)
    failed = {"merged_faces": None, "residual": 1.0e12}
    assert uncertified_residual(closer_faces, 48) < failed["residual"]
    nonconvex = dict(closer_support)
    nonconvex["report"] = {"watertight": True, "convex": False}
    assert uncertified_residual(closer_faces, 48) < uncertified_residual(nonconvex, 48)


def test_budget_grows_above_48_faces():
    low = _budget_for(64, screen=False)
    high = _budget_for(192, screen=False)
    higher = _budget_for(1008, screen=False)
    assert low["random_trials"] > 200
    assert high["random_trials"] >= low["random_trials"]
    assert higher["random_trials"] >= high["random_trials"]
    assert higher["generations"] >= high["generations"]
    assert higher["plane_parameters"] == 4 * 1008


def test_known_mesh_start_is_a_halfplane_approximation():
    planes = mesh_support_planes(
        "/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media/certified-318.stl"
    )
    assert planes[0].shape[0] >= 6
    starts = known_mesh_starts(12, np.random.default_rng(4))
    assert starts
    name, normals, offsets = starts[0]
    assert name
    assert normals.shape == (12, 3)
    assert offsets.shape == (12,)
