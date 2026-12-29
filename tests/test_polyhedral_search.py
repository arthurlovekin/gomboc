from pathlib import Path

import numpy as np

from search.halfplane import (
    activate_planes,
    cube_planes,
    drop_redundant_planes,
    halfplane_mesh,
    spherical_planes,
    tetrahedron_planes,
)
from search.polyhedral_controls import run_controls
from search.polyhedral_eval import evaluate_mesh_file, evaluate_planes, merged_face_count
from search.polyhedral_search import TO_1008, descent_targets, uncertified_order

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
    result = evaluate_planes(extra_n, extra_d, str(tmp_path / "cube_extra.stl"))
    assert result["merged_faces"] == 6
    assert result["support_counts"] == {"S": 6, "U": 8, "saddle": 12}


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
