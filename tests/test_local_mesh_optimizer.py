import json
from pathlib import Path

import numpy as np

from eval.validator import validate_stl
from search.even_sample import edge_length_cv, even_sample_verified_body, subdivide_icosahedron
from search.local_mesh import MOVE_NAMES, apply_move, detect_rotational_partners, repair_center_of_mass
from search.local_mesh_optimizer import evaluate_mesh, format_status, optimize, short_test


def test_even_sample_is_coarse_icosahedral_hull():
    directions, faces = subdivide_icosahedron(0)
    assert directions.shape == (12, 3)
    assert faces.shape == (20, 3)
    vertices, hull_faces = even_sample_verified_body(0)
    assert vertices.shape[0] >= 8
    assert hull_faces.shape[0] >= 12
    assert edge_length_cv(vertices, hull_faces) < 0.35


def test_verified_start_has_no_rotational_pairing():
    vertices, _faces = even_sample_verified_body(0)
    assert detect_rotational_partners(vertices, tol=1e-4) is None


def test_local_moves_change_one_region():
    vertices, faces = even_sample_verified_body(0)
    rng = np.random.default_rng(3)
    moved = apply_move(vertices, faces, "translate_vertex_xyz", rng, 0.02)
    assert moved is not None
    delta = np.linalg.norm(moved[0][: vertices.shape[0]] - vertices, axis=1)
    assert int(np.sum(delta > 1e-12)) == 1
    split = apply_move(vertices, faces, "split_face", rng, 0.02)
    assert split is not None
    assert split[0].shape[0] == vertices.shape[0] + 1
    assert split[1].shape[0] == faces.shape[0] + 2


def test_repair_moves_an_unused_vertex():
    vertices, faces = even_sample_verified_body(0)
    remembered = np.zeros(3)
    current = np.array([0.02, -0.01, 0.0])
    used = {0, 1, 2}
    repaired = repair_center_of_mass(vertices, faces, current, remembered, used)
    assert repaired is not None
    delta = np.linalg.norm(repaired[0] - vertices, axis=1)
    moved = np.where(delta > 1e-12)[0]
    assert moved.shape[0] == 1
    assert int(moved[0]) not in used


def test_evaluate_mesh_calls_current_checker(tmp_path, monkeypatch):
    vertices, faces = even_sample_verified_body(0)
    calls = []
    real = validate_stl

    def wrapped(path, *args, **kwargs):
        calls.append(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr("search.local_mesh_optimizer.validate_stl", wrapped)
    result = evaluate_mesh(vertices, faces, str(tmp_path / "sample.stl"))
    assert calls
    assert result["merged_faces"] is not None
    assert "S" in result


def test_short_run_prints_status_and_calls_checker(tmp_path, monkeypatch, capsys):
    calls = []
    real = validate_stl

    def wrapped(path, *args, **kwargs):
        calls.append(path)
        return real(path, *args, **kwargs)

    monkeypatch.setattr("search.local_mesh_optimizer.validate_stl", wrapped)
    status_path = tmp_path / "status.json"
    result = optimize(
        4,
        subdivisions=0,
        seed=7,
        step=0.015,
        status_json=status_path,
        print_status=True,
    )
    captured = capsys.readouterr().out.strip().splitlines()
    status_lines = [line for line in captured if line.startswith("iter=")]
    assert len(status_lines) == 5
    for line in status_lines:
        assert "elapsed=" in line
        assert "faces=" in line
        assert "S=" in line
        assert "U=" in line
        assert "saddle=" in line
        assert "range=" in line
        assert "accepted=" in line
    payload = json.loads(status_path.read_text(encoding="utf-8"))
    for key in (
        "iteration",
        "elapsed",
        "merged_faces",
        "S",
        "U",
        "saddle",
        "radius_range",
        "target_stable",
        "target_unstable",
        "accepted",
    ):
        assert key in payload
    assert "target_stable=" in status_lines[-1]
    assert "target_unstable=" in status_lines[-1]
    assert payload["iteration"] == 4
    assert result["checker_calls"] >= 5
    assert len(calls) >= 5
    assert result["iterations"] == 4
    assert any(row["accepted"] for row in result["history"][1:])


def test_short_test_entry_does_not_need_a_long_budget(tmp_path):
    status_path = tmp_path / "short.json"
    result = short_test(status_json=status_path, iterations=3)
    assert result["iterations"] == 3
    assert Path(status_path).is_file()
    assert format_status(result["final"]).startswith("iter=3")
    assert set(MOVE_NAMES)


FINISHED_STL = Path("/cursor/stores/bc-22b9d5dc-1910-4418-80f7-0e9ab8def8fc/media/local-mesh-full.stl")


def test_refine_finished_mesh_lands_near_700_faces(tmp_path):
    if not FINISHED_STL.is_file():
        return
    from search.refine_mesh import refine_finished_mesh

    refined = refine_finished_mesh(str(FINISHED_STL))
    assert 680 <= refined["merged_faces"] <= 750
    assert refined["targets"]["stable_index"] is not None
    assert refined["targets"]["unstable_index"] is not None
    result = evaluate_mesh(refined["vertices"], refined["faces"], str(tmp_path / "refined.stl"))
    assert result["convex"]
    assert result["watertight"]
    assert result["merged_faces"] == refined["merged_faces"]


def test_refined_search_designates_targets(tmp_path):
    if not FINISHED_STL.is_file():
        return
    status_path = tmp_path / "refined.json"
    result = optimize(
        2,
        seed=7,
        step=0.01,
        status_json=status_path,
        start_stl=FINISHED_STL,
        refine=True,
        print_status=False,
    )
    assert result["final"]["merged_faces"] is not None
    assert 680 <= result["history"][0]["merged_faces"] <= 750
    assert all(
        row["merged_faces"] is None or 680 <= row["merged_faces"] <= 750
        for row in result["history"]
    )
    assert result["final"]["target_stable"] is not None
    assert result["final"]["target_unstable"] is not None
    payload = json.loads(status_path.read_text(encoding="utf-8"))
    assert payload["target_stable"] is not None
    assert payload["target_unstable"] is not None
