from pathlib import Path

import numpy as np

from eval.geometry import is_convex, is_watertight_manifold, mass_properties_mesh
from eval.mesh_io import load_triangles
from eval.render import render_stable_down, rotation_stable_down
from eval.score import score_mesh
from eval.support import claim_point_on_mesh, support_counts, support_equilibria
from eval.topology import orient_mesh, weld_mesh
from eval.validator import prepare_mesh, validate_stl
from tests.helpers import cube_triangles, write_cube

ROOT = Path(__file__).resolve().parents[1]


def _oriented_cube(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    triangles = load_triangles(str(path))
    welded, scaled = prepare_mesh(triangles)
    return path, welded, scaled


def test_cube_mass_after_weld_and_orientation(tmp_path):
    _path, welded, scaled = _oriented_cube(tmp_path)
    volume, com = mass_properties_mesh(welded)
    assert abs(volume - 8.0) < 1e-9
    assert np.allclose(com, 0.0, atol=1e-9)
    assert is_watertight_manifold(welded)
    assert is_convex(welded, scaled["contact"])


def test_mixed_winding_does_not_move_the_center_of_mass(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    triangles = load_triangles(str(path))
    mixed = triangles.copy()
    mixed[::2, 1], mixed[::2, 2] = triangles[::2, 2].copy(), triangles[::2, 1].copy()
    welded = orient_mesh(weld_mesh(mixed, 1e-9))
    volume, com = mass_properties_mesh(welded)
    assert abs(volume - 8.0) < 1e-9
    assert np.allclose(com, 0.0, atol=1e-9)
    report_path = tmp_path / "mixed.stl"
    from bodies.mesh_radial import write_stl

    write_stl(str(report_path), mixed.reshape(-1, 3), np.arange(mixed.size // 3).reshape(-1, 3))
    report = validate_stl(str(report_path))
    assert report["oriented"] is True
    assert abs(report["volume"] - 8.0) < 1e-6
    assert np.allclose(report["com"], 0.0, atol=1e-6)
    assert report["support_counts"] == {"S": 6, "U": 8, "saddle": 12}
    assert report["passed"] is False


def test_cube_support_counts(tmp_path):
    path, welded, scaled = _oriented_cube(tmp_path)
    _volume, com = mass_properties_mesh(welded)
    counts = support_counts(support_equilibria(welded, com, scaled["contact"]))
    assert counts == {"S": 6, "U": 8, "saddle": 12}
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["support_counts"] == counts
    assert report["max_equilibrium_mesh_error"] <= scaled["contact"]


def test_off_mesh_claim_fails(tmp_path):
    _path, welded, scaled = _oriented_cube(tmp_path)
    assert claim_point_on_mesh(welded, np.array([0.0, 0.0, -1.0]), scaled["contact"])
    assert not claim_point_on_mesh(welded, np.array([0.0, 0.0, 0.0]), scaled["contact"])


def test_nine_face_strict_claim_is_not_certified():
    path = ROOT / "eval" / "stl" / "poly_strict_gomboc_9mf.stl"
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["oriented"] is True
    assert report["support_counts"] == {"S": 8, "U": 10, "saddle": 16}
    score = score_mesh(report, prepare_mesh(load_triangles(str(path)))[0].vertices)
    assert score["range"] > 0.10
    assert score["certified"] is False


def test_score_uses_validation_com(tmp_path):
    path, welded, _scaled = _oriented_cube(tmp_path)
    report = validate_stl(str(path))
    score = score_mesh(report, welded.vertices)
    assert abs(score["range"]) < 1e-12
    assert score["meets_bar"] is False


def test_stable_down_rotation_and_render(tmp_path):
    from eval.render import render_views

    rotation = rotation_stable_down(np.array([0.0, 0.0, 1.0]))
    assert np.allclose(rotation @ np.array([0.0, 0.0, 1.0]), [0.0, 0.0, -1.0])
    path, welded, _scaled = _oriented_cube(tmp_path)
    turned = welded.vertices @ rotation.T
    images = render_views(turned, welded.faces, str(tmp_path / "cube"))
    assert Path(images[0]).is_file()
    assert Path(images[1]).is_file()
    try:
        render_stable_down(str(path), str(tmp_path / "cube-stable"))
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_missing_file_fails_without_crash():
    report = validate_stl("does-not-exist.stl")
    assert report["passed"] is False
    assert report["com"] is None
    assert report["reasons"]


def test_open_mesh_has_no_center_of_mass():
    triangles = cube_triangles()[:-1]
    welded = weld_mesh(triangles, 1e-9)
    assert not is_watertight_manifold(welded)
