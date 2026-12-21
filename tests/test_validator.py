import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from bodies.mesh_radial import mesh_radial, write_stl
from eval.report import write_json
from eval.validator import validate_stl
from tests.helpers import write_cube

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def test_cube_fails_with_diagnostics(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["convex"] is True
    assert report["watertight"] is True
    assert report["volume"] > 0
    assert len(report["clustered_equilibria"]) > 2
    assert "reasons" in report
    assert any("clustered equilibria" in reason for reason in report["reasons"])


def test_eval_cube_stl_fails_with_more_than_two_clustered_equilibria():
    report = validate_stl(str(ROOT / "eval" / "stl" / "Cube.stl"))
    assert report["passed"] is False
    assert len(report["clustered_equilibria"]) > 2
    clustered = report["clustered_equilibria"]
    assert sum(c["type"] == "stable" for c in clustered) == 6
    assert sum(c["type"] == "unstable" for c in clustered) == 8
    assert sum(c["type"] == "saddle" for c in clustered) == 12


def test_pyramid_fails_with_more_than_two_clustered_equilibria():
    report = validate_stl(str(ROOT / "eval" / "stl" / "right_triangular_pyramid.stl"))
    assert report["passed"] is False
    assert len(report["clustered_equilibria"]) > 2


def test_original_gomboc_binary_fails_convexity():
    report = validate_stl(str(ROOT / "eval" / "stl" / "gomboc_binary.stl"))
    assert report["passed"] is False
    assert report["watertight"] is True
    assert report["convex"] is False
    assert any("not convex" in reason for reason in report["reasons"])


def test_gomboc_binary_convex_hull_is_convex_but_fails_gomboc_check():
    report = validate_stl(str(ROOT / "eval" / "stl" / "gomboc_binary_hull.stl"))
    assert report["convex"] is True
    assert report["watertight"] is True
    assert report["volume"] > 0
    assert report["passed"] is False
    clustered = report["clustered_equilibria"]
    n_stable = sum(c["type"] == "stable" for c in clustered)
    n_unstable = sum(c["type"] == "unstable" for c in clustered)
    assert not (n_stable == 1 and n_unstable == 1)
    assert any("clustered equilibria" in reason for reason in report["reasons"])


def _unit_sphere(theta, phi):
    return np.ones_like(theta, dtype=np.float64)


def test_unit_sphere_mesh_fails_validation(tmp_path):
    vertices, faces = mesh_radial(_unit_sphere, n_polar=16, n_azimuth=32)
    path = tmp_path / "sphere.stl"
    write_stl(str(path), vertices, faces)
    report = validate_stl(str(path))
    assert report["convex"] is True
    assert report["watertight"] is True
    assert report["volume"] > 0
    assert report["passed"] is False
    assert report["reasons"]
    clustered = report["clustered_equilibria"]
    n_stable = sum(c["type"] == "stable" for c in clustered)
    n_unstable = sum(c["type"] == "unstable" for c in clustered)
    assert not (n_stable == 1 and n_unstable == 1)
    assert any(cluster["mixed"] for cluster in clustered)


def test_missing_file_fails_without_crash():
    report = validate_stl("does-not-exist.stl")
    assert report["passed"] is False
    assert report["reasons"]


def test_unreadable_mesh_fails_without_crash(tmp_path):
    path = tmp_path / "bad.stl"
    path.write_bytes(b"not an stl")
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["reasons"]
    assert "unreadable mesh" in report["reasons"][0]


def test_weld_failure_returns_failed_report(tmp_path):
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
            [1, 2, 4],
        ],
        dtype=np.int32,
    )
    path = tmp_path / "nonmanifold.stl"
    write_stl(str(path), vertices, faces)
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["reasons"]
    assert "welding failed" in report["reasons"][0]
    assert "non-manifold edge" in report["reasons"][0]
    assert report["volume"] > 0
    assert report["com"] is not None


def test_report_numeric_values_are_float64_and_json_serializable(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    report = validate_stl(str(path))
    assert isinstance(report["volume"], float)
    assert all(isinstance(value, float) for value in report["com"])
    assert all(isinstance(value, float) for value in report["tolerances"].values() if value is not None)
    for contact in report["raw_contacts"]:
        assert all(isinstance(value, float) for value in contact["point"])
        assert isinstance(contact["degenerate"], bool)
    for cluster in report["clustered_equilibria"]:
        assert isinstance(cluster["height"], float)
        assert all(isinstance(value, float) for value in cluster["representative"])

    out = tmp_path / "cube.json"
    write_json(str(out), report)
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["passed"] is False
    assert loaded["volume"] == report["volume"]
    assert loaded["com"] == report["com"]


def test_post_weld_exception_returns_failed_report(tmp_path, monkeypatch):
    path = write_cube(tmp_path / "cube.stl")

    def boom(*_args, **_kwargs):
        raise RuntimeError("contacts exploded")

    monkeypatch.setattr("eval.validator.find_contacts", boom)
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["reasons"]
    assert report["volume"] > 0
    assert report["com"] is not None
    assert any("contacts exploded" in reason for reason in report["reasons"])


def test_plot_unreadable_path_does_not_crash():
    result = subprocess.run(
        [PYTHON, "-m", "eval.validator", "does-not-exist.stl", "--plot"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "FAIL" in result.stdout
    assert "unreadable mesh" in result.stdout
    assert "Traceback" not in result.stderr
    assert "Traceback" not in result.stdout
