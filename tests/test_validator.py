import json

import numpy as np

from bodies.mesh_radial import write_stl
from eval.report import write_json
from eval.validator import validate_stl
from tests.helpers import write_cube


def test_cube_fails_with_diagnostics(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["convex"] is True
    assert report["watertight"] is True
    assert report["volume"] > 0
    assert len(report["raw_contacts"]) > 2
    assert report["clustered_equilibria"]
    assert "reasons" in report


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
