import numpy as np

from eval.geometry import mass_properties, mass_properties_welded
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh
from tests.helpers import write_cube


def test_welded_mass_properties_cube(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    welded = weld_mesh(triangles, 1e-9)
    volume, com = mass_properties_welded(welded)
    assert abs(volume - 8.0) < 1e-5
    assert np.allclose(com, 0.0, atol=1e-5)


def test_mixed_winding_stl_uses_outward_volume(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    flipped = triangles.copy()
    flipped[:, 1], flipped[:, 2] = triangles[:, 2].copy(), triangles[:, 1].copy()
    mixed = np.vstack([triangles, flipped])
    raw_vol, _raw_com = mass_properties(mixed)
    assert abs(raw_vol) < 1e-3
    welded = weld_mesh(mixed, 1e-9)
    volume, com = mass_properties_welded(welded)
    assert abs(volume - 8.0) < 1e-5
    assert np.allclose(com, 0.0, atol=1e-5)


def test_poly_strict_gomboc_9mf_recount():
    from pathlib import Path

    stl = Path(__file__).resolve().parents[1] / "results/few_face_polyhedra/poly_strict_gomboc_9mf.stl"
    if not stl.is_file():
        return
    from search.exact_polyhedral_equilibria import exact_polyhedral_report

    report = exact_polyhedral_report(str(stl))
    assert report["support_counts"] == {"S": 8, "U": 10, "saddle": 16}
    assert abs(report["volume"] - 13.7768) < 0.05
    assert not report["strict_poly_gomboc"]