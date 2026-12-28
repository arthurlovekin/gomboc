import numpy as np

from eval.geometry import mass_properties
from eval.mesh_io import load_triangles
from eval.tolerances import scaled_tolerances
from eval.topology import weld_mesh
from search.polyhedral_support_equilibria import (
    max_point_mesh_error,
    poincare_hopf,
    support_counts,
    support_equilibria,
)
from tests.helpers import write_cube


def test_cube_support_counts_poincare_hopf(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    scaled = scaled_tolerances(triangles.reshape(-1, 3))
    welded = weld_mesh(triangles, scaled["weld"])
    _volume, com = mass_properties(triangles)
    com = np.asarray(com, dtype=np.float64)
    eq = support_equilibria(welded, com, scaled["contact"])
    counts = support_counts(eq)
    assert counts == {"S": 6, "U": 8, "saddle": 12}
    assert poincare_hopf(counts) == 2
    assert max_point_mesh_error(welded, eq, scaled["contact"]) <= scaled["contact"] * 8