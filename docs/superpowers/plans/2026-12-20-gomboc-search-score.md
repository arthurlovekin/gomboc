# Gömböc Search Score Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a deterministic score that ranks candidate bodies from a designed validator report plus the certified mesh, with tests that use fixture reports and never call a live validator.

**Architecture:** `eval/score.py` reads a validator-shaped report and a float64 triangle mesh. It measures COM radii on mesh vertices, weights variance by incident face area, applies a hard correctness gate, orders failures with a lexicographic residual, and ranks passing bodies by normalized radius range and then normalized area-weighted variance. Mirror symmetry is a reported diagnostic. There is no optimizer and no live validator call.

**Tech Stack:** Python 3.10, NumPy, pytest. Do not add SciPy. Do not add numpy-stl for this score. Tests construct meshes and reports in memory.

## Global Constraints

- A gömböc here means a convex, homogeneous, mono-monostatic body: exactly one stable and one unstable equilibrium when resting on a horizontal plane.
- Score function and tests only. Do not implement an optimizer, search loop, or mesher.
- Input is one designed validator report plus the certified mesh that report describes. Tests use fixture reports. Do not import or call `eval.validator`, `eval.run_eval`, or any live validator.
- Radii are Euclidean distances from the report center of mass to certified-mesh vertices. Do not measure radii from the coordinate origin.
- Radius range and radius variance use certified-mesh vertices. Variance weights each vertex by one third of each incident face area. Range is `(max_radius - min_radius) / max_radius` on vertices with positive area weight.
- Area-weighted variance used for ranking is the weighted variance of those vertex radii divided by `max_radius ** 2`, so a uniform scale does not change the tie-break.
- Use float64 for vertices, COM, radii, areas, weights, heights, and every later geometry value. Faces are int32.
- Body size for the solved height-gap bar is `volume ** (1.0 / 3.0)` from the report volume. Do not use the bounding-box diagonal for that bar. The bounding-box diagonal is used only to scale the default contact tolerance and the mirror mismatch tolerance.
- Hard fail, ranked below every certified body, when any of these hold: the report is uncertified (`passed` is not true, or watertight is not true, or volume/COM/mesh is unusable); the mesh is non-convex; the Poincaré–Hopf checksum `S - N_saddle + U` is not 2; any clustered saddle is present; a degenerate raw contact belongs to either of the two required equilibria; clustered counts are not exactly `S=1`, `U=1`, saddles `=0`; resolution is missing or not stable.
- Non-convex candidates are rejected. Convexity violation is the maximum outward supporting-plane distance of any mesh vertex, divided by body size, and is the first residual key. Do not compute or score a convex hull.
- Near-miss residual orders failures lexicographically by convexity violation, then equilibrium error `|S-1| + |U-1| + N_saddle`, then resolution disagreement. Smaller residual keys rank above larger ones. Radius range and variance do not order failures.
- Passing bodies are those that clear every hard-fail gate. Rank them by radius range, larger first, then by normalized area-weighted variance, larger first.
- Solved bar, reported separately from ranking: radius range at least `0.10`, and absolute height gap between the stable and unstable clustered equilibria at least `0.01 * volume ** (1.0 / 3.0)`. A larger range is better. A body can rank as passing without meeting the solved bar.
- Mirror symmetry is measured and reported. It does not reject, fail, or reorder a body.
- The designed `validate_stl` key list is `passed`, `reasons`, `convex`, `watertight`, `volume`, `com`, `raw_contacts`, `clustered_equilibria`, `tolerances`, `warnings`. The score also requires a `resolution` object `{"stable": bool, "history": [{"n_polar", "n_azimuth", "S", "U"}, ...]}` on the report it is given. Fixture reports include that object. Missing `resolution`, or `stable` not true, is a hard fail and sets resolution disagreement.
- Cluster dicts use `type`, `mixed`, `representative`, `member_count`, `height`, `member_indices`. Raw contacts use `kind`, `index`, `point`, `degenerate`, `type`. `member_indices` index into `raw_contacts`.
- Default contact tolerance when the report omits `tolerances.contact`: `1e-8` times the bounding-box diagonal of the mesh vertices.
- Mirror mismatch tolerance: `1e-6` times the bounding-box diagonal. Candidate planes pass through the report COM. Candidate normals are the three coordinate axes and the three eigenvectors of the COM-centered vertex covariance.
- Do not modify `eval/gomboc_checker.py` or `eval/gomboc_checker_test.py`.
- Do not treat `eval/stl/gomboc_binary.stl`, Sloan formulas, or the historical checker as score oracles.
- Run commands from the repository root. Use `python -m pytest`. On Ubuntu, `python` is the interpreter that can import NumPy and pytest. If `..\gomboc_venv\Scripts\python.exe` exists, that interpreter is acceptable. Commands below are single invocations and do not use `&&`.

## File Structure

- Create: `eval/__init__.py` — package marker, only when the file is absent.
- Create: `tests/conftest.py` — repo-root import path, only when the file is absent.
- Create: `tests/__init__.py` — empty package marker so `tests.score_fixtures` imports.
- Create: `tests/score_fixtures.py` — in-memory float64 meshes and validator-shaped fixture reports.
- Create: `eval/score.py` — radius statistics, convexity violation, hard gate, residual, mirror diagnostic, ranking.
- Create: `tests/test_score_radii.py`
- Create: `tests/test_score_gate.py`
- Create: `tests/test_score_residual.py`
- Create: `tests/test_score_rank.py`
- Create: `tests/test_score_mirror.py`
- Create: `tests/test_score.py` — end-to-end `score_body` contract and source guards.
- Modify: none of `eval/gomboc_checker.py`, `eval/gomboc_checker_test.py`.

`score_body(report, vertices, faces) -> dict` return keys, all required:

- `certified` bool
- `hard_fail` bool
- `reasons` list of strings
- `range` float or `None`
- `variance` float or `None`
- `min_radius` float or `None`
- `max_radius` float or `None`
- `body_size` float or `None`
- `height_gap` float or `None`
- `solved` bool
- `convexity_violation` float
- `equilibrium_error` float
- `resolution_error` float
- `mirror_symmetry` dict with `detected` bool, `plane_normal` length-3 list or `None`, `max_mismatch` float
- `rank_key` tuple
- `S`, `U`, `n_saddle` ints
- `checksum` int or `None`

`rank_key` for a certified body is `(1, range, variance)`. For a hard-fail body it is `(0, -convexity_violation, -equilibrium_error, -resolution_error)`. Larger `rank_key` is better. `ranks_above(left, right)` is true only when `left["rank_key"] > right["rank_key"]`.

---

### Task 1: Score scaffolding and fixture reports

**Files:**
- Create: `eval/__init__.py` if missing
- Create: `tests/conftest.py` if missing
- Create: `tests/__init__.py`
- Create: `tests/score_fixtures.py`
- Create: `tests/test_score.py`

**Interfaces:**
- Consumes: NumPy
- Produces:
  - importable `eval` package and pytest path
  - `octahedron(stretch_x=1.0) -> tuple[np.ndarray, np.ndarray]`
  - `dented_mesh() -> tuple[np.ndarray, np.ndarray]`
  - `asymmetric_mesh() -> tuple[np.ndarray, np.ndarray]`
  - `mesh_volume_com(vertices, faces) -> tuple[float, np.ndarray]`
  - `passing_report(vertices, faces, **overrides) -> dict`
  - `failing_report(vertices, faces, **overrides) -> dict`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_score.py
import numpy as np
from tests.score_fixtures import octahedron, passing_report


def test_fixture_octahedron_is_float64_and_report_has_resolution():
    vertices, faces = octahedron()
    assert vertices.dtype == np.float64
    assert faces.dtype == np.int32
    report = passing_report(vertices, faces)
    assert report["passed"] is True
    assert report["resolution"]["stable"] is True
    assert len(report["clustered_equilibria"]) == 2
    assert report["volume"] > 0.0
    assert np.allclose(report["com"], 0.0, atol=1e-12)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score.py::test_fixture_octahedron_is_float64_and_report_has_resolution -v`

Expected: FAIL with `ModuleNotFoundError` for `tests.score_fixtures`

- [ ] **Step 3: Write minimal scaffolding**

If `eval/__init__.py` does not exist:

```python
"""STL gömböc validation and scoring."""
```

If `tests/conftest.py` does not exist:

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

`tests/__init__.py`: empty file.

```python
# tests/score_fixtures.py
from __future__ import annotations

import copy
import numpy as np


def mesh_volume_com(vertices: np.ndarray, faces: np.ndarray):
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    volume = 0.0
    com = np.zeros(3, dtype=np.float64)
    for face in faces:
        a, b, c = vertices[face[0]], vertices[face[1]], vertices[face[2]]
        tet = float(np.dot(a, np.cross(b, c))) / 6.0
        volume += tet
        com += tet * (a + b + c) / 4.0
    if volume < 0.0:
        volume = -volume
        com = -com
    if volume == 0.0:
        raise ValueError("zero volume")
    com /= volume
    return float(volume), com.astype(np.float64)


def octahedron(stretch_x: float = 1.0):
    sx = float(stretch_x)
    vertices = np.array(
        [
            [sx, 0.0, 0.0],
            [-sx, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ],
        dtype=np.int32,
    )
    return vertices, faces


def dented_mesh():
    vertices, faces = octahedron()
    dent = np.array([0.2, 0.2, 0.2], dtype=np.float64)
    vertices = np.vstack([vertices, dent])
    new_faces = []
    for face in faces:
        if [int(face[0]), int(face[1]), int(face[2])] == [0, 2, 4]:
            new_faces.extend([[0, 2, 6], [2, 4, 6], [4, 0, 6]])
        else:
            new_faces.append([int(face[0]), int(face[1]), int(face[2])])
    return vertices, np.asarray(new_faces, dtype=np.int32)


def asymmetric_mesh():
    vertices, faces = octahedron(stretch_x=1.2)
    vertices = vertices.copy()
    vertices[2] = np.array([0.15, 1.0, 0.05], dtype=np.float64)
    return vertices, faces


def _base_report(vertices, faces, passed: bool):
    volume, com = mesh_volume_com(vertices, faces)
    vertices = np.asarray(vertices, dtype=np.float64)
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    diag = float(np.linalg.norm(extent))
    stable_point = vertices[1]
    unstable_point = vertices[0]
    report = {
        "path": "fixture",
        "passed": bool(passed),
        "reasons": [] if passed else ["fixture fail"],
        "convex": True,
        "watertight": True,
        "volume": volume,
        "com": com.tolist(),
        "raw_contacts": [
            {
                "kind": "vertex",
                "index": 1,
                "point": stable_point.tolist(),
                "degenerate": False,
                "type": "stable",
            },
            {
                "kind": "vertex",
                "index": 0,
                "point": unstable_point.tolist(),
                "degenerate": False,
                "type": "unstable",
            },
        ],
        "clustered_equilibria": [
            {
                "type": "stable",
                "mixed": False,
                "representative": stable_point.tolist(),
                "member_count": 1,
                "height": 0.40,
                "member_indices": [0],
            },
            {
                "type": "unstable",
                "mixed": False,
                "representative": unstable_point.tolist(),
                "member_count": 1,
                "height": 0.70,
                "member_indices": [1],
            },
        ],
        "tolerances": {
            "weld": 1e-9 * diag,
            "contact": 1e-8 * diag,
            "height": 1e-10 * diag,
            "cluster_scale": 2.0,
            "cluster_radius": 0.1,
        },
        "warnings": [],
        "resolution": {
            "stable": True,
            "history": [
                {"n_polar": 64, "n_azimuth": 128, "S": 1, "U": 1},
                {"n_polar": 128, "n_azimuth": 256, "S": 1, "U": 1},
                {"n_polar": 256, "n_azimuth": 512, "S": 1, "U": 1},
            ],
        },
    }
    return report


def passing_report(vertices, faces, **overrides):
    report = _base_report(vertices, faces, passed=True)
    report.update(copy.deepcopy(overrides))
    return report


def failing_report(vertices, faces, **overrides):
    report = _base_report(vertices, faces, passed=False)
    report.update(copy.deepcopy(overrides))
    return report
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score.py::test_fixture_octahedron_is_float64_and_report_has_resolution -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/__init__.py tests/conftest.py tests/__init__.py tests/score_fixtures.py tests/test_score.py
git commit -m "chore: scaffold score fixtures and pytest imports"
```

If `eval/__init__.py` or `tests/conftest.py` already existed before this task, omit those paths from `git add`.

---

### Task 2: COM radii, range, and area-weighted variance

**Files:**
- Create: `eval/score.py`
- Create: `tests/test_score_radii.py`

**Interfaces:**
- Consumes: float64 vertices `(V, 3)`, int32 faces `(F, 3)`, COM length 3
- Produces:
  - `face_areas(vertices, faces) -> np.ndarray` shape `(F,)`
  - `vertex_area_weights(vertices, faces) -> np.ndarray` shape `(V,)`
  - `com_radii(vertices, com) -> np.ndarray` shape `(V,)`
  - `radius_statistics(vertices, faces, com) -> dict` with `min_radius`, `max_radius`, `range`, `variance`, `weights`

Definitions, all float64:

- `area_f = 0.5 * ||(v1 - v0) × (v2 - v0)||`
- `weight_i = sum(area_f / 3 for faces incident to i)`
- `rho_i = ||vertices_i - com||`
- Ignore vertices with `weight_i == 0` for min, max, range, and variance
- `range = (max_radius - min_radius) / max_radius`
- `mean = sum(weight_i * rho_i) / sum(weight_i)`
- `variance = (sum(weight_i * (rho_i - mean) ** 2) / sum(weight_i)) / max_radius ** 2`
- If no positive-weight vertex exists, or `max_radius == 0`, raise `ValueError`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_score_radii.py
import numpy as np
from eval.score import radius_statistics
from tests.score_fixtures import mesh_volume_com, octahedron


def test_regular_octahedron_has_zero_range_and_variance():
    vertices, faces = octahedron()
    _volume, com = mesh_volume_com(vertices, faces)
    stats = radius_statistics(vertices, faces, com)
    assert stats["min_radius"] == stats["max_radius"]
    assert abs(stats["range"]) < 1e-15
    assert abs(stats["variance"]) < 1e-15


def test_stretched_octahedron_range_matches_vertex_extrema():
    vertices, faces = octahedron(stretch_x=1.25)
    _volume, com = mesh_volume_com(vertices, faces)
    stats = radius_statistics(vertices, faces, com)
    assert abs(stats["min_radius"] - 1.0) < 1e-12
    assert abs(stats["max_radius"] - 1.25) < 1e-12
    assert abs(stats["range"] - (0.25 / 1.25)) < 1e-12
    assert stats["variance"] > 0.0


def test_radii_use_com_not_origin():
    vertices, faces = octahedron(stretch_x=1.25)
    shifted = vertices + np.array([3.0, -2.0, 1.5], dtype=np.float64)
    _volume, com = mesh_volume_com(shifted, faces)
    stats = radius_statistics(shifted, faces, com)
    origin_radii = np.linalg.norm(shifted, axis=1)
    assert abs(stats["max_radius"] - 1.25) < 1e-12
    assert float(origin_radii.max()) > 2.0


def test_uniform_scale_preserves_range_and_normalized_variance():
    vertices, faces = octahedron(stretch_x=1.25)
    _volume, com = mesh_volume_com(vertices, faces)
    base = radius_statistics(vertices, faces, com)
    scaled = vertices * 4.0
    _volume2, com2 = mesh_volume_com(scaled, faces)
    scaled_stats = radius_statistics(scaled, faces, com2)
    assert abs(base["range"] - scaled_stats["range"]) < 1e-12
    assert abs(base["variance"] - scaled_stats["variance"]) < 1e-12


def test_area_weights_match_face_areas_and_normalized_variance():
    vertices, faces = octahedron(stretch_x=1.25)
    _volume, com = mesh_volume_com(vertices, faces)
    base = radius_statistics(vertices, faces, com)
    stats = radius_statistics(vertices, faces, com)
    assert abs(float(stats["weights"].sum()) - float(base["weights"].sum())) < 1e-12
    areas = 0.5 * np.linalg.norm(
        np.cross(
            vertices[faces[:, 1]] - vertices[faces[:, 0]],
            vertices[faces[:, 2]] - vertices[faces[:, 0]],
        ),
        axis=1,
    )
    assert abs(float(stats["weights"].sum()) - float(areas.sum())) < 1e-12
    rho = np.linalg.norm(vertices - com, axis=1)
    weights = stats["weights"]
    mean = float(np.sum(weights * rho) / np.sum(weights))
    raw_var = float(np.sum(weights * (rho - mean) ** 2) / np.sum(weights))
    expected = raw_var / (float(rho.max()) ** 2)
    assert abs(stats["variance"] - expected) < 1e-12
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score_radii.py -v`

Expected: FAIL with `ModuleNotFoundError` or `ImportError` for `eval.score`

- [ ] **Step 3: Write minimal implementation**

```python
# eval/score.py
from __future__ import annotations

import numpy as np


def face_areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    cross = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    return 0.5 * np.linalg.norm(cross, axis=1)


def vertex_area_weights(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    weights = np.zeros(vertices.shape[0], dtype=np.float64)
    areas = face_areas(vertices, faces)
    for face, area in zip(faces, areas):
        share = float(area) / 3.0
        weights[int(face[0])] += share
        weights[int(face[1])] += share
        weights[int(face[2])] += share
    return weights


def com_radii(vertices: np.ndarray, com: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64).reshape(3)
    return np.linalg.norm(vertices - com, axis=1)


def radius_statistics(vertices: np.ndarray, faces: np.ndarray, com: np.ndarray) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    weights = vertex_area_weights(vertices, faces)
    radii = com_radii(vertices, com)
    mask = weights > 0.0
    if not np.any(mask):
        raise ValueError("mesh has no positive-area vertices")
    used_r = radii[mask]
    used_w = weights[mask]
    min_radius = float(used_r.min())
    max_radius = float(used_r.max())
    if max_radius <= 0.0:
        raise ValueError("max radius is zero")
    mean = float(np.sum(used_w * used_r) / np.sum(used_w))
    raw_var = float(np.sum(used_w * (used_r - mean) ** 2) / np.sum(used_w))
    return {
        "min_radius": min_radius,
        "max_radius": max_radius,
        "range": (max_radius - min_radius) / max_radius,
        "variance": raw_var / (max_radius ** 2),
        "weights": weights,
        "radii": radii,
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score_radii.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/score.py tests/test_score_radii.py
git commit -m "feat: measure COM radius range and area-weighted variance"
```

---

### Task 3: Convexity violation without a convex hull

**Files:**
- Modify: `eval/score.py`
- Create: `tests/test_score_gate.py`

**Interfaces:**
- Consumes: vertices, faces, COM, body size, contact tolerance
- Produces:
  - `bounding_box_diagonal(vertices) -> float`
  - `body_size_from_volume(volume) -> float` equal to `volume ** (1.0 / 3.0)`
  - `outward_face_normals(vertices, faces, com) -> np.ndarray`
  - `convexity_violation(vertices, faces, com, body_size, contact_tol) -> float`

Convexity violation is `max(0, max_signed_outward_distance) / body_size`. A vertex is outward of a face when `(vertex - face_origin) · outward_normal > 0`. Distances at most `contact_tol` count as zero. Do not build a convex hull. If `body_size <= 0`, return `1e9`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_score_gate.py
import numpy as np
from eval.score import body_size_from_volume, convexity_violation
from tests.score_fixtures import dented_mesh, mesh_volume_com, octahedron


def test_octahedron_convexity_violation_is_zero():
    vertices, faces = octahedron(stretch_x=1.2)
    volume, com = mesh_volume_com(vertices, faces)
    size = body_size_from_volume(volume)
    violation = convexity_violation(vertices, faces, com, size, contact_tol=1e-8)
    assert violation == 0.0


def test_dented_mesh_has_positive_convexity_violation():
    vertices, faces = dented_mesh()
    volume, com = mesh_volume_com(vertices, faces)
    size = body_size_from_volume(volume)
    violation = convexity_violation(vertices, faces, com, size, contact_tol=1e-8)
    assert violation > 0.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score_gate.py::test_octahedron_convexity_violation_is_zero tests/test_score_gate.py::test_dented_mesh_has_positive_convexity_violation -v`

Expected: FAIL with import error for `body_size_from_volume` or `convexity_violation`

- [ ] **Step 3: Write minimal implementation**

Append to `eval/score.py`:

```python
def bounding_box_diagonal(vertices: np.ndarray) -> float:
    vertices = np.asarray(vertices, dtype=np.float64)
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    return float(np.linalg.norm(extent))


def body_size_from_volume(volume: float) -> float:
    volume = float(volume)
    if volume <= 0.0:
        raise ValueError("volume must be positive")
    return float(volume ** (1.0 / 3.0))


def outward_face_normals(vertices: np.ndarray, faces: np.ndarray, com: np.ndarray) -> np.ndarray:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    com = np.asarray(com, dtype=np.float64).reshape(3)
    normals = np.cross(
        vertices[faces[:, 1]] - vertices[faces[:, 0]],
        vertices[faces[:, 2]] - vertices[faces[:, 0]],
    )
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    lengths = np.where(lengths == 0.0, 1.0, lengths)
    normals = normals / lengths
    inward = np.sum(normals * (com - vertices[faces[:, 0]]), axis=1)
    normals[inward > 0.0] *= -1.0
    return normals.astype(np.float64)


def convexity_violation(
    vertices: np.ndarray,
    faces: np.ndarray,
    com: np.ndarray,
    body_size: float,
    contact_tol: float,
) -> float:
    if body_size <= 0.0:
        return 1e9
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    normals = outward_face_normals(vertices, faces, com)
    max_out = 0.0
    for i, face in enumerate(faces):
        origin = vertices[int(face[0])]
        signed = (vertices - origin) @ normals[i]
        local = float(np.max(signed))
        if local > max_out:
            max_out = local
    if max_out <= float(contact_tol):
        return 0.0
    return float(max_out) / float(body_size)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score_gate.py::test_octahedron_convexity_violation_is_zero tests/test_score_gate.py::test_dented_mesh_has_positive_convexity_violation -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/score.py tests/test_score_gate.py
git commit -m "feat: measure supporting-plane convexity violation"
```

---

### Task 4: Hard-fail gate

**Files:**
- Modify: `eval/score.py`
- Modify: `tests/test_score_gate.py`

**Interfaces:**
- Consumes: validator-shaped report, vertices, faces, convexity violation, radius statistics
- Produces: `hard_fail_reasons(report, vertices, faces, violation) -> list[str]`
- Produces helpers used later: `_counts(report) -> tuple[int, int, int]`, `_checksum(S, n_saddle, U) -> int`, `_equilibria_degenerate(report) -> bool`, `_contact_tol(report, vertices) -> float`

Hard-fail reasons, appended in this order when the condition holds:

1. `unusable mesh or report` if vertices or faces are empty, COM is missing, or volume is missing or not positive
2. `uncertified` if `passed` is not true
3. `not watertight` if `watertight` is not true
4. `non-convex` if `convex` is not true or `violation > 0`
5. `equilibrium counts` if clustered `S != 1` or `U != 1` or `n_saddle != 0` or clusters are missing
6. `checksum` if `S - n_saddle + U != 2`
7. `saddle` if `n_saddle > 0`
8. `degenerate equilibrium contact` if either required cluster has a member raw contact with `degenerate` true, or `member_indices` is missing
9. `resolution` if `resolution` is missing or `resolution["stable"]` is not true
10. `radius statistics` if radius statistics cannot be computed

Any non-empty reason list is a hard fail. Do not take a convex hull when the mesh is non-convex.

- [ ] **Step 1: Write the failing test**

Append to `tests/test_score_gate.py`:

```python
from eval.score import hard_fail_reasons
from tests.score_fixtures import failing_report, passing_report


def _violation_for(vertices, faces, report):
    from eval.score import body_size_from_volume, convexity_violation, bounding_box_diagonal
    size = body_size_from_volume(report["volume"])
    tol = report["tolerances"]["contact"]
    return convexity_violation(vertices, faces, report["com"], size, tol)


def test_passing_octahedron_has_no_hard_fail_reasons():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    reasons = hard_fail_reasons(report, vertices, faces, _violation_for(vertices, faces, report))
    assert reasons == []


def test_uncertified_report_hard_fails():
    vertices, faces = octahedron(stretch_x=1.2)
    report = failing_report(vertices, faces)
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "uncertified" in reasons


def test_nonconvex_mesh_hard_fails_without_hull():
    vertices, faces = dented_mesh()
    report = passing_report(vertices, faces, convex=False, passed=False, reasons=["mesh is not convex"])
    violation = _violation_for(vertices, faces, report)
    reasons = hard_fail_reasons(report, vertices, faces, violation)
    assert "non-convex" in reasons
    assert violation > 0.0


def test_saddle_and_failed_checksum_hard_fail():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    report["clustered_equilibria"].append(
        {
            "type": "saddle",
            "mixed": False,
            "representative": vertices[2].tolist(),
            "member_count": 1,
            "height": 0.55,
            "member_indices": [0],
        }
    )
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "saddle" in reasons
    assert "checksum" in reasons


def test_degenerate_contact_on_stable_equilibrium_hard_fails():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    report["raw_contacts"][0]["degenerate"] = True
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "degenerate equilibrium contact" in reasons


def test_unstable_resolution_hard_fails():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    report["resolution"] = {
        "stable": False,
        "history": [
            {"n_polar": 64, "n_azimuth": 128, "S": 1, "U": 1},
            {"n_polar": 128, "n_azimuth": 256, "S": 2, "U": 1},
        ],
    }
    reasons = hard_fail_reasons(report, vertices, faces, 0.0)
    assert "resolution" in reasons
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score_gate.py -v`

Expected: FAIL with import error for `hard_fail_reasons`

- [ ] **Step 3: Write minimal implementation**

Append to `eval/score.py`:

```python
def _counts(report: dict) -> tuple[int, int, int]:
    clusters = report.get("clustered_equilibria") or []
    stable = sum(1 for c in clusters if c.get("type") == "stable")
    unstable = sum(1 for c in clusters if c.get("type") == "unstable")
    saddle = sum(1 for c in clusters if c.get("type") == "saddle")
    return int(stable), int(unstable), int(saddle)


def _checksum(stable: int, saddle: int, unstable: int) -> int:
    return int(stable) - int(saddle) + int(unstable)


def _contact_tol(report: dict, vertices: np.ndarray) -> float:
    tolerances = report.get("tolerances") or {}
    if tolerances.get("contact") is not None:
        return float(tolerances["contact"])
    return 1e-8 * bounding_box_diagonal(vertices)


def _equilibria_degenerate(report: dict) -> bool:
    clusters = report.get("clustered_equilibria") or []
    raw = report.get("raw_contacts") or []
    required = [c for c in clusters if c.get("type") in ("stable", "unstable")]
    if len(required) != 2:
        return False
    for cluster in required:
        indices = cluster.get("member_indices")
        if indices is None:
            return True
        for idx in indices:
            if int(idx) < 0 or int(idx) >= len(raw):
                return True
            if bool(raw[int(idx)].get("degenerate")):
                return True
    return False


def hard_fail_reasons(report, vertices, faces, violation: float) -> list[str]:
    reasons = []
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    volume = report.get("volume")
    com = report.get("com")
    if (
        vertices.size == 0
        or faces.size == 0
        or com is None
        or volume is None
        or float(volume) <= 0.0
    ):
        reasons.append("unusable mesh or report")
        return reasons
    if report.get("passed") is not True:
        reasons.append("uncertified")
    if report.get("watertight") is not True:
        reasons.append("not watertight")
    if report.get("convex") is not True or float(violation) > 0.0:
        reasons.append("non-convex")
    clusters = report.get("clustered_equilibria")
    if not clusters:
        reasons.append("equilibrium counts")
        stable = unstable = saddle = 0
    else:
        stable, unstable, saddle = _counts(report)
        if stable != 1 or unstable != 1 or saddle != 0:
            reasons.append("equilibrium counts")
    checksum = _checksum(stable, saddle, unstable)
    if checksum != 2:
        reasons.append("checksum")
    if saddle > 0:
        reasons.append("saddle")
    if _equilibria_degenerate(report):
        reasons.append("degenerate equilibrium contact")
    resolution = report.get("resolution")
    if not isinstance(resolution, dict) or resolution.get("stable") is not True:
        reasons.append("resolution")
    try:
        radius_statistics(vertices, faces, com)
    except Exception:
        reasons.append("radius statistics")
    return reasons
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score_gate.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/score.py tests/test_score_gate.py
git commit -m "feat: hard-fail uncertified, non-convex, checksum, saddle, degenerate, and resolution cases"
```

---

### Task 5: Near-miss residual

**Files:**
- Modify: `eval/score.py`
- Create: `tests/test_score_residual.py`

**Interfaces:**
- Consumes: report, convexity violation
- Produces: `residual_components(report, violation) -> dict` with `convexity_violation`, `equilibrium_error`, `resolution_error`

Rules:

- `convexity_violation` is the float passed in
- If clusters are missing: `S = 0`, `U = 0`, `n_saddle = 0`, and `equilibrium_error = 2.0`
- Otherwise `equilibrium_error = abs(S - 1) + abs(U - 1) + n_saddle`
- If `resolution` is missing or `stable` is not true: start `resolution_error` at `1.0`, then add `abs(S_i - S_last) + abs(U_i - U_last)` for every history row against the last history row. If history is missing or empty, `resolution_error = 1.0`
- If resolution is stable: `resolution_error = 0.0`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_score_residual.py
from eval.score import residual_components
from tests.score_fixtures import dented_mesh, failing_report, octahedron, passing_report


def test_stable_pass_has_zero_residual_components():
    vertices, faces = octahedron(stretch_x=1.2)
    report = passing_report(vertices, faces)
    residual = residual_components(report, 0.0)
    assert residual["convexity_violation"] == 0.0
    assert residual["equilibrium_error"] == 0.0
    assert residual["resolution_error"] == 0.0


def test_residual_orders_convexity_then_equilibria_then_resolution():
    vertices, faces = octahedron(stretch_x=1.2)
    mild = failing_report(vertices, faces)
    mild["clustered_equilibria"].append(
        {
            "type": "stable",
            "mixed": False,
            "representative": vertices[2].tolist(),
            "member_count": 1,
            "height": 0.41,
            "member_indices": [0],
        }
    )
    severe = failing_report(vertices, faces)
    severe["clustered_equilibria"].extend(
        [
            {
                "type": "stable",
                "mixed": False,
                "representative": vertices[2].tolist(),
                "member_count": 1,
                "height": 0.41,
                "member_indices": [0],
            },
            {
                "type": "unstable",
                "mixed": False,
                "representative": vertices[3].tolist(),
                "member_count": 1,
                "height": 0.69,
                "member_indices": [1],
            },
        ]
    )
    dent_vertices, dent_faces = dented_mesh()
    dent = failing_report(dent_vertices, dent_faces, convex=False)
    resolution = failing_report(vertices, faces)
    resolution["resolution"] = {"stable": False, "history": []}

    r_mild = residual_components(mild, 0.0)
    r_severe = residual_components(severe, 0.0)
    r_dent = residual_components(dent, 0.4)
    r_res = residual_components(resolution, 0.0)

    assert r_mild["equilibrium_error"] < r_severe["equilibrium_error"]
    assert r_dent["convexity_violation"] > r_mild["convexity_violation"]
    assert r_res["resolution_error"] > 0.0
    mild_key = (
        r_mild["convexity_violation"],
        r_mild["equilibrium_error"],
        r_mild["resolution_error"],
    )
    severe_key = (
        r_severe["convexity_violation"],
        r_severe["equilibrium_error"],
        r_severe["resolution_error"],
    )
    dent_key = (
        r_dent["convexity_violation"],
        r_dent["equilibrium_error"],
        r_dent["resolution_error"],
    )
    res_key = (
        r_res["convexity_violation"],
        r_res["equilibrium_error"],
        r_res["resolution_error"],
    )
    assert mild_key < severe_key
    assert mild_key < dent_key
    assert mild_key < res_key
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score_residual.py -v`

Expected: FAIL with import error for `residual_components`

- [ ] **Step 3: Write minimal implementation**

Append to `eval/score.py`:

```python
def residual_components(report: dict, violation: float) -> dict:
    clusters = report.get("clustered_equilibria")
    if not clusters:
        equilibrium_error = 2.0
    else:
        stable, unstable, saddle = _counts(report)
        equilibrium_error = float(abs(stable - 1) + abs(unstable - 1) + saddle)
    resolution = report.get("resolution")
    if not isinstance(resolution, dict) or resolution.get("stable") is not True:
        history = []
        if isinstance(resolution, dict):
            history = list(resolution.get("history") or [])
        if not history:
            resolution_error = 1.0
        else:
            last = history[-1]
            resolution_error = 1.0
            for row in history:
                resolution_error += abs(int(row.get("S", 0)) - int(last.get("S", 0)))
                resolution_error += abs(int(row.get("U", 0)) - int(last.get("U", 0)))
    else:
        resolution_error = 0.0
    return {
        "convexity_violation": float(violation),
        "equilibrium_error": float(equilibrium_error),
        "resolution_error": float(resolution_error),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score_residual.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/score.py tests/test_score_residual.py
git commit -m "feat: order score failures by convexity, equilibria, and resolution"
```

---

### Task 6: Mirror-symmetry diagnostic

**Files:**
- Modify: `eval/score.py`
- Create: `tests/test_score_mirror.py`

**Interfaces:**
- Consumes: vertices, COM, bounding-box diagonal
- Produces: `mirror_symmetry(vertices, com) -> dict` with `detected`, `plane_normal`, `max_mismatch`

Algorithm:

- Tolerance `1e-6 * bounding_box_diagonal`
- Candidate normals: `(1,0,0)`, `(0,1,0)`, `(0,0,1)`, and the three eigenvectors of the covariance of `vertices - com`
- Skip a candidate whose norm is 0; otherwise unit-normalize
- Reflect each vertex through the plane `n · (x - com) = 0`
- `mismatch` is the maximum, over reflected vertices, of the distance to the nearest original vertex
- Keep the candidate with the smallest mismatch
- `detected` is true when that mismatch is `<=` tolerance
- `plane_normal` is that candidate when detected, otherwise `None`
- `max_mismatch` is the smallest candidate mismatch

- [ ] **Step 1: Write the failing test**

```python
# tests/test_score_mirror.py
import numpy as np
from eval.score import mirror_symmetry
from tests.score_fixtures import asymmetric_mesh, mesh_volume_com, octahedron


def test_octahedron_reports_mirror_symmetry():
    vertices, faces = octahedron()
    _volume, com = mesh_volume_com(vertices, faces)
    result = mirror_symmetry(vertices, com)
    assert result["detected"] is True
    assert result["plane_normal"] is not None
    assert result["max_mismatch"] <= 1e-9


def test_asymmetric_mesh_does_not_report_mirror_symmetry():
    vertices, faces = asymmetric_mesh()
    _volume, com = mesh_volume_com(vertices, faces)
    result = mirror_symmetry(vertices, com)
    assert result["detected"] is False
    assert result["plane_normal"] is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score_mirror.py -v`

Expected: FAIL with import error for `mirror_symmetry`

- [ ] **Step 3: Write minimal implementation**

Append to `eval/score.py`:

```python
def mirror_symmetry(vertices: np.ndarray, com: np.ndarray) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    com = np.asarray(com, dtype=np.float64).reshape(3)
    diag = bounding_box_diagonal(vertices)
    tol = 1e-6 * diag
    centered = vertices - com
    cov = centered.T @ centered
    _evals, evecs = np.linalg.eigh(cov)
    candidates = [
        np.array([1.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.0, 1.0, 0.0], dtype=np.float64),
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]
    for i in range(3):
        candidates.append(np.asarray(evecs[:, i], dtype=np.float64))

    best_mismatch = None
    best_normal = None
    for raw in candidates:
        norm = float(np.linalg.norm(raw))
        if norm == 0.0:
            continue
        normal = raw / norm
        offsets = centered @ normal
        reflected = vertices - 2.0 * offsets[:, None] * normal[None, :]
        mismatch = 0.0
        for point in reflected:
            dist = float(np.min(np.linalg.norm(vertices - point, axis=1)))
            if dist > mismatch:
                mismatch = dist
        if best_mismatch is None or mismatch < best_mismatch:
            best_mismatch = mismatch
            best_normal = normal

    detected = best_mismatch is not None and best_mismatch <= tol
    return {
        "detected": bool(detected),
        "plane_normal": best_normal.tolist() if detected else None,
        "max_mismatch": float(best_mismatch if best_mismatch is not None else 1e9),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score_mirror.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/score.py tests/test_score_mirror.py
git commit -m "feat: report mirror symmetry without rejecting candidates"
```

---

### Task 7: Rank key, solved bar, and `score_body`

**Files:**
- Modify: `eval/score.py`
- Create: `tests/test_score_rank.py`
- Modify: `tests/test_score.py`

**Interfaces:**
- Consumes: report, vertices, faces
- Produces:
  - `score_body(report, vertices, faces) -> dict`
  - `ranks_above(left: dict, right: dict) -> bool`
  - `rank_key` as specified in File Structure

Solved is true only when `certified` is true, `range >= 0.10`, both clustered heights exist, and `abs(height_unstable - height_stable) >= 0.01 * volume ** (1.0 / 3.0)`.

On hard fail, `certified` is false, `solved` is false, and `rank_key` ignores range and variance. Still fill radius fields when statistics can be computed. Mirror symmetry is always filled when COM and vertices exist.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_score_rank.py
from eval.score import ranks_above, score_body
from tests.score_fixtures import failing_report, octahedron, passing_report


def test_larger_range_ranks_above_smaller_range():
    small_v, small_f = octahedron(stretch_x=1.05)
    large_v, large_f = octahedron(stretch_x=1.25)
    small = score_body(passing_report(small_v, small_f), small_v, small_f)
    large = score_body(passing_report(large_v, large_f), large_v, large_f)
    assert small["certified"] is True
    assert large["certified"] is True
    assert large["range"] > small["range"]
    assert ranks_above(large, small)
    assert not ranks_above(small, large)


def test_equal_range_uses_variance_tie_break():
    vertices, faces = octahedron(stretch_x=1.25)
    report = passing_report(vertices, faces)
    left = score_body(report, vertices, faces)
    right = dict(left)
    right["variance"] = left["variance"] - 1e-6
    right["rank_key"] = (1, right["range"], right["variance"])
    assert ranks_above(left, right)


def test_every_certified_body_ranks_above_every_hard_fail():
    vertices, faces = octahedron(stretch_x=1.02)
    certified = score_body(passing_report(vertices, faces), vertices, faces)
    failed_vertices, failed_faces = octahedron(stretch_x=1.8)
    failed = score_body(
        failing_report(failed_vertices, failed_faces),
        failed_vertices,
        failed_faces,
    )
    assert certified["certified"] is True
    assert failed["hard_fail"] is True
    assert failed["range"] > certified["range"]
    assert ranks_above(certified, failed)


def test_solved_bar_requires_range_and_height_gap():
    vertices, faces = octahedron(stretch_x=1.05)
    low = score_body(passing_report(vertices, faces), vertices, faces)
    assert low["range"] < 0.10
    assert low["solved"] is False

    wide_v, wide_f = octahedron(stretch_x=1.25)
    wide_report = passing_report(wide_v, wide_f)
    wide = score_body(wide_report, wide_v, wide_f)
    assert wide["range"] >= 0.10
    assert wide["solved"] is True

    tight = passing_report(wide_v, wide_f)
    size = wide["body_size"]
    tight["clustered_equilibria"][0]["height"] = 0.50
    tight["clustered_equilibria"][1]["height"] = 0.50 + 0.009 * size
    tight_score = score_body(tight, wide_v, wide_f)
    assert tight_score["certified"] is True
    assert tight_score["solved"] is False

    ok = passing_report(wide_v, wide_f)
    ok["clustered_equilibria"][0]["height"] = 0.50
    ok["clustered_equilibria"][1]["height"] = 0.50 + 0.01 * size
    ok_score = score_body(ok, wide_v, wide_f)
    assert ok_score["solved"] is True
```

Append to `tests/test_score.py`:

```python
from pathlib import Path
from eval.score import score_body
from tests.score_fixtures import octahedron, passing_report


def test_score_body_returns_required_keys():
    vertices, faces = octahedron(stretch_x=1.25)
    result = score_body(passing_report(vertices, faces), vertices, faces)
    required = {
        "certified",
        "hard_fail",
        "reasons",
        "range",
        "variance",
        "min_radius",
        "max_radius",
        "body_size",
        "height_gap",
        "solved",
        "convexity_violation",
        "equilibrium_error",
        "resolution_error",
        "mirror_symmetry",
        "rank_key",
        "S",
        "U",
        "n_saddle",
        "checksum",
    }
    assert required <= set(result)
    assert result["certified"] is True
    assert result["hard_fail"] is False
    assert result["rank_key"][0] == 1


def test_score_source_does_not_import_live_validator_or_checker():
    source = Path("eval/score.py").read_text(encoding="utf-8")
    assert "eval.validator" not in source
    assert "validate_stl" not in source
    assert "gomboc_checker" not in source
    checker = Path("eval/gomboc_checker.py").read_text(encoding="utf-8")
    assert "def check_face_supports_com" in checker
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score_rank.py tests/test_score.py -v`

Expected: FAIL with import error for `score_body`

- [ ] **Step 3: Write minimal implementation**

Append to `eval/score.py`:

```python
def _height_gap(report: dict):
    clusters = report.get("clustered_equilibria") or []
    stable = [c for c in clusters if c.get("type") == "stable"]
    unstable = [c for c in clusters if c.get("type") == "unstable"]
    if len(stable) != 1 or len(unstable) != 1:
        return None
    if stable[0].get("height") is None or unstable[0].get("height") is None:
        return None
    return abs(float(unstable[0]["height"]) - float(stable[0]["height"]))


def score_body(report: dict, vertices, faces) -> dict:
    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    com = report.get("com")
    volume = report.get("volume")
    body_size = None
    stats = None
    violation = 1e9
    mirror = {
        "detected": False,
        "plane_normal": None,
        "max_mismatch": 1e9,
    }
    if com is not None and vertices.size:
        com_arr = np.asarray(com, dtype=np.float64).reshape(3)
        try:
            mirror = mirror_symmetry(vertices, com_arr)
        except Exception:
            pass
        if volume is not None and float(volume) > 0.0 and faces.size:
            body_size = body_size_from_volume(float(volume))
            violation = convexity_violation(
                vertices,
                faces,
                com_arr,
                body_size,
                _contact_tol(report, vertices),
            )
            try:
                stats = radius_statistics(vertices, faces, com_arr)
            except Exception:
                stats = None

    reasons = hard_fail_reasons(report, vertices, faces, violation)
    residual = residual_components(report, violation)
    clusters = report.get("clustered_equilibria") or []
    if clusters:
        stable, unstable, saddle = _counts(report)
        checksum = _checksum(stable, saddle, unstable)
    else:
        stable = unstable = saddle = 0
        checksum = None
    certified = len(reasons) == 0
    height_gap = _height_gap(report)
    range_value = None if stats is None else float(stats["range"])
    variance_value = None if stats is None else float(stats["variance"])
    solved = bool(
        certified
        and range_value is not None
        and range_value >= 0.10
        and height_gap is not None
        and body_size is not None
        and height_gap >= 0.01 * body_size
    )
    if certified:
        rank_key = (1, range_value, variance_value)
    else:
        rank_key = (
            0,
            -residual["convexity_violation"],
            -residual["equilibrium_error"],
            -residual["resolution_error"],
        )
    return {
        "certified": certified,
        "hard_fail": not certified,
        "reasons": reasons,
        "range": range_value,
        "variance": variance_value,
        "min_radius": None if stats is None else float(stats["min_radius"]),
        "max_radius": None if stats is None else float(stats["max_radius"]),
        "body_size": body_size,
        "height_gap": height_gap,
        "solved": solved,
        "convexity_violation": residual["convexity_violation"],
        "equilibrium_error": residual["equilibrium_error"],
        "resolution_error": residual["resolution_error"],
        "mirror_symmetry": mirror,
        "rank_key": rank_key,
        "S": int(stable),
        "U": int(unstable),
        "n_saddle": int(saddle),
        "checksum": checksum,
    }


def ranks_above(left: dict, right: dict) -> bool:
    return tuple(left["rank_key"]) > tuple(right["rank_key"])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score_rank.py tests/test_score.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/score.py tests/test_score_rank.py tests/test_score.py
git commit -m "feat: rank certified bodies by radius range then variance"
```

---

### Task 8: Failure ranking, mirror non-rejection, and full suite

**Files:**
- Modify: `tests/test_score_rank.py`
- Modify: `tests/test_score.py`

**Interfaces:**
- Consumes: `score_body`, `ranks_above`
- Produces: regression tests that lock residual order, hard-fail versus pass, solved range floor, and mirror non-rejection

- [ ] **Step 1: Write the failing test**

Append to `tests/test_score_rank.py`:

```python
from tests.score_fixtures import dented_mesh


def test_failures_rank_by_residual_not_by_range():
    mild_v, mild_f = octahedron(stretch_x=1.8)
    mild_report = failing_report(mild_v, mild_f)
    mild_report["clustered_equilibria"].append(
        {
            "type": "stable",
            "mixed": False,
            "representative": mild_v[2].tolist(),
            "member_count": 1,
            "height": 0.41,
            "member_indices": [0],
        }
    )
    mild = score_body(mild_report, mild_v, mild_f)

    dent_v, dent_f = dented_mesh()
    dent_report = failing_report(
        dent_v,
        dent_f,
        convex=False,
        passed=False,
        reasons=["mesh is not convex"],
    )
    dent = score_body(dent_report, dent_v, dent_f)
    assert mild["hard_fail"] is True
    assert dent["hard_fail"] is True
    assert dent["convexity_violation"] > mild["convexity_violation"]
    assert ranks_above(mild, dent)


def test_mirror_symmetry_does_not_reject_or_reorder():
    vertices, faces = octahedron(stretch_x=1.25)
    result = score_body(passing_report(vertices, faces), vertices, faces)
    assert result["mirror_symmetry"]["detected"] is True
    assert result["certified"] is True
    assert result["hard_fail"] is False
    assert "mirror" not in " ".join(result["reasons"])
```

Append to `tests/test_score.py`:

```python
def test_range_floor_is_inclusive():
    vertices, faces = octahedron(stretch_x=1.0 / 0.9)
    result = score_body(passing_report(vertices, faces), vertices, faces)
    assert abs(result["range"] - 0.10) < 1e-12
    assert result["solved"] is True
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_score_rank.py::test_failures_rank_by_residual_not_by_range tests/test_score_rank.py::test_mirror_symmetry_does_not_reject_or_reorder tests/test_score.py::test_range_floor_is_inclusive -v`

Expected: FAIL if ranking still orders a dented failure above a milder equilibrium failure, or if mirror detection rejects a certified body, or if range `0.10` is not treated as solved. If all three tests already PASS, continue to Step 4 without changing production code.

- [ ] **Step 3: Write minimal implementation**

No new production code if Task 7 already implements the contract. If a test fails, fix only `eval/score.py` so that:

- hard-fail bodies never receive `rank_key[0] == 1`
- residual comparison ignores `range` and `variance`
- mirror detection never appends a reason and never clears `certified`
- `range >= 0.10` is inclusive

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_score.py tests/test_score_radii.py tests/test_score_gate.py tests/test_score_residual.py tests/test_score_mirror.py tests/test_score_rank.py -v`

Expected: PASS

Also confirm the historical checker was not edited:

Run: `python -c "from pathlib import Path; text = Path('eval/gomboc_checker.py').read_text(encoding='utf-8'); assert 'def check_face_supports_com' in text"`

Expected: no assertion error

- [ ] **Step 5: Commit**

```bash
git add tests/test_score_rank.py tests/test_score.py eval/score.py
git commit -m "test: lock score ranking, solved bar, and mirror diagnostic"
```

---

## Self-review notes for the implementer

- Every locked score rule has a task: COM radii, area-weighted variance, hard fails, residual order, range-then-variance ranking, solved bar with `volume ** (1.0 / 3.0)`, convexity violation without a hull, mirror report, float64 fixtures, and no live validator.
- Fixture reports are the only validator input. Do not import `eval.validator` to satisfy a test.
- If a stretched octahedron fixture reports COM away from the origin, fix `mesh_volume_com` winding before changing score formulas.
- If the dented mesh does not produce a positive convexity violation, inspect the replacement faces `[0, 2, 6]`, `[2, 4, 6]`, `[4, 0, 6]` and the dent coordinate `[0.2, 0.2, 0.2]` before loosening the gate. Moving one octahedron vertex inward is not a valid non-convex fixture, because that mesh remains convex.
- If the asymmetric mesh still reports mirror symmetry, the moved vertex is too close to a principal plane; keep the locked coordinates `[0.15, 1.0, 0.05]`.
- The score certifies more strictly than the designed validator: saddles, checksum mismatch, degenerate contacts on the two equilibria, and unstable resolution are hard fails here even though the validator treats the checksum as a warning and does not use resolution inside `validate_stl`.
- Do not add an optimizer, CLI search, or hull projection in this plan.
