# Gömböc Validator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an STL validator with diagnostics and use it to evaluate an independent reconstruction of the Várkonyi–Domokos 2006 mono-monostatic body.

**Architecture:** A radial mesher writes watertight float64 STLs. A separate validator loads any STL, welds topology, checks convexity and COM, detects face/edge/vertex contacts, clusters them, and writes JSON plus a text summary. Reconstruction implements the 2006 formulas and independently recenters the COM. An evaluation runner applies the same validator to controls and the reconstructed body.

**Tech Stack:** Python 3.10, NumPy, numpy-stl, pytest, Plotly (optional plot only). Use the existing venv at `..\gomboc_venv`. Do not add SciPy.

## Global Constraints

- A gömböc here means a convex, homogeneous, mono-monostatic body: exactly one stable and one unstable equilibrium when resting on a horizontal plane.
- Published claims are treated skeptically. The popularized commercial shape is a measured case, not a positive reference.
- The existing `eval/gomboc_checker.py` remains a historical reference. It is not the validator.
- Use float64 for vertices and all later geometry.
- Default tolerances, all recorded in the report: welding \(10^{-9}\) times the bounding-box diagonal; supporting-plane / contact tests \(10^{-8}\) times the bounding-box diagonal; height comparison \(10^{-10}\) times the bounding-box diagonal; clustering radius twice the median edge length.
- Initial calibration grid is 64 polar samples by 128 azimuthal samples, poles included as vertices. Double both counts until clustered stable and unstable counts are unchanged across two successive doublings. Maximum grid is 512 by 1024.
- COM centering target: COM offset from the origin at most \(10^{-8}\) in body units, where the unperturbed sphere has radius 1. Scalar search on \(c\) in \((0.1, 1.0)\). Start from \(c \approx 0.275\), \(d = 5 \times 10^{-5}\). If needed, halve \(d\) down to \(d = 10^{-6}\).
- Pass if and only if preconditions succeed, the mesh is convex, and after clustering there is exactly one stable equilibrium and exactly one unstable equilibrium.
- Poincaré–Hopf checksum \(S - N_{\text{saddle}} + U = 2\) is a warning, not an automatic fail.
- Out of scope: continuous score, search/optimization, multi-agent search, 3D printing, treating Sloan formulas or `eval/stl/gomboc_binary.stl` as proven positives.
- Do not modify `eval/gomboc_checker.py` or `eval/gomboc_checker_test.py`.
- Run commands from the repo root `C:\Users\arthu\OneDrive\Documents\Projects\gomboc\gomboc` in PowerShell. Use `;` rather than `&&`.
- Python executable: `..\gomboc_venv\Scripts\python.exe`.

## File Structure

- Create: `requirements.txt` — pinned runtime and test dependencies already present in the venv.
- Create: `bodies/__init__.py` — package marker.
- Create: `eval/__init__.py` — package marker.
- Create: `bodies/mesh_radial.py` — sample \(r = F(\theta, \varphi)\) and write STL.
- Create: `bodies/varkonyi_domokos.py` — 2006 radial formula and singular-point check.
- Create: `bodies/calibrate.py` — COM centering and \((c, d)\) search.
- Create: `bodies/sloan.py` — Sloan 2023 formulas, added only after the validator is trusted.
- Create: `eval/tolerances.py` — default tolerance dataclass and scaling by bounding-box diagonal.
- Create: `eval/mesh_io.py` — load STL to float64 triangles.
- Create: `eval/topology.py` — weld vertices and build adjacency.
- Create: `eval/geometry.py` — watertight/manifold, convexity, volume, COM.
- Create: `eval/contacts.py` — face, edge, and vertex equilibrium contacts.
- Create: `eval/classify.py` — COM height and neighbor classification.
- Create: `eval/cluster.py` — cluster contacts and classify clusters.
- Create: `eval/report.py` — JSON and text report writers.
- Create: `eval/validator.py` — STL validation entry point and CLI.
- Create: `eval/run_eval.py` — evaluation order from the spec.
- Create: `tests/conftest.py` — repo-root import path and mesh helpers.
- Create: `tests/test_mesh_radial.py`
- Create: `tests/test_topology.py`
- Create: `tests/test_geometry.py`
- Create: `tests/test_contacts.py`
- Create: `tests/test_classify_cluster.py`
- Create: `tests/test_validator.py`
- Create: `tests/test_varkonyi_domokos.py`
- Create: `tests/test_calibrate.py`
- Create: `tests/test_sloan.py`
- Create: `eval/reports/.gitkeep` — JSON output folder.
- Modify: `.gitignore` — ignore generated reports and STL outputs, keep `.gitkeep`.
- Modify: `README.md` — point to the validator CLI after it works.

Coordinate convention used everywhere except Sloan wrappers: \(\theta \in [0, 2\pi)\) is azimuth, \(\varphi \in [-\pi/2, \pi/2]\) is latitude, and

\[
x = r\cos\varphi\cos\theta,\quad y = r\cos\varphi\sin\theta,\quad z = r\sin\varphi.
\]

---

### Task 1: Project scaffolding

**Files:**
- Create: `requirements.txt`
- Create: `bodies/__init__.py`
- Create: `eval/__init__.py`
- Create: `eval/reports/.gitkeep`
- Create: `tests/conftest.py`
- Create: `tests/test_scaffold.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: existing venv packages
- Produces: importable `bodies` and `eval` packages; pytest runnable from repo root

- [ ] **Step 1: Write the failing test**

```python
# tests/test_scaffold.py
def test_packages_import():
    import bodies
    import eval as eval_pkg
    assert bodies is not None
    assert eval_pkg is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_scaffold.py -v`

Expected: FAIL with `ModuleNotFoundError` for `bodies`

- [ ] **Step 3: Write minimal scaffolding**

`requirements.txt`:

```
numpy==2.2.2
numpy-stl==3.2.0
pytest==8.3.4
plotly==6.0.0
```

Confirm the pin with `..\gomboc_venv\Scripts\python.exe -c "import importlib.metadata as m; print(m.version('numpy-stl'))"`. If it is not `3.2.0`, pin the installed version.

`bodies/__init__.py`:

```python
"""Radial body reconstruction and meshing."""
```

`eval/__init__.py` already does not exist; create it:

```python
"""STL gömböc validation."""
```

`eval/reports/.gitkeep`: empty file.

`tests/conftest.py`:

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
```

`.gitignore` replace with:

```
gomboc_env/
__pycache__/
.pytest_cache/
eval/reports/*.json
eval/reports/*.txt
bodies/stl/*.stl
```

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_scaffold.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add requirements.txt bodies/__init__.py eval/__init__.py eval/reports/.gitkeep tests/conftest.py tests/test_scaffold.py .gitignore
git commit -m "chore: scaffold validator packages and pytest layout"
```

---

### Task 2: Radial mesher

**Files:**
- Create: `bodies/mesh_radial.py`
- Create: `tests/test_mesh_radial.py`
- Create: `bodies/stl/.gitkeep`

**Interfaces:**
- Consumes: NumPy, numpy-stl
- Produces:
  - `mesh_radial(radius_fn, n_polar: int, n_azimuth: int) -> tuple[np.ndarray, np.ndarray]`
  - `write_stl(path: str, vertices: np.ndarray, faces: np.ndarray) -> None`
  - `radius_fn(theta: np.ndarray, phi: np.ndarray) -> np.ndarray` with the plan coordinate convention

- [ ] **Step 1: Write the failing test**

```python
# tests/test_mesh_radial.py
import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl


def unit_sphere(theta, phi):
    return np.ones_like(theta, dtype=np.float64)


def test_sphere_mesh_is_closed_and_unit_radius(tmp_path):
    vertices, faces = mesh_radial(unit_sphere, n_polar=8, n_azimuth=16)
    assert vertices.dtype == np.float64
    assert faces.dtype == np.int32
    radii = np.linalg.norm(vertices, axis=1)
    assert np.allclose(radii, 1.0, atol=1e-12)
    assert vertices.shape[0] == 2 + 6 * 16
    assert faces.shape[0] == 2 * 16 * 6
    path = tmp_path / "sphere.stl"
    write_stl(str(path), vertices, faces)
    assert path.exists()
    assert path.stat().st_size > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_mesh_radial.py -v`

Expected: FAIL with `ModuleNotFoundError` or `ImportError` for `bodies.mesh_radial`

- [ ] **Step 3: Write minimal implementation**

```python
# bodies/mesh_radial.py
from __future__ import annotations

import numpy as np
from stl import mesh


def mesh_radial(radius_fn, n_polar: int, n_azimuth: int):
    if n_polar < 3 or n_azimuth < 3:
        raise ValueError("n_polar and n_azimuth must be at least 3")

    phi = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_polar, dtype=np.float64)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False, dtype=np.float64)

    south = np.array([[0.0, 0.0, -float(radius_fn(np.array([0.0]), np.array([-0.5 * np.pi]))[0])]], dtype=np.float64)
    north = np.array([[0.0, 0.0, float(radius_fn(np.array([0.0]), np.array([0.5 * np.pi]))[0])]], dtype=np.float64)

    rings = []
    for p in phi[1:-1]:
        th = theta
        ph = np.full_like(th, p)
        r = np.asarray(radius_fn(th, ph), dtype=np.float64)
        x = r * np.cos(p) * np.cos(th)
        y = r * np.cos(p) * np.sin(th)
        z = r * np.sin(p) * np.ones_like(th)
        rings.append(np.column_stack([x, y, z]))

    vertices = np.vstack([south, *rings, north]).astype(np.float64)
    south_i = 0
    north_i = vertices.shape[0] - 1
    n_rings = n_polar - 2

    faces = []
    for j in range(n_azimuth):
        a = 1 + j
        b = 1 + (j + 1) % n_azimuth
        faces.append([south_i, b, a])
    for i in range(n_rings - 1):
        base0 = 1 + i * n_azimuth
        base1 = 1 + (i + 1) * n_azimuth
        for j in range(n_azimuth):
            a = base0 + j
            b = base0 + (j + 1) % n_azimuth
            c = base1 + j
            d = base1 + (j + 1) % n_azimuth
            faces.append([a, b, d])
            faces.append([a, d, c])
    last = 1 + (n_rings - 1) * n_azimuth
    for j in range(n_azimuth):
        a = last + j
        b = last + (j + 1) % n_azimuth
        faces.append([north_i, a, b])

    return vertices, np.asarray(faces, dtype=np.int32)


def write_stl(path: str, vertices: np.ndarray, faces: np.ndarray) -> None:
    data = np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype)
    for i, face in enumerate(faces):
        data["vectors"][i] = vertices[face]
    mesh.Mesh(data, remove_empty_areas=False).save(path)
```

Create empty `bodies/stl/.gitkeep`.

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_mesh_radial.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add bodies/mesh_radial.py bodies/stl/.gitkeep tests/test_mesh_radial.py
git commit -m "feat: add watertight radial surface mesher"
```

---

### Task 3: STL load, welding, and topology

**Files:**
- Create: `eval/mesh_io.py`
- Create: `eval/topology.py`
- Create: `eval/tolerances.py`
- Create: `tests/helpers.py`
- Create: `tests/test_topology.py`

**Interfaces:**
- Consumes: `bodies.mesh_radial.write_stl`
- Produces:
  - `Tolerances` dataclass with fields `weld`, `contact`, `height`, `cluster_scale` defaulting to `1e-9`, `1e-8`, `1e-10`, `2.0`
  - `scaled_tolerances(vertices, tolerances) -> dict` with absolute `weld`, `contact`, `height`, plus raw `cluster_scale`
  - `load_triangles(path: str) -> np.ndarray` shape `(F, 3, 3)` float64
  - `WeldedMesh` with `vertices (V,3)`, `faces (F,3)`, `edges (E,2)`, `edge_faces (E,2)`, `vertex_faces: list[list[int]]`, `face_neighbors: list[list[int]]`
  - `weld_mesh(triangles, weld_tol) -> WeldedMesh`

- [ ] **Step 1: Write the failing test**

```python
# tests/helpers.py
import numpy as np
from bodies.mesh_radial import write_stl


def cube_triangles(scale=1.0):
    s = float(scale)
    v = np.array([
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    return v[faces]


def write_cube(path, scale=1.0):
    tris = cube_triangles(scale)
    vertices = tris.reshape(-1, 3)
    faces = np.arange(vertices.shape[0], dtype=np.int32).reshape(-1, 3)
    write_stl(str(path), vertices, faces)
    return path
```

```python
# tests/test_topology.py
import numpy as np
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import write_cube


def test_cube_welds_to_8_vertices_12_faces_18_edges(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    welded = weld_mesh(triangles, weld_tol=1e-9)
    assert welded.vertices.shape == (8, 3)
    assert welded.faces.shape == (12, 3)
    assert welded.edges.shape == (18, 2)
    assert welded.edge_faces.shape == (18, 2)
    assert all(len(adj) >= 3 for adj in welded.vertex_faces)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_topology.py -v`

Expected: FAIL with import error for `eval.mesh_io`

- [ ] **Step 3: Write minimal implementation**

```python
# eval/tolerances.py
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Tolerances:
    weld: float = 1e-9
    contact: float = 1e-8
    height: float = 1e-10
    cluster_scale: float = 2.0


def bounding_box_diagonal(vertices: np.ndarray) -> float:
    extent = vertices.max(axis=0) - vertices.min(axis=0)
    return float(np.linalg.norm(extent))


def scaled_tolerances(vertices: np.ndarray, tolerances: Tolerances | None = None) -> dict:
    tol = tolerances or Tolerances()
    diag = bounding_box_diagonal(vertices)
    return {
        "diag": diag,
        "weld": tol.weld * diag,
        "contact": tol.contact * diag,
        "height": tol.height * diag,
        "cluster_scale": tol.cluster_scale,
        "raw": tol,
    }
```

```python
# eval/mesh_io.py
import numpy as np
from stl import mesh


def load_triangles(path: str) -> np.ndarray:
    loaded = mesh.Mesh.from_file(path)
    triangles = np.asarray(loaded.vectors, dtype=np.float64)
    if triangles.size == 0:
        raise ValueError("empty mesh")
    return triangles
```

```python
# eval/topology.py
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class WeldedMesh:
    vertices: np.ndarray
    faces: np.ndarray
    edges: np.ndarray
    edge_faces: np.ndarray
    vertex_faces: list
    face_neighbors: list


def weld_mesh(triangles: np.ndarray, weld_tol: float) -> WeldedMesh:
    raw = triangles.reshape(-1, 3)
    keys = np.round(raw / weld_tol).astype(np.int64)
    unique_keys, inverse = np.unique(keys, axis=0, return_inverse=True)
    vertices = np.zeros((unique_keys.shape[0], 3), dtype=np.float64)
    counts = np.zeros(unique_keys.shape[0], dtype=np.int64)
    for i, idx in enumerate(inverse):
        vertices[idx] += raw[i]
        counts[idx] += 1
    vertices /= counts[:, None]

    faces = inverse.reshape(-1, 3).astype(np.int32)
    areas = np.linalg.norm(np.cross(vertices[faces[:, 1]] - vertices[faces[:, 0]],
                                    vertices[faces[:, 2]] - vertices[faces[:, 0]]), axis=1)
    if np.any(areas <= weld_tol * weld_tol):
        raise ValueError("degenerate faces after welding")

    edge_map = {}
    for fi, face in enumerate(faces):
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edge_map.setdefault(key, []).append(fi)

    edges = []
    edge_faces = []
    for key, adj in edge_map.items():
        edges.append(key)
        if len(adj) == 1:
            edge_faces.append([adj[0], -1])
        else:
            edge_faces.append(adj[:2] if len(adj) == 2 else [adj[0], adj[1]])

    vertex_faces = [[] for _ in range(vertices.shape[0])]
    for fi, face in enumerate(faces):
        for vi in face:
            vertex_faces[int(vi)].append(fi)

    face_neighbors = [[] for _ in range(faces.shape[0])]
    for adj in edge_map.values():
        if len(adj) == 2:
            face_neighbors[adj[0]].append(adj[1])
            face_neighbors[adj[1]].append(adj[0])

    return WeldedMesh(
        vertices=vertices,
        faces=faces,
        edges=np.asarray(edges, dtype=np.int32),
        edge_faces=np.asarray(edge_faces, dtype=np.int32),
        vertex_faces=vertex_faces,
        face_neighbors=face_neighbors,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_topology.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/mesh_io.py eval/topology.py eval/tolerances.py tests/helpers.py tests/test_topology.py
git commit -m "feat: load STLs and weld mesh topology"
```

---

### Task 4: Geometry preconditions

**Files:**
- Create: `eval/geometry.py`
- Create: `tests/test_geometry.py`

**Interfaces:**
- Consumes: `WeldedMesh`, `load_triangles`, `mesh_radial`, `write_stl`
- Produces:
  - `mass_properties(triangles) -> tuple[float, np.ndarray]` volume and COM
  - `is_watertight_manifold(mesh: WeldedMesh) -> bool`
  - `is_convex(mesh: WeldedMesh, contact_tol: float) -> bool`
  - `face_normals(mesh: WeldedMesh) -> np.ndarray` outward unit normals

- [ ] **Step 1: Write the failing test**

```python
# tests/test_geometry.py
import numpy as np
from bodies.mesh_radial import mesh_radial, write_stl
from eval.geometry import face_normals, is_convex, is_watertight_manifold, mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import cube_triangles, write_cube


def test_cube_mass_convex_watertight(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    volume, com = mass_properties(triangles)
    assert abs(volume - 8.0) < 1e-6
    assert np.allclose(com, 0.0, atol=1e-6)
    welded = weld_mesh(triangles, 1e-9)
    assert is_watertight_manifold(welded)
    assert is_convex(welded, contact_tol=1e-8)
    normals = face_normals(welded)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1.0)


def test_open_mesh_is_not_watertight():
    triangles = cube_triangles()[:-1]
    welded = weld_mesh(triangles, 1e-9)
    assert not is_watertight_manifold(welded)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_geometry.py -v`

Expected: FAIL with import error for `eval.geometry`

- [ ] **Step 3: Write minimal implementation**

```python
# eval/geometry.py
import numpy as np
from stl import mesh as stl_mesh


def mass_properties(triangles: np.ndarray):
    data = np.zeros(triangles.shape[0], dtype=stl_mesh.Mesh.dtype)
    data["vectors"] = triangles
    volume, cog, _inertia = stl_mesh.Mesh(data, remove_empty_areas=False).get_mass_properties()
    volume = float(volume)
    com = np.asarray(cog, dtype=np.float64)
    if not np.isfinite(volume) or volume == 0.0 or not np.all(np.isfinite(com)):
        raise ValueError("could not compute volume or COM")
    return abs(volume), com


def face_normals(welded) -> np.ndarray:
    v = welded.vertices
    f = welded.faces
    normals = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / lengths
    volume_sign, com = mass_properties(v[f])
    inward = np.sum(normals * (com - v[f[:, 0]]), axis=1)
    normals[inward > 0] *= -1.0
    return normals


def is_watertight_manifold(welded) -> bool:
    if welded.edge_faces.shape[0] == 0:
        return False
    if np.any(welded.edge_faces < 0):
        return False
    counts = {}
    for face in welded.faces:
        for a, b in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            key = (int(min(a, b)), int(max(a, b)))
            counts[key] = counts.get(key, 0) + 1
    return all(c == 2 for c in counts.values())


def is_convex(welded, contact_tol: float) -> bool:
    normals = face_normals(welded)
    v = welded.vertices
    for i, face in enumerate(welded.faces):
        origin = v[face[0]]
        signed = (v - origin) @ normals[i]
        if np.any(signed > contact_tol):
            return False
    return True
```

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_geometry.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/geometry.py tests/test_geometry.py
git commit -m "feat: check watertightness, convexity, volume, and COM"
```

---

### Task 5: Contact detection

**Files:**
- Create: `eval/contacts.py`
- Create: `tests/test_contacts.py`

**Interfaces:**
- Consumes: `WeldedMesh`, `face_normals`, COM
- Produces:
  - `Contact` dataclass: `kind: str` (`face`/`edge`/`vertex`), `index: int`, `point: np.ndarray`, `normal: np.ndarray`, `degenerate: bool`
  - `find_contacts(welded, com, contact_tol) -> list[Contact]`

Detection rules:

- Face: COM is on the inward side of the supporting plane and the orthogonal projection of the COM lies in the closed triangle.
- Edge: COM projection onto the edge line lies on the closed segment, and `V - COM` lies in the outward wedge of the two adjacent face normals after removing the edge direction.
- Vertex: `V - COM` lies in the cone of outward incident face normals.
- Mark degenerate when a projection is within `contact_tol` of a triangle edge or segment endpoint.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_contacts.py
from eval.contacts import find_contacts
from eval.geometry import mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import write_cube


def test_cube_has_face_edge_and_vertex_contacts(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    contacts = find_contacts(welded, com, contact_tol=1e-8)
    kinds = {c.kind for c in contacts}
    assert "face" in kinds
    assert sum(c.kind == "face" for c in contacts) == 6
    assert sum(c.kind == "vertex" for c in contacts) == 8
    assert sum(c.kind == "edge" for c in contacts) == 12
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_contacts.py -v`

Expected: FAIL with import error for `eval.contacts`

- [ ] **Step 3: Write minimal implementation**

```python
# eval/contacts.py
from dataclasses import dataclass
import numpy as np
from eval.geometry import face_normals


@dataclass
class Contact:
    kind: str
    index: int
    point: np.ndarray
    normal: np.ndarray
    degenerate: bool


def _unit(v):
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


def _point_in_triangle(p, a, b, c, tol):
    v0 = c - a
    v1 = b - a
    v2 = p - a
    dot00 = np.dot(v0, v0)
    dot01 = np.dot(v0, v1)
    dot02 = np.dot(v0, v2)
    dot11 = np.dot(v1, v1)
    dot12 = np.dot(v1, v2)
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-18:
        return False, False
    u = (dot11 * dot02 - dot01 * dot12) / denom
    v = (dot00 * dot12 - dot01 * dot02) / denom
    inside = (u >= -tol) and (v >= -tol) and (u + v <= 1 + tol)
    degenerate = inside and (abs(u) <= tol or abs(v) <= tol or abs(u + v - 1) <= tol)
    return inside, degenerate


def find_contacts(welded, com, contact_tol: float):
    normals = face_normals(welded)
    verts = welded.vertices
    contacts = []

    for i, face in enumerate(welded.faces):
        n = normals[i]
        a, b, c = verts[face]
        signed = np.dot(com - a, n)
        if signed > contact_tol:
            continue
        proj = com - signed * n
        inside, degenerate = _point_in_triangle(proj, a, b, c, contact_tol)
        if inside:
            contacts.append(Contact("face", i, proj, n, degenerate))

    for ei, (ia, ib) in enumerate(welded.edges):
        f0, f1 = welded.edge_faces[ei]
        if f0 < 0 or f1 < 0:
            continue
        a = verts[ia]
        b = verts[ib]
        edge = b - a
        length = np.linalg.norm(edge)
        u = edge / length
        t = np.dot(com - a, u)
        if t < -contact_tol or t > length + contact_tol:
            continue
        t_clamped = min(max(t, 0.0), length)
        point = a + t_clamped * u
        n0 = normals[f0]
        n1 = normals[f1]
        n0p = _unit(n0 - np.dot(n0, u) * u)
        n1p = _unit(n1 - np.dot(n1, u) * u)
        direction = point - com
        direction = direction - np.dot(direction, u) * u
        if np.linalg.norm(direction) <= contact_tol:
            continue
        d = _unit(direction)
        # d must lie in the cone of the two outward perpendicular normals
        cross01 = np.dot(np.cross(n0p, n1p), u)
        if cross01 < 0:
            n0p, n1p = n1p, n0p
        in_wedge = np.dot(np.cross(n0p, d), u) >= -contact_tol and np.dot(np.cross(d, n1p), u) >= -contact_tol
        if in_wedge:
            degenerate = t <= contact_tol or t >= length - contact_tol
            contacts.append(Contact("edge", ei, point, d, degenerate))

    for vi, incident in enumerate(welded.vertex_faces):
        if not incident:
            continue
        point = verts[vi]
        direction = point - com
        if np.linalg.norm(direction) <= contact_tol:
            continue
        d = _unit(direction)
        ns = np.stack([normals[fi] for fi in incident], axis=0)
        gram = ns @ ns.T
        rhs = ns @ d
        try:
            lambdas = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        residual = np.linalg.norm(ns.T @ lambdas - d)
        if residual <= 10 * contact_tol and np.all(lambdas >= -contact_tol):
            contacts.append(Contact("vertex", vi, point.copy(), d, False))

    return contacts
```

If the cube test does not get 12 edges and 8 vertices, print contact kinds and fix the wedge/cone predicates before changing the expected counts. Cube COM is at the origin, so all 6 faces, 12 edges, and 8 vertices are true contacts.

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_contacts.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/contacts.py tests/test_contacts.py
git commit -m "feat: detect face, edge, and vertex equilibrium contacts"
```

---

### Task 6: Classification and clustering

**Files:**
- Create: `eval/classify.py`
- Create: `eval/cluster.py`
- Create: `tests/test_classify_cluster.py`

**Interfaces:**
- Consumes: `Contact`, `WeldedMesh`, COM, height tolerance, cluster scale
- Produces:
  - `com_height(contact, com) -> float`
  - `classify_contacts(contacts, welded, com, height_tol) -> list[str]` with values `stable`/`unstable`/`saddle`
  - `cluster_contacts(contacts, types, welded, cluster_radius) -> list[dict]`
  - cluster dict keys: `type`, `mixed`, `representative`, `member_count`, `height`, `member_indices`

Neighbor rule for raw contacts: two contacts are neighbors if their mesh entities share a vertex.

Cluster representative: member whose contact point is closest to the cluster centroid.

Cluster neighbors: clusters whose members share a mesh edge or vertex.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_classify_cluster.py
from eval.classify import classify_contacts
from eval.cluster import cluster_contacts
from eval.contacts import find_contacts
from eval.geometry import mass_properties
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh
from tests.helpers import write_cube


def test_cube_faces_stable_vertices_unstable(tmp_path):
    path = write_cube(tmp_path / "cube.stl", scale=1.0)
    triangles = load_triangles(str(path))
    _volume, com = mass_properties(triangles)
    welded = weld_mesh(triangles, 1e-9)
    contacts = find_contacts(welded, com, 1e-8)
    types = classify_contacts(contacts, welded, com, height_tol=1e-10)
    face_types = [t for c, t in zip(contacts, types) if c.kind == "face"]
    vertex_types = [t for c, t in zip(contacts, types) if c.kind == "vertex"]
    edge_types = [t for c, t in zip(contacts, types) if c.kind == "edge"]
    assert face_types == ["stable"] * 6
    assert vertex_types == ["unstable"] * 8
    assert edge_types == ["saddle"] * 12
    clusters = cluster_contacts(contacts, types, welded, cluster_radius=0.1, com=com, height_tol=1e-10)
    assert sum(c["type"] == "stable" for c in clusters) == 6
    assert sum(c["type"] == "unstable" for c in clusters) == 8
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_classify_cluster.py -v`

Expected: FAIL with import error for `eval.classify`

- [ ] **Step 3: Write minimal implementation**

```python
# eval/classify.py
import numpy as np


def com_height(contact, com) -> float:
    return float(abs(np.dot(com - contact.point, contact.normal)))


def _contact_vertices(contact, welded):
    if contact.kind == "face":
        return set(int(i) for i in welded.faces[contact.index])
    if contact.kind == "edge":
        return set(int(i) for i in welded.edges[contact.index])
    return {int(contact.index)}


def classify_contacts(contacts, welded, com, height_tol: float):
    heights = [com_height(c, com) for c in contacts]
    verts = [_contact_vertices(c, welded) for c in contacts]
    types = []
    for i, hi in enumerate(heights):
        neighbor_heights = [
            heights[j] for j in range(len(contacts))
            if i != j and verts[i] & verts[j]
        ]
        if not neighbor_heights:
            types.append("saddle")
            continue
        lower = all(hi <= nh + height_tol for nh in neighbor_heights)
        higher = all(hi >= nh - height_tol for nh in neighbor_heights)
        if lower and not higher:
            types.append("stable")
        elif higher and not lower:
            types.append("unstable")
        else:
            types.append("saddle")
    return types
```

```python
# eval/cluster.py
import numpy as np
from eval.classify import com_height, _contact_vertices


def cluster_contacts(contacts, types, welded, cluster_radius: float, com, height_tol: float):
    n = len(contacts)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if np.linalg.norm(contacts[i].point - contacts[j].point) <= cluster_radius:
                union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    clusters = []
    for members in groups.values():
        pts = np.stack([contacts[i].point for i in members], axis=0)
        centroid = pts.mean(axis=0)
        rep_local = int(np.argmin(np.linalg.norm(pts - centroid, axis=1)))
        rep_index = members[rep_local]
        kinds = {contacts[i].kind for i in members}
        verts = set()
        for i in members:
            verts |= _contact_vertices(contacts[i], welded)
        clusters.append({
            "mixed": len(kinds) > 1,
            "representative": contacts[rep_index].point.tolist(),
            "member_count": len(members),
            "height": com_height(contacts[rep_index], com),
            "member_indices": members,
            "rep_index": rep_index,
            "_verts": verts,
        })

    for i, cluster in enumerate(clusters):
        neighbor_heights = [
            other["height"] for j, other in enumerate(clusters)
            if i != j and cluster["_verts"] & other["_verts"]
        ]
        hi = cluster["height"]
        if not neighbor_heights:
            cluster["type"] = "saddle"
        else:
            lower = all(hi <= nh + height_tol for nh in neighbor_heights)
            higher = all(hi >= nh - height_tol for nh in neighbor_heights)
            if lower and not higher:
                cluster["type"] = "stable"
            elif higher and not lower:
                cluster["type"] = "unstable"
            else:
                cluster["type"] = "saddle"
        del cluster["_verts"]
        del cluster["rep_index"]
    return clusters


def median_edge_length(welded) -> float:
    lengths = np.linalg.norm(
        welded.vertices[welded.edges[:, 0]] - welded.vertices[welded.edges[:, 1]],
        axis=1,
    )
    return float(np.median(lengths))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_classify_cluster.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add eval/classify.py eval/cluster.py tests/test_classify_cluster.py
git commit -m "feat: classify and cluster equilibrium contacts"
```

---

### Task 7: Validator CLI and reports

**Files:**
- Create: `eval/report.py`
- Create: `eval/validator.py`
- Create: `tests/test_validator.py`

**Interfaces:**
- Consumes: all eval helpers
- Produces:
  - `validate_stl(path: str, tolerances: Tolerances | None = None) -> dict`
  - CLI: `python -m eval.validator path.stl [--json out.json] [--plot]`
  - report keys: `passed`, `reasons`, `convex`, `watertight`, `volume`, `com`, `raw_contacts`, `clustered_equilibria`, `tolerances`, `warnings`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_validator.py
from eval.validator import validate_stl
from tests.helpers import write_cube


def test_cube_fails_with_diagnostics(tmp_path):
    path = write_cube(tmp_path / "cube.stl")
    report = validate_stl(str(path))
    assert report["passed"] is False
    assert report["convex"] is True
    assert report["watertight"] is True
    assert report["volume"] > 0
    assert len(report["clustered_equilibria"]) > 2
    assert "reasons" in report


def test_missing_file_fails_without_crash():
    report = validate_stl("does-not-exist.stl")
    assert report["passed"] is False
    assert report["reasons"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_validator.py -v`

Expected: FAIL with import error for `eval.validator`

- [ ] **Step 3: Write minimal implementation**

```python
# eval/report.py
import json
from pathlib import Path


def write_json(path: str, report: dict) -> None:
    Path(path).write_text(json.dumps(report, indent=2), encoding="utf-8")


def summarize(report: dict) -> str:
    status = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"{status}: {report.get('path', '')}",
        f"convex={report.get('convex')} watertight={report.get('watertight')}",
        f"volume={report.get('volume')} com={report.get('com')}",
        f"clustered={len(report.get('clustered_equilibria') or [])}",
    ]
    for reason in report.get("reasons") or []:
        lines.append(f"reason: {reason}")
    for warning in report.get("warnings") or []:
        lines.append(f"warning: {warning}")
    return "\n".join(lines)
```

```python
# eval/validator.py
from __future__ import annotations

import argparse
from eval.cluster import cluster_contacts, median_edge_length
from eval.classify import classify_contacts
from eval.contacts import find_contacts
from eval.geometry import is_convex, is_watertight_manifold, mass_properties
from eval.mesh_io import load_triangles
from eval.report import summarize, write_json
from eval.tolerances import Tolerances, scaled_tolerances
from eval.topology import weld_mesh


def _empty_report(path, reason):
    return {
        "path": path,
        "passed": False,
        "reasons": [reason],
        "convex": None,
        "watertight": None,
        "volume": None,
        "com": None,
        "raw_contacts": [],
        "clustered_equilibria": [],
        "tolerances": None,
        "warnings": [],
    }


def validate_stl(path: str, tolerances: Tolerances | None = None) -> dict:
    try:
        triangles = load_triangles(path)
    except Exception as exc:
        return _empty_report(path, f"unreadable mesh: {exc}")

    try:
        volume, com = mass_properties(triangles)
    except Exception as exc:
        report = _empty_report(path, f"COM/volume failed: {exc}")
        return report

    prelim = scaled_tolerances(triangles.reshape(-1, 3), tolerances)
    try:
        welded = weld_mesh(triangles, prelim["weld"])
    except Exception as exc:
        report = _empty_report(path, f"welding failed: {exc}")
        report["volume"] = volume
        report["com"] = com.tolist()
        return report

    scaled = scaled_tolerances(welded.vertices, tolerances)
    watertight = is_watertight_manifold(welded)
    convex = is_convex(welded, scaled["contact"])
    reasons = []
    warnings = []
    if not watertight:
        reasons.append("mesh is not watertight or not 2-manifold")
    if not convex:
        reasons.append("mesh is not convex")

    raw_contacts = []
    clusters = []
    if watertight and convex:
        contacts = find_contacts(welded, com, scaled["contact"])
        types = classify_contacts(contacts, welded, com, scaled["height"])
        radius = scaled["cluster_scale"] * median_edge_length(welded)
        clusters = cluster_contacts(contacts, types, welded, radius, com, scaled["height"])
        raw_contacts = [
            {
                "kind": c.kind,
                "index": c.index,
                "point": c.point.tolist(),
                "degenerate": c.degenerate,
                "type": t,
            }
            for c, t in zip(contacts, types)
        ]
        n_stable = sum(c["type"] == "stable" for c in clusters)
        n_unstable = sum(c["type"] == "unstable" for c in clusters)
        n_saddle = sum(c["type"] == "saddle" for c in clusters)
        if not (n_stable == 1 and n_unstable == 1):
            reasons.append(
                f"clustered equilibria are S={n_stable} U={n_unstable}, need S=1 U=1"
            )
        if n_stable - n_saddle + n_unstable != 2:
            warnings.append(
                f"Poincare-Hopf checksum S - saddles + U = {n_stable - n_saddle + n_unstable}, expected 2"
            )
        scaled["cluster_radius"] = radius

    report = {
        "path": path,
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "convex": convex,
        "watertight": watertight,
        "volume": volume,
        "com": com.tolist(),
        "raw_contacts": raw_contacts,
        "clustered_equilibria": clusters,
        "tolerances": {
            "weld": scaled["weld"],
            "contact": scaled["contact"],
            "height": scaled["height"],
            "cluster_scale": scaled["cluster_scale"],
            "cluster_radius": scaled.get("cluster_radius"),
        },
        "warnings": warnings,
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stl_path")
    parser.add_argument("--json")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    report = validate_stl(args.stl_path)
    print(summarize(report))
    if args.json:
        write_json(args.json, report)
    if args.plot:
        _plot(args.stl_path, report)


def _plot(stl_path, report):
    import plotly.graph_objects as go
    from eval.mesh_io import load_triangles
    triangles = load_triangles(stl_path)
    verts = triangles.reshape(-1, 3)
    fig = go.Figure(data=[go.Scatter3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2], mode="markers")])
    fig.show()


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_validator.py tests/test_contacts.py tests/test_classify_cluster.py -v`

Expected: PASS

Also run: `..\gomboc_venv\Scripts\python.exe -m eval.validator eval/stl/Cube.stl`

Expected: text summary starting with `FAIL`

- [ ] **Step 5: Commit**

```bash
git add eval/report.py eval/validator.py tests/test_validator.py
git commit -m "feat: add STL validator CLI with JSON diagnostics"
```

---

### Task 8: Várkonyi–Domokos formula

**Files:**
- Create: `bodies/varkonyi_domokos.py`
- Create: `tests/test_varkonyi_domokos.py`

**Interfaces:**
- Consumes: plan coordinate convention
- Produces:
  - `f_map(phi, c)`
  - `delta_r(theta, phi, c)`
  - `radius(theta, phi, c, d)`
  - `singular_points_are_poles_only(c, d, n_polar=64, n_azimuth=128) -> bool`

Formulas from Várkonyi–Domokos 2006, equations (1)–(8):

\[
f(\varphi,c)=\pi\left(\frac{e^{\varphi/(\pi c)+1/(2c)}-1}{e^{1/c}-1}-\frac12\right)
\]

\[
f_1=\sin(f(\varphi,c)),\quad f_2=-f_1(-\varphi,c)
\]

\[
a=\frac{1}{1+\tan^2\theta\cdot\cos^2(f(\varphi,c))/\cos^2(f(-\varphi,c))}
\]

\[
\Delta R=a f_1+(1-a)f_2 \quad(|\varphi|<\pi/2),\quad \Delta R(\pi/2)=1,\quad \Delta R(-\pi/2)=-1
\]

\[
R=1+d\Delta R
\]

- [ ] **Step 1: Write the failing test**

```python
# tests/test_varkonyi_domokos.py
import numpy as np
from bodies.varkonyi_domokos import delta_r, f_map, radius


def test_poles_and_symmetry():
    c = 0.275
    assert abs(delta_r(np.array([0.0]), np.array([0.5 * np.pi]), c)[0] - 1.0) < 1e-12
    assert abs(delta_r(np.array([0.0]), np.array([-0.5 * np.pi]), c)[0] + 1.0) < 1e-12
    phi = np.array([0.0])
    assert abs(f_map(phi, c)[0]) < 1e-12
    r_n = radius(np.array([0.0]), np.array([0.5 * np.pi]), c, 5e-5)[0]
    r_s = radius(np.array([0.0]), np.array([-0.5 * np.pi]), c, 5e-5)[0]
    assert r_n > 1.0
    assert r_s < 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_varkonyi_domokos.py -v`

Expected: FAIL with import error for `bodies.varkonyi_domokos`

- [ ] **Step 3: Write minimal implementation**

```python
# bodies/varkonyi_domokos.py
import numpy as np


def f_map(phi, c):
    phi = np.asarray(phi, dtype=np.float64)
    expo = np.exp(phi / (np.pi * c) + 1.0 / (2.0 * c))
    return np.pi * ((expo - 1.0) / (np.exp(1.0 / c) - 1.0) - 0.5)


def delta_r(theta, phi, c):
    theta = np.asarray(theta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    out = np.empty(np.broadcast(theta, phi).shape, dtype=np.float64)
    theta_b, phi_b = np.broadcast_arrays(theta, phi)
    pole_n = np.isclose(phi_b, 0.5 * np.pi)
    pole_s = np.isclose(phi_b, -0.5 * np.pi)
    mid = ~(pole_n | pole_s)
    out[pole_n] = 1.0
    out[pole_s] = -1.0
    if np.any(mid):
        fp = f_map(phi_b[mid], c)
        fm = f_map(-phi_b[mid], c)
        f1 = np.sin(fp)
        f2 = -np.sin(fm)
        tan2 = np.tan(theta_b[mid]) ** 2
        a = 1.0 / (1.0 + tan2 * (np.cos(fp) ** 2) / (np.cos(fm) ** 2))
        out[mid] = a * f1 + (1.0 - a) * f2
    return out


def radius(theta, phi, c, d):
    return 1.0 + d * delta_r(theta, phi, c)


def singular_points_are_poles_only(c, d, n_polar=64, n_azimuth=128) -> bool:
    phi = np.linspace(-0.5 * np.pi + 1e-3, 0.5 * np.pi - 1e-3, n_polar)
    theta = np.linspace(0.0, 2.0 * np.pi, n_azimuth, endpoint=False)
    tt, pp = np.meshgrid(theta, phi)
    dphi = 1e-5
    dth = 1e-5
    r = radius(tt, pp, c, d)
    r_p = radius(tt, pp + dphi, c, d)
    r_m = radius(tt, pp - dphi, c, d)
    r_tp = radius(tt + dth, pp, c, d)
    r_tm = radius(tt - dth, pp, c, d)
    grad = np.hypot((r_p - r_m) / (2 * dphi), (r_tp - r_tm) / (2 * dth))
    return bool(np.all(grad > 1e-8 * d))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_varkonyi_domokos.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add bodies/varkonyi_domokos.py tests/test_varkonyi_domokos.py
git commit -m "feat: implement Várkonyi-Domokos radial formula"
```

---

### Task 9: COM calibration

**Files:**
- Create: `bodies/calibrate.py`
- Create: `tests/test_calibrate.py`

**Interfaces:**
- Consumes: `radius`, `mesh_radial`, `write_stl`, `mass_properties`, `is_convex`, `weld_mesh`, `load_triangles`
- Produces:
  - `mesh_com(c, d, n_polar, n_azimuth) -> np.ndarray`
  - `calibrate_parameters(n_polar=64, n_azimuth=128) -> dict` with keys `c`, `d`, `com`, `convex`, `history`

Search:

1. Start `d = 5e-5`.
2. For current `d`, evaluate COM at `c=0.275`. Then binary/scalar search `c` in `(0.1, 1.0)` using the z-component of COM, because the construction puts COM on the polar axis by symmetry. If `abs(com_x)` or `abs(com_y)` exceeds `1e-8`, record that symmetry failed.
3. Accept when `||com|| <= 1e-8` and the mesh is convex.
4. Otherwise halve `d` until `d < 1e-6`, then fail.

Use 40 bisection iterations on `c`. If COM_z changes sign between 0.1 and 1.0, bisect; otherwise scan 17 values and pick the smallest `||com||`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_calibrate.py
from bodies.calibrate import calibrate_parameters, mesh_com


def test_mesh_com_near_origin_for_sphere_like_small_d():
    com = mesh_com(c=0.275, d=0.0, n_polar=16, n_azimuth=32)
    assert abs(com[0]) < 1e-9
    assert abs(com[1]) < 1e-9
    assert abs(com[2]) < 1e-9


def test_calibrate_returns_history():
    result = calibrate_parameters(n_polar=16, n_azimuth=32)
    assert "history" in result
    assert len(result["history"]) >= 1
    assert "c" in result and "d" in result
```

The second test uses a coarse grid so it stays fast. It does not require the 1e-8 COM target; Task 10 does that at calibration resolution.

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_calibrate.py -v`

Expected: FAIL with import error for `bodies.calibrate`

- [ ] **Step 3: Write minimal implementation**

```python
# bodies/calibrate.py
import numpy as np
from bodies.mesh_radial import mesh_radial
from bodies.varkonyi_domokos import radius
from eval.geometry import is_convex, mass_properties
from eval.topology import weld_mesh


def mesh_com(c, d, n_polar, n_azimuth):
    def radius_fn(theta, phi):
        return radius(theta, phi, c, d)

    vertices, faces = mesh_radial(radius_fn, n_polar, n_azimuth)
    triangles = vertices[faces]
    _volume, com = mass_properties(triangles)
    return com


def _mesh_convex(c, d, n_polar, n_azimuth) -> bool:
    def radius_fn(theta, phi):
        return radius(theta, phi, c, d)

    vertices, faces = mesh_radial(radius_fn, n_polar, n_azimuth)
    welded = weld_mesh(vertices[faces], 1e-9 * 4.0)
    return is_convex(welded, 1e-8 * 4.0)


def _search_c(d, n_polar, n_azimuth):
    history = []

    def eval_c(c):
        com = mesh_com(c, d, n_polar, n_azimuth)
        history.append({"c": float(c), "d": float(d), "com": com.tolist()})
        return com

    c_lo, c_hi = 0.1, 1.0
    com_lo = eval_c(c_lo)
    com_hi = eval_c(c_hi)
    best_c = 0.275
    best_com = eval_c(best_c)
    if com_lo[2] == 0 or com_lo[2] * com_hi[2] < 0:
        lo, hi = c_lo, c_hi
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            com_mid = eval_c(mid)
            if abs(com_mid[2]) < abs(best_com[2]):
                best_c, best_com = mid, com_mid
            if com_lo[2] * com_mid[2] <= 0:
                hi = mid
                com_hi = com_mid
            else:
                lo = mid
                com_lo = com_mid
    else:
        for c in np.linspace(0.1, 1.0, 17):
            com = eval_c(c)
            if np.linalg.norm(com) < np.linalg.norm(best_com):
                best_c, best_com = float(c), com
    return best_c, best_com, history


def calibrate_parameters(n_polar=64, n_azimuth=128):
    d = 5e-5
    history = []
    last = None
    while d >= 1e-6:
        c, com, local = _search_c(d, n_polar, n_azimuth)
        history.extend(local)
        convex = _mesh_convex(c, d, n_polar, n_azimuth)
        last = {"c": c, "d": d, "com": com.tolist(), "convex": convex, "history": history}
        if np.linalg.norm(com) <= 1e-8 and convex:
            return last
        d *= 0.5
    last["failed"] = True
    last["reason"] = "COM centering or convexity did not converge down to d=1e-6"
    return last
```

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_calibrate.py -v`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add bodies/calibrate.py tests/test_calibrate.py
git commit -m "feat: calibrate Várkonyi-Domokos parameters from mesh COM"
```

---

### Task 10: Evaluation runner

**Files:**
- Create: `eval/run_eval.py`
- Create: `tests/test_run_eval.py`
- Modify: `README.md`

**Interfaces:**
- Consumes: `validate_stl`, `mesh_radial`, `write_stl`, `calibrate_parameters`, `radius`
- Produces: CLI `python -m eval.run_eval` that writes `eval/reports/summary.json`

Evaluation order:

1. Cube and `eval/stl/right_triangular_pyramid.stl` must fail with more than two clustered equilibria.
2. Sphere mesh with \(F=1\) at the calibration resolution must not pass as a unique stable/unstable pair.
3. Reconstruct Várkonyi–Domokos, resolution sweep, validate.
4. Measure `eval/stl/gomboc_binary.stl` and `eval/stl/failed_gomboc_attempt.stl`. Do not require a particular pass/fail.

Resolution sweep for the reconstructed body: start 64×128, double until clustered S and U counts stay unchanged across two successive doublings, max 512×1024. If they never stabilize, evaluation fails with a resolution diagnostic.

If the reconstructed body fails, write the investigation order into the summary: formula implementation, COM centering, mesh resolution, welding and topology, equilibrium tolerances.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_run_eval.py
from eval.run_eval import evaluate_controls


def test_controls_fail_as_required(tmp_path):
    result = evaluate_controls(tmp_path, n_polar=16, n_azimuth=32)
    assert result["cube"]["passed"] is False
    assert result["pyramid"]["passed"] is False
    assert result["sphere"]["passed"] is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_run_eval.py -v`

Expected: FAIL with import error for `eval.run_eval`

- [ ] **Step 3: Write minimal implementation**

```python
# eval/run_eval.py
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from bodies.calibrate import calibrate_parameters
from bodies.mesh_radial import mesh_radial, write_stl
from bodies.varkonyi_domokos import radius, singular_points_are_poles_only
from eval.report import summarize, write_json
from eval.validator import validate_stl

ROOT = Path(__file__).resolve().parents[1]


def _write_cube(path, scale=1.0):
    s = float(scale)
    vertices = np.array([
        [-s, -s, -s], [s, -s, -s], [s, s, -s], [-s, s, -s],
        [-s, -s, s], [s, -s, s], [s, s, s], [-s, s, s],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [3, 7, 6], [3, 6, 2],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int32)
    write_stl(str(path), vertices, faces)
    return path


def _write_radial(path, radius_fn, n_polar, n_azimuth):
    vertices, faces = mesh_radial(radius_fn, n_polar, n_azimuth)
    write_stl(str(path), vertices, faces)
    return path


def evaluate_controls(work_dir, n_polar=64, n_azimuth=128):
    work = Path(work_dir)
    cube_path = _write_cube(work / "cube.stl")
    sphere_path = _write_radial(work / "sphere.stl", lambda th, ph: np.ones_like(th), n_polar, n_azimuth)
    pyramid = validate_stl(str(ROOT / "eval/stl/right_triangular_pyramid.stl"))
    sphere = validate_stl(str(sphere_path))
    sphere["resolution"] = {"n_polar": n_polar, "n_azimuth": n_azimuth}
    return {
        "cube": validate_stl(str(cube_path)),
        "pyramid": pyramid,
        "sphere": sphere,
    }


def _counts(report):
    clusters = report.get("clustered_equilibria") or []
    s = sum(c["type"] == "stable" for c in clusters)
    u = sum(c["type"] == "unstable" for c in clusters)
    return s, u


def evaluate_reconstructed(work_dir):
    work = Path(work_dir)
    n_polar, n_azimuth = 64, 128
    history = []
    prev = None
    stable_pair = None
    while True:
        calib = calibrate_parameters(n_polar, n_azimuth)
        def radius_fn(theta, phi, c=calib["c"], d=calib["d"]):
            return radius(theta, phi, c, d)
        stl_path = _write_radial(work / f"vd_{n_polar}_{n_azimuth}.stl", radius_fn, n_polar, n_azimuth)
        report = validate_stl(str(stl_path))
        report["resolution"] = {"n_polar": n_polar, "n_azimuth": n_azimuth}
        poles_only = singular_points_are_poles_only(calib["c"], calib["d"], n_polar, n_azimuth)
        counts = _counts(report)
        history.append({
            "n_polar": n_polar,
            "n_azimuth": n_azimuth,
            "calib": calib,
            "counts": counts,
            "passed": report["passed"],
            "singular_points_are_poles_only": poles_only,
        })
        if prev is not None and counts == prev:
            if stable_pair == counts:
                return {"passed": report["passed"], "history": history, "report": report, "calib": calib}
            stable_pair = counts
        else:
            stable_pair = None
        prev = counts
        if n_polar >= 512:
            return {
                "passed": False,
                "reason": "resolution sweep did not stabilize",
                "history": history,
                "report": report,
                "calib": calib,
            }
        n_polar *= 2
        n_azimuth *= 2


def main():
    reports = ROOT / "eval/reports"
    reports.mkdir(exist_ok=True)
    work = ROOT / "bodies/stl"
    work.mkdir(exist_ok=True)
    controls = evaluate_controls(work)
    reconstructed = evaluate_reconstructed(work)
    measured = {
        "gomboc_binary": validate_stl(str(ROOT / "eval/stl/gomboc_binary.stl")),
        "failed_attempt": validate_stl(str(ROOT / "eval/stl/failed_gomboc_attempt.stl")),
    }
    summary = {
        "controls": {k: {"passed": v["passed"], "reasons": v["reasons"]} for k, v in controls.items()},
        "reconstructed": reconstructed,
        "measured": {k: {"passed": v["passed"], "reasons": v["reasons"]} for k, v in measured.items()},
        "investigation_order": [
            "formula implementation",
            "COM centering",
            "mesh resolution",
            "welding and topology",
            "equilibrium tolerances",
        ],
    }
    write_json(str(reports / "summary.json"), summary)
    lines = []
    for name, report in controls.items():
        lines.append(summarize(report))
        write_json(str(reports / f"{name}.json"), report)
        (reports / f"{name}.txt").write_text(summarize(report), encoding="utf-8")
    recon_report = reconstructed.get("report") or {"passed": False, "reasons": [reconstructed.get("reason", "missing report")]}
    lines.append(summarize(recon_report))
    write_json(str(reports / "reconstructed.json"), recon_report)
    (reports / "reconstructed.txt").write_text(summarize(recon_report), encoding="utf-8")
    for name, report in measured.items():
        lines.append(summarize(report))
        write_json(str(reports / f"{name}.json"), report)
        (reports / f"{name}.txt").write_text(summarize(report), encoding="utf-8")
    (reports / "summary.txt").write_text("\n\n".join(lines), encoding="utf-8")
    print("\n\n".join(lines))


if __name__ == "__main__":
    main()
```

README addition:

```markdown
## Validator

From the repo root, using the project venv:

`..\gomboc_venv\Scripts\python.exe -m eval.validator eval\stl\Cube.stl`

Full evaluation:

`..\gomboc_venv\Scripts\python.exe -m eval.run_eval`
```

- [ ] **Step 4: Run tests and the evaluation**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests -v`

Expected: PASS

Run: `..\gomboc_venv\Scripts\python.exe -m eval.run_eval`

Expected: writes `eval/reports/summary.json`. Cube, pyramid, and sphere fail. Reconstructed body result is recorded honestly. If it fails, follow the investigation order in the spec before changing pass criteria.

- [ ] **Step 5: Commit**

```bash
git add eval/run_eval.py tests/test_run_eval.py README.md
git commit -m "feat: evaluate controls and reconstructed Várkonyi-Domokos body"
```

---

### Task 11: Sloan formulas after the validator is trusted

**Files:**
- Create: `bodies/sloan.py`
- Create: `tests/test_sloan.py`
- Modify: `eval/run_eval.py`

**Interfaces:**
- Consumes: mesher and validator
- Produces:
  - `sloan1_radius(theta, phi_inclination, beta)`
  - `sloan2_radius(theta, phi_inclination, beta)`
  - wrappers that accept the plan latitude convention

Sloan uses inclination \(\varphi_s \in [0, \pi]\) from the \(+z\) axis:

\[
r^4 = 1 + 4\beta\sin\varphi_s\cos(\theta - 5\varphi_s)
\]

\[
r^4 = 1 + 4\beta\sin\varphi_s\cos\left(\theta - \frac{3\pi}{2}(\cos\varphi_s - \cos^3\varphi_s/3)\right)
\]

Convert with \(\varphi_s = \pi/2 - \varphi\). Start from \(\beta=0.15\) and \(\beta=0.17\). If the mesh is not convex, halve \(\beta\) until convex or \(\beta < 10^{-3}\). Record results. Do not treat a pass as independent proof of the paper.

Only start this task after Task 10 has produced a trusted validator on cube/pyramid/sphere and a recorded reconstructed-body result.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sloan.py
import numpy as np
from bodies.sloan import sloan1_radius_latitude


def test_sloan1_radius_is_positive_and_near_one_for_small_beta():
    theta = np.array([0.0, 1.0])
    phi = np.array([0.0, 0.2])
    r = sloan1_radius_latitude(theta, phi, beta=0.05)
    assert np.all(r > 0)
    assert np.all(np.abs(r - 1.0) < 0.2)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_sloan.py -v`

Expected: FAIL with import error for `bodies.sloan`

- [ ] **Step 3: Write minimal implementation**

```python
# bodies/sloan.py
import numpy as np


def sloan1_radius(theta, phi_s, beta):
    r4 = 1.0 + 4.0 * beta * np.sin(phi_s) * np.cos(theta - 5.0 * phi_s)
    return np.power(r4, 0.25)


def sloan2_radius(theta, phi_s, beta):
    phase = 1.5 * np.pi * (np.cos(phi_s) - (np.cos(phi_s) ** 3) / 3.0)
    r4 = 1.0 + 4.0 * beta * np.sin(phi_s) * np.cos(theta - phase)
    return np.power(r4, 0.25)


def sloan1_radius_latitude(theta, phi, beta):
    return sloan1_radius(theta, 0.5 * np.pi - phi, beta)


def sloan2_radius_latitude(theta, phi, beta):
    return sloan2_radius(theta, 0.5 * np.pi - phi, beta)
```

Add this function to `eval/run_eval.py` and import the Sloan wrappers:

```python
from bodies.sloan import sloan1_radius_latitude, sloan2_radius_latitude
from eval.geometry import is_convex
from eval.mesh_io import load_triangles
from eval.topology import weld_mesh


def _convex_beta(radius_latitude, beta0, work, name, n_polar=64, n_azimuth=128):
    beta = float(beta0)
    history = []
    while beta >= 1e-3:
        def radius_fn(theta, phi, beta=beta):
            return radius_latitude(theta, phi, beta)
        path = _write_radial(work / f"{name}_{beta:.5f}.stl", radius_fn, n_polar, n_azimuth)
        triangles = load_triangles(str(path))
        welded = weld_mesh(triangles, 1e-9 * 4.0)
        convex = is_convex(welded, 1e-8 * 4.0)
        report = validate_stl(str(path))
        report["resolution"] = {"n_polar": n_polar, "n_azimuth": n_azimuth}
        history.append({"beta": beta, "convex": convex, "passed": report["passed"]})
        if convex:
            return {"beta": beta, "convex": True, "report": report, "history": history}
        beta *= 0.5
    return {"beta": beta, "convex": False, "report": report, "history": history, "failed": True}


def evaluate_sloan(work_dir):
    work = Path(work_dir)
    return {
        "sloan1": _convex_beta(sloan1_radius_latitude, 0.15, work, "sloan1"),
        "sloan2": _convex_beta(sloan2_radius_latitude, 0.17, work, "sloan2"),
    }
```

In `main`, after `reconstructed = evaluate_reconstructed(work)`, add:

```python
    sloan = evaluate_sloan(work)
    summary["sloan"] = {
        name: {
            "beta": item["beta"],
            "convex": item["convex"],
            "passed": item["report"]["passed"],
            "reasons": item["report"]["reasons"],
        }
        for name, item in sloan.items()
    }
```

Also write `eval/reports/sloan1.json` and `eval/reports/sloan2.json` from `item["report"]`. Do not change the pass condition if Sloan fails.

- [ ] **Step 4: Run test to verify it passes**

Run: `..\gomboc_venv\Scripts\python.exe -m pytest tests/test_sloan.py -v`

Expected: PASS

Run: `..\gomboc_venv\Scripts\python.exe -m eval.run_eval`

Expected: `eval/reports/summary.json` contains a `sloan` section with measured pass/fail and convexity.

- [ ] **Step 5: Commit**

```bash
git add bodies/sloan.py tests/test_sloan.py eval/run_eval.py
git commit -m "feat: measure Sloan analytic bodies with the STL validator"
```

---

## Self-review notes for the implementer

- Spec reconstruction, meshing, validator, evaluation, error handling, and later Sloan suite each have a task.
- Optional plot exists as `--plot` and is not required for pass/fail.
- If cube contact counts fail, debug Task 5 before continuing.
- If the reconstructed body fails at max resolution, do not loosen the pass condition. Follow the investigation order.
- PowerShell does not support `&&`.
)
