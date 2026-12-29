# Gömböc

Find a convex homogeneous body with one stable rest and one unstable rest, then score its radius range. [docs/overview.md](docs/overview.md) has the definition and the print goal.

Git history keeps earlier searches, certificates, and checkers. This tree keeps the tools a later search still needs.

## Entry points

Load a mesh:

```bash
python3 -c "from eval.mesh_io import load_triangles; print(load_triangles('eval/stl/Cube.stl').shape)"
```

Certify a mesh:

```bash
python3 -m eval.validator eval/stl/Cube.stl
```

`eval.validator.validate_stl` welds the mesh, orients the closed surface, and only then computes volume and center of mass. It counts support equilibria on coplanar-merged faces, edges, and vertices. A pass requires a convex watertight body with `S=1`, `U=1`, and `saddle=0`. A reported contact fails if its point is not on the mesh.

Score radius range from that report:

```bash
python3 -c "from eval.score import radius_range"
```

`eval.score.score_mesh(report, vertices)` uses the validation center of mass. Range is `(max_radius - min_radius) / max_radius`. The search bar is `0.10`.

Render a stable-down view:

```bash
python3 -m eval.render eval/stl/Cube.stl --out /tmp/cube
```

The renderer needs exactly one stable support. It writes `prefix-front.png` and `prefix-back.png`.

Search:

```bash
python3 -m search.hull_search --trials 20 --seed 1
python3 -m search.polyhedral_controls
python3 -m search.polyhedral_search --schedule
```

The polyhedral search builds intersecting half-planes, writes the hull mesh, and scores that mesh with `validate_stl`. A body is kept only when the validator passes and the center-of-mass radius range is at least `0.10`. Face count is the coplanar-merged count.

## What is not certified

Earlier 8-face and 9-face “strict” polyhedra are not certified. Those counts used a center of mass from inconsistently wound triangles. With a consistently oriented center of mass, `eval/stl/poly_strict_gomboc_9mf.stl` has support counts `S=8`, `U=10`, `saddle=16`.

`eval/gomboc_checker.py` is the historical face/vertex support script. Its public functions are unchanged. It is not the certificate.

## Tests

```bash
python3 -m pytest
```
