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
```

Local mesh optimizer, short test only:

```bash
python3 -m search.local_mesh_optimizer --short-test --status-json /tmp/local-mesh-status.json
```

The optimizer starts from a coarse even sample of a previously verified smooth gömböc and scores each candidate with `eval.validator.validate_stl` after weld and orientation.

A finished mesh can be split on its extra equilibria and searched again:

```bash
python3 -m search.local_mesh_optimizer --iterations 20000 --start-stl mesh.stl --refine --step 0.0005 --status-json /tmp/local-mesh-refined-status.json --stl-out /tmp/local-mesh-refined-best.stl
```

## What is not certified

Earlier 8-face and 9-face “strict” polyhedra are not certified. Those counts used a center of mass from inconsistently wound triangles. With a consistently oriented center of mass, `eval/stl/poly_strict_gomboc_9mf.stl` has support counts `S=8`, `U=10`, `saddle=16`.

`eval/gomboc_checker.py` is the historical face/vertex support script. Its public functions are unchanged. It is not the certificate.

## Tests

```bash
python3 -m pytest
```
