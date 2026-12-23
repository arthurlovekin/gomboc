# Gömböc Validator Design

Date: 2026-12-20

## Purpose

Build a trustworthy STL validator and use it to evaluate an independent reconstruction of the original proven mono-monostatic body. This is the first milestone. Search for a new gömböc, scoring, and long-running multi-agent work come later.

A gömböc here means a convex, homogeneous, mono-monostatic body: exactly one stable and one unstable equilibrium when resting on a horizontal plane.

Published claims are treated skeptically. The popularized commercial shape is a measured case, not a positive reference.

## Scope

In scope:

- Reconstruct the Várkonyi–Domokos 2006 body from the published radial formulas.
- Independently check COM centering and convexity; do not accept printed parameter values as certified.
- Mesh that body to a watertight STL at a resolution high enough for the nearly spherical case.
- Validate any STL and return pass/fail plus diagnostics.
- Evaluate negative controls and the reconstructed body.
- After the validator is trusted, add Sloan 2023 formulas to the same pipeline, still skeptically.

Out of scope for this milestone:

- Continuous “how close to gömböc” score
- Search or optimization for a new shape
- Multi-agent long-running search
- 3D printing
- Treating Sloan formulas or `eval/stl/gomboc_binary.stl` as proven positives

The existing `eval/gomboc_checker.py` remains a historical reference. It is not the validator.

## Architecture

Four isolated pieces:

1. **Body reconstruction** — `bodies/varkonyi_domokos.py`
   - Implements \(R(\theta, \varphi, c, d)\).
   - Recomputes COM offset and convexity.
   - Solves for a valid \((c, d)\) near the paper’s numerical hint.

2. **Meshing** — `bodies/mesh_radial.py`
   - Samples any radial surface \(r = F(\theta, \varphi)\) on a spherical grid.
   - Writes a watertight STL in float64.

3. **STL validator** — `eval/validator.py` and small helpers
   - Loads an STL, welds vertices, builds topology.
   - Reports convexity, COM, supporting contacts, clustered equilibria, and pass/fail.

4. **Evaluation runner** — `eval/run_eval.py`
   - Reconstructs, meshes, validates, and runs the same validator on control meshes.

Data flow:

```
formula → STL → topology → convexity/COM → contacts → clustered equilibria → report
```

Each piece has one job. The validator accepts an STL path and tolerances; it does not know which body produced the mesh. The mesher accepts a radial function; it does not classify equilibria.

## Reconstruction

Implement the 2006 surface:

\[
R(\theta, \varphi, c, d) = 1 + d\,\Delta R(\theta, \varphi, c)
\]

using the published maps \(f\), \(f_1\), \(f_2\), and blending weight \(a\). Coordinate conventions in the papers must be implemented as written, then checked by confirming that, after COM centering, the only singular points of \(R\) are the two poles.

Starting guess from the papers: \(c \approx 0.275\), \(d = 5 \times 10^{-5}\). Then independently:

1. Mesh the body at the current calibration resolution and compute the COM.
2. Hold \(d\) fixed and solve for \(c\) so the COM offset from the origin is at most \(10^{-8}\) in body units, where the unperturbed sphere has radius 1. Use a scalar search on \(c\) in \((0.1, 1.0)\).
3. Check convexity of the mesh.
4. If no such \(c\) exists, or the mesh is not convex, decrease \(d\) by half and retry, down to \(d = 10^{-6}\). Record every tried pair and any discrepancy with the published hint.

The existence proof claims some valid \((c, d)\). The printed decimals are a starting guess only.

Sloan formulas, when added later, use the same mesher and validator. Their published \(\beta\) bounds are also starting guesses.

## Meshing

- Sample \(\varphi\) from pole to pole and \(\theta\) around the axis.
- Include both poles as single vertices.
- Triangulate without cracks or duplicate faces.
- Use float64 for vertices and all later geometry.
- Write binary or ASCII STL; the validator must accept both.

Resolution is a parameter. The initial calibration grid is 64 polar samples by 128 azimuthal samples, poles included as vertices. Calibration then doubles both counts until the clustered stable and unstable counts are unchanged across two successive doublings. The maximum grid is 512 by 1024. That stable count is the calibration result. If the count never stabilizes by the maximum grid, the evaluation fails with a resolution diagnostic rather than a forced pass.

## Validator

### Input

An STL path, plus explicit numeric tolerances. Defaults, all recorded in the report:

- welding: \(10^{-9}\) times the bounding-box diagonal
- supporting-plane / contact tests: \(10^{-8}\) times the bounding-box diagonal
- height comparison: \(10^{-10}\) times the bounding-box diagonal
- clustering radius: twice the median edge length

### Preconditions

The validator refuses to certify, and returns fail with a reason, when:

- the file cannot be read or the mesh is empty
- the mesh is not watertight or not 2-manifold
- welding produces degenerate faces
- the mesh is not convex
- volume or COM cannot be computed

It still reports every diagnostic computed before the stop.

### Topology

Weld vertices within the welding tolerance. Build unique faces, edges, and vertices, plus edge-to-face and vertex-to-face adjacency. All contact tests use this welded mesh.

### Convexity

A mesh is convex when every face plane is a supporting plane: all vertices lie on the inward side of that plane, within tolerance. Non-convex meshes fail.

### Equilibria on the mesh

A contact is an equilibrium candidate when the COM lies on the inward side of the supporting plane or supporting cone:

- **Face:** orthogonal projection of the COM onto the face plane lies in the closed triangle, and the face is supporting.
- **Edge:** projection of the COM onto the edge line lies on the closed segment, and the COM lies in the outward normal wedge of the two adjacent faces.
- **Vertex:** the COM lies in the outward normal cone of the incident faces.

Contacts whose projections fall within tolerance of a boundary are marked degenerate and kept in the report.

### Classification

For each detected contact, compute COM height above the supporting plane. Compare with neighboring contacts on the mesh adjacency:

- lower than all neighbors → stable
- higher than all neighbors → unstable
- otherwise → saddle

### Clustering

On a finely meshed smooth body, one physical equilibrium can appear as adjacent mesh contacts. Cluster contacts whose contact points lie within the clustering radius. Default clustering radius is twice the median edge length, and is recorded in the report. Clusters may mix faces, edges, and vertices.

Each cluster reports type, representative location, member count, and COM height. The representative is the member whose contact point is closest to the cluster centroid. After clustering, classify each cluster by comparing its representative COM height with neighboring clusters: clusters whose members share a mesh edge or vertex are neighbors. Lower than all neighboring clusters is stable, higher is unstable, otherwise saddle. Pass/fail uses these clustered types.

If a cluster contains mixed raw contact types, keep the cluster and mark it mixed.

### Pass condition

Pass if and only if:

- preconditions succeed
- the mesh is convex
- after clustering there is exactly one stable equilibrium and exactly one unstable equilibrium

Saddles are reported. For a nondegenerate convex body the checksum \(S - N_{\text{saddle}} + U = 2\) is expected. A mismatch is a warning, not an automatic fail.

### Outputs

Each run writes:

- JSON report: pass/fail, reasons, convexity, watertightness, volume, COM, raw contacts, clustered equilibria, resolution, tolerances, warnings
- short human-readable summary of the same result

Optional 3D plot of the mesh with equilibria marked. The plot is for inspection. The JSON is the result.

## Evaluation

Run in this order:

1. Cube and right triangular pyramid: must fail, with more than two equilibria.
2. Sphere mesh generated by the same radial mesher with \(F = 1\), at the calibration resolution: must not pass as a unique stable/unstable pair.
3. Reconstructed Várkonyi–Domokos body: target positive case.
4. `eval/stl/gomboc_binary.stl` and `eval/stl/failed_gomboc_attempt.stl`: measured, not assumed. The commercial shape is expected to fail; the validator decides.
5. After the validator is trusted: Sloan 2023 Gömböc 1 and Gömböc 2, same pipeline.

If the reconstructed proven body fails, investigate in this order before rejecting either the paper or the validator:

1. formula implementation
2. COM centering
3. mesh resolution
4. welding and topology
5. equilibrium tolerances

Only after those checks pass is a remaining failure treated as a real disagreement.

## Error handling

- Invalid input produces a failed JSON report, not a crash, except for programmer errors such as missing required arguments.
- Degenerate contacts are reported, not dropped.
- Non-convergence of COM centering or of the resolution sweep is a failed evaluation with a specific reason.
- Warnings never convert a fail into a pass.

## Later work

After this validator is trusted:

1. Expand the validation suite with Sloan’s formulas.
2. Design a search for a new, more visually interesting gömböc.
3. Use long-running agents in that search: propose shapes, remesh and revalidate, and try to falsify candidates.

Those later stages get their own design after this milestone is complete.
