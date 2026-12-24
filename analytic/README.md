# Analytic gömböc search

This package searches radial parameterizations and certifies a body only with an
analytic validator. It does not mesh the body and it does not use
`eval/gomboc_checker.py`.

A gömböc here is a convex homogeneous body with exactly one stable and one
unstable equilibrium.

```bash
python3 -m analytic.search
python3 -m analytic.coefficient_search
python3 -m analytic.robust_range_search
python3 -m pytest tests/test_analytic_validator.py tests/test_radial_coefficients.py tests/test_robust_range_search.py
```

Certified bodies from the parameterization and correction searches are written
under `analytic/certified/`, including the `corrected_linear_*` certificates. The
coefficient search writes a mixed helical certificate under
`analytic/certified/radial_coefficients/` only when the range is at least `0.10`
or beats that search's starting best of `0.0869`. After the correction search,
the largest certified range in `analytic/certified/search_summary.json` is
`0.1020`. A certified body is not a solved search result unless its COM radius
range is at least `0.10` and a print tolerance has been named. The print
tolerance is still unnamed.

The range search continues past Sloan formula 2: higher winding, mixed phases,
extra radial terms, and amplitude continuation of curvature-tuned phases. A trial
is kept only when `analytic.validator.certify` accepts it.

Near misses at range `0.10` are retried with small corrections. The linear-phase
miss is corrected by a pole-smooth second harmonic,
`delta sin(polar)^p cos(2 psi)` with `p >= 2`. Five of those corrected bodies
are certified. The largest certified COM radius range from that correction
search is `0.1020`.

`analytic.coefficient_search` searches a mixed helical family: Sloan formula 2
plus a second harmonic and a `P4` curvature correction. Ten certified bodies in
that family have COM radius range at least `0.10`. The largest certified range
in that family is `0.10055`. The search is not solved while the print tolerance
is unnamed.

`analytic.robust_range_search` continues the corrected linear family and keeps a
body only when the analytic validator certifies it and both equilibrium wells
are at least as deep as `corrected_linear_b0.0540_d0.0040_p2`. Depth is the
smaller absolute height-Hessian eigenvalue and the COM-height change at surface
distance `0.10` along the shallow direction. Certificates that pass that gate
are written under `analytic/certified/robust_range/`. The search also tries one
pole-smooth third harmonic and a combination of the correction with a zonal
`P4` term and with the mixed radial `r^4` family on the same linear phase.
The closing frontier uses correction power near `3.9`, a third harmonic with
pole power `5`, and a negative `P4` amplitude, and it stops where a larger
range fails covering or the robustness gate. Helical windings and free
spherical harmonics are not searched. The print tolerance is still unnamed, so
the search is not marked solved.

`analytic.aligned_crease_search` builds a crease or split along the helical
radius ridge of the intersecting-helix body. An edged hull is accepted only by
`support_function_edge_hull`. The smooth analytic validator is not a certificate
for an edged body. `solved` stays false.

`analytic.whole_body_search` raises the helical scale of that smooth body only
while the curvature covering still closes, and it keeps a longer fading crease
along the same ridge with a smaller poke. The smooth body is certified by
`analytic.validator.certify`. The edged hull is accepted only by
`support_function_edge_hull`. `solved` stays false.

`analytic.covering_wall_search` moves the second phase harmonic with the first
helical amplitude, so a smooth body can certify past the uniform-scale covering
wall. It also keeps a fading crease along the same ridge when the poke stays at
most `0.007` and the stable well stays at least as deep as
`alignclean_L0.60_p0.007`. The smooth body is certified by
`analytic.validator.certify`. The edged hull is accepted only by
`support_function_edge_hull`. `solved` stays false.
