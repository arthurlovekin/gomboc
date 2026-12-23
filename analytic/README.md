# Analytic gömböc search

This package searches radial parameterizations and certifies a body only with an
analytic validator. It does not mesh the body and it does not use
`eval/gomboc_checker.py`.

A gömböc here is a convex homogeneous body with exactly one stable and one
unstable equilibrium.

```bash
python3 -m analytic.search
python3 -m pytest tests/test_analytic_validator.py
```

Certified bodies are written under `analytic/certified/`. A certified body is not
a solved search result unless its COM radius range is at least `0.10` and a print
tolerance has been named. The print tolerance is still unnamed.

The range search continues past Sloan formula 2: higher winding, mixed phases,
extra radial terms, and amplitude continuation of curvature-tuned phases. A trial
is kept only when `analytic.validator.certify` accepts it.

Near misses at range `0.10` are retried with small corrections. The linear-phase
miss is corrected by a pole-smooth second harmonic,
`delta sin(polar)^p cos(2 psi)` with `p >= 2`.
