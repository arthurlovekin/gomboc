# Analytic gömböc search

This package searches radial parameterizations and certifies a body only with an
analytic validator. It does not mesh the body and it does not use
`eval/gomboc_checker.py`.

A gömböc here is a convex homogeneous body with exactly one stable and one
unstable equilibrium.

```bash
python3 -m analytic.search
python3 -m analytic.coefficient_search
python3 -m pytest tests/test_analytic_validator.py tests/test_radial_coefficients.py
```

Certified bodies are written under `analytic/certified/`. The coefficient search
writes a mixed helical certificate under `analytic/certified/radial_coefficients/`
only when the range is at least `0.10` or beats the previous certified best
`0.0869`. A certified body is not a solved search result unless its COM radius
range is at least `0.10` and a print tolerance has been named. The print
tolerance is still unnamed.

The range search continues past Sloan formula 2: higher winding, mixed phases,
extra radial terms, and amplitude continuation of curvature-tuned phases. A trial
is kept only when `analytic.validator.certify` accepts it.

`analytic.coefficient_search` searches a mixed helical family: Sloan formula 2
plus a second harmonic and a `P4` curvature correction. Ten certified bodies in
that family have COM radius range at least `0.10`. The largest certified range is
`0.10055`. The search is not solved while the print tolerance is unnamed.
