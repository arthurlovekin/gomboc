# Sphere-normal gömböc search

This search starts from a sphere and twists the surface with helical ripples. It does not certify a body by sweeping a fine STL mesh.

On a smooth strictly convex body, a rest pose is an equilibrium when the contact normal passes through the center of mass. The checker integrates the homogeneous center of mass from the radial formula, measures radii from that center, tests strict convexity, and counts critical points of the centered radius. A kept body is convex, homogeneous, and has exactly one stable and one unstable equilibrium under that continuous check.

The historical file `eval/gomboc_checker.py` is unchanged. The live mesh validator is not part of this branch.

Run the tests and the search from the repository root:

```
python3 -m pytest tests/test_continuous_checker.py
python3 search/sphere_normal_search.py
```

A kept body is a candidate. The search is solved only when a kept body has radius range at least `0.10` and a later print shows the gömböc behavior.
