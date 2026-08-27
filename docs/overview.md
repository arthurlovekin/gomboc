# Gömböc
The [popularized gömböc](https://gomboc-shop.com/) is *not actually a mono-monostatic body*, but such objects do exist. I want to find one and 3d-print it.

More specifically, the paper [Static Equilibria of Rigid Bodies: Dice, Pebbles, and the Poincar´e-Hopf Theorem](varkonyi2006static) proves that gömböcs exist, but the object that they use as an example is almost perfectly spherical, thus requiring very high precision to manufacture, and making it not very interesting to look at. The paper [Mono-monostatic Bodies: The Answer to Arnold’s Question](varkonyi2006mono) also shows pictures of a different turtle-like gömböc for which they do not provide any proof or derivation. This object has been popularized as a gömböc, but contrary to their claims, it is not actually a mono-monostatic body. I would like to find a new gömböc that is more visually interesting (larger contours, more interesting shape), that is also provably a mono-monostatic body.

## Definition:
A gömböc, also called a mono-monostatic body, is a three-dimensional, convex, homogeneous (constant-density) body with exactly one stable equilibrium point and one unstable equilibrium point when resting on a flat surface.

## Goal:
Produce an stl file of a new gömböc that is provably a mono-monostatic body, and also maximize the curvature (or range of radii) of the surface so that it is visually interesting. I will 3d-print the final product.

## Approaches:
0. Sanity Check: Implement the true gomboc (almost perfectly spherical) derived in [Static Equilibria of Rigid Bodies: Dice, Pebbles, and the Poincare-Hopf Theorem](varkonyi2006static), and validate the implementation with the `gomboc_checker.py` script. Use this as a starting point for other approaches.
1. Create a solid from a collection of half-planes (convex by construction). Then use gradient descent or other optimization to move the planes until they form a gömböc.
2. Brute force search across parameterizations of a solid. Promising starting points can be derived from existing literature (varkonyi2006mono, varkonyi2006static, sloan2023analytical), or by doing deeper research into existing equations that come close.
3. Create a solid from a collection of points, each connected in triangles to their nearest neighbor. Use gradient descent or other optimization to move the points until they form a gömböc (note that convexity also has to be checked separately)
4. Create a interactive "sculpting" tool with instant test feedback so that a human can visualize the problem and manually adjust faces and vertices. This will help build intuition, essentially using intuition as an optimization algorithm. Intuitively, I think gömböcs with no symmetry or radial symmetry (like a helix) are possible, but mirror symmetry makes it impossible.
5. Choose your own approach.

## Testing framework
The `gomboc_checker.py` takes in a stl file, and checks each face, edge, and vertex to see if a support vector through it intersects the center of mass (COM).
For the above methods, a more efficient loss function and verifier can probably be derived.

## Additional challenges
- Make a gömböc that is entirely smooth ("1 face", no edges or vertices).
- Make a gömböc with the minimum number of polygonal faces

## References
@article{varkonyi2006mono,
  author  = {V{\'a}rkonyi, P. L. and Domokos, G.},
  title   = {Mono-monostatic Bodies: The Answer to {Arnold}'s Question},
  journal = {The Mathematical Intelligencer},
  volume  = {28},
  number  = {4},
  pages   = {34--38},
  year    = {2006},
  publisher = {Springer},
  url     = {https://www.gomboc.eu/docs/100.pdf}
  summary = {Intuitions on what a mono-monostatic body is "like" and "not like" in terms of thickness; 2D proof that no monostatic bodies exist in 2D}
}

@article{varkonyi2006static,
  author  = {V{\'a}rkonyi, P. L. and Domokos, G.},
  title   = {Static Equilibria of Rigid Bodies: Dice, Pebbles, and the {Poincar{\'e}}-Hopf Theorem},
  journal = {Journal of Nonlinear Science},
  volume  = {16},
  pages   = {255--281},
  year    = {2006},
  doi     = {10.1007/s00332-005-0691-8},
  publisher = {Springer},
  url     = {https://gomboc.eu/wp-content/uploads/2021/09/93.pdf}
  summary = {Provides an explicit construction for a homogeneous, convex, mono-monostatic body.}
}

@misc{sloan2023analytical,
  author       = {Sloan, Millard Lee},
  title        = {Analytical Gomboc},
  year         = {2023},
  eprint       = {2306.14914},
  archivePrefix = {arXiv},
  primaryClass = {math.MG},
  doi          = {10.48550/arXiv.2306.14914},
  url          = {https://arxiv.org/abs/2306.14914}
}


### MLA format
Várkonyi, P. L., and G. Domokos. “Mono-monostatic Bodies: The Answer to Arnold’s Question.” The Mathematical Intelligencer, vol. 28, no. 4, 2006, pp. 34–38, https://www.gomboc.eu/docs/100.pdf

Várkonyi, P. L., and G. Domokos. “Static Equilibria of Rigid Bodies: Dice, Pebbles, and the Poincaré-Hopf Theorem.” Journal of Nonlinear Science, vol. 16, 2006, pp. 255–281, https://doi.org/10.1007/s00332-005-0691-8

Sloan, Millard Lee. “Analytical Gomboc.” arXiv, 19 June 2023, https://doi.org/10.48550/arXiv.2306.14914.
