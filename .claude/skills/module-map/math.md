# math (L0)

Paths are under `crates/math/src/`.

| Task | File(s) |
|------|---------|
| Points, vectors, matrices | `vec.rs`, `mat.rs` |
| Planes | `plane.rs` |
| NURBS curve evaluation/manipulation | `nurbs/curve.rs` |
| NURBS surface evaluation | `nurbs/surface.rs` |
| NURBS knot insertion/removal | `nurbs/knot_ops.rs` |
| Bezier decomposition | `nurbs/decompose.rs` |
| Bezier clipping intersection | `nurbs/bezier_clip.rs` |
| Curve/surface fitting (LSPIA) | `nurbs/fitting.rs`, `nurbs/surface_fitting.rs` |
| Point projection onto curves | `nurbs/projection.rs` |
| Proof that a surface projection is the nearest point | `nurbs/projection/nearest.rs` |
| Proof of how far a trimmed B-spline surface reaches along a direction | `nurbs/reach.rs` |
| Self-intersection detection | `nurbs/self_intersection.rs` |
| 3D curves (Line, Circle, Ellipse, Parabola, Hyperbola) | `curves.rs` |
| 2D curves (Line2D, Circle2D, Ellipse2D) | `curves2d.rs` |
| Analytic surfaces (Cylinder, Cone, Sphere, Torus) | `surfaces.rs` |
| Surface-surface intersection | `nurbs/intersection/` (mod, surface_marching, surface_seeding, curve_surface, plane, line, ray, chaining, tests) |
| Analytic-analytic intersection | `analytic_intersection.rs` |
| Fits of a section of two analytic surfaces, bounded off both along their whole length | `analytic_intersection/section_fit.rs` |
| Proof that the marcher's seeds reach every part of a section over a patch | `analytic_intersection/cover.rs` |
| AABB / bounding boxes | `aabb.rs` |
| BVH (bounding volume hierarchy) | `bvh.rs` |
| CDT (constrained Delaunay) | `cdt/` (mod, insert, locate, constraints, adjacency, tests) |
| Convex hull | `convex_hull.rs` |
| Filtered exact predicates | `filtered.rs` |
| Float tolerance | `tolerance.rs` |
| Geometric predicates (orient2d/3d) | `predicates.rs` |
| Ray-triangle intersection | `ray_triangle.rs` |
| 2D polygon offset | `polygon_offset.rs` |
| 2D polygon ops (clip, fillet, chamfer) | `polygon2d.rs` |
| SIMD batch operations | `simd.rs` |
| Parametric geometry traits | `traits.rs` |
| NURBS basis function evaluation | `nurbs/basis.rs` |
| Surface evaluator (power-basis cache) | `nurbs/evaluator.rs` |
| Polynomial power-basis (Horner evaluation) | `nurbs/power_basis.rs` |
| Orthonormal reference frame | `frame.rs` |
| Oriented bounding box (PCA + SAT) | `obb.rs` |
| Chord deviation arc discretization | `chord.rs` |
| Gauss-Legendre quadrature | `quadrature.rs` |
| Point in a region of segments and conic arcs | `region2d.rs` |
