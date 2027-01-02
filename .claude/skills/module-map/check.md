# check (L2)

Paths are under `crates/check/src/`.

| Task | File(s) |
|------|---------|
| Public API, `CheckError` | `lib.rs`, `error.rs` |
| Shared utilities (face polygon, AABB, edge sampling) | `util.rs` |
| Ray-surface intersection (all types + solvers) | `classify/ray_surface.rs` |
| UV boundary polygon, containment tests | `classify/boundary.rs` |
| Which points of its surface a B-spline face holds, read from its loops in the surface's own parameters | `classify/nurbs_region.rs` |
| A face's outline as chords that keep their edges, so that a point close to one is read against the edge itself | `outline.rs` |
| A curved face's wires drawn in a plane from its surface's parameters (a point's side of a wire, a wire's way round) | `face_loops.rs` |
| A bound over each chord on how far a wire drawn on a B-spline surface strays from it | `face_loops/bound.rs` |
| Point-in-solid classification (ray casting) | `classify/mod.rs` |
| Winding number classifier | `classify/winding.rs` |
| CheckId enum, ValidationReport, severity | `validate/checks.rs` |
| Wire topological checks | `validate/wire.rs` |
| Shell topological checks | `validate/shell.rs` |
| Solid checks (Euler, duplicate faces) | `validate/solid.rs` |
| Vertex geometric checks | `validate/vertex.rs` |
| Edge geometric checks | `validate/edge.rs` |
| Face geometric checks | `validate/face.rs` |
| A face's holes against its outline and each other | `validate/face_wires.rs` |
| Plane faces of one solid that cover the same area | `validate/face_overlap.rs` |
| Faces of one solid on one sphere, cylinder, cone or torus that cover the same area | `validate/curved_overlap.rs` |
| Validation orchestrator | `validate/mod.rs` |
| GProps accumulator (Huygens' theorem) | `properties/accumulator.rs` |
| Closed-form formulas (box, sphere, cylinder, etc.) | `properties/analytic.rs` |
| AABB computation | `properties/bbox.rs` |
| Face Gauss integration | `properties/face_integrator.rs` |
| The (u, v) range a face covers on its surface | `properties/uv_range.rs` |
| Properties orchestrator (volume, area, CoM) | `properties/mod.rs` |
| Point-to-surface distance (all analytic types) | `distance/analytic.rs` |
| Edge-to-edge distance | `distance/edge.rs` |
| Point-to-solid, solid-to-solid distance | `distance/mod.rs` |
