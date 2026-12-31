# heal (L2)

Paths are under `crates/heal/src/`.

| Task | File(s) |
|------|---------|
| Public API, `HealError`, `Status` | `lib.rs`, `error.rs`, `status.rs` |
| Healing context (tolerance, reshape, messages) | `context.rs` |
| Entity replacement/removal tracking | `reshape.rs` |
| Edge analysis (3D/PCurve deviation, degeneracy) | `analysis/edge.rs` |
| Wire analysis (ordering, closure, gaps, small edges) | `analysis/wire.rs` |
| Surface analysis (singularity, closure, equivalence) | `analysis/surface.rs` |
| Face analysis (small face, degenerate face) | `analysis/face.rs` |
| Shell analysis (manifold, free edges, orientation) | `analysis/shell.rs` |
| Curve analysis (length, continuity) | `analysis/curve.rs` |
| Free boundary detection | `analysis/free_bounds.rs` |
| Wire edge ordering | `analysis/wire_order.rs` |
| Tolerance statistics | `analysis/tolerance.rs` |
| Entity counting | `analysis/contents.rs` |
| Fix config (tri-state FixMode per fix type) | `fix/config.rs` |
| Fix orchestrator (shape → solid → shell → face → wire → edge) | `fix/mod.rs` |
| Edge fixing (SameParameter, vertex tolerance) | `fix/edge.rs` |
| Wire fixing (reorder, gaps, small, degenerate) | `fix/wire.rs` |
| Face fixing (orientation, small area, seam insertion) | `fix/face.rs` |
| Shell fixing (orientation consistency) | `fix/shell.rs` |
| Solid fixing (top-level orchestrator) | `fix/solid.rs` |
| Small face removal | `fix/small_face.rs` |
| Seams missing from cylinder/cone faces bounded by their rims alone | `fix/seam.rs` |
| Wireframe repair | `fix/wireframe.rs` |
| Split over-connected vertices | `fix/split_vertex.rs` |
| Unify same-domain faces (merge coplanar/co-cylindrical) | `upgrade/unify_same_domain.rs` |
| Curve splitting at continuity breaks | `upgrade/split_curve.rs` |
| Surface splitting | `upgrade/split_surface.rs` |
| NURBS → Bezier conversion | `upgrade/convert_to_bezier.rs` |
| Remove internal wires | `upgrade/remove_internal_wires.rs` |
| Shell sewing (stitch free edges) | `upgrade/shell_sewing.rs` |
| 3D → 2D PCurve projection | `construct/project_curve.rs` |
| Curve type conversions | `construct/convert_curve.rs` |
| Surface type conversions | `construct/convert_surface.rs` |
| Convert all to B-Spline | `custom/convert_to_bspline.rs` |
| B-Spline degree/continuity restriction | `custom/bspline_restriction.rs` |
| Recognize NURBS as elementary surfaces | `custom/convert_to_elementary.rs` |
| HealOperator trait | `pipeline/operator.rs` |
| Operator registry | `pipeline/registry.rs` |
| Configurable pipeline executor | `pipeline/process.rs` |
| 13 built-in operators | `pipeline/builtin.rs` |
