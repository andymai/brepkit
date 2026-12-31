# geometry (L1)

Paths are under `crates/geometry/src/`.

| Task | File(s) |
|------|---------|
| Uniform curve sampling | `sampling/uniform.rs` |
| Deflection-adaptive sampling | `sampling/deflection.rs` |
| Arc-length-uniform sampling | `sampling/arc_length.rs` |
| Curvature-adaptive sampling (NURBS) | `sampling/curvature.rs` |
| Surface grid sampling | `sampling/surface.rs` |
| Point-to-curve projection | `extrema/point_curve.rs` |
| Curve-to-curve distance | `extrema/curve_curve.rs` |
| Point-to-surface distance (analytic) | `extrema/point_surface.rs` |
| Segment-segment distance | `extrema/segment.rs` |
| Lipschitz global optimizer | `extrema/lipschitz.rs` |
| Circle/Ellipse/Line → NURBS | `convert/curve_to_nurbs.rs` |
| Analytic surfaces → NURBS | `convert/surface_to_nurbs.rs` |
| NURBS → analytic curve recognition | `convert/recognize_curve.rs` |
| NURBS → analytic surface recognition | `convert/recognize_surface.rs` |
| Error types | `error.rs` |
