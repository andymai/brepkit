# offset (L2)

Paths are under `crates/offset/src/`.

| Task | File(s) |
|------|---------|
| Public API (offset_solid, thick_solid) | `lib.rs` |
| Error types | `error.rs` |
| Central data structures (OffsetData, EdgeClass, etc.) | `data.rs` |
| Edge/vertex convexity classification | `analyse.rs` |
| Per-face surface offset (analytic + NURBS) | `offset.rs` |
| 3D face-face intersection | `inter3d.rs` |
| 2D edge splitting from intersections | `inter2d.rs` |
| Wire loop reconstruction | `loops.rs` |
| Arc joints (pipe + sphere cap) | `arc_joint.rs` |
| Shell assembly + solid creation | `assemble.rs` |
| Self-intersection removal (BOP-based) | `self_int.rs` |
