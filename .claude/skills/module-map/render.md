# render (L4)

Paths are under `crates/render/src/`.

| Task | File(s) |
|------|---------|
| Public API, `RenderOpts`, `RenderOutput` | `lib.rs` |
| Camera and view/projection matrices | `camera.rs` |
| Solid → GPU vertex/index/edge buffers | `mesh.rs` |
| wgpu device setup, render passes, readback | `pipeline.rs` |
| GPU compute mesher for analytic quadrics | `compute_mesh.rs` |
| Interactive viewer (feature = `window`) | `viewer.rs` |
| Error types | `error.rs` |
