# wasm (L4)

Paths are under `crates/wasm/src/`.

| Task | File(s) |
|------|---------|
| `BrepKernel` struct, constructor, private helpers | `kernel.rs` |
| Error types, validation helpers (`validate_positive`, `validate_finite`) | `error.rs` |
| Shape type wrappers (`JsMesh`, `JsEdgeLines`, `JsPoint3`, `JsVec3`) | `shapes.rs` |
| Entity handle resolution (`resolve_*`) & ID converters | `handles.rs` |
| Shared free functions, constants (`TOL`), 2D polygon helpers | `helpers.rs` |
| Checkpoint & sketch state structs | `state.rs` |
| Typed result structs (`GroupedMeshResult`, `UvMeshResult`, tsify) | `types.rs` |
| **Binding modules** (`bindings/`) | |
| Primitive solid creation | `bindings/primitives.rs` |
| Shape construction (vertices, edges, wires, faces) | `bindings/shapes.rs` |
| Modeling operations (extrude, revolve, sweep, loft, fillet, etc.) | `bindings/operations.rs` |
| Boolean operations (fuse, cut, intersect) | `bindings/booleans.rs` |
| Transform, copy, mirror, pattern | `bindings/transforms.rs` |
| Topology query, edge/surface evaluation | `bindings/query.rs` |
| Measurement (volume, area, bbox, distances) | `bindings/measure.rs` |
| Tessellation & wireframe | `bindings/tessellate.rs` |
| File I/O import/export (`#[cfg(feature = "io")]`) | `bindings/io.rs` |
| Shape healing, validation, feature recognition | `bindings/heal.rs` |
| Checkpoint / restore | `bindings/checkpoint.rs` |
| 2D sketch constraint solver | `bindings/sketch.rs` |
| Assembly management | `bindings/assembly.rs` |
| 2D polygon operations | `bindings/polygon2d.rs` |
| NURBS curve/surface manipulation | `bindings/nurbs.rs` |
| Batch execution & dispatch | `bindings/batch.rs` |
| Gridfinity integration tests | `bindings/gridfinity_tests.rs` |
| **Proc macro crate** (`crates/wasm-macros/`) | |
| `#[wasm_binding]` attribute (panic safety); not used by `brepkit-wasm` yet | `wasm-macros/src/lib.rs` |
