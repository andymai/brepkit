# topology (L1)

Paths are under `crates/topology/src/`.

| Task | File(s) |
|------|---------|
| Arena & typed `Id<T>` handles | `arena.rs` |
| `Topology` struct (the arena owner) | `topology.rs` |
| Vertex, Edge, Wire, Face, Shell, Solid | `vertex.rs`, `edge.rs`, `wire.rs`, `face.rs`, `shell.rs`, `solid.rs` |
| Compound, CompSolid | `compound.rs`, `compsolid.rs` |
| Adjacency index (edge-to-face, face neighbors) | `adjacency.rs` |
| The faces of an edge in the whole topology (`Topology::faces_of_edge`) | `owners.rs` |
| Builder helpers | `builder.rs` |
| Shape explorer (iterate children) | `explorer.rs` |
| PCurve registry | `pcurve.rs` |
| Planar face boundary in its plane (segments, arcs), its area, the proved way round of a flat loop, and the axes of a plane's (u, v) | `planar.rs` |
| Topology validation | `validation.rs` |
| Test utilities (`test-utils` feature) | `test_utils.rs` |
