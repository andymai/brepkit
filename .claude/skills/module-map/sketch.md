# sketch (L2)

Paths are under `crates/sketch/src/`.

| Task | File(s) |
|------|---------|
| GCS system (CRUD, solve orchestration) | `gcs/system.rs` |
| Constraint types (19 variants, Jacobians) | `gcs/constraint.rs` |
| Entity arena (Points, Lines, Circles, Arcs) | `gcs/entity.rs` |
| DogLeg trust-region solver | `gcs/solver.rs` |
| QR factorization (rank detection) | `gcs/qr.rs` |
| DOF analysis | `gcs/dof.rs` |
| Error types | `lib.rs` (`SketchError`) |
