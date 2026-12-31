# brepkit — Project Guidelines

brepkit is the B-Rep modeling engine behind brepjs. It provides the computational
backend (geometry, booleans, tessellation, I/O) while brepjs provides the
developer-facing TypeScript API.

This file loads in every session, so it holds only what every session needs, in under
200 lines. Detail for one crate or one kind of task goes in `.claude/skills/`
([index](.claude/skills/README.md)).

## Architecture

Strict layered Cargo workspace. Each layer depends only on layers below it.

### Layer dependency rules

| Layer | Crate | Holds | Allowed workspace deps |
|-------|-------|-------|------------------------|
| L0 | `math` | Vectors, matrices, NURBS, predicates | *(none)* |
| L1 | `geometry` | Curve sampling, extrema, geometry conversion | `math` |
| L1 | `topology` | B-Rep data structures (arena-based) | `math` |
| L2 | `algo` | GFA boolean engine, classification, intersection | `math`, `topology` |
| L2 | `blend` | Walking-based fillet and chamfer engine | `math`, `topology` |
| L2 | `check` | Classification, validation, properties, distance | `math`, `topology`, `geometry` |
| L2 | `heal` | Shape healing (analysis, fixing, upgrading) | `math`, `topology`, `geometry` |
| L2 | `offset` | Solid offset engine (global face-face intersection) | `math`, `topology`, `geometry` |
| L2 | `sketch` | 2D parametric constraint solver (GCS) | *(none)* |
| L3 | `operations` | Booleans, fillets, extrusions, tessellation | `math`, `topology`, `geometry`, all of L2 |
| L3 | `io` | STEP, 3MF, STL, IGES, OBJ, PLY, glTF import/export | `math`, `topology`, `operations` |
| L4 | `render` | Offscreen GPU rendering (wgpu) to image + face-id buffer | `math`, `topology`, `operations`; no crate may depend on `render` |
| L4 | `wasm` | JS bindings (wasm-bindgen) | all but `render` (`blend` only transitively, via `operations`) |

Each crate is `crates/<name>/`, package `brepkit-<name>`. `use brepkit_*` paths follow
the same table. The table is the intent; `scripts/check-boundaries.sh` checks each
`[dependencies]` section in CI and is slightly looser. No git hook runs it, so run it
before you push a `Cargo.toml` change. More: the `layer-boundaries` skill.

## Module Map

To find the file for a task, read `.claude/skills/module-map/<crate>.md`: one table per
crate, from task to file. Rows for new, moved or split files go there, not here.

## Ripple-Effect Checklists

### Adding an `EdgeCurve` variant

Defined in `topology/src/edge.rs`: `Line`, `NurbsCurve`, `Circle`, `Ellipse`. List every
direct-match file with `rg -l 'EdgeCurve::' crates/*/src/`, then follow "Either enum".

### Adding a `FaceSurface` variant

Defined in `topology/src/face.rs`: `Plane`, `Nurbs`, `Cylinder`, `Cone`, `Sphere`, `Torus`.
List every direct-match file with `rg -l 'FaceSurface::' crates/*/src/`, then follow
"Either enum".

### Either enum

The compiler flags only the exhaustive matches. Many production matches have a `_ =>` arm,
and `if let` and `matches!` never fail to compile, so those sites take a new variant
silently: go through every file in the list. Start with `operations/src/tessellate/`,
`operations/src/boolean/`, `transform.rs`, `copy.rs`, `section.rs`, `fill_face.rs`,
`distance.rs`, `measure/edge_length.rs`, `feature_recognition.rs`, `offset_face.rs`, the
STEP and IGES readers and writers, and `wasm/src/bindings/{query,batch,nurbs}.rs`.

Call sites that use the delegate methods on the enums (`evaluate`, `type_tag`,
`as_analytic`, ...) need no change. The full procedure, the delegates, and the extra steps
for an analytic surface: `layer-boundaries` skill,
[reference.md](.claude/skills/layer-boundaries/reference.md).

Do not add a new `_ =>` arm on either enum in production code: write the variants out.

## Common Pitfalls

### Borrow checker: "snapshot then allocate"
You cannot hold a reference into the arena while you allocate in it. Read what you need
into locals first, then allocate:

```rust
// ✅ Correct: snapshot first
let v = topo.vertex(vid)?;
let (point, tol) = (v.point(), v.tolerance());
let a = topo.add_vertex(Vertex::new(point, tol));

// ❌ Wrong: `v` still borrows `topo` when the second call allocates
let v = topo.vertex(vid)?;
let a = topo.add_vertex(Vertex::new(v.point(), v.tolerance()));
let b = topo.add_vertex(Vertex::new(v.point(), v.tolerance()));
```

### Closure return type annotations
`OperationsError` has several `From` impls, so a closure that uses `?` needs its return
type: `|x| -> Result<_, OperationsError> { ... }`.

### Walking faces in a solid
A solid has an `outer_shell()` and zero or more `inner_shells()` (cavities, from
`shell_op` and boolean cuts). Code that visits only `outer_shell()` compiles and silently
skips cavity faces. Use `brepkit_topology::explorer::solid_faces(topo, solid_id)?`, which
returns the faces of every shell.

Exception: operations that are per-shell by nature (orientation fixes, sewing, "don't
empty this shell" guards) iterate shell by shell. `heal/src/fix/small_face.rs` is the
template: a loop over shells and a per-shell helper with its own guard. Use `solid_faces`
when the operation is solid-scoped (counting, recognition, type conversion).

### `mul_add` in library code
Never call `f64::mul_add` in `crates/*/src`. WebAssembly has no fused multiply-add, so
each call goes to a slow software routine. Use `brepkit_math::madd::Madd::madd`
(`self * a + b`), which gives the same bits on every target. `scripts/check-mul-add.sh`
fails CI on a call; its one exception is `math/src/nurbs/intersection/tests.rs`, whose
fixtures need the single rounding. Integration tests, examples and benches can use it.

### Dev-dependency cycles
Never add `brepkit-operations`, or any other crate that depends on topology, as a
dev-dependency of `brepkit-topology`: it causes "two different versions of crate" errors.
Use topology's `test-utils` feature instead.

### Complex functions
Do not split a complex CAD operation only to make it shorter. `clippy::too_many_lines` is
allowed for the whole workspace, so no attribute is needed.

## Cookbook: Common Agent Tasks

| Task | Read |
|------|------|
| Recipe 1: Add a new primitive | `add-operation` skill |
| Recipe 2: Add a new IO format | `io-formats` skill |
| Recipe 3: Add a new operation | `add-operation` skill |
| Recipe 4: Add a new WASM binding | `wasm-bindings` skill |
| Add a crate, or publish to crates.io | `release-flow` skill, [reference.md](.claude/skills/release-flow/reference.md) |
| Profile, or take a flamegraph | `profiling` skill |

Each skill is `.claude/skills/<name>/SKILL.md`. If your session does not list a skill,
read its file.

## Commands

```bash
cargo build --workspace                    # Build all
cargo test --workspace                     # Test all
cargo clippy --all-targets --all-features -- -D warnings  # Lint, as the hook and CI do
cargo fmt --all                            # Format
cargo build -p brepkit-wasm --target wasm32-unknown-unknown  # WASM
./scripts/check-boundaries.sh              # Verify layer deps
./scripts/check-doc-paths.sh               # Verify doc file paths still resolve
./scripts/check-mul-add.sh                 # Verify library code has no f64::mul_add
./scripts/check-versions.sh                # Verify all crates share one version
cargo publish --workspace --dry-run        # Verify the workspace is publishable
```

## Key Patterns

- **Errors:** one `thiserror` enum per crate (`MathError`, `TopologyError`,
  `OperationsError`, `IoError`, ...), with `#[error(transparent)]` across crate
  boundaries. Never `unwrap()`, `expect()` or `panic!()` in library code: return `Result`.
- **Topology:** the `Topology` arena owns every entity; refer to entities by typed
  `Id<T>`. The `adjacency` module answers edge-to-face and face-neighbor queries.
- **Tolerance:** `Tolerance` defaults to `linear` 1e-7, `angular` 1e-12 and `relative`
  1e-10. Compare floats with `tolerance.approx_eq(a, b)`, never `==`.
- **Types:** `Point3` is a position and `Vec3` a direction, as separate newtypes. `Mat4`
  is for affine transforms.
- **Geometry:** keep an exact analytic curve or surface where one fits, and use NURBS for
  the rest (`analytic-preservation` skill).

## Lints

Set in the workspace `Cargo.toml`. CI and the pre-commit hook turn every warning into an
error.

- Deny: `unsafe_code`, `unwrap_used`, `panic`, `dbg_macro`, `print_stdout`,
  `print_stderr`, `clippy::all`
- Warn: `missing_docs`, `expect_used`, `todo`, `clippy::pedantic`, `clippy::nursery`
- Test modules start with `#![allow(clippy::unwrap_used, clippy::expect_used)]`, plus
  `clippy::panic` if they call `panic!`.

## Testing

- Unit tests: in the module, or in `<module>/tests.rs`
- Integration tests: `crates/<crate>/tests/`. Golden tests:
  `crates/operations/tests/golden_regression.rs`, with data in `tests/golden/data/`. The
  root `tests/` holds only that data and READMEs.
- `proptest` for properties; `criterion` benches in `crates/operations/benches/`
- Placement, fixtures and golden updates: `testing` skill

## Git Conventions

- `main` is the primary branch and is protected: work on a branch and open a PR.
- Conventional commits. The commitlint hook prints a violation but does not block it, so
  fix the message yourself. The PR title becomes the squash commit that release-please
  reads.
- Pre-commit runs fmt, clippy, taplo and cargo-machete, and no tests. Pre-push runs
  nothing: CI is the gate, so test the crates you touched before you push.
- Hooks, review gate, merging, worktrees: `pr-workflow` skill
