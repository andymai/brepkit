---
name: io-formats
description: Use when a STEP or other file imports wrong (missing solids, all-NURBS where analytic was expected, hard UnsupportedEntity errors), when verifying writer output round-trips, when capturing a faithful fixture from a real file, or when adding or extending a format in crates/io. Covers the format matrix, STEP reader anatomy, the analytic round-trip check, and heal-after-import.
---

# I/O Formats

The `brepkit-io` crate (L3) reads and writes STEP, IGES, STL, 3MF, OBJ, PLY, glTF,
and a native binary. Treat it as a product surface: a real file that imports wrong
poisons every downstream skill, because most debugging fixtures come from importing
a file. The reader must be trustworthy first.

## When to use

- A STEP import drops solids, errors on an entity, or returns NURBS where you expected
  cylinders/planes.
- Proving a written file re-reads with its geometry intact (writer conformance).
- Capturing a fixture from a real file and confirming it is faithful (analytic, not lossy).
- Adding or extending a format (Recipe 2 of the CLAUDE.md cookbook).

## Format matrix

`find crates/io/src -type f` for the modules. Signatures verified against current source.

| Format | Kind | Analytic fidelity | Reader entry | Writer entry |
|--------|------|-------------------|--------------|--------------|
| STEP | B-Rep | Faithful: all 6 `FaceSurface` + 4 `EdgeCurve` variants round-trip | `step::reader::read_step(&str, &mut Topology) -> Vec<SolidId>` | `step::write_step(&Topology, &[SolidId]) -> String` |
| IGES | B-Rep | Round trips solids, curved faces as B-splines (see below) | `iges::reader::read_iges(&str, &mut Topology) -> Vec<SolidId>` | `iges::writer::write_iges(&Topology, &[SolidId]) -> String` |
| STL | Mesh-only by design | n/a (faceted) | `stl::read_stl(&[u8]) -> TriangleMesh`; `stl::read_stl_solid(topo, data, tol)` | `stl::write_stl(topo, solids, deflection, StlFormat)` |
| 3MF | Mesh-only by design | n/a | `threemf::read_threemf(data)`; `read_threemf_solid(topo, data, tol)` | `threemf::write_threemf(topo, solids, deflection)` |
| OBJ | Mesh-only by design | n/a | `obj::read_obj(&str)`; `read_obj_solid(topo, input, tol)` | `obj::write_obj(topo, solids, deflection)` |
| PLY | Mesh-only by design | n/a | `ply::read_ply(data)`; `read_ply_solid(topo, data, tol)` | `ply::write_ply(topo, solids, deflection, PlyFormat)` |
| glTF (GLB) | Mesh-only by design | n/a | `gltf::read_glb(data)`; `read_glb_solid(topo, data, tol)` | `gltf::write_glb(topo, solids, deflection)` |
| arena (native) | B-Rep, lossless binary | Faithful (full arena dump) | `arena_io::deserialize_solid(bytes, topo)` | `arena_io::serialize_solid(topo, solid_id)` |

**Mesh-only is by design, not a bug.** All five mesh `*_solid` readers delegate to
`stl::import::import_mesh` (`crates/io/src/stl/import.rs`), which welds vertices by
tolerance and auto-flips winding by signed volume. The result is a solid whose every
face is a planar triangle. A high-face-count all-planar solid out of STL/OBJ/PLY/3MF/GLB
is correct output. Do not file it as analytic degradation.

**IGES keeps solids, not analytic surfaces.** The writer sends each face as a 144 over its
108 or 128, each boundary as a 142 holding a 102 of 110s and 126s, arcs as exact rational
quadratics and curved analytic faces as the exact B-splines `convert_to_bspline` gives. The
reader sews 144s and bounded 108s by position into solids. The writer sends a cylinder as a 128,
so it reads back as NURBS. The reader skips other entities, solids sharing an edge in one file
come back as one, and the output is checked against this reader only. Use STEP when analytic
faces matter. A document's entities refer to each other by number, so documents cannot be joined
by appending them: `exportIgesSolids` writes several solids into one.

`StlFormat` has variants `Binary` and `Ascii` (`rg -n 'enum StlFormat'
crates/io/src/stl/writer.rs`). `PlyFormat` has variants `Ascii` and
`BinaryLittleEndian` (not `Binary`) (`rg -n 'enum PlyFormat'
crates/io/src/ply/writer.rs`). Errors
are one enum `IoError` in `crates/io/src/lib.rs` (`ParseError`, `UnsupportedEntity`,
`InvalidTopology`, plus transparent `Topology`/`Operations`/`Io`/`Zip`).

## STEP reader in one screen

Full anatomy in [reference.md](reference.md) section 1. The load-bearing facts:

- **Shapes come back as solids** (`rg -n 'SHAPE_ITEMS' crates/io/src/step/reader.rs`).
  `MANIFOLD_SOLID_BREP` and `BREP_WITH_VOIDS` become solids; each shell of a
  `SHELL_BASED_SURFACE_MODEL` and each face set of a `FACE_BASED_SURFACE_MODEL` becomes a
  solid of that one shell, which may be open (volume is meaningless there).
  `GEOMETRIC_SET` and wireframe reps are dropped silently.
- **Analytic surfaces round-trip as their exact type.** `PLANE`, `CYLINDRICAL_SURFACE`,
  `CONICAL_SURFACE`, `SPHERICAL_SURFACE`, `TOROIDAL_SURFACE` map to the matching
  `FaceSurface`; `LINE`/`CIRCLE`/`ELLIPSE` to `EdgeCurve`; `B_SPLINE_*` to NURBS.
  `SURFACE_OF_REVOLUTION` (`step/revolution.rs`) becomes the exact plane, cylinder, cone,
  sphere or torus its profile sweeps, else a rational NURBS revolution.
- **Unsupported entity = hard error, whole import fails.** `build_surface` and
  `build_curve_geometry` end in `_ => Err(IoError::UnsupportedEntity {..})`. One offset
  surface aborts the entire file. No best-effort mode.
- **Millimetres, placed** (`step/assembly.rs`). Each representation's length unit
  (SI prefix or `CONVERSION_BASED_UNIT`) scales its shapes to mm, and assembly placements
  (`ITEM_DEFINED_TRANSFORMATION` relationships, `MAPPED_ITEM`) put each shape where the
  assembly does, one copy per use. No pcurves: trimming is topological (vertex endpoints +
  edge-loop order); pcurve/seam records are ignored and recomputed downstream.
- **Missing seams are added** (`heal/src/fix/seam.rs`, through `operations::heal::close_seams`): a cylinder or cone face bounded by its rims
  alone, or a pointed cone by its base rim (with or without a `VERTEX_LOOP` apex), gets the
  seam line brepkit's primitives carry. Beyond that the reader does **no healing**.
- **Solid order follows the file**: shape records by id, each shape's placements in turn.

## Procedure: "this STEP imports wrong"

Goal is to separate three failure classes: reader bug/gap, unhealed geometry, genuinely
bad file. Checkpoints in brackets.

1. **Read and census.** `let solids = step::reader::read_step(&s, &mut topo)?;`
   [If `solids.len()` is short of the file's solid and surface-model count (times their
   assembly uses), the rest were dropped reps: reader gap, not your geometry.] Census surface types by walking
   `brepkit_topology::explorer::solid_faces(&topo, sid)?` and matching `face.surface()`
   (or the `type_tag` / `is_analytic` delegates from `math/src/traits.rs`).
   [All-NURBS where you expected analytic means either a lossy source file or the file
   genuinely stored B-splines; go to step 5.]
2. **Validate.** `brepkit_operations::validate::validate_solid(&topo, sid)?`; check
   `report.is_valid()`. [Errors here with surfaces that imported fine means unhealed
   geometry, go to step 6.]
3. **Tessellate and watertight-check.** `brepkit_operations::tessellate::tessellate_solid`
   then `is_watertight` / `boundary_edge_count`. See the solid-verification and
   tessellation siblings.
4. **Classify.** Use ray-cast `brepkit_check::classify::classify_point`
   (`crates/check/src/classify/mod.rs`). [Never trust `classify_point_winding` /
   `classify_point_robust` on faceted or NURBS solids; that mistake has cost prior
   debuggers a wrong theory.]
5. **Classify the failure:**
   - *Reader bug/gap*: `IoError::UnsupportedEntity { entity }` (grep the name against the
     `build_surface` / `build_curve_geometry` arms), or fewer solids than the file's brep
     count.
   - *Unhealed geometry*: imports, but `validate_solid` flags gaps/orientation, or
     surfaces came in as NURBS. Heal after import (step 6).
   - *Genuinely bad file*: open it in an external STEP viewer; if malformed there too,
     it is the file.
6. **Heal after import** (verified names, `crates/operations/src/heal.rs`):
   - `heal_solid` / `repair_solid`: gaps, orientation, degenerate edges, coincident
     vertices, wire spurs.
   - `convert_to_elementary(topo, solid, tolerance)`: analytic recovery, the inverse of
     convert-to-bspline. Recovers Cylinder/Cone/Sphere/Torus/Plane and Circle/Line/Ellipse
     from NURBS that were exported by systems that emit everything as B-splines. Caveat:
     recognition is tolerance-driven and can reconstruct slightly different parameters than
     the original (overfit risk), and it is non-transactional (checkpoint first if you need
     atomicity).
   - `brepkit_heal::upgrade::unify_same_domain::unify_same_domain`: merge coplanar /
     co-cylindrical adjacent faces (wasm `unifyFaces`).

## The analytic round-trip check (why the reader must be trustworthy)

Write, read back, assert the surface/curve *type* survived. Canonical test:
`step_roundtrip_cylinder_surface_type` in `crates/io/tests/cross_format.rs` writes a
cylinder, `read_step`s it, asserts a face `matches!(.., FaceSurface::Cylinder(_))`.

Why it matters: fixtures for every other skill lean on the reader. The workflow is build a
case in the brepjs tool, `exportSTEP(operand)` to a file, `read_step` it, debug the real
geometry. **Before trusting a STEP fixture, confirm the operands round-trip analytic
(CIRCLE/CYLINDER, not NURBS).** An all-NURBS import of an analytic part means you are
debugging a different solid than the one that failed. If a file stores an analytic part as
B-splines, `convert_to_elementary` (or `recognize_surface` / `recognize_curve` in
`crates/geometry/src/convert/`) recovers it, but can overfit slightly different numbers.
When a STEP fixture will not preserve the failing state at all (in-memory-id-specific bugs),
escalate to the lossless arena dump (`serializeSolid` / `deserializeSolid` in wasm;
`arena_io::serialize_solid` / `deserialize_solid` in Rust).

## Writer conformance basics

The STEP writer (`crates/io/src/step/writer.rs`) emits ISO-10303-21 with
`FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'))`, length unit `SI_UNIT(.MILLI.,.METRE.)`
(millimetres), angle unit radians. Surface/curve coverage is exhaustive: every
`FaceSurface` and `EdgeCurve` variant has a real STEP entity (no drops, unlike IGES).
The writer takes `&[SolidId]` (multi-solid) and errors `InvalidTopology` on an empty slice.

Sanity-check output two ways: (a) re-read it and run the type + volume asserts above
(pattern `step_output_has_valid_syntax` checks the `ISO-10303-21;` / `HEADER;` / `DATA;` /
`END-ISO-10303-21;` envelope); (b) open it in an external STEP viewer.

## Adding a format (Recipe 2)

Pattern: `obj/` (simplest), `step/` (most complex).

1. Create `io/src/format/mod.rs`, with `reader.rs` and `writer.rs` beside it.
2. Add the module to `io/src/lib.rs`.
3. Writer: text formats return `String`, binary formats return `Vec<u8>`.
   - B-Rep, text: `pub fn write_step(topo: &Topology, solids: &[SolidId]) -> Result<String, IoError>`
   - Mesh, binary: `pub fn write_ply(topo, solids, deflection, format) -> Result<Vec<u8>, IoError>`
4. Reader: a B-Rep reader takes the input first and `topo` second, and returns every solid
   in the file: `pub fn read_step(input: &str, topo: &mut Topology) -> Result<Vec<SolidId>, IoError>`.
   A mesh format has two readers, as "Mesh reader convention" below says.
5. Add the bindings `importFormat` and `exportFormat` in `bindings/io.rs`.
6. Add rows for the files to `.claude/skills/module-map/io.md`.

Details:

- **wasm bindings live in `bindings/io.rs`, not `kernel.rs`.** The whole file is
  `#![cfg(feature = "io")]` and `io` is a **default** feature; bindings are auto-gated, add
  no new cfg.
- **Skip batch dispatch.** `rg -in 'step|import|export'
  crates/wasm/src/bindings/batch.rs` has no hits; I/O ops are direct `BrepKernel` methods.
- **Round-trip / golden tests go in `crates/io/tests/`** (crate-level), model on
  `cross_format.rs`; golden data in `crates/io/tests/data/`.
- **Mesh reader convention:** expose both `read_<fmt>(data) -> TriangleMesh` and
  `read_<fmt>_solid(topo, data, tolerance) -> SolidId` (delegates to `import_mesh`).

## Pitfalls: what NOT to conclude

| Observation | Wrong conclusion | Reality |
|-------------|------------------|---------|
| Import returned fewer solids than the file has | Reader lost geometry | Only solids and surface models become shapes; `GEOMETRIC_SET` and wireframe reps are dropped silently. Grep the file for its shape rep type. |
| OBJ/STL import is all planar triangles | Import degraded analytic surfaces | Mesh formats carry no analytic data; a faceted solid is correct output. |
| STEP surfaces all came in as NURBS | Reader bug | The file likely stored B-splines. Confirm in a viewer, then `convert_to_elementary`. |
| `UnsupportedEntity` error | The file is corrupt | The reader hit a surface/curve type with no arm. It is a reader gap; the file may be fine. |
| Fixture volume matches, so the fixture is faithful | Fixture reproduces the bug | If it round-tripped to NURBS you are debugging a different solid. Assert the surface *type*, or use the arena dump. |
| IGES import read a cylinder | It came back analytic | It reads as NURBS: the writer sends curved faces as 128 B-splines, and the reader does not recognize analytic surfaces in them. Use STEP or arena for analytic faces. |
| A part shows up several times | Reader duplicated geometry | The assembly uses it several times; each placement is its own solid. |
| Coordinates look 25.4x off | Reader ignores units | Output is always mm; a tool that assumed the file's own unit needs converting. |

## Sibling skills

- **solid-verification**: the measure / validate / watertight / classify bar in depth.
- **analytic-preservation**: keeping and recovering typed analytic surfaces; the census.
- **tessellation**: watertightness and periodic-band meshing after import.
- **testing** and **parity-benchmarking**: capturing faithful fixtures (STEP or arena)
  from a real tool scenario.
- **wasm-bindings**: exposing a new format's import/export on `BrepKernel`.

## Reference

STEP entity-to-topology mapping, the exact match arms, and the healing-pass catalog:
[reference.md](reference.md).
