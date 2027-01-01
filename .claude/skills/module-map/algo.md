# algo (L2)

Paths are under `crates/algo/src/`.

| Task | File(s) |
|------|---------|
| GFA entry point | `gfa.rs` |
| Boolean operation selection | `bop.rs` |
| Error types | `error.rs` |
| GFA data structures (Pave, PaveBlock, GfaArena) | `ds/pave.rs`, `ds/arena.rs` |
| Intersection curve data | `ds/curve.rs` |
| Face classification state | `ds/face_info.rs` |
| PaveFiller orchestrator | `pave_filler/mod.rs` |
| Phases VV/VE/EE/VF/EF/FF | `pave_filler/phase_*.rs` |
| Sections along loose tool edges (imprint) | `pave_filler/tool_edges.rs` |
| A short section of a cylinder and a B-spline wall, traced between the two corners the faces share | `pave_filler/phase_ff/between_corners.rs` |
| A NURBS face's pcurves in its surface's parameters (on which side of its wires a point lies) | `pave_filler/nurbs_trim.rs` |
| Whether a NURBS surface's sides keep apart (no seam, fold or pole), for phase EF and the ray cast | `nurbs_sides.rs` |
| A proved bound on how far a B-spline curve lies from a face's surface (plane, analytic or B-spline) | `surface_reach.rs` |
| Tolerances of B-spline sections, proved off both of their faces, for linking a section with a boundary edge | `pave_filler/section_tolerance.rs` |
| Pave block splitting + edge creation | `pave_filler/make_blocks.rs`, `pave_filler/make_split_edges.rs` |
| FaceInfo population | `pave_filler/fill_face_info.rs` |
| Builder (face splitting + assembly) | `builder/mod.rs`, `builder/assemble.rs` |
| Face splitting (UV-space) | `builder/face_splitter/` (mod, containment, conversion, edge_splitting, pole_round, sampling, special_cases, tube_band), `builder/classify_2d.rs` |
| A closed B-spline wall cut from one of its rims and back to it (a bar standing across the rim), or through to its other rim: the notch or strip and the piece with the seam | `builder/face_splitter/rim_notch.rs` |
| A ball face with a pole of every chart on it, split about the pole it holds | `builder/face_splitter/pole_round.rs` |
| PCurve computation | `builder/pcurve_compute.rs` |
| Pcurves of edges on a B-spline face, each proved within a tolerance of its edge (proved in each GFA store, so phase EF boxes a face by its own part of its surface) | `builder/nurbs_pcurve.rs`, `ds/shape_store.rs` |
| Plane frame (3D↔UV projection) | `builder/plane_frame.rs` |
| Wire loop reconstruction | `builder/wire_builder.rs` |
| Split types + face class | `builder/split_types.rs`, `builder/face_class.rs` |
| Face image population | `builder/fill_images.rs`, `builder/fill_images_faces.rs` |
| Same-domain face merging | `builder/same_domain.rs` |
| Interference indexing | `ds/interference.rs`, `ds/shape_index.rs` |
| Analytic classifier (8 variants) | `classifier/analytic.rs` |
| Ray-cast classifier | `classifier/ray_cast.rs` |
