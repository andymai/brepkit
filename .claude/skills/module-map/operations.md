# operations (L3)

Paths are under `crates/operations/src/`.

| Task | File(s) |
|------|---------|
| Primitives (box, cylinder, cone, sphere, torus) | `primitives.rs` |
| Boolean (union/cut/intersect) | `boolean/` (mod, types, classify, assembly, tests) |
| Mesh boolean (co-refinement) | `mesh_boolean.rs` |
| Extrude, Revolve, Sweep, Loft, Pipe | `extrude.rs`, `revolve.rs`, `sweep.rs`, `loft.rs`, `pipe.rs` |
| Loft along guide rails and under end conditions | `loft/network.rs` |
| The sections and walls of a sweep or pipe along any path, each profile edge on its own curve | `sweep/exact.rs` (frames, scale laws, corners, fitted trajectories), `sweep/chain.rs` (rings, walls, caps) |
| Sweep along a closed planar chain of lines and arcs | `sweep/spine.rs` |
| Helical sweep | `helix.rs` |
| Chamfer, Fillet | `chamfer.rs`, `fillet/` (mod, rolling_ball, g1_chain, concave_end, geometry, radius_law, helpers, tests) |
| Chamfer along chains of lines and arcs (tangent joins, corners, cylinder rulings, ends on a plane), one or two distances | `chamfer_chain.rs` |
| Chamfer the convex arcs of a cylinder's rim beside a block standing on it, by cutting each arc's bevel ring kept to its cap | `chamfer_arcs.rs` |
| Chamfer separate straight edges between planes, ending on planes square to them, by cutting their bevels' prisms | `chamfer_prism.rs` |
| Shell (hollow solid) | `shell_op.rs` |
| Draft (taper faces) | `draft.rs` |
| Section / Split | `section.rs`, `split.rs` |
| Imprint faces and edges on a solid, split it by faces | `imprint.rs` |
| Transform, Mirror, Copy | `transform.rs`, `mirror.rs`, `copy.rs` |
| Measure (bbox, area, volume, CoM) | `measure/` (mod, volume, area, bounding_box, edge_length, helpers) |
| Distance queries | `distance.rs` |
| Tessellation | `tessellate/` (mod, face, planar, nonplanar, nurbs, solid, touches, edge_sampling, mesh_ops, tests) |
| Point classification (in/on/out solid) | `classify.rs` |
| Offset face / solid | `offset_face.rs`, `offset_v2.rs` (delegates to brepkit-offset), `offset_trim.rs` |
| Offset wire | `offset_wire.rs` |
| Face filling (Coons patch) | `fill_face.rs` |
| Blend, match and fair surfaces with G0/G1/G2 control | `blend_surface.rs`, `blend_surface/` (chain, neighbour, rows, spline, match_edge, fair, fold) |
| Shape healing | `heal.rs` |
| Defeaturing | `defeature.rs` |
| Feature recognition | `feature_recognition.rs` |
| Pattern (linear/circular) | `pattern.rs` |
| Shape queries (edge filtering) | `query.rs` |
| Sewing | `sew.rs` |
| Thickening | `thicken.rs` |
| Untrimming | `untrim.rs` |
| Validation | `validate.rs` |
| Assembly management | `assembly.rs` |
| 2D sketch constraint solver | `sketch.rs` |
| Evolution tracking | `evolution.rs` |
| Compound operations | `compound_ops.rs` |
| Blend v2 wrappers (fillet/chamfer) | `blend_ops.rs` |
| Round a prism cap's whole rim when the walls are shorter than the radius (the ball rolls over the floor's rim) | `fillet_short_wall.rs` |
| A straight edge ending at a step in the wall beside it narrower than the round: the round runs on past the step to the part's end | `fillet_past_step.rs` |
| Round straight edges between planes and cylinders along them by cutting their prisms, kept to the walls of faces narrower than the round | `fillet_prism.rs` |
| Round a convex circular rim (whole or an arc, a plane cap on a coaxial wall) by cutting the ring its section sweeps, less the ring's pieces the part keeps apart from the rim | `fillet_rim_ring.rs` |
| Round edges a straight-walled hole's mouth reaches under: fill the hole just under its mouth, round, and cut the slice out again | `fillet_over_mouth.rs` |
| Round edges a recess's mouth reaches under: fill the recess, round the filled part, and cut the recess out again | `fillet_over_recess.rs` |
| Round a rim over a lug on the wall (or a pocket in it), its top nearer the rim than the round reaches, also standing across the edge where an older round meets the wall: take the lug off (fill the pocket), round the bare wall, and fuse it back (cut it out) with its sides run on | `fillet_over_lug.rs` |
| Round a rim that ends on two tighter rounds, with the edges at its ends: a torus, and a tangent patch at each end | `fillet_between_rounds.rs` |
| Round the mitred corners of a rim rounded tighter before, its round run on round each corner as a torus | `fillet_mitred_rim.rs` |
| Round a straight hollow edge over a wall lower than the round (a gear tooth's root): a cylinder from the root on to the flank, the wall gone | `fillet_swallowed_wall.rs` |
| Round edges past corner arcs tighter than the round: the straight rounds meet in a crease over each, a band turned about the arc's axis below it | `fillet_tight_corner.rs` |
| Edges a file stored off the faces they bound, redrawn on a copy where those faces cross | `redrawn_edges.rs` |
| Cavities that an offset closes up, and walls that it moves past each other | `offset_walls.rs` |
| Shared winding utilities | `winding.rs` |
| Edge projection with hidden-line removal | `projection.rs` |
| Loft end caps | `cap.rs` |
| Open shells from open wires (extrude, revolve, loft, sweep) | `sheet.rs` |
| Keep a solid's cavities through an outer-shell rebuild | `cavities.rs` |
