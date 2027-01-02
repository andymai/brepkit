# blend (L2)

Paths are under `crates/blend/src/`.

| Task | File(s) |
|------|---------|
| Public API, `BlendError`, `BlendResult` | `lib.rs` |
| Radius law (constant, linear, S-curve, custom) | `radius_law.rs` |
| Spine (edge chain, arc-length parameterization) | `spine.rs` |
| Cross-section (contact points, center, radius) | `section.rs` |
| Stripe (fillet band, contact curves, PCurves) | `stripe.rs` |
| Blend constraint functions | `blend_func.rs` |
| Newton-Raphson walking engine | `walker.rs` |
| Analytic fast paths (plane-plane, plane-cyl, etc.) | `analytic.rs` |
| Fillet builder (orchestration) | `fillet_builder.rs` |
| A leg's foot on a curved wall crossing a round's contact: the leg runs on to the band | `fillet_builder/foot_across_outline.rs` |
| Closed B-spline rim whose curve meets itself at an angle, cut in two halves before it is rounded | `kinked_rim.rs` |
| Closed rim whose outline bends tighter than the round's radius, rounded past its tips and folded off along a crease | `tight_tip.rs` |
| Rim of a plane cap on a cylinder wall lower than the radius near the rim's ends, rounded by balls that roll over the concave edge the wall ends on | `rim_roll_over.rs` |
| Closed rim of a plane face on a B-spline wall lower than the round reaches along part of the rim: the ball rolls on to the face joined smoothly past it | `rim_run_on.rs` |
| Closed rim on a leaning B-spline wall whose outline bends tighter than the round's radius, its sheets cut off along the creases they fold on | `folded_rim.rs` |
| Two rounds on a narrow face whose edges lean toward each other: the second rests on the first's contact | `fillet_builder/leaning_pivot.rs` |
| Chamfer builder (orchestration) | `chamfer_builder.rs` |
| Vertex blend / corner solver | `corner.rs` |
| A walked round whose end runs past the far end of its cap's corner edge | `fillet_builder/end_past_corner.rs` |
| A round whose contact lies all off its face refused; the piece of a face left past a round turned right side out | `fillet_builder/off_face.rs` |
| Two rounds a short step of the outline sets apart, each ended on the step's plane | `corner/step.rs` |
| A band whose side stands still over a stretch (a cut crossing), cut into a face for each stretch | `standing_band.rs` |
| Corner set back along its rounds (patches and surgery) | `setback_corner.rs` |
| Walked rounds set back to their common ball at a convex corner | `walked_setback.rs` |
| Face trimming along contact curves | `trimmer.rs` |
| Shared builder utilities | `builder_utils.rs` |
