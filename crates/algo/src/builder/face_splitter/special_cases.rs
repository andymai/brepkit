//! Special topology handlers for face splitting edge cases.

use brepkit_math::madd::Madd;
use brepkit_math::vec::{Point2, Point3, Vec2};
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::{FaceId, FaceSurface};

use super::super::plane_frame::PlaneFrame;
use super::super::split_types::{OrientedPCurveEdge, SectionEdge, SplitSubFace};
use super::conversion::uv_endpoints_from_pcurve;
use super::edge_splitting::split_boundary_edges_at_3d_points;
use crate::ds::Rank;

/// Split a face with no seam edges directly into cap + remainder sub-faces.
///
/// Faces whose boundary consists entirely of Line edges (no seam edges)
/// can't be split by the wire builder (it needs vertical seam connections).
/// This function bypasses the wire builder and constructs sub-faces
/// geometrically from the section edges:
///
/// - **Cap**: bounded by the section arcs chained into one closed loop.
/// - **Remainder**: when the cap loop stays interior, the original boundary
///   with the reversed cap as a hole; when a cap arc runs along the face
///   boundary (e.g. the in-region equator arc of a faceted sphere whose
///   boundary polygon is inscribed in the same circle), the covered boundary
///   edges are replaced by the arc, and the remainder is chained from the
///   uncovered boundary edges plus the reversed non-coincident arcs.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn split_noseam_face_direct(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    wire_pts: &[Point3],
    holes: &[Vec<OrientedPCurveEdge>],
    tol: f64,
) -> Vec<SplitSubFace> {
    let close_tol = tol * 100.0;

    // Helper: return the face unsplit (used in fallback paths).
    let unsplit = || {
        vec![SplitSubFace {
            surface: surface.clone(),
            outer_wire: boundary_edges.to_vec(),
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: None,
        }]
    };

    // Collect open section arcs on this face, plus any closed-circle sections
    // (interior cap circles, e.g. a latitude cut that stays inside one
    // hemisphere) which become holes in the assembled region.
    let mut open_sections: Vec<OrientedPCurveEdge> = Vec::new();
    let mut closed_sections: Vec<OrientedPCurveEdge> = Vec::new();
    for section in sections {
        let pcurve_on_this_face = match rank {
            Rank::A => &section.pcurve_a,
            Rank::B => &section.pcurve_b,
        };

        let precomputed_uv = match rank {
            Rank::A => section.start_uv_a.zip(section.end_uv_a),
            Rank::B => section.start_uv_b.zip(section.end_uv_b),
        };
        let (start_uv, end_uv) = precomputed_uv.unwrap_or_else(|| {
            uv_endpoints_from_pcurve(
                pcurve_on_this_face,
                section.start,
                section.end,
                surface,
                wire_pts,
            )
        });

        let edge = OrientedPCurveEdge {
            curve_3d: section.curve_3d.clone(),
            pcurve: pcurve_on_this_face.clone(),
            start_uv,
            end_uv,
            start_3d: section.start,
            end_3d: section.end,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };

        // Full-circle section edges (start approx end in 3D) are interior caps;
        // open arcs were produced by the FF boundary-crossing split.
        if (section.start - section.end).length() < tol {
            closed_sections.push(edge);
        } else {
            open_sections.push(edge);
        }
    }

    if open_sections.is_empty() {
        return unsplit();
    }

    // Chain the arcs into a single closed loop, greedily matching endpoints
    // (with reversal). When the open arcs are disjoint (each crossing the
    // boundary at distinct points, sharing no endpoints — e.g. a sphere
    // hemisphere cut by several box faces along great-circle arcs), they
    // cannot chain alone; assemble the regions by interleaving the boundary
    // sub-segments between the arcs (a UV-space planar arrangement).
    let Some(cap_edges) = chain_closed_loop(open_sections.clone(), close_tol) else {
        return split_noseam_by_arrangement(
            surface,
            boundary_edges,
            &open_sections,
            &closed_sections,
            holes,
            rank,
            reversed,
            face_id,
            tol,
        );
    };
    // A closed section inside the face (a box's top across a patch around
    // the pole) splits one of the two pieces below: the interior cap below
    // nests it in the piece holding it, and the pieces along the boundary
    // fail the face rather than keep a piece whole over it. One in the
    // boundary's own plane runs along the boundary.
    let boundary_plane = seam_plane(boundary_edges);
    let on_boundary = |c: &OrientedPCurveEdge| {
        boundary_plane.is_some_and(|(n, at)| {
            edge_samples(c, 8)
                .iter()
                .all(|p| (*p - at).dot(n).abs() <= 1e3 * tol)
        })
    };
    let interior_closed: Vec<OrientedPCurveEdge> = closed_sections
        .iter()
        .filter(|c| !on_boundary(c))
        .cloned()
        .collect();

    // Boundary edges covered by a cap arc: both segment endpoints lie on
    // the arc's circle within its angular span. Those edges are replaced
    // by the (exact) arc in the cap; the remainder must not reuse them.
    let covered: Vec<bool> = boundary_edges
        .iter()
        .map(|be| cap_edges.iter().any(|arc| arc_covers_segment(arc, be, tol)))
        .collect();
    let coincident: Vec<bool> = cap_edges
        .iter()
        .map(|arc| {
            boundary_edges
                .iter()
                .zip(&covered)
                .any(|(be, &cov)| cov && arc_covers_segment(arc, be, tol))
        })
        .collect();

    let reverse_of = |e: &OrientedPCurveEdge| OrientedPCurveEdge {
        curve_3d: e.curve_3d.clone(),
        pcurve: e.pcurve.clone(),
        start_uv: e.end_uv,
        end_uv: e.start_uv,
        start_3d: e.end_3d,
        end_3d: e.start_3d,
        forward: !e.forward,
        source_edge_idx: e.source_edge_idx,
        pave_block_id: e.pave_block_id,
    };

    if covered.iter().any(|&c| c) && !interior_closed.is_empty() {
        return Vec::new();
    }
    if covered.iter().any(|&c| c) {
        // Cap loop runs along part of the boundary: remainder = uncovered
        // boundary edges + reversed non-coincident arcs, chained closed.
        let mut pool: Vec<OrientedPCurveEdge> = boundary_edges
            .iter()
            .zip(&covered)
            .filter(|&(_, &cov)| !cov)
            .map(|(be, _)| be.clone())
            .collect();
        for (arc, &coin) in cap_edges.iter().zip(&coincident) {
            if !coin {
                pool.push(reverse_of(arc));
            }
        }
        // An arc riding the boundary that ends partway along a chord (a box
        // floor in the equator's plane, its walls meeting the equator
        // between the chordal vertices) leaves the uncovered chords short of
        // its ends, so no remainder closes. The arrangement rebuilds the
        // seam as its exact circle and splits it where the other arcs reach
        // it, which lays the riding arc's span down again as a seam arc. Only
        // an arc flush with the boundary's plane at the vertex scale does: a
        // floor a few 1e-6 off it would leave the seam arcs' ends off their
        // circle.
        let Some(remainder) = chain_closed_loop(pool, close_tol) else {
            let flush = |a: &OrientedPCurveEdge| {
                boundary_plane.is_some_and(|(n, at)| {
                    edge_samples(a, 8)
                        .iter()
                        .all(|p| (*p - at).dot(n).abs() <= tol * 10.0)
                })
            };
            let riding_flush = cap_edges
                .iter()
                .zip(&coincident)
                .filter(|&(_, &coin)| coin)
                .all(|(arc, _)| flush(arc));
            let crossing: Vec<OrientedPCurveEdge> = cap_edges
                .iter()
                .zip(&coincident)
                .filter(|&(_, &coin)| !coin)
                .map(|(arc, _)| arc.clone())
                .collect();
            if crossing.is_empty() || !riding_flush {
                return Vec::new();
            }
            return split_noseam_by_arrangement(
                surface,
                boundary_edges,
                &crossing,
                &closed_sections,
                holes,
                rank,
                reversed,
                face_id,
                tol,
            );
        };
        // The remainder starts on the face's own boundary, so it keeps the
        // face's winding; the cap chained its arcs whichever way they came
        // and must run each arc it shares with the remainder the other way.
        let runs_with_remainder = cap_edges
            .iter()
            .zip(&coincident)
            .filter(|&(_, &coin)| !coin)
            .find_map(|(arc, _)| {
                remainder.iter().find_map(|e| {
                    let same = (e.start_3d - arc.start_3d).length() < close_tol
                        && (e.end_3d - arc.end_3d).length() < close_tol;
                    let opposite = (e.start_3d - arc.end_3d).length() < close_tol
                        && (e.end_3d - arc.start_3d).length() < close_tol;
                    (same || opposite).then_some(same)
                })
            });
        let cap_edges = if runs_with_remainder == Some(true) {
            reverse_loop(&cap_edges)
        } else {
            cap_edges
        };

        let cap_interior = sphere_loop_interior(surface, &cap_edges);
        let remainder_interior = sphere_loop_interior(surface, &remainder);
        return vec![
            SplitSubFace {
                surface: surface.clone(),
                outer_wire: cap_edges,
                inner_wires: Vec::new(),
                reversed,
                parent: face_id,
                rank,
                precomputed_interior: cap_interior,
            },
            SplitSubFace {
                surface: surface.clone(),
                outer_wire: remainder,
                inner_wires: Vec::new(),
                reversed,
                parent: face_id,
                rank,
                precomputed_interior: remainder_interior,
            },
        ];
    }

    // Cap loop is interior to the boundary: cap + band-with-hole. The chain
    // runs whichever way its arcs came; the cap wants it counter-clockwise
    // about the outward normal and the hole the reverse, or the band's hole
    // winds with its outer wire, which no whole-face flip can repair.
    let cap_edges = if sphere_loop_counter_clockwise(surface, &cap_edges) == Some(false) {
        reverse_loop(&cap_edges)
    } else {
        cap_edges
    };
    let hole_edges = reverse_loop(&cap_edges);
    // The face's own holes are attached to the pieces afterwards, which
    // does not weigh them against a nested section's patch.
    if !interior_closed.is_empty() && !holes.is_empty() {
        return Vec::new();
    }
    if !interior_closed.is_empty() {
        return nest_closed_sections(
            surface,
            boundary_edges,
            cap_edges,
            &interior_closed,
            (rank, reversed, face_id),
        );
    }
    // The band's hole can run through a pole, where the generic hole test
    // reads no `(u, v)` polygon: sample the band clear of it here, or fail
    // the face rather than classify the band by a sample in its hole.
    let Some(band_interior) = region_sample(
        surface,
        boundary_edges,
        &[std::slice::from_ref(&hole_edges), holes].concat(),
    ) else {
        return Vec::new();
    };
    vec![
        SplitSubFace {
            surface: surface.clone(),
            outer_wire: cap_edges,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: None,
        },
        SplitSubFace {
            surface: surface.clone(),
            outer_wire: boundary_edges.to_vec(),
            inner_wires: vec![hole_edges],
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(band_interior),
        },
    ]
}

/// Whether a sphere region's `(u, v)` polygon holds `p`, read a turn either
/// way in `u`.
fn uv_region_holds(poly: &[brepkit_math::vec::Point2], p: brepkit_math::vec::Point2) -> bool {
    use brepkit_math::vec::Point2;
    use std::f64::consts::TAU;
    let u_min = poly.iter().map(|q| q.x()).fold(f64::INFINITY, f64::min);
    let u = u_min + (p.x() - u_min).rem_euclid(TAU);
    [u, u + TAU, u - TAU]
        .into_iter()
        .any(|u| super::super::classify_2d::point_in_polygon_2d(Point2::new(u, p.y()), poly))
}

/// A sphere face's interior cap and band with closed sections inside them
/// (a box whose floor and walls ring the pole and whose top cuts a circle
/// round it): each section is a hole of whichever piece holds most of its
/// samples in `(u, v)` and bounds a patch of its own, each piece sampled
/// clear of its holes. A section in the band round the cap (a tube's wall
/// circling a column's cap) holds the cap as its patch's hole. Empty (the
/// face fails) when a section lies in another's patch or a piece has no
/// clear sample.
fn nest_closed_sections(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    cap: Vec<OrientedPCurveEdge>,
    closed: &[OrientedPCurveEdge],
    (rank, reversed, face_id): (crate::ds::Rank, bool, FaceId),
) -> Vec<SplitSubFace> {
    use brepkit_math::vec::Point2;
    let FaceSurface::Sphere(sphere) = surface else {
        return Vec::new();
    };
    // Each section as its patch: counter-clockwise about the outward normal,
    // with the disc it bounds on its left.
    let patches: Vec<Vec<OrientedPCurveEdge>> = closed
        .iter()
        .map(|c| {
            let edge = vec![c.clone()];
            if sphere_loop_counter_clockwise(surface, &edge) == Some(false) {
                reverse_loop(&edge)
            } else {
                edge
            }
        })
        .collect();
    let patch_uv: Vec<Vec<Point2>> = patches
        .iter()
        .map(|p| sphere_region_polygon(sphere, p))
        .collect();
    let samples: Vec<Vec<Point2>> = patches
        .iter()
        .map(|p| sphere_loop_polyline(sphere, p))
        .collect();
    let held = |poly: &[Point2], pts: &[Point2]| {
        pts.iter().filter(|&&q| uv_region_holds(poly, q)).count() * 2 > pts.len()
    };
    for (i, pts) in samples.iter().enumerate() {
        if patch_uv
            .iter()
            .enumerate()
            .any(|(j, poly)| i != j && held(poly, pts))
        {
            return Vec::new();
        }
    }
    let cap_uv = sphere_region_polygon(sphere, &cap);
    let cap_pts = sphere_loop_polyline(sphere, &cap);
    let (mut cap_holes, mut band_holes) = (Vec::new(), Vec::new());
    let mut patch_holes: Vec<Vec<Vec<OrientedPCurveEdge>>> = vec![Vec::new(); patches.len()];
    for (i, (patch, pts)) in patches.iter().zip(&samples).enumerate() {
        if held(&cap_uv, pts) {
            cap_holes.push(reverse_loop(patch));
        } else {
            band_holes.push(reverse_loop(patch));
            if held(&patch_uv[i], &cap_pts) {
                patch_holes[i].push(reverse_loop(&cap));
            }
        }
    }
    if patch_holes.iter().all(Vec::is_empty) {
        band_holes.insert(0, reverse_loop(&cap));
    }
    let piece = |outer: Vec<OrientedPCurveEdge>, holes: Vec<Vec<OrientedPCurveEdge>>| {
        let inside = region_sample(surface, &outer, &holes)?;
        Some(SplitSubFace {
            surface: surface.clone(),
            outer_wire: outer,
            inner_wires: holes,
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(inside),
        })
    };
    let mut pieces = Vec::new();
    for built in [
        piece(cap, cap_holes),
        piece(boundary_edges.to_vec(), band_holes),
    ]
    .into_iter()
    .chain(
        patches
            .into_iter()
            .zip(patch_holes)
            .map(|(p, holes)| piece(p, holes)),
    ) {
        let Some(built) = built else {
            return Vec::new();
        };
        pieces.push(built);
    }
    pieces
}

/// Split a sphere face whose disjoint open arcs cannot chain alone into a
/// region sub-face, by interleaving the seam (boundary) sub-segments between
/// the arcs.
///
/// Each open arc crosses the seam boundary at its two endpoints. The seam is a
/// polygon inscribed in the seam circle, so the arcs land OFF its chords (by
/// the polygon sagitta) and the chords cannot be split at them. Instead
/// reconstruct the seam as its exact circle, split that at the crossings, and
/// trace the arrangement of (seam arcs + open arcs) in UV. Its regions are an
/// annular collar (it wraps fully around longitude) bounded by a scalloped
/// "bottom chain" (seam arcs alternating with the arcs), and a lune past each
/// chain of arcs, bounded by one seam arc; each interior latitude cap is an
/// inner hole of the region holding it.
#[allow(clippy::too_many_arguments)]
fn split_noseam_by_arrangement(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    open_sections: &[OrientedPCurveEdge],
    closed_sections: &[OrientedPCurveEdge],
    holes: &[Vec<OrientedPCurveEdge>],
    rank: crate::ds::Rank,
    reversed: bool,
    face_id: FaceId,
    tol: f64,
) -> Vec<SplitSubFace> {
    // Every arc here crosses the face, so when a region cannot be traced
    // the face fails (an empty split) instead of being kept whole: one
    // sample would then classify the whole hemisphere, which can close a
    // wrong solid the result gates accept.
    if open_sections.is_empty() {
        return Vec::new();
    }
    // The collar is the region holding the pole, and each region past a
    // chain of arcs (a section split over its crest is one chain of two
    // arcs) is a lune kept beside it, so one chain is enough: a half-space
    // across the seam, or a column whose corners reach inside the ball
    // joining three walls' arcs into one chain.
    let Some((seam_n, seam_p)) = seam_plane(boundary_edges) else {
        return Vec::new();
    };
    // Arcs that close into a loop of their own clear of the seam (a
    // column's corner dipping into the hemisphere beside a chain across
    // it) bound a hole and a patch, as a closed section does.
    let clear_of_seam = |p: Point3| (p - seam_p).dot(seam_n).abs() > tol * 1e3;
    let (inner_loops, open_sections) =
        split_off_closed_chains(open_sections, tol * 100.0, &clear_of_seam);
    let open_sections = open_sections.as_slice();
    // One chain from the seam through the pole and back (a wall holding the
    // axis, or two walls meeting on it) leaves no region holding the pole:
    // the face is the two lunes either side of the chain.
    if closed_sections.is_empty()
        && inner_loops.is_empty()
        && let Some(lunes) = split_into_lunes(
            surface,
            boundary_edges,
            open_sections,
            holes,
            (seam_n, seam_p),
            (rank, reversed, face_id),
            tol,
        )
    {
        return lunes;
    }
    // Arcs riding the seam (a box floor in the equator's plane, flush with it
    // at the vertex scale) split no region off. Where one ends between the
    // chordal vertices the face's chords cannot meet the pieces beside it
    // there, so the face stays whole with its seam rebuilt as the exact
    // circle split at those ends.
    let rides_seam = |a: &OrientedPCurveEdge| {
        edge_samples(a, 8)
            .into_iter()
            .all(|p| (p - seam_p).dot(seam_n).abs() <= tol * 10.0)
    };
    let off_vertex = |p: Point3| {
        boundary_edges
            .iter()
            .all(|e| (e.start_3d - p).length() >= tol * 100.0)
    };
    if closed_sections.is_empty()
        && inner_loops.is_empty()
        && open_sections.iter().all(rides_seam)
        && open_sections
            .iter()
            .any(|a| off_vertex(a.start_3d) || off_vertex(a.end_3d))
    {
        let Some(seam_arcs) = build_seam_arcs_split(
            surface,
            boundary_edges,
            open_sections,
            tol,
            SeamSplit::HalveWide,
        ) else {
            return Vec::new();
        };
        let Some(inside) = region_sample(surface, &seam_arcs, &[]) else {
            return Vec::new();
        };
        return vec![SplitSubFace {
            surface: surface.clone(),
            outer_wire: seam_arcs,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(inside),
        }];
    }
    // Any other chain through or near the pole leaves no region holding the
    // pole, or one the region polygons' chords misread, so no collar to keep.
    if let FaceSurface::Sphere(sphere) = surface
        && passes_near_pole(sphere, seam_n, open_sections)
    {
        return Vec::new();
    }
    let seam_ends = open_sections
        .iter()
        .flat_map(|a| [a.start_3d, a.end_3d])
        .filter(|&p| (p - seam_p).dot(seam_n).abs() <= tol * 1e3)
        .count();
    if seam_ends < 2 {
        return Vec::new();
    }

    // Reconstruct the seam as its exact circle and split it at the crossings,
    // so the seam arcs share endpoints EXACTLY with the open arcs. A seam of
    // circle arcs is split where the face across it splits it too, so it
    // takes no extra vertex there.
    let circle_seam = boundary_edges
        .iter()
        .all(|e| matches!(e.curve_3d, EdgeCurve::Circle(_)));
    let Some(seam_arcs) = build_seam_arcs_split(
        surface,
        boundary_edges,
        open_sections,
        tol,
        if circle_seam {
            SeamSplit::AtCrossings
        } else {
            SeamSplit::Halve
        },
    ) else {
        return Vec::new();
    };

    // Half-edge soup: every seam arc and every open arc in both orientations,
    // so the angular traversal can bound a region from either side.
    let both = |e: &OrientedPCurveEdge| -> [OrientedPCurveEdge; 2] {
        let rev = OrientedPCurveEdge {
            curve_3d: e.curve_3d.clone(),
            pcurve: e.pcurve.clone(),
            start_uv: e.end_uv,
            end_uv: e.start_uv,
            start_3d: e.end_3d,
            end_3d: e.start_3d,
            forward: !e.forward,
            source_edge_idx: e.source_edge_idx,
            pave_block_id: e.pave_block_id,
        };
        [e.clone(), rev]
    };
    let mut soup: Vec<OrientedPCurveEdge> = Vec::new();
    for e in &seam_arcs {
        soup.extend(both(e));
    }
    for a in open_sections {
        soup.extend(both(a));
    }

    // Trace the arrangement faces in UV. The shared seam plane (all crossings
    // at one latitude) makes the generic wire builder's endpoint-tangent sort
    // ambiguous, so use a dedicated tracer that reads each half-edge's
    // direction from its pcurve.
    let loops = trace_region_loops(&soup, tol * 10.0);

    let hole_loops: Vec<Vec<OrientedPCurveEdge>> = closed_sections
        .iter()
        .map(|c| vec![c.clone()])
        .chain(inner_loops)
        .collect();

    // Net longitude wound by a loop (≈ ±2π for a chain that encircles the
    // sphere once, ~0 for a lune or a back-and-forth chain). Robust where signed
    // UV area is degenerate (all arrangement vertices sit on the seam, v=0).
    // Read from the edges' own curves: an arc starting on the parameter seam
    // can carry a pcurve a turn out at that end, which runs the long way round.
    let net_u = |l: &[OrientedPCurveEdge]| -> f64 {
        use std::f64::consts::{PI, TAU};
        match surface {
            FaceSurface::Sphere(sphere) => {
                let poly = sphere_loop_polyline(sphere, l);
                if poly.len() < 2 {
                    return 0.0;
                }
                // Sum of shortest signed u-steps (each wrapped into
                // (-pi, pi]) — a discretization-independent winding measure.
                (0..poly.len())
                    .map(|i| {
                        let d = poly[(i + 1) % poly.len()].x() - poly[i].x();
                        d - TAU * ((d + PI) / TAU).floor()
                    })
                    .sum()
            }
            FaceSurface::Plane { .. }
            | FaceSurface::Cylinder(_)
            | FaceSurface::Cone(_)
            | FaceSurface::Torus(_)
            | FaceSurface::Nurbs(_) => loop_polyline_unwrapped(l).1,
        }
    };
    // A loop that runs out along a curve and back along it again. Two
    // different curves between the same two points (a section's arc and the
    // seam arc under it) bound a region.
    let middle = |e: &OrientedPCurveEdge| edge_samples(e, 2).get(1).copied();
    let loop_is_sliver = |l: &[OrientedPCurveEdge]| -> bool {
        for i in 0..l.len() {
            for j in (i + 1)..l.len() {
                if (l[i].start_3d - l[j].end_3d).length() < tol * 100.0
                    && (l[i].end_3d - l[j].start_3d).length() < tol * 100.0
                    && middle(&l[i])
                        .zip(middle(&l[j]))
                        .is_none_or(|(a, b)| (a - b).length() < tol * 100.0)
                {
                    return true;
                }
            }
        }
        false
    };

    // The collar's outer wire is the unique non-sliver loop encircling the
    // sphere once in longitude, and not one of seam arcs alone (the region
    // past the seam, which a broken trace can leave as the only other
    // winding loop). Orient it to wind as the parent boundary does, so the
    // collar is its interior.
    // A seam of circle arcs is the exact circle, and an arc 1e-4 off its
    // plane (a rod's footprint just past it) bounds a region beside it.
    let seam_band = if circle_seam { tol * 10.0 } else { tol * 1e3 };
    let on_seam = |e: &OrientedPCurveEdge| {
        edge_samples(e, 2)
            .iter()
            .all(|&p| (p - seam_p).dot(seam_n).abs() <= seam_band)
    };
    let parent_net_u = net_u(boundary_edges);
    let mut best: Option<usize> = None;
    for (i, l) in loops.iter().enumerate() {
        if l.len() < 2 || loop_is_sliver(l) || l.iter().all(&on_seam) {
            continue;
        }
        if net_u(l).abs() < std::f64::consts::PI {
            continue;
        }
        if best.is_none_or(|b| l.len() > loops[b].len()) {
            best = Some(i);
        }
    }

    let Some(region_idx) = best else {
        return Vec::new();
    };
    let mut region = loops[region_idx].clone();
    let flip = net_u(&region) * parent_net_u < 0.0;
    if flip {
        region = reverse_loop(&region);
    }

    // The lunes past the chains (a wall's cap cut off by the seam) lie on the
    // face too, and a cut keeps them. The walk traces every region of the
    // face with one orientation, the region past the seam with the other, so
    // a lune is a loop that runs a seam arc the way the collar does.
    let mut lunes: Vec<&Vec<OrientedPCurveEdge>> = Vec::new();
    if let Some(collar_way) = loops[region_idx]
        .iter()
        .find(|e| on_seam(e))
        .map(|e| e.forward)
    {
        for (i, l) in loops.iter().enumerate() {
            if i == region_idx || loop_is_sliver(l) || l.iter().all(&on_seam) {
                continue;
            }
            if l.iter().any(|e| on_seam(e) && e.forward == collar_way) {
                lunes.push(l);
            }
        }
    }

    // Each closed section on this hemisphere (a latitude cap, a bore's rim)
    // is a hole of the region holding most of its samples in `(u, v)`, and
    // bounds a patch of its own.
    let FaceSurface::Sphere(sphere) = surface else {
        return Vec::new();
    };
    let lune_uv: Vec<Vec<brepkit_math::vec::Point2>> = lunes
        .iter()
        .map(|l| sphere_region_polygon(sphere, l))
        .collect();
    let holds = |poly: &[brepkit_math::vec::Point2], p: brepkit_math::vec::Point2| {
        use std::f64::consts::TAU;
        let u_min = poly.iter().map(|q| q.x()).fold(f64::INFINITY, f64::min);
        let u = u_min + (p.x() - u_min).rem_euclid(TAU);
        [u, u + TAU, u - TAU].into_iter().any(|u| {
            super::super::classify_2d::point_in_polygon_2d(
                brepkit_math::vec::Point2::new(u, p.y()),
                poly,
            )
        })
    };
    let mut lune_holes: Vec<Vec<Vec<OrientedPCurveEdge>>> = vec![Vec::new(); lunes.len()];
    let mut collar_holes: Vec<Vec<OrientedPCurveEdge>> = Vec::new();
    let mut patches: Vec<(Vec<OrientedPCurveEdge>, Point3)> = Vec::new();
    // A section held by no lune must lie in the collar: one past a region
    // the trace missed would put a hole outside the collar.
    let collar_uv = sphere_region_polygon(sphere, &region);
    for hl in &hole_loops {
        let samples = sphere_loop_polyline(sphere, hl);
        let held = |r: &[brepkit_math::vec::Point2]| {
            samples.iter().filter(|&&p| holds(r, p)).count() * 2 > samples.len()
        };
        let home = lune_uv.iter().position(|r| held(r));
        if home.is_none() && !held(&collar_uv) {
            return Vec::new();
        }
        let hole = as_hole(hl, parent_net_u);
        let patch = reverse_loop(&hole);
        let Some(inside) = region_sample(surface, &patch, &[]) else {
            return Vec::new();
        };
        patches.push((patch, inside));
        match home {
            Some(k) => lune_holes[k].push(hole),
            None => collar_holes.push(hole),
        }
    }
    // A section inside another's patch would leave that patch a hole short.
    for (i, a) in hole_loops.iter().enumerate() {
        let a_pts: Vec<Point3> = a.iter().flat_map(|e| edge_samples(e, 8)).collect();
        let Some((n, c)) = loop_plane(&a_pts) else {
            return Vec::new();
        };
        let apex_side = (patches[i].1 - c).dot(n);
        for (j, b) in hole_loops.iter().enumerate() {
            if i != j
                && b.iter()
                    .flat_map(|e| edge_samples(e, 8))
                    .all(|p| (p - c).dot(n) * apex_side > 0.0)
            {
                return Vec::new();
            }
        }
    }

    // Each region's classification sample lies inside it and clear of its
    // holes: a sample in a hole reads the hole's patch instead. The face's
    // own holes go to the pieces afterwards, and a sample keeps clear of
    // them too.
    let Some(interior_3d) = region_sample(surface, &region, &[&collar_holes[..], holes].concat())
    else {
        return Vec::new();
    };
    let mut pieces = vec![SplitSubFace {
        surface: surface.clone(),
        outer_wire: region,
        inner_wires: collar_holes,
        reversed,
        parent: face_id,
        rank,
        precomputed_interior: Some(interior_3d),
    }];
    for (l, lune_holes) in lunes.into_iter().zip(lune_holes) {
        let outer_wire = if flip { reverse_loop(l) } else { l.clone() };
        let Some(interior) =
            region_sample(surface, &outer_wire, &[&lune_holes[..], holes].concat())
        else {
            return Vec::new();
        };
        pieces.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire,
            inner_wires: lune_holes,
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(interior),
        });
    }
    for (outer_wire, interior) in patches {
        pieces.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(interior),
        });
    }
    pieces
}

/// A closed section as a hole of the region around it. The regions wind as
/// the face's boundary does (`parent_net_u`), so a hole that winds the axis
/// (a latitude cap's rim) winds against it, and any other hole runs
/// clockwise in `(u, v)`, `u` unwrapped along it (it can straddle the seam).
fn as_hole(section: &[OrientedPCurveEdge], parent_net_u: f64) -> Vec<OrientedPCurveEdge> {
    use std::f64::consts::PI;
    let (unwrapped, net_u) = loop_polyline_unwrapped(section);
    let reverse = if net_u.abs() > PI {
        net_u * parent_net_u > 0.0
    } else {
        let area: f64 = (0..unwrapped.len())
            .map(|i| {
                let (a, b) = (unwrapped[i], unwrapped[(i + 1) % unwrapped.len()]);
                a.0.madd(b.1, -(b.0 * a.1))
            })
            .sum();
        area > 0.0
    };
    if reverse {
        reverse_loop(section)
    } else {
        section.to_vec()
    }
}

/// A point of a sphere face region well inside it: the candidate of a grid
/// over its `(u, v)` box that lies within its outer loop (closed through the
/// pole on its left when it winds the axis) and outside its holes, farthest
/// from all of them.
fn region_sample(
    surface: &FaceSurface,
    outer: &[OrientedPCurveEdge],
    holes: &[Vec<OrientedPCurveEdge>],
) -> Option<Point3> {
    use brepkit_math::vec::Point2;
    use std::f64::consts::TAU;
    // Grid points across `u` and `v`: a coarse grid first, the fine one for a
    // region the coarse one misses.
    const COARSE: (usize, usize) = (12, 6);
    const FINE: (usize, usize) = (48, 24);
    let FaceSurface::Sphere(sphere) = surface else {
        return None;
    };
    let outer_uv = sphere_region_polygon(sphere, outer);
    if outer_uv.len() < 3 {
        return None;
    }
    // A hole runs against its region, so its own patch (on its right) is
    // what a hole that winds the axis closes around.
    let hole_uv: Vec<Vec<Point2>> = holes
        .iter()
        .map(|h| sphere_region_polygon(sphere, &reverse_loop(h)))
        .filter(|h| h.len() >= 3)
        .collect();
    let shifted = |poly: &[Point2], p: Point2| -> [Point2; 3] {
        let u_min = poly.iter().map(|q| q.x()).fold(f64::INFINITY, f64::min);
        let u = u_min + (p.x() - u_min).rem_euclid(TAU);
        [u, u + TAU, u - TAU].map(|u| Point2::new(u, p.y()))
    };
    let inside = |poly: &[Point2], p: Point2| {
        shifted(poly, p)
            .into_iter()
            .find(|&q| super::super::classify_2d::point_in_polygon_2d(q, poly))
    };
    // The squared distance from `q` to `poly`'s sides, or any value no more
    // than `floor` once it is known to be at most that.
    let reach = |poly: &[Point2], q: Point2, floor: f64| -> f64 {
        let mut near = f64::INFINITY;
        for k in 0..poly.len() {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            let (ab, aq) = (b - a, q - a);
            let t = (aq.x().madd(ab.x(), aq.y() * ab.y())
                / ab.x().madd(ab.x(), ab.y() * ab.y()).max(f64::MIN_POSITIVE))
            .clamp(0.0, 1.0);
            let (dx, dy) = (aq.x() - ab.x() * t, aq.y() - ab.y() * t);
            near = near.min(dx.madd(dx, dy * dy));
            if near <= floor {
                break;
            }
        }
        near
    };
    let (u_lo, u_hi) = outer_uv
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), q| {
            (a.min(q.x()), b.max(q.x()))
        });
    let (v_lo, v_hi) = outer_uv
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), q| {
            (a.min(q.y()), b.max(q.y()))
        });
    // The point of a grid over `(u, v)` farthest from the region's sides.
    let search = |(u0, u1): (f64, f64),
                  (v0, v1): (f64, f64),
                  (nu, nv): (usize, usize),
                  best: &mut Option<(f64, Point2)>| {
        for i in 0..nu {
            for j in 0..nv {
                #[allow(clippy::cast_precision_loss)]
                let p = Point2::new(
                    (u1 - u0).madd((i as f64 + 0.5) / nu as f64, u0),
                    (v1 - v0).madd((j as f64 + 0.5) / nv as f64, v0),
                );
                let Some(q) = inside(&outer_uv, p) else {
                    continue;
                };
                if hole_uv.iter().any(|h| inside(h, p).is_some()) {
                    continue;
                }
                let floor = best.map_or(-1.0, |(r, _)| r);
                let mut room = reach(&outer_uv, q, floor);
                for h in &hole_uv {
                    for s in shifted(h, p) {
                        room = room.min(reach(h, s, floor));
                    }
                }
                if room > floor {
                    *best = Some((room, p));
                }
            }
        }
    };
    let mut best: Option<(f64, Point2)> = None;
    search((u_lo, u_hi), (v_lo, v_hi), COARSE, &mut best);
    if best.is_none() {
        search((u_lo, u_hi), (v_lo, v_hi), FINE, &mut best);
    }
    let (_, p) = best?;
    Some(sphere.evaluate(p.x(), p.y()))
}

/// Whether any of `arcs` passes within `5e-3` of the radius of either pole
/// of `sphere` along `axis`, where the region tracer cannot read which side
/// holds the pole. Each arc is read at a spacing under half that reach, so
/// one crossing a pole between its ends is caught.
fn passes_near_pole(
    sphere: &brepkit_math::surfaces::SphericalSurface,
    axis: brepkit_math::vec::Vec3,
    arcs: &[OrientedPCurveEdge],
) -> bool {
    let reach = 5e-3 * sphere.radius();
    let poles = [1.0, -1.0].map(|s| sphere.center() + axis * (s * sphere.radius()));
    arcs.iter().any(|arc| {
        let coarse = edge_samples(arc, 64);
        let length: f64 = coarse.windows(2).map(|w| (w[1] - w[0]).length()).sum();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let n = ((2.0 * length / reach).ceil() as usize).clamp(64, 1 << 14);
        edge_samples(arc, n)
            .iter()
            .any(|&p| poles.iter().any(|&pole| (p - pole).length() < reach))
    })
}

/// A sphere face split by one chain of arcs running from its seam through
/// its pole and back to the seam: the two lunes either side of the chain,
/// each closed by the seam arc on its side (run the way the face's boundary
/// runs), sampled halfway up the meridian over that arc's middle. `None`
/// unless the arcs make exactly that one chain.
fn split_into_lunes(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    arcs: &[OrientedPCurveEdge],
    holes: &[Vec<OrientedPCurveEdge>],
    (seam_n, seam_p): (brepkit_math::vec::Vec3, Point3),
    (rank, reversed, face_id): (crate::ds::Rank, bool, FaceId),
    tol: f64,
) -> Option<Vec<SplitSubFace>> {
    let FaceSurface::Sphere(sphere) = surface else {
        return None;
    };
    // The face's own holes are attached to the pieces afterwards as whole
    // loops, which a chain through or beside one would leave in the wrong
    // lune or touching its wire.
    if !holes.is_empty() {
        return None;
    }
    let near = tol * 100.0;
    let on_seam = |p: Point3| (p - seam_p).dot(seam_n).abs() <= tol * 1e3;
    let turned = |e: &OrientedPCurveEdge| reverse_loop(std::slice::from_ref(e)).remove(0);
    let mut pool = arcs.to_vec();
    let first = pool
        .iter()
        .position(|a| on_seam(a.start_3d) || on_seam(a.end_3d))?;
    let head = pool.swap_remove(first);
    let mut chain = vec![if on_seam(head.start_3d) {
        head
    } else {
        turned(&head)
    }];
    while !pool.is_empty() {
        let tail = chain.last()?.end_3d;
        if on_seam(tail) {
            return None;
        }
        let k = pool.iter().position(|a| {
            (a.start_3d - tail).length() < near || (a.end_3d - tail).length() < near
        })?;
        let next = pool.swap_remove(k);
        chain.push(if (next.start_3d - tail).length() < near {
            next
        } else {
            turned(&next)
        });
    }
    let (a, b) = (chain[0].start_3d, chain.last()?.end_3d);
    if !on_seam(b) || (a - b).length() < near {
        return None;
    }
    if !passes_near_pole(sphere, seam_n, &chain) {
        return None;
    }
    let seam_arcs = build_seam_arcs(surface, boundary_edges, arcs, tol)?;
    // The seam arcs from `from` on to `to`, end to start. A seam of circle
    // arcs keeps its own vertices, so a side can take more than one arc.
    let run = |from: Point3, to: Point3| -> Option<Vec<OrientedPCurveEdge>> {
        let mut at = from;
        let mut out = Vec::new();
        for _ in 0..seam_arcs.len() {
            let arc = seam_arcs
                .iter()
                .find(|s| (s.start_3d - at).length() < near)?;
            out.push(arc.clone());
            at = arc.end_3d;
            if (at - to).length() < near {
                return Some(out);
            }
        }
        None
    };
    let (back, over) = (run(b, a)?, run(a, b)?);
    if back.len() + over.len() != seam_arcs.len() {
        return None;
    }
    // Each lune's sample lies on the great circle from its seam arc's middle
    // toward the chain's middle (by length), halfway to where that circle
    // first meets the chain: the seam arc bounds the lune, so that stretch
    // lies inside it however the chain bends back over the lune (a stepped
    // tool's notch wall).
    let center = sphere.center();
    let chain_dirs: Vec<brepkit_math::vec::Vec3> = chain
        .iter()
        .flat_map(|arc| edge_samples(arc, 64))
        .map(|p| (p - center).normalize())
        .collect::<Result<_, _>>()
        .ok()?;
    let lengths: Vec<f64> = chain_dirs
        .windows(2)
        .map(|w| (w[1] - w[0]).length())
        .collect();
    let total: f64 = lengths.iter().sum();
    let mut walked = 0.0;
    let mut chain_mid = chain_dirs[0];
    for (w, &step) in chain_dirs.windows(2).zip(&lengths) {
        if walked + step >= 0.5 * total {
            let f = (0.5 * total - walked) / step.max(f64::MIN_POSITIVE);
            chain_mid = (w[0] + (w[1] - w[0]) * f).normalize().ok()?;
            break;
        }
        walked += step;
    }
    // The fraction of the way from `m` to `c` (both unit) where the great
    // circle between them first crosses the chain, or 1.
    let first_crossing = |m: brepkit_math::vec::Vec3, c: brepkit_math::vec::Vec3| {
        let (plane, span) = (m.cross(c), m.dot(c).clamp(-1.0, 1.0).acos());
        let mut first = 1.0_f64;
        for w in chain_dirs.windows(2) {
            let (p, q) = (w[0], w[1]);
            let side = |x: brepkit_math::vec::Vec3| plane.dot(x);
            let (sp, sq) = (side(p), side(q));
            if sp * sq > 0.0 {
                continue;
            }
            let chord = p.cross(q);
            if chord.dot(m) * chord.dot(c) > 0.0 {
                continue;
            }
            let Ok(x) = plane.cross(chord).normalize() else {
                continue;
            };
            let x = if x.dot(m + c) < 0.0 { x * -1.0 } else { x };
            if x.dot(p + q) <= 0.0 {
                continue;
            }
            let t = m.dot(x).clamp(-1.0, 1.0).acos() / span.max(f64::MIN_POSITIVE);
            if t > 1e-9 {
                first = first.min(t);
            }
        }
        (first, span)
    };
    // The point of a run of seam arcs halfway along it.
    let middle = |seam: &[OrientedPCurveEdge]| -> Option<Point3> {
        let pts: Vec<Point3> = seam.iter().flat_map(|arc| edge_samples(arc, 64)).collect();
        let steps: Vec<f64> = pts.windows(2).map(|w| (w[1] - w[0]).length()).collect();
        let half = 0.5 * steps.iter().sum::<f64>();
        let mut walked = 0.0;
        for (w, &step) in pts.windows(2).zip(&steps) {
            if walked + step >= half {
                let f = (half - walked) / step.max(f64::MIN_POSITIVE);
                return Some(w[0] + (w[1] - w[0]) * f);
            }
            walked += step;
        }
        None
    };
    let lune = |outer: Vec<OrientedPCurveEdge>, seam: &[OrientedPCurveEdge]| {
        let m = (middle(seam)? - center).normalize().ok()?;
        let (reach, span) = first_crossing(m, chain_mid);
        let (a, b) = ((1.0 - 0.5 * reach) * span, 0.5 * reach * span);
        let across = (m * a.sin() + chain_mid * b.sin()).normalize().ok()?;
        Some(SplitSubFace {
            surface: surface.clone(),
            outer_wire: outer,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(center + across * sphere.radius()),
        })
    };
    let first_side: Vec<OrientedPCurveEdge> =
        chain.iter().cloned().chain(back.iter().cloned()).collect();
    let second_side: Vec<OrientedPCurveEdge> = reverse_loop(&chain)
        .into_iter()
        .chain(over.iter().cloned())
        .collect();
    Some(vec![lune(first_side, &back)?, lune(second_side, &over)?])
}

/// Reconstruct a sphere face's seam (boundary) as its exact circle and split it
/// at the open arcs' crossing points into seam-arc edges.
///
/// The seam circle is the intersection of the boundary polygon's plane with the
/// sphere. Splitting the *circle* (rather than the inscribed chords) means the
/// seam arcs share their endpoints exactly with the open arcs, which is what
/// makes the assembled region watertight.
fn build_seam_arcs(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    open_sections: &[OrientedPCurveEdge],
    tol: f64,
) -> Option<Vec<OrientedPCurveEdge>> {
    build_seam_arcs_split(
        surface,
        boundary_edges,
        open_sections,
        tol,
        SeamSplit::AtCrossings,
    )
}

/// Where [`build_seam_arcs_split`] splits the seam circle besides the
/// crossings. The assembler merges edges by their ends, so two arcs sharing
/// both ends would be welded into one edge.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SeamSplit {
    AtCrossings,
    /// Into pieces under half a turn, as two seam arcs of one face can
    /// share both ends.
    HalveWide,
    /// At the middle of each arc, as a second ball whose seam lies in the
    /// same plane meets the same crossings, its arcs between them lying on
    /// another circle.
    Halve,
}

/// [`build_seam_arcs`], with the seam circle also split as `split` says.
fn build_seam_arcs_split(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    open_sections: &[OrientedPCurveEdge],
    tol: f64,
    split: SeamSplit,
) -> Option<Vec<OrientedPCurveEdge>> {
    use brepkit_math::curves::Circle3D;
    use std::f64::consts::{PI, TAU};

    let FaceSurface::Sphere(sphere) = surface else {
        return None;
    };

    let (plane_n, plane_pt) = seam_plane(boundary_edges)?;

    // Seam circle on the sphere: centre offset from the sphere centre along the
    // plane normal by the plane's signed distance; radius from Pythagoras.
    let h = (plane_pt - sphere.center()).dot(plane_n);
    let rr = sphere.radius() * sphere.radius() - h * h;
    if rr <= tol * tol {
        return None;
    }
    let seam_radius = rr.sqrt();
    let seam_center = sphere.center() + plane_n * h;
    let seam_circle = Circle3D::new(seam_center, plane_n, seam_radius).ok()?;

    // Crossing points = the open arcs' ends on the seam circle (an arc split
    // at its crest also ends off it, where the seam has no vertex).
    let mut unique: Vec<Point3> = Vec::new();
    for p in open_sections.iter().flat_map(|a| [a.start_3d, a.end_3d]) {
        if (p - plane_pt).dot(plane_n).abs() > tol * 1e3 {
            continue;
        }
        if !unique.iter().any(|q| (*q - p).length() < tol * 100.0) {
            unique.push(p);
        }
    }
    if unique.len() < 2 {
        return None;
    }
    // An outline of arcs of the circle keeps its own vertices, which the
    // face across the seam keeps too.
    if boundary_edges
        .iter()
        .all(|e| matches!(e.curve_3d, EdgeCurve::Circle(_)))
    {
        for p in boundary_edges.iter().map(|e| e.start_3d) {
            if !unique.iter().any(|q| (*q - p).length() < tol * 100.0) {
                unique.push(p);
            }
        }
    }

    // Sort crossings by angle on the seam circle, then build the arc between
    // each consecutive pair (closing the loop).
    let mut by_angle: Vec<(f64, Point3)> = unique
        .into_iter()
        .map(|p| (seam_circle.project(p), p))
        .collect();
    by_angle.sort_by(|a, b| a.0.total_cmp(&b.0));
    if split != SeamSplit::AtCrossings {
        for entry in &mut by_angle {
            entry.0 = entry.0.rem_euclid(TAU);
        }
        by_angle.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut extra = Vec::new();
        for (i, &(a0, _)) in by_angle.iter().enumerate() {
            let a1 = by_angle[(i + 1) % by_angle.len()].0;
            let span = (a1 - a0).rem_euclid(TAU);
            let span = if span <= 0.0 { TAU } else { span };
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let pieces = match split {
                SeamSplit::HalveWide => (span / (0.999 * PI)).ceil().max(1.0) as usize,
                // Halves of an arc too short to halve would fall under the
                // closeness at which the arcs below are skipped.
                SeamSplit::Halve if seam_radius * span >= tol * 400.0 => 2,
                SeamSplit::Halve | SeamSplit::AtCrossings => 1,
            };
            for k in 1..pieces {
                #[allow(clippy::cast_precision_loss)]
                let at = (a0 + span * k as f64 / pieces as f64).rem_euclid(TAU);
                extra.push((at, seam_circle.evaluate(at)));
            }
        }
        by_angle.extend(extra);
        by_angle.sort_by(|a, b| a.0.total_cmp(&b.0));
    }

    let mut arcs: Vec<OrientedPCurveEdge> = Vec::new();
    let m = by_angle.len();
    for i in 0..m {
        let (_, start_3d) = by_angle[i];
        let (_, end_3d) = by_angle[(i + 1) % m];
        if (start_3d - end_3d).length() < tol * 100.0 {
            continue;
        }
        // The arc runs counter-clockwise from `start_3d` to `end_3d` about the
        // seam's normal, past half a turn or across the seam meridian as it
        // may: its pcurve follows that span, and its end's `u` is carried on
        // from its start's through its middle.
        let curve = EdgeCurve::Circle(seam_circle.clone());
        let pcurve = super::super::pcurve_compute::compute_boundary_pcurve_on_surface(
            &curve,
            start_3d,
            end_3d,
            true,
            surface,
            &[],
            None,
        );
        let start_uv =
            super::super::pcurve_compute::project_point_on_surface(start_3d, surface, &[], None);
        let (a0, a1) = (by_angle[i].0, by_angle[(i + 1) % m].0);
        let mid_3d = seam_circle.evaluate(a0 + 0.5 * (a1 - a0).rem_euclid(TAU));
        let project_u = |p: Point3| {
            super::super::pcurve_compute::project_point_on_surface(p, surface, &[], None).x()
        };
        let wrap = |d: f64| d - TAU * ((d + PI) / TAU).floor();
        let mid_u = start_uv.x() + wrap(project_u(mid_3d) - start_uv.x());
        let end_uv0 =
            super::super::pcurve_compute::project_point_on_surface(end_3d, surface, &[], None);
        let end_uv = brepkit_math::vec::Point2::new(mid_u + wrap(end_uv0.x() - mid_u), end_uv0.y());
        arcs.push(OrientedPCurveEdge {
            curve_3d: curve,
            pcurve,
            start_uv,
            end_uv,
            start_3d,
            end_3d,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        });
    }
    if arcs.len() < 2 {
        return None;
    }
    Some(arcs)
}

/// Trace the faces of a planar half-edge arrangement in UV.
///
/// `soup` holds every undirected edge in both orientations. Each directed
/// half-edge belongs to exactly one face loop; the next half-edge in a face is
/// the first one counter-clockwise from the incoming edge's reverse at the
/// shared vertex (the standard DCEL face walk). Directions are read from each
/// pcurve so curved arcs that share a vertex with straight seam segments at the
/// same latitude are distinguished. Returns every traced loop, the region past
/// the seam included (callers tell the regions apart).
fn trace_region_loops(soup: &[OrientedPCurveEdge], tol: f64) -> Vec<Vec<OrientedPCurveEdge>> {
    use std::collections::HashMap;
    use std::f64::consts::TAU;

    let q = |v: f64| -> i64 {
        #[allow(clippy::cast_possible_truncation)]
        let r = (v / tol).round() as i64;
        r
    };
    // u wraps; quantize u modulo 2π so seam-opposite endpoints share a key,
    // and wrap the quantized key too: a `u` a rounding error short of 2π
    // quantizes to the period itself.
    let period = q(TAU);
    let key = |p: brepkit_math::vec::Point2| -> (i64, i64) {
        (q(p.x().rem_euclid(TAU)).rem_euclid(period), q(p.y()))
    };

    // Direction of a half-edge at one endpoint, from the pcurve's analytic
    // tangent (it already encodes the correct arc and bulge — avoiding the
    // shorter-arc ambiguity of half-circle 3D arcs and the straight-vs-curved
    // confusion at a shared latitude). A reversed half-edge reuses the forward
    // pcurve, so its logical start is the pcurve's domain end. `from_start=true`
    // returns the OUTGOING direction at the logical start; `false` the INCOMING
    // direction at the logical end (pointing back toward the start).
    let edge_dir = |e: &OrientedPCurveEdge, from_start: bool| -> f64 {
        use brepkit_math::curves2d::Curve2D;
        let (mut dx, dy) = if let Curve2D::Nurbs(nurbs) = &e.pcurve {
            let (t0, t1) = nurbs.domain();
            let (t_at, sign) = match (from_start, e.forward) {
                (true, true) => (t0, 1.0),
                (true, false) => (t1, -1.0),
                (false, true) => (t1, -1.0),
                (false, false) => (t0, 1.0),
            };
            let tan = nurbs.tangent(t_at);
            (tan.x() * sign, tan.y() * sign)
        } else if let Curve2D::Line(line) = &e.pcurve {
            // A line's own direction: its end's `u` may be more than half a
            // turn from its start's (a seam arc past half a turn), which the
            // wrapped difference below would read backwards.
            let sign = if from_start == e.forward { 1.0 } else { -1.0 };
            let d = line.direction();
            return (d.y() * sign).atan2(d.x() * sign).rem_euclid(TAU);
        } else if from_start {
            (e.end_uv.x() - e.start_uv.x(), e.end_uv.y() - e.start_uv.y())
        } else {
            (e.start_uv.x() - e.end_uv.x(), e.start_uv.y() - e.end_uv.y())
        };
        if dx.abs() > TAU * 0.5 {
            dx -= dx.signum() * TAU;
        }
        dy.atan2(dx).rem_euclid(TAU)
    };
    let out_dir = |e: &OrientedPCurveEdge| -> f64 { edge_dir(e, true) };
    let in_dir = |e: &OrientedPCurveEdge| -> f64 { edge_dir(e, false) };

    let mut outgoing: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, e) in soup.iter().enumerate() {
        outgoing.entry(key(e.start_uv)).or_default().push(i);
    }

    let mut used = vec![false; soup.len()];
    let mut loops: Vec<Vec<OrientedPCurveEdge>> = Vec::new();

    for start in 0..soup.len() {
        if used[start] {
            continue;
        }
        let mut loop_edges: Vec<OrientedPCurveEdge> = Vec::new();
        let mut cur = start;
        let mut closed = false;
        for _ in 0..=soup.len() {
            used[cur] = true;
            loop_edges.push(soup[cur].clone());
            let end_key = key(soup[cur].end_uv);
            if end_key == key(soup[start].start_uv) && loop_edges.len() >= 2 {
                closed = true;
                break;
            }
            let arrive_back = in_dir(&soup[cur]);
            let Some(cands) = outgoing.get(&end_key) else {
                break;
            };
            let mut best: Option<usize> = None;
            let mut best_score = f64::MAX;
            let mut fallback: Option<usize> = None;
            let mut fb_score = f64::MAX;
            for &c in cands {
                if used[c] {
                    continue;
                }
                let cd = out_dir(&soup[c]);
                // First edge counter-clockwise from the reverse of the arriving
                // edge (CCW-interior face walk).
                let ccw = (cd - arrive_back).rem_euclid(TAU);
                if ccw < fb_score {
                    fb_score = ccw;
                    fallback = Some(c);
                }
                if ccw < 1e-4 || (TAU - ccw) < 1e-4 {
                    continue; // near-exact reverse (U-turn)
                }
                if ccw < best_score {
                    best_score = ccw;
                    best = Some(c);
                }
            }
            let Some(next) = best.or(fallback) else {
                break;
            };
            cur = next;
        }
        if closed && loop_edges.len() >= 2 {
            loops.push(loop_edges);
        }
    }
    loops
}

/// UV point on an oriented half-edge at fraction `f` in [0,1] of its logical
/// start→end. A reversed half-edge reuses the forward pcurve, so its start is
/// the pcurve's domain end; curved (NURBS) pcurves are sampled over their own
/// domain (which is not generally [0,1]).
fn sample_half_edge_uv(e: &OrientedPCurveEdge, f: f64) -> brepkit_math::vec::Point2 {
    use brepkit_math::curves2d::Curve2D;
    use brepkit_math::vec::Point2;
    match &e.pcurve {
        Curve2D::Nurbs(nurbs) => {
            let (t0, t1) = nurbs.domain();
            let p = if e.forward {
                t0 + (t1 - t0) * f
            } else {
                t1 - (t1 - t0) * f
            };
            nurbs.evaluate(p)
        }
        _ => Point2::new(
            e.start_uv.x() + (e.end_uv.x() - e.start_uv.x()) * f,
            e.start_uv.y() + (e.end_uv.y() - e.start_uv.y()) * f,
        ),
    }
}

/// The region a loop leaves on its left in a sphere's `(u, v)`: its polyline
/// unwrapped in `u`, closed through the pole on its left when it winds the
/// axis.
fn sphere_region_polygon(
    sphere: &brepkit_math::surfaces::SphericalSurface,
    loop_edges: &[OrientedPCurveEdge],
) -> Vec<brepkit_math::vec::Point2> {
    use brepkit_math::vec::Point2;
    use std::f64::consts::{FRAC_PI_2, PI, TAU};
    let pts = sphere_loop_polyline(sphere, loop_edges);
    if pts.len() < 3 {
        return pts;
    }
    let mut poly = super::unwrapped_u(&pts);
    if let Some(north) = super::winds_the_axis(&pts) {
        let pole = if north { FRAC_PI_2 } else { -FRAC_PI_2 };
        let (first, last) = (pts[0], poly[poly.len() - 1]);
        let turned = last.x() + ((first.x() - last.x() + PI).rem_euclid(TAU) - PI);
        poly.push(Point2::new(turned, first.y()));
        poly.push(Point2::new(turned, pole));
        poly.push(Point2::new(first.x(), pole));
    }
    poly
}

/// A loop's polyline in a sphere's `(u, v)`, from points along each edge's
/// own curve: a fitted pcurve can overshoot the pole's `v` near it. A point at
/// a pole has no `u` of its own and takes its neighbour's within its edge.
fn sphere_loop_polyline(
    sphere: &brepkit_math::surfaces::SphericalSurface,
    loop_edges: &[OrientedPCurveEdge],
) -> Vec<brepkit_math::vec::Point2> {
    use brepkit_math::vec::Point2;
    let mut poly = Vec::new();
    for e in loop_edges {
        let n = if matches!(e.curve_3d, EdgeCurve::Line) {
            1
        } else {
            16
        };
        let mut uv: Vec<Point2> = edge_samples(e, n)
            .into_iter()
            .map(|p| {
                let (u, v) = sphere.project_point(p);
                Point2::new(u, v)
            })
            .collect();
        for k in 0..uv.len() {
            if std::f64::consts::FRAC_PI_2 - uv[k].y().abs() <= 1e-9 {
                let near = if k + 1 < uv.len() {
                    k + 1
                } else {
                    k.saturating_sub(1)
                };
                uv[k] = Point2::new(uv[near].x(), uv[k].y());
            }
        }
        poly.extend_from_slice(&uv[..n]);
    }
    poly
}

/// A loop's samples on its edges' pcurves (sixteen to a curved edge, one to
/// a line), with `u` read as the loop runs: along each edge as its pcurve
/// moves, continuously, and from each edge's end to the next one's start the
/// short way round. Also the net `u` the loop winds, closing from its last
/// edge's end to its first edge's start. Between two samples a pcurve can
/// run most of a turn (a steep cut's near vertex), which a step the short
/// way round reads as a step back.
fn loop_polyline_unwrapped(loop_edges: &[OrientedPCurveEdge]) -> (Vec<(f64, f64)>, f64) {
    use std::f64::consts::{PI, TAU};
    let wrap = |d: f64| d - TAU * ((d + PI) / TAU).floor();
    let mut out: Vec<(f64, f64)> = Vec::new();
    let mut end: Option<(f64, f64)> = None;
    let mut first_raw: Option<f64> = None;
    for e in loop_edges {
        let n = if matches!(e.curve_3d, EdgeCurve::Line) {
            1
        } else {
            16
        };
        let start = sample_half_edge_uv(e, 0.0);
        first_raw.get_or_insert_with(|| start.x());
        let base = end.map_or_else(|| start.x(), |(lifted, raw)| lifted + wrap(start.x() - raw));
        for k in 0..n {
            #[allow(clippy::cast_precision_loss)]
            let q = sample_half_edge_uv(e, k as f64 / f64::from(n));
            out.push((base + q.x() - start.x(), q.y()));
        }
        let last = sample_half_edge_uv(e, 1.0);
        end = Some((base + last.x() - start.x(), last.x()));
    }
    let net = match (end, first_raw, out.first()) {
        (Some((lifted, raw)), Some(first), Some(&(u0, _))) => lifted + wrap(first - raw) - u0,
        _ => 0.0,
    };
    (out, net)
}

/// The plane of a closed polyline: its unit Newell normal (along its vector
/// area, so the loop runs counter-clockwise about it) and its vertex centroid.
/// `None` for fewer than three points or no area.
fn loop_plane(pts: &[Point3]) -> Option<(brepkit_math::vec::Vec3, Point3)> {
    use brepkit_math::vec::Vec3;
    if pts.len() < 3 {
        return None;
    }
    let mut n = Vec3::new(0.0, 0.0, 0.0);
    let mut c = Vec3::new(0.0, 0.0, 0.0);
    for (a, b) in pts.iter().zip(pts.iter().cycle().skip(1)) {
        n += Vec3::new(
            (a.y() - b.y()) * (a.z() + b.z()),
            (a.z() - b.z()) * (a.x() + b.x()),
            (a.x() - b.x()) * (a.y() + b.y()),
        );
        c += Vec3::new(a.x(), a.y(), a.z());
    }
    #[allow(clippy::cast_precision_loss)]
    let c = c * (1.0 / pts.len() as f64);
    Some((n.normalize().ok()?, Point3::new(c.x(), c.y(), c.z())))
}

/// Whether `curve` is an arc of the equator of `sphere`'s own chart: a circle
/// through the sphere's centre, of its radius, about its `z` axis.
pub(super) fn on_chart_equator(
    sphere: &brepkit_math::surfaces::SphericalSurface,
    curve: &EdgeCurve,
    tol: f64,
) -> bool {
    let EdgeCurve::Circle(c) = curve else {
        return false;
    };
    let near = tol * sphere.radius().max(1.0);
    (c.center() - sphere.center()).length() <= near
        && (c.radius() - sphere.radius()).abs() <= near
        && 1.0 - c.normal().dot(sphere.z_axis()).abs() <= 1e-9
}

/// The plane of a sphere face's seam, its normal along the way the outline
/// runs round it, and a point on it. An outline of arcs of one circle gives
/// the circle's plane. A chord polygon gives the plane of its vertices.
fn seam_plane(boundary_edges: &[OrientedPCurveEdge]) -> Option<(brepkit_math::vec::Vec3, Point3)> {
    let Some(EdgeCurve::Circle(first)) = boundary_edges.first().map(|e| &e.curve_3d) else {
        let verts: Vec<Point3> = boundary_edges.iter().map(|e| e.start_3d).collect();
        return loop_plane(&verts);
    };
    let way = |e: &OrientedPCurveEdge| match &e.curve_3d {
        EdgeCurve::Circle(c) if e.forward => Some(c.normal()),
        EdgeCurve::Circle(c) => Some(-c.normal()),
        EdgeCurve::Line | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => None,
    };
    let n = way(&boundary_edges[0])?;
    let at = first.center();
    for e in boundary_edges {
        let EdgeCurve::Circle(c) = &e.curve_3d else {
            return None;
        };
        if way(e)?.dot(n) < 1.0 - 1e-9 || (c.center() - at).dot(n).abs() > 1e-9 * c.radius() {
            return None;
        }
    }
    Some((n, at))
}

/// Reverse a loop's orientation (a hole is traversed opposite to the containing
/// region's outer wire).
pub(super) fn reverse_loop(loop_edges: &[OrientedPCurveEdge]) -> Vec<OrientedPCurveEdge> {
    loop_edges
        .iter()
        .rev()
        .map(|e| OrientedPCurveEdge {
            curve_3d: e.curve_3d.clone(),
            pcurve: e.pcurve.clone(),
            start_uv: e.end_uv,
            end_uv: e.start_uv,
            start_3d: e.end_3d,
            end_3d: e.start_3d,
            forward: !e.forward,
            source_edge_idx: e.source_edge_idx,
            pave_block_id: e.pave_block_id,
        })
        .collect()
}

/// The arcs of `pool` that chain, end to start (reversing arcs as needed),
/// back to their first arc with every point sampled along them `clear`,
/// each as a closed loop, and the arcs left over.
fn split_off_closed_chains(
    pool: &[OrientedPCurveEdge],
    close_tol: f64,
    clear: &dyn Fn(Point3) -> bool,
) -> (Vec<Vec<OrientedPCurveEdge>>, Vec<OrientedPCurveEdge>) {
    let mut left: Vec<OrientedPCurveEdge> = pool.to_vec();
    let mut loops = Vec::new();
    let mut i = 0;
    while i < left.len() {
        let mut chain = vec![left[i].clone()];
        let mut used = vec![i];
        let closed = loop {
            let (start, end) = (chain[0].start_3d, chain[chain.len() - 1].end_3d);
            if chain.len() > 1 && (end - start).length() < close_tol {
                break true;
            }
            let next = (0..left.len()).filter(|j| !used.contains(j)).find_map(|j| {
                if (left[j].start_3d - end).length() < close_tol {
                    Some((j, false))
                } else if (left[j].end_3d - end).length() < close_tol {
                    Some((j, true))
                } else {
                    None
                }
            });
            let Some((j, flip)) = next else {
                break false;
            };
            used.push(j);
            chain.push(if flip {
                reverse_loop(std::slice::from_ref(&left[j])).remove(0)
            } else {
                left[j].clone()
            });
        };
        // Along each arc, not only at its ends: one touching the seam
        // between them still meets the seam there.
        let clear_all = chain
            .iter()
            .all(|e| edge_samples(e, 16).into_iter().all(clear));
        if closed && clear_all {
            used.sort_unstable_by(|a, b| b.cmp(a));
            for j in used {
                left.remove(j);
            }
            loops.push(chain);
        } else {
            i += 1;
        }
    }
    (loops, left)
}

/// Greedily chain edges into one closed loop by matching 3D endpoints,
/// reversing edges as needed. Returns `None` when the edges are
/// disconnected, leave leftovers, or do not close.
fn chain_closed_loop(
    mut pool: Vec<OrientedPCurveEdge>,
    close_tol: f64,
) -> Option<Vec<OrientedPCurveEdge>> {
    if pool.is_empty() {
        return None;
    }
    let mut chain = vec![pool.remove(0)];
    while !pool.is_empty() {
        let cur_end = chain.last()?.end_3d;
        if let Some(pos) = pool
            .iter()
            .position(|e| (e.start_3d - cur_end).length() < close_tol)
        {
            chain.push(pool.remove(pos));
        } else if let Some(pos) = pool
            .iter()
            .position(|e| (e.end_3d - cur_end).length() < close_tol)
        {
            let mut e = pool.remove(pos);
            std::mem::swap(&mut e.start_uv, &mut e.end_uv);
            std::mem::swap(&mut e.start_3d, &mut e.end_3d);
            e.forward = !e.forward;
            chain.push(e);
        } else {
            return None;
        }
    }
    let gap = (chain.last()?.end_3d - chain.first()?.start_3d).length();
    if gap > close_tol { None } else { Some(chain) }
}

/// Whether a straight boundary segment lies along (is a chord of) the
/// arc: both endpoints on the arc's circle, within the arc's angular span.
fn arc_covers_segment(arc: &OrientedPCurveEdge, segment: &OrientedPCurveEdge, tol: f64) -> bool {
    use brepkit_topology::edge::EdgeCurve;
    let EdgeCurve::Circle(c) = &arc.curve_3d else {
        return false;
    };
    if !matches!(segment.curve_3d, EdgeCurve::Line) {
        return false;
    }
    let on_circle = |p: Point3| -> bool {
        let r = p - c.center();
        let axial = c.normal().dot(r);
        let radial = (r - c.normal() * axial).length();
        axial.abs() < tol * 100.0 && (radial - c.radius()).abs() < tol * 100.0
    };
    if !on_circle(segment.start_3d) || !on_circle(segment.end_3d) {
        return false;
    }
    // The arc's traversal direction comes from `forward` relative to the
    // circle's native (CCW) parameterization — not from the endpoint angles
    // alone, which are direction-ambiguous. Measuring membership as the
    // forward-progress delta from the start handles spans across the full
    // (0, 2pi) range, including arcs longer than pi (a 270° arc no longer
    // collapses to its complementary 90° short arc).
    let tau = std::f64::consts::TAU;
    let t0 = c.project(arc.start_3d);
    // Forward progress (always in [0, 2pi)) of `p` from the arc start in the
    // arc's traversal direction.
    let progress = |p: Point3| -> f64 {
        let delta = c.project(p) - t0;
        if arc.forward {
            delta.rem_euclid(tau)
        } else {
            (-delta).rem_euclid(tau)
        }
    };
    let span = progress(arc.end_3d);
    let eps = 1e-6;
    let within = |p: Point3| -> bool {
        let d = progress(p);
        // A point at the arc start wraps to ~2pi under rem_euclid; treat it
        // as 0 so segment endpoints coincident with the start still match.
        let d = if d > tau - eps { 0.0 } else { d };
        d <= span + eps
    };
    within(segment.start_3d) && within(segment.end_3d)
}

/// Whether a loop of section arcs on a sphere, within a hemisphere, runs
/// counter-clockwise about the outward normal: its vector area
/// `½ ∮ (P − C) × dP` points out through the region it bounds. `None` off a
/// sphere or for a loop too small to tell.
fn sphere_loop_counter_clockwise(
    surface: &FaceSurface,
    edges: &[OrientedPCurveEdge],
) -> Option<bool> {
    use brepkit_math::vec::Vec3;
    let FaceSurface::Sphere(s) = surface else {
        return None;
    };
    let center = s.center();
    let mut sweep = Vec3::new(0.0, 0.0, 0.0);
    for e in edges {
        for w in edge_samples(e, 16).windows(2) {
            sweep += (w[0] - center).cross(w[1] - w[0]) * 0.5;
        }
    }
    let inside = sphere_loop_interior(surface, edges)? - center;
    let turn = sweep.dot(inside);
    (turn.abs() > 1e-12 * s.radius().powi(3)).then_some(turn > 0.0)
}

/// Interior point for a loop on a sphere face: the spherical centroid of
/// the loop edges' midpoints, projected back onto the sphere. `None` for
/// non-sphere surfaces (callers fall back to UV-based interior sampling).
fn sphere_loop_interior(surface: &FaceSurface, edges: &[OrientedPCurveEdge]) -> Option<Point3> {
    use brepkit_math::vec::Vec3;
    let FaceSurface::Sphere(s) = surface else {
        return None;
    };
    let center = s.center();
    let mut dir = Vec3::new(0.0, 0.0, 0.0);
    for e in edges {
        let mid = super::super::pcurve_compute::evaluate_edge_at_t(
            &e.curve_3d,
            e.start_3d,
            e.end_3d,
            0.5,
        );
        if let Ok(d) = (mid - center).normalize() {
            dir += d;
        }
    }
    let d = dir.normalize().ok()?;
    Some(center + d * s.radius())
}

// ---------------------------------------------------------------------------
// Periodic faces take `split_periodic_face_into_bands` below; the disc-loop
// interpretation in `split_face_with_internal_loops` applies to plane faces
// (and to periodic faces only as a fallback when the band preconditions
// don't hold). The band path depends on the seam-anchor pre-pass in
// `fill_images_faces`, which re-parameterizes closed section circles to
// start at the face's seam — without it, the band's seam segments would
// connect arbitrary section angles and cut through the surface interior.
// ---------------------------------------------------------------------------

/// One end of a u-periodic lateral's band stack.
pub(super) enum BandEnd<'a> {
    /// A closed rim of the face: a circle, or a curve that winds the lateral
    /// once (a bore's rim through a ball off its centre); on a B-spline
    /// wall, also a chain of open arcs winding it once, from the seam.
    Rim(Vec<&'a OrientedPCurveEdge>),
    /// A pointed cone's apex, or the pole a B-spline dome closes to: the
    /// band against it closes on its seam alone.
    Apex,
}

/// The band stack of a cylinder or cone lateral, or of a torus band, cut
/// open along its seam: two rim circles, or one rim and the apex of a
/// pointed cone or the pole of a B-spline dome.
pub(super) struct BandStack<'a> {
    pub(super) seam_u: f64,
    pub(super) v_bot: f64,
    pub(super) bot: BandEnd<'a>,
    pub(super) v_top: f64,
    pub(super) top: BandEnd<'a>,
    /// The ends' `v` on the meridian opposite the seam, where a rim that is
    /// no circle need not share its `v` at the seam.
    pub(super) q_bot: f64,
    pub(super) q_top: f64,
    /// How a separator in the lower role (the bottom of the band above it)
    /// runs at the seam.
    pub(super) lower_tan: brepkit_math::vec::Vec3,
    /// On a torus, which is periodic in `v` too, the `v` the band's own
    /// `v` lie within a half turn of (its seam's middle, as the face lays
    /// it out); `None` elsewhere.
    pub(super) v_mid: Option<f64>,
}

/// `v` moved by whole turns to within a half turn of `v_mid`, where a
/// surface is periodic in `v` (a torus).
pub(super) fn unwrap_band_v(v: f64, v_mid: Option<f64>) -> f64 {
    use std::f64::consts::{PI, TAU};
    v_mid.map_or(v, |mid| (v - mid + PI).rem_euclid(TAU) - PI + mid)
}

/// The `u` a band stack spans: [`band_period`]'s, or a torus's turn about
/// its axis (a round's band about a rim, cut by a coaxial bore).
fn stack_period(surface: &FaceSurface) -> Option<(f64, f64)> {
    match surface {
        FaceSurface::Torus(_) => Some((0.0, std::f64::consts::TAU)),
        _ => band_period(surface),
    }
}

impl BandEnd<'_> {
    pub(super) fn edges(&self) -> Vec<OrientedPCurveEdge> {
        match self {
            Self::Rim(chain) => chain.iter().map(|&e| e.clone()).collect(),
            Self::Apex => Vec::new(),
        }
    }
}

/// Where a lateral's `u` starts and the turn it spans: a cylinder's or
/// cone's angle, or a NURBS patch closed in `u` (a tube swept, lofted or
/// converted from a cylinder), whose turn is its knot span.
pub(super) fn band_period(surface: &FaceSurface) -> Option<(f64, f64)> {
    match surface {
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => Some((0.0, std::f64::consts::TAU)),
        FaceSurface::Nurbs(n) if n.is_periodic_u() => {
            let (u0, u1) = n.domain_u();
            (u1 > u0).then_some((u0, u1 - u0))
        }
        _ => None,
    }
}

/// The points a lateral closes to at an end of its `v`, each with that `v`:
/// a cone's apex, and a B-spline wall's poles, the rows of its net whose
/// points are all one.
fn lateral_apexes(surface: &FaceSurface, close_tol: f64) -> Vec<(Point3, f64)> {
    match surface {
        FaceSurface::Cone(c) => vec![(c.apex(), 0.0)],
        FaceSurface::Nurbs(n) => {
            let (v0, v1) = n.domain_v();
            [(false, v0), (true, v1)]
                .into_iter()
                .filter_map(|(last, v)| {
                    let mut row = n
                        .control_points()
                        .iter()
                        .filter_map(|r| if last { r.last() } else { r.first() });
                    let &p = row.next()?;
                    row.all(|&q| (q - p).length() < close_tol).then_some((p, v))
                })
                .collect()
        }
        _ => Vec::new(),
    }
}

/// The curve of a lateral's seam from `pa` to `pb`, two points of its seam
/// meridian `seam_u`: a cylinder's or cone's ruling, and on a B-spline wall
/// the face's own boundary curve along the seam, which bends with the wall.
/// Where the seam is stored in pieces, it is the piece that reaches nearest
/// both points. A circle's or ellipse's arc is turned over where the stored
/// one runs from `pb` to `pa`.
pub(super) fn seam_curve_between(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    (seam_u, period): (f64, f64),
    (pa, pb): (Point3, Point3),
    close_tol: f64,
) -> Option<EdgeCurve> {
    if !matches!(surface, FaceSurface::Nurbs(_)) {
        return Some(EdgeCurve::Line);
    }
    let half = 0.5 * period;
    // Every meridian runs to a pole, the seam among them.
    let poles = lateral_apexes(surface, close_tol);
    let on_seam = |p: Point3| {
        poles
            .iter()
            .any(|&(pole, _)| (p - pole).length() < close_tol)
            || surface.project_point(p).is_some_and(|(u, _)| {
                ((u - seam_u + half).rem_euclid(period) - half).abs() < 1e-6 * period
            })
    };
    let mut nearest: Option<(f64, &OrientedPCurveEdge)> = None;
    for e in boundary_edges {
        if matches!(e.curve_3d, EdgeCurve::Line)
            || (e.start_3d - e.end_3d).length() <= close_tol
            || !on_seam(e.start_3d)
            || !on_seam(e.end_3d)
        {
            continue;
        }
        let off = |p: Point3| match &e.curve_3d {
            EdgeCurve::Line => f64::INFINITY,
            EdgeCurve::NurbsCurve(n) => {
                brepkit_math::nurbs::projection::project_point_to_curve(n, p, 1e-9)
                    .map_or(f64::INFINITY, |found| found.distance)
            }
            EdgeCurve::Circle(c) => (c.evaluate(c.project(p)) - p).length(),
            EdgeCurve::Ellipse(c) => (c.evaluate(c.project(p)) - p).length(),
        };
        let worst = off(pa).max(off(pb));
        if nearest.is_none_or(|(least, _)| worst < least) {
            nearest = Some((worst, e));
        }
    }
    match nearest {
        None => Some(EdgeCurve::Line),
        Some((_, e)) => arc_from_to(e, pa, pb),
    }
}

/// The curve of `e` for its piece from `pa` to `pb`: a circle's or ellipse's
/// runs counterclockwise about its axis, which is turned round where `e`
/// passes `pb` first. Any other curve is read either way, and is `e`'s own.
fn arc_from_to(e: &OrientedPCurveEdge, pa: Point3, pb: Point3) -> Option<EdgeCurve> {
    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use std::f64::consts::TAU;
    let (from, to) = if e.forward {
        (e.start_3d, e.end_3d)
    } else {
        (e.end_3d, e.start_3d)
    };
    let (t0, t1) = e.curve_3d.domain_with_endpoints(from, to);
    // How far along the arc a point lies; one a hair before its start is not
    // a turn past it.
    let along = |t: f64| {
        let past = (t - t0).rem_euclid(TAU);
        if past > f64::midpoint(t1 - t0, TAU) {
            past - TAU
        } else {
            past
        }
    };
    match &e.curve_3d {
        EdgeCurve::Circle(c) if along(c.project(pa)) > along(c.project(pb)) => {
            Circle3D::with_axes(c.center(), -c.normal(), c.radius(), c.u_axis(), -c.v_axis())
                .ok()
                .map(EdgeCurve::Circle)
        }
        EdgeCurve::Ellipse(c) if along(c.project(pa)) > along(c.project(pb)) => {
            Ellipse3D::with_axes(
                c.center(),
                -c.normal(),
                c.semi_major(),
                c.semi_minor(),
                c.u_axis(),
                -c.v_axis(),
            )
            .ok()
            .map(EdgeCurve::Ellipse)
        }
        curve @ (EdgeCurve::Line
        | EdgeCurve::NurbsCurve(_)
        | EdgeCurve::Circle(_)
        | EdgeCurve::Ellipse(_)) => Some(curve.clone()),
    }
}

/// The point a fraction `f` along `e` the way the face walks it. A closed
/// curve has one vertex to start and end on, and runs as it is stored.
pub(super) fn point_along(e: &OrientedPCurveEdge, f: f64, close_tol: f64) -> Point3 {
    let open = (e.start_3d - e.end_3d).length() >= close_tol;
    let arc = matches!(e.curve_3d, EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_));
    if open && arc && !e.forward {
        let (t0, t1) = e.curve_3d.domain_with_endpoints(e.end_3d, e.start_3d);
        let t = (t0 - t1).madd(f, t1);
        return e.curve_3d.evaluate_with_endpoints(t, e.end_3d, e.start_3d);
    }
    let (t0, t1) = e.curve_3d.domain_with_endpoints(e.start_3d, e.end_3d);
    e.curve_3d
        .evaluate_with_endpoints((t1 - t0).madd(f, t0), e.start_3d, e.end_3d)
}

/// Whether a closed curve winds a lateral of `u` period `period` once.
fn winds_once(
    surface: &FaceSurface,
    curve: &EdgeCurve,
    start: Point3,
    end: Point3,
    period: f64,
) -> Option<bool> {
    const SAMPLES: u32 = 64;
    let half = 0.5 * period;
    let (t0, t1) = curve.domain_with_endpoints(start, end);
    let pts: Vec<Point3> = (0..=SAMPLES)
        .map(|k| {
            let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
            curve.evaluate_with_endpoints(t, start, end)
        })
        .collect();
    // Read along the curve on a surface of revolution ([`edge_uv_samples`]),
    // and step by step to the nearest copy of `period` on a spline wall.
    //
    // [`edge_uv_samples`]: super::super::pcurve_compute::edge_uv_samples
    let turn = if super::super::pcurve_compute::surface_periods(surface)
        .0
        .is_some()
    {
        let uv = super::super::pcurve_compute::edge_uv_samples(curve, surface, &pts)?;
        uv.last()?.x() - uv.first()?.x()
    } else {
        let us: Vec<f64> = pts
            .iter()
            .map(|&p| surface.project_point(p).map(|(u, _)| u))
            .collect::<Option<_>>()?;
        us.windows(2)
            .map(|w| (w[1] - w[0] + half).rem_euclid(period) - half)
            .sum()
    };
    Some(turn.abs() > half)
}

/// Read a lateral's boundary as a band stack: closed rims plus seam lines on
/// one meridian, where a pointed cone's seam runs up to its apex, or a
/// B-spline dome's to its pole, in place of a second rim. A rim is a circle or
/// a closed curve that winds the lateral once, and every rim must start on the
/// seam.
#[allow(clippy::too_many_lines)]
pub(super) fn band_stack<'a>(
    surface: &FaceSurface,
    boundary_edges: &'a [OrientedPCurveEdge],
    close_tol: f64,
) -> Option<BandStack<'a>> {
    const RIM_SAMPLES: u32 = 64;
    let (u_start, period) = stack_period(surface)?;
    let is_torus = matches!(surface, FaceSurface::Torus(_));
    let half = 0.5 * period;
    let wrap = |d: f64| (d + half).rem_euclid(period) - half;
    // A curve's `(u, v)` samples the way the face walks it: a piece of a rim
    // can end off its vertex, and read as an edge it would run as stored.
    let rim_samples = |e: &OrientedPCurveEdge| -> Option<Vec<(f64, f64)>> {
        (0..=RIM_SAMPLES)
            .map(|k| {
                let f = f64::from(k) / f64::from(RIM_SAMPLES);
                surface.project_point(point_along(e, f, close_tol))
            })
            .collect()
    };
    let turn_of = |uv: &[(f64, f64)]| -> f64 { uv.windows(2).map(|w| wrap(w[1].0 - w[0].0)).sum() };
    // A closed curve's run in `u` along its own domain: an ellipse on a
    // cylinder or a cone lifted along it ([`edge_uv_samples`]), where a
    // sample step can carry most of a turn (a steep cut's near vertex);
    // any other curve read step by step the short way round.
    //
    // [`edge_uv_samples`]: super::super::pcurve_compute::edge_uv_samples
    let rim_turn = |e: &OrientedPCurveEdge| -> Option<f64> {
        if matches!(e.curve_3d, EdgeCurve::Ellipse(_))
            && matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
        {
            let (t0, t1) = e.curve_3d.domain_with_endpoints(e.start_3d, e.end_3d);
            let pts: Vec<Point3> = (0..=RIM_SAMPLES)
                .map(|k| {
                    let t = (t1 - t0).madd(f64::from(k) / f64::from(RIM_SAMPLES), t0);
                    e.curve_3d.evaluate_with_endpoints(t, e.start_3d, e.end_3d)
                })
                .collect();
            let uv = super::super::pcurve_compute::edge_uv_samples(&e.curve_3d, surface, &pts)?;
            return Some(uv.last()?.x() - uv.first()?.x());
        }
        Some(turn_of(&rim_samples(e)?))
    };

    let apexes = lateral_apexes(surface, close_tol);
    let apex_at = |p: Point3| {
        apexes
            .iter()
            .find(|(a, _)| (p - *a).length() < close_tol)
            .map(|&(_, v)| v)
    };

    let is_nurbs = matches!(surface, FaceSurface::Nurbs(_));
    let mut rims: Vec<Vec<&OrientedPCurveEdge>> = Vec::new();
    // Open arcs of a B-spline wall: seam pieces, or pieces of a rim.
    let mut open_arcs: Vec<&OrientedPCurveEdge> = Vec::new();
    let mut seam_points: Vec<Point3> = Vec::new();
    let mut seam_vs: Vec<f64> = Vec::new();
    // The `v` of each apex the seam runs to.
    let mut reached: Vec<f64> = Vec::new();
    for e in boundary_edges {
        let is_closed = (e.start_3d - e.end_3d).length() < close_tol;
        match (&e.curve_3d, is_closed) {
            // A torus band's seam is a meridian arc, under a half turn.
            (EdgeCurve::Circle(_), false) if is_torus => {
                if (e.end_uv.y() - e.start_uv.y()).abs() >= std::f64::consts::PI {
                    return None;
                }
                seam_points.extend([e.start_3d, e.end_3d]);
                seam_vs.extend([e.start_uv.y(), e.end_uv.y()]);
            }
            (EdgeCurve::Circle(_), true) => rims.push(vec![e]),
            (EdgeCurve::NurbsCurve(_) | EdgeCurve::Ellipse(_), true)
                if rim_turn(e)?.abs() > half =>
            {
                rims.push(vec![e]);
            }
            (EdgeCurve::NurbsCurve(_) | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_), false)
                if is_nurbs =>
            {
                open_arcs.push(e);
            }
            (EdgeCurve::Line, false) => {
                for p in [e.start_3d, e.end_3d] {
                    if let Some(v) = apex_at(p) {
                        reached.push(v);
                    } else {
                        seam_points.push(p);
                    }
                }
            }
            _ => return None,
        }
    }
    // An open arc whose ends share their `u` runs along the seam; the rest
    // chain end to end into rims, each winding the wall once.
    let mut rim_arcs: Vec<&OrientedPCurveEdge> = Vec::new();
    for e in open_arcs {
        // One that runs to a pole is a seam's: no rim does.
        let ends = [e.start_3d, e.end_3d];
        if ends.iter().any(|&p| apex_at(p).is_some()) {
            for p in ends {
                match apex_at(p) {
                    Some(v) => reached.push(v),
                    None => seam_points.push(p),
                }
            }
            seam_points.extend((1..8).map(|k| point_along(e, f64::from(k) / 8.0, close_tol)));
            continue;
        }
        let (ua, _) = surface.project_point(e.start_3d)?;
        let (ub, _) = surface.project_point(e.end_3d)?;
        if wrap(ub - ua).abs() < 1e-6 * period && rim_turn(e)?.abs() < 0.25 * period {
            seam_points.extend([e.start_3d, e.end_3d]);
        } else {
            rim_arcs.push(e);
        }
    }
    while let Some(first) = rim_arcs.pop() {
        let mut chain = vec![first];
        loop {
            let end = chain.last()?.end_3d;
            if (end - chain[0].start_3d).length() < close_tol {
                break;
            }
            let k = rim_arcs
                .iter()
                .position(|n| (n.start_3d - end).length() < close_tol)?;
            chain.push(rim_arcs.swap_remove(k));
        }
        let turn: f64 = chain.iter().map(|&e| rim_turn(e)).sum::<Option<f64>>()?;
        if turn.abs() <= half {
            return None;
        }
        rims.push(chain);
    }
    // The apex has no longitude, so the seam's u comes from its other points.
    let (seam_u, _) = surface.project_point(*seam_points.first()?)?;
    for &p in &seam_points {
        let (u, _) = surface.project_point(p)?;
        if wrap(u - seam_u).abs() > 1e-6 {
            return None;
        }
    }
    reached.dedup();
    let apex_v = match reached.as_slice() {
        [] => None,
        &[v] => Some(v),
        _ => return None,
    };
    // A chained rim starts where it crosses the seam.
    for chain in &mut rims {
        if chain.len() > 1 {
            let k = chain.iter().position(|e| {
                surface
                    .project_point(e.start_3d)
                    .is_some_and(|(u, _)| wrap(u - seam_u).abs() < 1e-6 * period)
            })?;
            chain.rotate_left(k);
        }
    }

    // A torus's seam, from its pcurves, sets the band's turn of `v`.
    let v_mid = if is_torus {
        let lo = seam_vs.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = seam_vs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if hi - lo >= std::f64::consts::PI || hi < lo {
            return None;
        }
        Some(f64::midpoint(lo, hi))
    } else {
        None
    };
    let rim_v = |chain: &[&OrientedPCurveEdge]| -> Option<f64> {
        let e = chain.first()?;
        let (_, v) = surface.project_point(e.start_3d)?;
        let v = unwrap_band_v(v, v_mid);
        let on_seam = surface.evaluate(seam_u, v)?;
        ((on_seam - e.start_3d).length() < close_tol).then_some(v)
    };
    // At the seam a rim runs along the meridian's circle, one way or the
    // other about the axis.
    let traversal_tangent = |chain: &[&OrientedPCurveEdge]| -> Option<brepkit_math::vec::Vec3> {
        let e = *chain.first()?;
        // A rim of several arcs is read the way the face walks it; a closed
        // curve has one vertex to start and end on, and a circle's tangent
        // is the stored one.
        let (t, as_walked) = if let EdgeCurve::Circle(c) = &e.curve_3d {
            (c.tangent(c.project(e.start_3d)), false)
        } else {
            let (_, v) = surface.project_point(e.start_3d)?;
            let step = 1e-4;
            let along = surface.evaluate(seam_u + step, v)? - surface.evaluate(seam_u - step, v)?;
            let turn: f64 = chain.iter().map(|&p| rim_turn(p)).sum::<Option<f64>>()?;
            (along * turn.signum(), chain.len() > 1)
        };
        Some(if e.forward || as_walked { t } else { -t })
    };
    let u_opposite = (seam_u + half - u_start).rem_euclid(period) + u_start;
    // A rim's `v` on the meridian opposite the seam.
    let rim_q = |chain: &[&OrientedPCurveEdge], v: f64| -> Option<f64> {
        if let [e] = chain
            && matches!(e.curve_3d, EdgeCurve::Circle(_))
        {
            return Some(v);
        }
        let mut samples = Vec::new();
        for &e in chain {
            samples.extend(rim_samples(e)?);
        }
        samples
            .into_iter()
            .min_by(|a, b| {
                wrap(a.0 - u_opposite)
                    .abs()
                    .total_cmp(&wrap(b.0 - u_opposite).abs())
            })
            .map(|(_, q)| q)
    };

    let stack = match (rims.as_slice(), apex_v) {
        ([a, b], None) => {
            let (va, vb) = (rim_v(a)?, rim_v(b)?);
            let ((v_bot, bot), (v_top, top)) = if va < vb {
                ((va, a), (vb, b))
            } else {
                ((vb, b), (va, a))
            };
            BandStack {
                seam_u,
                v_bot,
                q_bot: rim_q(bot, v_bot)?,
                q_top: rim_q(top, v_top)?,
                lower_tan: traversal_tangent(bot)?,
                bot: BandEnd::Rim(bot.clone()),
                v_top,
                top: BandEnd::Rim(top.clone()),
                v_mid,
            }
        }
        // The rim is on either side of an apex.
        ([rim], Some(v_apex)) => {
            let v = rim_v(rim)?;
            let q = rim_q(rim, v)?;
            let lower_tan = traversal_tangent(rim)?;
            if v > v_apex {
                BandStack {
                    seam_u,
                    v_bot: v_apex,
                    bot: BandEnd::Apex,
                    v_top: v,
                    top: BandEnd::Rim(rim.clone()),
                    q_bot: v_apex,
                    q_top: q,
                    lower_tan: -lower_tan,
                    v_mid,
                }
            } else {
                BandStack {
                    seam_u,
                    v_bot: v,
                    bot: BandEnd::Rim(rim.clone()),
                    v_top: v_apex,
                    top: BandEnd::Apex,
                    q_bot: q,
                    q_top: v_apex,
                    lower_tan,
                    v_mid,
                }
            }
        }
        _ => return None,
    };
    (stack.v_top - stack.v_bot >= close_tol).then_some(stack)
}

/// Split a whole torus (bounded only by its degenerate seam placeholders)
/// into bands around the tube at coaxial section circles: `n` circles make
/// `n` bands, each its lower circle along the ring, the meridian arc up
/// through the band, its upper circle back, and the arc down. Every circle
/// must start on one meridian, which becomes the bands' seam.
#[allow(clippy::too_many_arguments)]
pub(super) fn split_torus_by_coaxial_circles(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    tol: f64,
) -> Option<Vec<SplitSubFace>> {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use std::f64::consts::{PI, TAU};

    let FaceSurface::Torus(torus) = surface else {
        return None;
    };
    let close_tol = tol * 100.0;
    if sections.len() < 2
        || boundary_edges.iter().any(|e| {
            !matches!(e.curve_3d, EdgeCurve::Line) || (e.start_3d - e.end_3d).length() > close_tol
        })
    {
        return None;
    }
    let axis = torus.z_axis();
    let center = torus.center();
    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    if let Some(sectors) =
        split_torus_by_tube_loops(surface, torus, sections, rank, reversed, face_id, close_tol)
    {
        return Some(sectors);
    }

    // (v around the tube, the section, whether it runs +u about the axis)
    let mut rings: Vec<(f64, &SectionEdge, bool)> = Vec::with_capacity(sections.len());
    let mut seam_u: Option<f64> = None;
    for s in sections {
        let EdgeCurve::Circle(c) = &s.curve_3d else {
            return None;
        };
        let off_axis = (c.center() - center).cross(axis).length();
        if (s.start - s.end).length() > close_tol
            || c.normal().cross(axis).length() > 1e-9
            || off_axis > close_tol
        {
            return None;
        }
        let (u, v) = torus.project_point(s.start);
        match seam_u {
            None => seam_u = Some(u),
            Some(su) if wrap(u - su).abs() > 1e-6 => return None,
            Some(_) => {}
        }
        rings.push((v.rem_euclid(TAU), s, c.normal().dot(axis) > 0.0));
    }
    let seam_u = seam_u?;
    rings.sort_by(|a, b| a.0.total_cmp(&b.0));
    if rings.windows(2).any(|w| w[1].0 - w[0].0 < 1e-9)
        || rings[0].0 + TAU - rings[rings.len() - 1].0 < 1e-9
    {
        return None;
    }

    let radial = torus.x_axis() * seam_u.cos() + torus.y_axis() * seam_u.sin();
    let meridian = Circle3D::with_axes(
        center + radial * torus.major_radius(),
        radial.cross(axis),
        torus.minor_radius(),
        radial,
        axis,
    )
    .ok()?;
    let ring_edge = |s: &SectionEdge, forward: bool, v: f64| {
        let pcurve = match rank {
            Rank::A => s.pcurve_a.clone(),
            Rank::B => s.pcurve_b.clone(),
        };
        OrientedPCurveEdge {
            curve_3d: s.curve_3d.clone(),
            pcurve,
            start_uv: Point2::new(seam_u, v),
            end_uv: Point2::new(seam_u, v),
            start_3d: s.start,
            end_3d: s.start,
            forward,
            source_edge_idx: None,
            pave_block_id: s.pave_block_id,
        }
    };
    // The meridian runs counterclockwise about its normal as v grows.
    let arc = |v_lo: f64, v_hi: f64, up: bool| -> Option<OrientedPCurveEdge> {
        let (lo, hi) = (torus.evaluate(seam_u, v_lo), torus.evaluate(seam_u, v_hi));
        let pcurve =
            Curve2D::Line(Line2D::new(Point2::new(seam_u, v_lo), Vec2::new(0.0, 1.0)).ok()?);
        let (from, to, uv_from, uv_to) = if up {
            (lo, hi, Point2::new(seam_u, v_lo), Point2::new(seam_u, v_hi))
        } else {
            (hi, lo, Point2::new(seam_u, v_hi), Point2::new(seam_u, v_lo))
        };
        Some(OrientedPCurveEdge {
            curve_3d: EdgeCurve::Circle(meridian.clone()),
            pcurve,
            start_uv: uv_from,
            end_uv: uv_to,
            start_3d: from,
            end_3d: to,
            forward: up,
            source_edge_idx: None,
            pave_block_id: None,
        })
    };

    let n = rings.len();
    let mut bands = Vec::with_capacity(n);
    for i in 0..n {
        let (v_lo, lower, lower_plus_u) = rings[i];
        let (v_next, upper, upper_plus_u) = rings[(i + 1) % n];
        let v_hi = if i + 1 == n { v_next + TAU } else { v_next };
        // Counterclockwise in (u, v): the lower ring along +u, the upper
        // ring back along -u. The seam is split at its middle, so two bands
        // on different tori seamed between the same two vertices (a coaxial
        // lens) never share both ends of one edge.
        let v_mid = f64::midpoint(v_lo, v_hi);
        let wire = vec![
            ring_edge(lower, lower_plus_u, v_lo),
            arc(v_lo, v_mid, true)?,
            arc(v_mid, v_hi, true)?,
            ring_edge(upper, !upper_plus_u, v_hi),
            arc(v_mid, v_hi, false)?,
            arc(v_lo, v_mid, false)?,
        ];
        bands.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(torus.evaluate(seam_u + PI, f64::midpoint(v_lo, v_hi))),
        });
    }
    Some(bands)
}

/// A closed chain of sections that winds once around a torus's tube and not
/// around its ring (a tube cross-section, a plane's loop around the tube, or
/// arcs of several walls joined end to end), running monotonically along the
/// tube: its edges in order and its walk as `(v, u)`, unwrapped from its
/// first vertex.
struct TubeLoop {
    edges: Vec<OrientedPCurveEdge>,
    walk: Vec<(f64, f64)>,
}

impl TubeLoop {
    /// Read a closed chain as a loop around the tube, or `None`.
    fn new(
        torus: &brepkit_math::surfaces::ToroidalSurface,
        edges: Vec<OrientedPCurveEdge>,
        close_tol: f64,
    ) -> Option<Self> {
        use std::f64::consts::{FRAC_PI_4, PI, TAU};
        let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
        let mut walk: Vec<(f64, f64)> = Vec::new();
        for e in &edges {
            let (from, to) = natural_endpoints(e);
            // A closed circle's domain starts at its frame's origin, not its
            // vertex.
            let (t0, t1) = match &e.curve_3d {
                EdgeCurve::Circle(c) if (from - to).length() < close_tol => {
                    let a0 = c.project(from);
                    (a0, a0 + TAU)
                }
                curve => curve.domain_with_endpoints(from, to),
            };
            let n = 32_u32;
            let mut pts: Vec<Point3> = (0..=n)
                .map(|k| {
                    e.curve_3d.evaluate_with_endpoints(
                        (t1 - t0).madd(f64::from(k) / f64::from(n), t0),
                        from,
                        to,
                    )
                })
                .collect();
            if !e.forward {
                pts.reverse();
            }
            if (pts[0] - e.start_3d).length() > close_tol {
                return None;
            }
            for p in pts {
                let (u, v) = torus.project_point(p);
                let next = walk
                    .last()
                    .map_or((v, u), |&(lv, lu)| (lv + wrap(v - lv), lu + wrap(u - lu)));
                if let Some(&(lv, lu)) = walk.last()
                    && ((next.0 - lv).abs() > FRAC_PI_4 || (next.1 - lu).abs() > FRAC_PI_4)
                {
                    return None;
                }
                walk.push(next);
            }
        }
        let (&(v0, u0), &(v1, u1)) = (walk.first()?, walk.last()?);
        let turn = v1 - v0;
        if (u1 - u0).abs() > 1e-3 || (turn.abs() - TAU).abs() > 1e-3 {
            return None;
        }
        // Monotone along the tube, so its u reads off its v.
        if walk.windows(2).any(|w| (w[1].0 - w[0].0) * turn < -1e-9) {
            return None;
        }
        Some(Self { edges, walk })
    }

    fn up(&self) -> bool {
        self.walk[self.walk.len() - 1].0 > self.walk[0].0
    }

    /// The loop's `u` at tube angle `v`, in its walk's frame.
    fn u_at(&self, v: f64) -> f64 {
        use std::f64::consts::TAU;
        let (v0, v1) = (self.walk[0].0, self.walk[self.walk.len() - 1].0);
        let lo = v0.min(v1);
        let v = lo + (v - lo).rem_euclid(TAU);
        let up = self.up();
        let k = self
            .walk
            .partition_point(|&(w, _)| if up { w < v } else { w > v })
            .clamp(1, self.walk.len() - 1);
        let ((va, ua), (vb, ub)) = (self.walk[k - 1], self.walk[k]);
        if (vb - va).abs() < 1e-15 {
            ua
        } else {
            ua + (ub - ua) * (v - va) / (vb - va)
        }
    }

    /// Its vertices as `(index of the edge leaving it, point)`.
    fn vertices(&self) -> impl Iterator<Item = (usize, Point3)> + '_ {
        self.edges.iter().enumerate().map(|(k, e)| (k, e.start_3d))
    }

    /// Its edges from the vertex at `k`, running up the tube or down it.
    fn run_from(&self, k: usize, up: bool) -> Vec<OrientedPCurveEdge> {
        let mut edges = self.edges.clone();
        edges.rotate_left(k);
        if up == self.up() {
            edges
        } else {
            reverse_loop(&edges)
        }
    }
}

/// Whether the straight `(u, v)` seam from `(ua, va)` across `span` in `u` and
/// `dv` in `v` stays strictly inside the band from `first` to `next`. Both
/// loops read `u` piecewise-linearly off their walks, so the seam stays inside
/// if it does at every walk sample it passes and between them. The seam's own
/// ends are samples too, where it meets the loops, so only samples clear of
/// them count. A latitude seam (`dv` zero) passes none.
fn seam_inside(
    first: &TubeLoop,
    next: &TubeLoop,
    (ua, va): (f64, f64),
    span: f64,
    dv: f64,
) -> bool {
    use std::f64::consts::TAU;
    let breaks = first.walk.iter().chain(&next.walk).filter_map(|&(w, _)| {
        let d = if dv > 0.0 {
            (w - va).rem_euclid(TAU)
        } else {
            (va - w).rem_euclid(TAU)
        };
        (d > 1e-7 && d < dv.abs() - 1e-7).then(|| d / dv.abs())
    });
    (1..16).map(|k| f64::from(k) / 16.0).chain(breaks).all(|t| {
        let (u, v) = (span.madd(t, ua), dv.madd(t, va));
        let off = (u - first.u_at(v)).rem_euclid(TAU);
        let width = (next.u_at(v) - first.u_at(v)).rem_euclid(TAU);
        off > 1e-9 && off < width - 1e-9
    })
}

/// Whether the straight `(u, v)` seam from `(ua, va)` across `span` in `u`
/// and `dv` in `v` keeps clear of a lobe's `(u, v)` polygon: no point of it
/// inside, and no step of it crossing, touching or running along the
/// polygon's sides in any period copy.
fn seam_clear_of(lobe: &[(f64, f64)], (ua, va): (f64, f64), span: f64, dv: f64) -> bool {
    use std::f64::consts::TAU;
    const STEPS: u32 = 128;
    // Closer than this in (u, v), a seam touches the lobe's boundary.
    const CLEARANCE: f64 = 1e-6;
    let at = |k: u32| {
        let t = f64::from(k) / f64::from(STEPS);
        (span.madd(t, ua), dv.madd(t, va))
    };
    if (0..=STEPS).any(|k| {
        let (u, v) = at(k);
        torus_polygon_holds(lobe, u, v)
    }) {
        return false;
    }
    let orient = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
        (b.0 - a.0).madd(c.1 - a.1, -((b.1 - a.1) * (c.0 - a.0)))
    };
    let to_segment = |p: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let len2 = dx.madd(dx, dy * dy);
        let t = if len2 > 0.0 {
            ((p.0 - a.0).madd(dx, (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (p.0 - dx.madd(t, a.0)).hypot(p.1 - dy.madd(t, a.1))
    };
    let crosses = |p: (f64, f64), q: (f64, f64), a: (f64, f64), b: (f64, f64)| {
        (orient(p, q, a) * orient(p, q, b) < 0.0 && orient(a, b, p) * orient(a, b, q) < 0.0)
            || to_segment(p, a, b)
                .min(to_segment(q, a, b))
                .min(to_segment(a, p, q))
                .min(to_segment(b, p, q))
                < CLEARANCE
    };
    for su in [-TAU, 0.0, TAU] {
        for sv in [-2.0 * TAU, -TAU, 0.0, TAU, 2.0 * TAU] {
            for w in 0..lobe.len() {
                let (a, b) = (lobe[w], lobe[(w + 1) % lobe.len()]);
                let (a, b) = ((a.0 + su, a.1 + sv), (b.0 + su, b.1 + sv));
                if (0..STEPS).any(|k| crosses(at(k), at(k + 1), a, b)) {
                    return false;
                }
            }
        }
    }
    true
}

/// Sections stitched end to end into closed chains, a closed section a chain
/// of its own; `None` unless every section closes a chain.
fn closed_chains(
    sections: &[SectionEdge],
    surface: &FaceSurface,
    rank: Rank,
    join_tol: f64,
) -> Option<Vec<Vec<OrientedPCurveEdge>>> {
    let edges: Vec<OrientedPCurveEdge> = sections
        .iter()
        .map(|s| torus_section_to_edge(s, surface, rank))
        .collect();
    let mut used = vec![false; edges.len()];
    let mut chains = Vec::new();
    for first in 0..edges.len() {
        if used[first] {
            continue;
        }
        used[first] = true;
        let mut chain = vec![edges[first].clone()];
        loop {
            let tail = chain[chain.len() - 1].end_3d;
            if (tail - chain[0].start_3d).length() <= join_tol {
                break;
            }
            let (i, flip) = edges.iter().enumerate().find_map(|(i, e)| {
                if used[i] {
                    None
                } else if (e.start_3d - tail).length() < join_tol {
                    Some((i, false))
                } else if (e.end_3d - tail).length() < join_tol {
                    Some((i, true))
                } else {
                    None
                }
            })?;
            used[i] = true;
            chain.push(if flip {
                reverse_loop(std::slice::from_ref(&edges[i])).remove(0)
            } else {
                edges[i].clone()
            });
        }
        chains.push(chain);
    }
    Some(chains)
}

/// A loop on a torus that winds neither of its angles: its edges and its
/// `(u, v)` polygon.
type TorusLobe = (Vec<OrientedPCurveEdge>, Vec<(f64, f64)>);

/// Split a whole torus into sectors around the ring at closed chains of
/// sections that each wind once around the tube (tube cross-sections from
/// planes through the axis, a plane's loops around the tube, or arcs of
/// several walls joined end to end). Each sector runs from a vertex of one
/// loop along a seam to a vertex of the next, up that loop, back along the
/// seam and down the first. The seam is a latitude arc where the two
/// vertices share a tube angle, else the curve straight between them in
/// `(u, v)`.
#[allow(clippy::too_many_lines)]
fn split_torus_by_tube_loops(
    surface: &FaceSurface,
    torus: &brepkit_math::surfaces::ToroidalSurface,
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    close_tol: f64,
) -> Option<Vec<SplitSubFace>> {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use std::f64::consts::{PI, TAU};

    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    let mut loops: Vec<TubeLoop> = Vec::new();
    // A loop that winds neither angle (a wall's lobe beside the walls whose
    // loops wind the tube) is a hole of the sector holding it and bounds a
    // disc of its own.
    let mut lobes: Vec<TorusLobe> = Vec::new();
    for chain in closed_chains(sections, surface, rank, close_tol)? {
        if let Some(poly) = torus_loop_polygon(torus, &chain) {
            lobes.push((chain, poly));
        } else {
            loops.push(TubeLoop::new(torus, chain, close_tol)?);
        }
    }
    if loops.len() < 2 {
        return None;
    }
    // Order the loops around the ring along one latitude, clear of any
    // vertex two loops share.
    let order = (0..8_u32).find_map(|j| {
        let v_ref = loops[0].walk[0].0 + TAU * f64::from(j) / 8.0;
        let mut order: Vec<(f64, usize)> = loops
            .iter()
            .enumerate()
            .map(|(i, l)| (l.u_at(v_ref).rem_euclid(TAU), i))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        (!(order.windows(2).any(|w| w[1].0 - w[0].0 < 1e-9)
            || order[0].0 + TAU - order[order.len() - 1].0 < 1e-9))
            .then_some(order)
    })?;
    let loops: Vec<&TubeLoop> = order.iter().map(|&(_, i)| &loops[i]).collect();
    // The width of the sector past loop `i` at `v`.
    let width = |i: usize, v: f64| {
        (loops[(i + 1) % loops.len()].u_at(v) - loops[i].u_at(v)).rem_euclid(TAU)
    };

    let seam_piece = |from: (f64, f64), to: (f64, f64)| -> Option<OrientedPCurveEdge> {
        let ((u0, v0), (u1, v1)) = (from, to);
        let (a, b) = (torus.evaluate(u0, v0), torus.evaluate(u1, v1));
        let direction = Vec2::new(u1 - u0, v1 - v0);
        let pcurve = Curve2D::Line(Line2D::new(Point2::new(u0, v0), direction).ok()?);
        let curve_3d = if (v1 - v0).abs() < 1e-12 {
            // The latitude runs counterclockwise about the axis as u grows.
            let (sin_v, cos_v) = v0.sin_cos();
            let latitude = Circle3D::with_axes(
                torus.center() + torus.z_axis() * (torus.minor_radius() * sin_v),
                torus.z_axis(),
                torus.minor_radius().madd(cos_v, torus.major_radius()),
                torus.x_axis(),
                torus.y_axis(),
            )
            .ok()?;
            if u1 < u0 {
                return None;
            }
            EdgeCurve::Circle(latitude)
        } else {
            let pts: Vec<Point3> = (0..=16_u32)
                .map(|k| {
                    let t = f64::from(k) / 16.0;
                    torus.evaluate((u1 - u0).madd(t, u0), (v1 - v0).madd(t, v0))
                })
                .collect();
            EdgeCurve::NurbsCurve(brepkit_math::nurbs::fitting::interpolate(&pts, 3).ok()?)
        };
        Some(OrientedPCurveEdge {
            curve_3d,
            pcurve,
            start_uv: Point2::new(u0, v0),
            end_uv: Point2::new(u1, v1),
            start_3d: a,
            end_3d: b,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        })
    };

    let n = loops.len();
    // Each lobe lies wholly in one sector, and in no other lobe.
    let sector_of = |u: f64, v: f64| {
        (0..n).find(|&i| {
            let off = (u - loops[i].u_at(v)).rem_euclid(TAU);
            off > 1e-9 && off < width(i, v) - 1e-9
        })
    };
    let mut held: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, (_, poly)) in lobes.iter().enumerate() {
        let mut home = None;
        for &(u, v) in poly {
            let at = sector_of(u, v)?;
            if home.is_some_and(|h| h != at) {
                return None;
            }
            home = Some(at);
        }
        if lobes
            .iter()
            .enumerate()
            .any(|(j, (_, other))| j != k && torus_polygon_holds(other, poly[0].0, poly[0].1))
        {
            return None;
        }
        held[home?].push(k);
    }
    let mut sectors = Vec::with_capacity(n);
    for i in 0..n {
        let (first, next) = (loops[i], loops[(i + 1) % n]);
        // Loops that touch at a vertex (a plane tangent to the tube's inner
        // side cuts two loops crossing at a node) close the sector between
        // them where it narrows to that vertex: its inside is a disc already,
        // and a seam would cut it in two.
        let pinch = first.vertices().find_map(|(ka, a)| {
            next.vertices()
                .find(|&(_, b)| (b - a).length() < close_tol)
                .map(|(kb, _)| (ka, kb, torus.project_point(a).1))
        });
        if let Some((ka, kb, v_node)) = pinch
            && [v_node - 1e-3, v_node + 1e-3]
                .iter()
                .all(|&v| width(i, v) < PI)
        {
            if !held[i].is_empty() {
                return None;
            }
            let mut wire = next.run_from(kb, true);
            wire.extend(first.run_from(ka, false));
            let v_far = v_node + PI;
            let interior = torus.evaluate(first.u_at(v_far) + 0.5 * width(i, v_far), v_far);
            sectors.push(SplitSubFace {
                surface: surface.clone(),
                outer_wire: wire,
                inner_wires: Vec::new(),
                reversed,
                parent: face_id,
                rank,
                precomputed_interior: Some(interior),
            });
            continue;
        }
        // The vertex pair nearest in tube angle whose straight seam stays
        // inside the sector and clear of its lobes; where a lobe lies on the
        // short way round, the seam can wind once around the tube instead.
        let mut pairs: Vec<(f64, usize, Point3, usize, Point3)> = Vec::new();
        for (ka, a) in first.vertices() {
            for (kb, b) in next.vertices() {
                let dv = wrap(torus.project_point(b).1 - torus.project_point(a).1);
                let dv = if dv.abs() < 1e-9 { 0.0 } else { dv };
                for turn in [dv, dv + TAU, dv - TAU] {
                    pairs.push((turn, ka, a, kb, b));
                }
            }
        }
        pairs.sort_by(|p, q| p.0.abs().total_cmp(&q.0.abs()));
        let seam = pairs.iter().find_map(|&(dv, ka, a, kb, b)| {
            let (ua, va) = torus.project_point(a);
            let (ub, _) = torus.project_point(b);
            let span = (ub - ua).rem_euclid(TAU);
            (seam_inside(first, next, (ua, va), span, dv)
                && held[i]
                    .iter()
                    .all(|&k| seam_clear_of(&lobes[k].1, (ua, va), span, dv)))
            .then_some((ka, (ua, va), kb, (ua + span, va + dv)))
        })?;
        let (ka, at_a, kb, at_b) = seam;
        let mid = (f64::midpoint(at_a.0, at_b.0), f64::midpoint(at_a.1, at_b.1));
        let (out_1, out_2) = (seam_piece(at_a, mid)?, seam_piece(mid, at_b)?);
        let back = reverse_loop(&[out_1.clone(), out_2.clone()]);
        // Counterclockwise in (u, v): along the ring, up the next loop, back
        // along the ring, down the first. The seam is split at its middle,
        // so two sectors on different tori seamed between the same two
        // vertices never share both ends of one edge.
        let mut wire = vec![out_1, out_2];
        wire.extend(next.run_from(kb, true));
        wire.extend(back);
        wire.extend(first.run_from(ka, false));
        // Inside, half a turn round the tube from the seam.
        let v_far = at_a.1 + PI;
        let u_lo = first.u_at(v_far);
        let interior = torus.evaluate(u_lo + 0.5 * width(i, v_far), v_far);
        sectors.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(interior),
        });
    }
    if lobes.is_empty() {
        return Some(sectors);
    }
    let (discs, _) = torus_loop_interiors(
        torus,
        &lobes.iter().map(|(l, _)| l.clone()).collect::<Vec<_>>(),
    )?;
    // Sectors run counterclockwise in (u, v): a disc does too, and its hole
    // the other way.
    for (i, lobe_ids) in held.iter().enumerate() {
        if lobe_ids.is_empty() {
            continue;
        }
        for &k in lobe_ids {
            let (edges, poly) = &lobes[k];
            let flat: Vec<Point2> = poly.iter().map(|&(u, v)| Point2::new(u, v)).collect();
            let ccw = super::super::classify_2d::signed_area_2d(&flat) > 0.0;
            let (disc, hole) = if ccw {
                (edges.clone(), reverse_loop(edges))
            } else {
                (reverse_loop(edges), edges.clone())
            };
            sectors[i].inner_wires.push(hole);
            sectors.push(SplitSubFace {
                surface: surface.clone(),
                outer_wire: disc,
                inner_wires: Vec::new(),
                reversed,
                parent: face_id,
                rank,
                precomputed_interior: Some(discs[k]),
            });
        }
        // The sector's sample, midway across it, moves clear of its holes:
        // the candidate around the tube farthest from every lobe.
        let lobe_samples: Vec<Point3> = lobe_ids
            .iter()
            .flat_map(|&k| lobes[k].0.iter().flat_map(|e| edge_samples(e, 32)))
            .collect();
        let best = (0..32_u32)
            .filter_map(|j| {
                let v = TAU * (f64::from(j) + 0.5) / 32.0;
                let u = 0.5f64.madd(width(i, v), loops[i].u_at(v));
                if lobe_ids
                    .iter()
                    .any(|&k| torus_polygon_holds(&lobes[k].1, u, v))
                {
                    return None;
                }
                let at = torus.evaluate(u, v);
                let clear = lobe_samples
                    .iter()
                    .map(|&q| (q - at).length())
                    .fold(f64::INFINITY, f64::min);
                Some((clear, at))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))?;
        sectors[i].precomputed_interior = Some(best.1);
    }
    Some(sectors)
}

/// A closed chain of sections on a torus that winds once around its ring
/// and not around its tube (a tilted plane's trace on the tube, round the
/// axis), running monotonically along the ring: its edges in order and its
/// walk as `(u, v)`, unwrapped from its first vertex.
struct RingLoop {
    edges: Vec<OrientedPCurveEdge>,
    walk: Vec<(f64, f64)>,
    /// How far the loop can stray in `v` from the walk's chords.
    sag: f64,
}

impl RingLoop {
    /// Read a closed chain as a loop around the ring, or `None`.
    fn new(
        torus: &brepkit_math::surfaces::ToroidalSurface,
        edges: Vec<OrientedPCurveEdge>,
        close_tol: f64,
    ) -> Option<Self> {
        use std::f64::consts::{FRAC_PI_4, PI, TAU};
        let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
        let mut walk: Vec<(f64, f64)> = Vec::new();
        for e in &edges {
            let (from, to) = natural_endpoints(e);
            // A closed circle's domain starts at its frame's origin, not its
            // vertex.
            let (t0, t1) = match &e.curve_3d {
                EdgeCurve::Circle(c) if (from - to).length() < close_tol => {
                    let a0 = c.project(from);
                    (a0, a0 + TAU)
                }
                curve => curve.domain_with_endpoints(from, to),
            };
            let n = 128_u32;
            let mut pts: Vec<Point3> = (0..=n)
                .map(|k| {
                    e.curve_3d.evaluate_with_endpoints(
                        (t1 - t0).madd(f64::from(k) / f64::from(n), t0),
                        from,
                        to,
                    )
                })
                .collect();
            if !e.forward {
                pts.reverse();
            }
            if (pts[0] - e.start_3d).length() > close_tol {
                return None;
            }
            for p in pts {
                let (u, v) = torus.project_point(p);
                let next = walk
                    .last()
                    .map_or((u, v), |&(lu, lv)| (lu + wrap(u - lu), lv + wrap(v - lv)));
                if let Some(&(lu, lv)) = walk.last()
                    && ((next.0 - lu).abs() > FRAC_PI_4 || (next.1 - lv).abs() > FRAC_PI_4)
                {
                    return None;
                }
                walk.push(next);
            }
        }
        let (&(u0, v0), &(u1, v1)) = (walk.first()?, walk.last()?);
        let turn = u1 - u0;
        if (v1 - v0).abs() > 1e-3 || (turn.abs() - TAU).abs() > 1e-3 {
            return None;
        }
        // Monotone along the ring, so its v reads off its u.
        if walk.windows(2).any(|w| (w[1].0 - w[0].0) * turn < -1e-9) {
            return None;
        }
        // A chord strays from its curve by an eighth of the second difference.
        let sag = walk
            .windows(3)
            .map(|w| (w[0].1 - 2.0 * w[1].1 + w[2].1).abs() / 8.0)
            .fold(0.0, f64::max);
        Some(Self { edges, walk, sag })
    }

    /// Whether it runs the way `u` grows.
    fn along(&self) -> bool {
        self.walk[self.walk.len() - 1].0 > self.walk[0].0
    }

    /// The loop's `v` at ring angle `u`, in its walk's frame.
    fn v_at(&self, u: f64) -> f64 {
        use std::f64::consts::TAU;
        let (u0, u1) = (self.walk[0].0, self.walk[self.walk.len() - 1].0);
        let lo = u0.min(u1);
        let u = lo + (u - lo).rem_euclid(TAU);
        let along = self.along();
        let k = self
            .walk
            .partition_point(|&(w, _)| if along { w < u } else { w > u })
            .clamp(1, self.walk.len() - 1);
        let ((ua, va), (ub, vb)) = (self.walk[k - 1], self.walk[k]);
        if (ub - ua).abs() < 1e-15 {
            va
        } else {
            va + (vb - va) * (u - ua) / (ub - ua)
        }
    }

    /// Its vertices as `(index of the edge leaving it, point)`.
    fn vertices(&self) -> impl Iterator<Item = (usize, Point3)> + '_ {
        self.edges.iter().enumerate().map(|(k, e)| (k, e.start_3d))
    }

    /// Its edges from the vertex at `k`, running the way `u` grows or back.
    fn run_from(&self, k: usize, along: bool) -> Vec<OrientedPCurveEdge> {
        let mut edges = self.edges.clone();
        edges.rotate_left(k);
        if along == self.along() {
            edges
        } else {
            reverse_loop(&edges)
        }
    }
}

/// Whether the straight `(u, v)` seam from `(ua, va)` across `du` in `u` and
/// `span` in `v` stays strictly inside the band from `first` up to `next`,
/// read like [`seam_inside`] with the two angles' roles swapped. A meridian
/// seam (`du` zero) passes no walk sample.
fn ring_seam_inside(
    first: &RingLoop,
    next: &RingLoop,
    (ua, va): (f64, f64),
    du: f64,
    span: f64,
) -> bool {
    use std::f64::consts::TAU;
    // The seam can pass each angle of the walks more than once.
    let turns = (du.abs() / TAU).ceil() as u32;
    let breaks = first
        .walk
        .iter()
        .chain(&next.walk)
        .flat_map(|&(w, _)| {
            let d = if du > 0.0 {
                (w - ua).rem_euclid(TAU)
            } else {
                (ua - w).rem_euclid(TAU)
            };
            (0..turns).map(move |k| d + f64::from(k) * TAU)
        })
        .filter(|&d| d > 1e-7 && d < du.abs() - 1e-7)
        .map(|d| d / du.abs());
    let margin = first.sag + next.sag + 1e-9;
    (1..16).map(|k| f64::from(k) / 16.0).chain(breaks).all(|t| {
        let (u, v) = (du.madd(t, ua), span.madd(t, va));
        let off = (v - first.v_at(u)).rem_euclid(TAU);
        let width = (next.v_at(u) - first.v_at(u)).rem_euclid(TAU);
        off > margin && off < width - margin
    })
}

/// A cubic through a seam `uv(t)` on a torus, `t` running from 0 to 1 and its
/// ends held at `from` and `to`, sampled finer until it stays on the torus to
/// `tol` between its samples, and those samples in `(u, v)`. `None` when no
/// sampling gets there.
fn fit_ring_seam(
    torus: &brepkit_math::surfaces::ToroidalSurface,
    uv: &dyn Fn(f64) -> (f64, f64),
    from: Point3,
    to: Point3,
    tol: f64,
) -> Option<(brepkit_math::nurbs::curve::NurbsCurve, Vec<Point2>)> {
    const MAX_SPANS: u32 = 256;
    let mut spans = 16_u32;
    while spans <= MAX_SPANS {
        let flat: Vec<Point2> = (0..=spans)
            .map(|k| {
                let (u, v) = uv(f64::from(k) / f64::from(spans));
                Point2::new(u, v)
            })
            .collect();
        let mut pts: Vec<Point3> = flat.iter().map(|p| torus.evaluate(p.x(), p.y())).collect();
        let last = pts.len() - 1;
        (pts[0], pts[last]) = (from, to);
        let curve = brepkit_math::nurbs::fitting::interpolate(&pts, 3).ok()?;
        let (t0, t1) = curve.domain();
        let off = |t: f64| {
            let p = curve.evaluate(t);
            let (u, v) = torus.project_point(p);
            (torus.evaluate(u, v) - p).length()
        };
        let probes = 4 * spans;
        if (0..=probes).all(|k| off((t1 - t0).madd(f64::from(k) / f64::from(probes), t0)) <= tol) {
            return Some((curve, flat));
        }
        spans *= 2;
    }
    None
}

/// Split a whole torus into bands around the tube at closed chains of
/// sections that each wind once around the ring and not around the tube (a
/// plane tilted across the torus's hole, shallower than the tube's
/// tangent, leaves two). Each band runs up a seam from a vertex of one loop
/// to a vertex of the next, back along that loop, down the seam and along
/// the first. The seam is a meridian arc where the two vertices share a ring
/// angle, else the curve straight between them in `(u, v)`. `None`, for the
/// general splitter, where a loop winds neither angle or two loops touch.
pub(super) fn split_torus_by_ring_loops(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    tol: f64,
) -> Option<Vec<SplitSubFace>> {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use std::f64::consts::{PI, TAU};

    let FaceSurface::Torus(torus) = surface else {
        return None;
    };
    let close_tol = tol * 100.0;
    if sections.len() < 2
        || boundary_edges.iter().any(|e| {
            !matches!(e.curve_3d, EdgeCurve::Line) || (e.start_3d - e.end_3d).length() > close_tol
        })
    {
        return None;
    }
    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    let mut loops: Vec<RingLoop> = Vec::new();
    for chain in closed_chains(sections, surface, rank, close_tol)? {
        loops.push(RingLoop::new(torus, chain, close_tol)?);
    }
    if loops.len() < 2 {
        return None;
    }
    // Loops touching at a vertex leave a band pinched there, which no seam can
    // cross, wherever the width probes below happen to read.
    for (i, a) in loops.iter().enumerate() {
        for b in &loops[i + 1..] {
            for (_, p) in a.vertices() {
                if b.vertices().any(|(_, q)| (p - q).length() <= close_tol) {
                    return None;
                }
            }
        }
    }
    // Order the loops around the tube along one meridian.
    let order = (0..8_u32).find_map(|j| {
        let u_ref = loops[0].walk[0].0 + TAU * f64::from(j) / 8.0;
        let mut order: Vec<(f64, usize)> = loops
            .iter()
            .enumerate()
            .map(|(i, l)| (l.v_at(u_ref).rem_euclid(TAU), i))
            .collect();
        order.sort_by(|a, b| a.0.total_cmp(&b.0));
        (!(order.windows(2).any(|w| w[1].0 - w[0].0 < 1e-9)
            || order[0].0 + TAU - order[order.len() - 1].0 < 1e-9))
            .then_some(order)
    })?;
    let loops: Vec<&RingLoop> = order.iter().map(|&(_, i)| &loops[i]).collect();
    let n = loops.len();
    // The width of the band above loop `i` at `u`.
    let width = |i: usize, u: f64| (loops[(i + 1) % n].v_at(u) - loops[i].v_at(u)).rem_euclid(TAU);
    // Loops that touch leave a band pinched to a point: the general
    // splitter's. So does a band no wider than the loops' sampling can read,
    // where a point or a seam placed between the walks could lie outside it.
    for i in 0..n {
        let narrowest = 4.0 * (loops[i].sag + loops[(i + 1) % n].sag).max(2.5e-7);
        if (0..32_u32).any(|k| width(i, TAU * f64::from(k) / 32.0) < narrowest) {
            return None;
        }
    }

    let seam_piece = |from: (f64, f64), to: (f64, f64)| -> Option<OrientedPCurveEdge> {
        let ((u0, v0), (u1, v1)) = (from, to);
        let (a, b) = (torus.evaluate(u0, v0), torus.evaluate(u1, v1));
        let direction = Vec2::new(u1 - u0, v1 - v0);
        let pcurve = Curve2D::Line(Line2D::new(Point2::new(u0, v0), direction).ok()?);
        let curve_3d = if (u1 - u0).abs() < 1e-12 {
            // The meridian runs counterclockwise about its normal as v grows.
            let radial = torus.x_axis() * u0.cos() + torus.y_axis() * u0.sin();
            let meridian = Circle3D::with_axes(
                torus.center() + radial * torus.major_radius(),
                radial.cross(torus.z_axis()),
                torus.minor_radius(),
                radial,
                torus.z_axis(),
            )
            .ok()?;
            if v1 < v0 {
                return None;
            }
            EdgeCurve::Circle(meridian)
        } else {
            let line = |t: f64| ((u1 - u0).madd(t, u0), (v1 - v0).madd(t, v0));
            EdgeCurve::NurbsCurve(fit_ring_seam(torus, &line, a, b, close_tol)?.0)
        };
        Some(OrientedPCurveEdge {
            curve_3d,
            pcurve,
            start_uv: Point2::new(u0, v0),
            end_uv: Point2::new(u1, v1),
            start_3d: a,
            end_3d: b,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        })
    };

    let mut bands = Vec::with_capacity(n);
    for i in 0..n {
        let (first, next) = (loops[i], loops[(i + 1) % n]);
        // The vertex pair nearest in ring angle whose straight seam stays
        // inside the band.
        let mut pairs: Vec<(f64, usize, Point3, usize, Point3)> = Vec::new();
        for (ka, a) in first.vertices() {
            for (kb, b) in next.vertices() {
                let du = wrap(torus.project_point(b).0 - torus.project_point(a).0);
                let du = if du.abs() < 1e-9 { 0.0 } else { du };
                for turn in [du, du + TAU, du - TAU] {
                    pairs.push((turn, ka, a, kb, b));
                }
            }
        }
        pairs.sort_by(|p, q| p.0.abs().total_cmp(&q.0.abs()));
        let straight = pairs.iter().find_map(|&(du, ka, a, kb, b)| {
            let (ua, va) = torus.project_point(a);
            let (_, vb) = torus.project_point(b);
            let span = (vb - va).rem_euclid(TAU);
            ring_seam_inside(first, next, (ua, va), du, span).then_some((
                ka,
                (ua, va),
                kb,
                (ua + du, va + span),
            ))
        });
        let (ka, at_a, kb, up_1, up_2) = if let Some((ka, at_a, kb, at_b)) = straight {
            let mid = (f64::midpoint(at_a.0, at_b.0), f64::midpoint(at_a.1, at_b.1));
            (ka, at_a, kb, seam_piece(at_a, mid)?, seam_piece(mid, at_b)?)
        } else {
            // Where the band narrows between two lone vertices (a plane
            // nearly as steep as the tube's tangent), the seam follows the
            // band instead, rising from the first loop to the next along it.
            let ((ka, a), (kb, b)) = (first.vertices().next()?, next.vertices().next()?);
            let ((ua, va), (ub, vb)) = (torus.project_point(a), torus.project_point(b));
            let du = wrap(ub - ua);
            let lo = first.v_at(ua);
            let on_band = |t: f64| {
                let u = du.madd(t, ua);
                (u, t.madd(width(i, u), va + first.v_at(u) - lo))
            };
            let far_v = vb + ((on_band(1.0).1 - vb) / TAU).round() * TAU;
            let path = |t: f64| {
                if t <= 0.0 {
                    (ua, va)
                } else if t >= 1.0 {
                    (ua + du, far_v)
                } else {
                    on_band(t)
                }
            };
            let piece = |t0: f64, t1: f64, from: Point3, to: Point3| {
                let part = |t: f64| path((t1 - t0).madd(t, t0));
                let (curve, flat) = fit_ring_seam(torus, &part, from, to, close_tol)?;
                let last = flat.len() - 1;
                Some(OrientedPCurveEdge {
                    curve_3d: EdgeCurve::NurbsCurve(curve),
                    pcurve: super::super::pcurve_compute::fit_nurbs2d_through_points(&flat),
                    start_uv: flat[0],
                    end_uv: flat[last],
                    start_3d: from,
                    end_3d: to,
                    forward: true,
                    source_edge_idx: None,
                    pave_block_id: None,
                })
            };
            let middle = path(0.5);
            let mid = torus.evaluate(middle.0, middle.1);
            (
                ka,
                (ua, va),
                kb,
                piece(0.0, 0.5, a, mid)?,
                piece(0.5, 1.0, mid, b)?,
            )
        };
        let down = reverse_loop(&[up_1.clone(), up_2.clone()]);
        // Counterclockwise in (u, v): up the seam, back along the next loop,
        // down the seam, along the first. The seam is split at its middle,
        // so two bands on different tori seamed between the same two
        // vertices never share both ends of one edge.
        let mut wire = vec![up_1, up_2];
        wire.extend(next.run_from(kb, false));
        wire.extend(down);
        wire.extend(first.run_from(ka, true));
        // Inside, half a turn round the ring from the seam.
        let u_far = at_a.0 + PI;
        let v_lo = first.v_at(u_far);
        let interior = torus.evaluate(u_far, 0.5f64.madd(width(i, u_far), v_lo));
        bands.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(interior),
        });
    }
    Some(bands)
}

/// Split a u-periodic face (cylinder/cone lateral) into stacked bands at
/// its closed section circles.
///
/// A closed circle on a u-periodic surface does not bound a disc — it
/// separates the surface into bands. For N internal circles sorted by v,
/// emits N+1 band sub-faces, each bounded by:
/// lower circle + seam segment up + upper circle reversed + seam segment
/// down. The end bands reuse the face's original boundary circle edges; a
/// pointed cone's apex band has no circle at the apex.
///
/// Preconditions (returns `None` so the caller can fall back otherwise):
/// - the boundary reads as a [`band_stack`]: 2 closed circle edges, or 1
///   and a cone's apex, plus seam edges at one u (lines, or a torus's
///   meridian arcs)
/// - every section is a full closed circle whose start point sits on the
///   seam (guaranteed by the seam-anchor pre-pass) at a v strictly between
///   the stack's ends, with no two circles at the same v; or, on a cylinder
///   or cone with at least one such circle, part of a notch: an open chain
///   from a rim back to the same rim, clear of the seam and inside the end
///   band beside that rim (see [`notch_rim`])
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::items_after_statements
)]
pub(super) fn split_periodic_face_into_bands(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    tol: f64,
) -> Option<Vec<SplitSubFace>> {
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::vec::{Point2, Vec2};

    let close_tol = tol * 100.0;
    let (u_start, period) = stack_period(surface)?;
    let half = 0.5 * period;
    let BandStack {
        seam_u,
        v_bot,
        bot,
        v_top,
        top,
        q_bot,
        q_top,
        lower_tan: ref_tan,
        v_mid,
    } = band_stack(surface, boundary_edges, close_tol)?;

    if std::env::var("BK_BAND_TRACE").is_ok() {
        for e in boundary_edges {
            if let EdgeCurve::Circle(c) = &e.curve_3d {
                log::debug!(
                    "BAND-IN face {face_id:?} circle z={:.1} axis_z={:.0} fwd={}",
                    e.start_3d.z(),
                    c.normal().z(),
                    e.forward
                );
            }
        }
    }

    // Collect section circles with their v and natural-direction alignment.
    struct BandCircle {
        v: f64,
        /// Its `v` on the meridian opposite the seam: a winding loop on a
        /// NURBS tube need not keep one `v` round it.
        q: f64,
        lower: OrientedPCurveEdge,
        upper: OrientedPCurveEdge,
    }
    let u_opposite = (seam_u + half - u_start).rem_euclid(period) + u_start;
    let q_of = |s: &SectionEdge, v: f64| -> Option<f64> {
        if matches!(s.curve_3d, EdgeCurve::Circle(_)) {
            return Some(v);
        }
        let (t0, t1) = s.curve_3d.domain_with_endpoints(s.start, s.end);
        (0..=64)
            .map(|k| {
                let t = (t1 - t0).madd(f64::from(k) / 64.0, t0);
                surface.project_point(s.curve_3d.evaluate_with_endpoints(t, s.start, s.end))
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .min_by(|a, b| {
                let off = |u: f64| ((u - u_opposite + half).rem_euclid(period) - half).abs();
                off(a.0).total_cmp(&off(b.0))
            })
            .map(|(_, q)| q)
    };
    let mut mids: Vec<BandCircle> = Vec::with_capacity(sections.len());
    let mut open: Vec<&SectionEdge> = Vec::new();
    for s in sections {
        if (s.start - s.end).length() > close_tol {
            open.push(s);
            continue;
        }
        // On a NURBS tube a section winding it once is a marched or fitted
        // loop rather than a circle, and runs its own sense from its start.
        let natural_tan = match &s.curve_3d {
            EdgeCurve::Circle(c) => c.tangent(c.project(s.start)),
            EdgeCurve::NurbsCurve(_) | EdgeCurve::Ellipse(_)
                if matches!(surface, FaceSurface::Nurbs(_))
                    && winds_once(surface, &s.curve_3d, s.start, s.end, period)? =>
            {
                let (t0, _) = s.curve_3d.domain_with_endpoints(s.start, s.end);
                s.curve_3d.tangent_with_endpoints(t0, s.start, s.end)
            }
            _ => return None,
        };
        let (_, v) = surface.project_point(s.start)?;
        let v = unwrap_band_v(v, v_mid);
        let on_seam = surface.evaluate(seam_u, v)?;
        if (on_seam - s.start).length() > close_tol {
            return None;
        }
        // A section circle at a boundary circle's v duplicates the existing
        // boundary edge (flush cap configuration) — no split there.
        if (v - v_bot).abs() < close_tol || (v_top - v).abs() < close_tol {
            continue;
        }
        if v < v_bot || v > v_top {
            return None;
        }
        let lower_fwd = natural_tan.dot(ref_tan) > 0.0;
        let pcurve = match rank {
            Rank::A => &s.pcurve_a,
            Rank::B => &s.pcurve_b,
        };
        let mk = |forward: bool| OrientedPCurveEdge {
            curve_3d: s.curve_3d.clone(),
            pcurve: pcurve.clone(),
            start_uv: Point2::new(seam_u, v),
            end_uv: Point2::new(seam_u, v),
            start_3d: s.start,
            end_3d: s.start,
            forward,
            source_edge_idx: None,
            pave_block_id: s.pave_block_id,
        };
        mids.push(BandCircle {
            v,
            q: q_of(s, v)?,
            lower: mk(lower_fwd),
            upper: mk(!lower_fwd),
        });
    }
    if mids.is_empty() {
        // Every section coincided with a boundary circle (fully flush
        // tool): no band split applies — let the generic paths handle the
        // coplanar-cap interaction.
        return None;
    }
    mids.sort_by(|a, b| a.v.partial_cmp(&b.v).unwrap_or(std::cmp::Ordering::Equal));
    if mids.windows(2).any(|w| w[1].v - w[0].v < close_tol) {
        return None;
    }

    // Open sections must notch a rim within its end band; the rims they
    // reach take them in place of the arcs they span.
    let mut bot_edges = bot.edges();
    let mut top_edges = top.edges();
    let mut notch_pieces: Vec<(Vec<OrientedPCurveEdge>, Point3)> = Vec::new();
    let (mut bot_reach, mut top_reach) = (None, None);
    if !open.is_empty() {
        if !matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
            return None;
        }
        let (v_low, v_high) = (mids.first()?.v, mids.last()?.v);
        let chains = chain_open_sections(&open, surface, rank, close_tol)?;
        let (mut on_bot, mut on_top) = (Vec::new(), Vec::new());
        for chain in chains {
            let (_, v0) = surface.project_point(chain.first()?.start_3d)?;
            let (_, v1) = surface.project_point(chain.last()?.end_3d)?;
            let near = |a: f64, b: f64| (a - b).abs() < close_tol;
            if near(v0, v_top) && near(v1, v_top) {
                on_top.push(chain);
            } else if near(v0, v_bot) && near(v1, v_bot) {
                on_bot.push(chain);
            } else {
                return None;
            }
        }
        if !on_bot.is_empty() {
            let BandEnd::Rim(rim) = &bot else {
                return None;
            };
            let [rim] = rim.as_slice() else {
                return None;
            };
            let n = notch_rim(surface, rim, on_bot, false, seam_u, period, close_tol)?;
            if n.reach >= v_low - close_tol {
                return None;
            }
            bot_edges = n.edges;
            notch_pieces.extend(n.pieces);
            bot_reach = Some(n.reach);
        }
        if !on_top.is_empty() {
            let BandEnd::Rim(rim) = &top else {
                return None;
            };
            let [rim] = rim.as_slice() else {
                return None;
            };
            let n = notch_rim(surface, rim, on_top, true, seam_u, period, close_tol)?;
            if n.reach <= v_high + close_tol {
                return None;
            }
            top_edges = n.edges;
            notch_pieces.extend(n.pieces);
            top_reach = Some(n.reach);
        }
    }

    // A torus's seam is a meridian, the tube's circle at `seam_u`, run the
    // short way from `pa` to `pb` (its two copies, up and down, one arc).
    let seam_curve = |pa: Point3, pb: Point3| -> Option<EdgeCurve> {
        let FaceSurface::Torus(torus) = surface else {
            return seam_curve_between(
                surface,
                boundary_edges,
                (seam_u, period),
                (pa, pb),
                close_tol,
            );
        };
        let ring = surface.evaluate(seam_u, 0.0)? - torus.center();
        let ring = ring * (1.0 / ring.length());
        let centre = torus.center() + ring * torus.major_radius();
        let mut normal = torus.z_axis().cross(ring);
        if normal.cross(pa - centre).dot(pb - pa) < 0.0 {
            normal = -normal;
        }
        Some(EdgeCurve::Circle(
            brepkit_math::curves::Circle3D::new(centre, normal, torus.minor_radius()).ok()?,
        ))
    };
    let mk_seam = |va: f64, vb: f64| -> Option<OrientedPCurveEdge> {
        let pa = surface.evaluate(seam_u, va)?;
        let pb = surface.evaluate(seam_u, vb)?;
        let dir = Vec2::new(0.0, if vb > va { 1.0 } else { -1.0 });
        let pcurve = Curve2D::Line(Line2D::new(Point2::new(seam_u, va), dir).ok()?);
        Some(OrientedPCurveEdge {
            curve_3d: seam_curve(pa, pb)?,
            pcurve,
            start_uv: Point2::new(seam_u, va),
            end_uv: Point2::new(seam_u, vb),
            start_3d: pa,
            end_3d: pb,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        })
    };

    // Assemble bands bottom-to-top. Levels: bot boundary, sections, top
    // boundary, each with its `v` at the seam and opposite it. Each band:
    // lower circle, seam up, upper circle, seam down. An apex level has no
    // edge: the band against it closes on the seam.
    type Level = (f64, f64, Vec<OrientedPCurveEdge>, Vec<OrientedPCurveEdge>);
    let mut levels: Vec<Level> = Vec::new();
    levels.push((v_bot, q_bot, bot_edges.clone(), bot_edges));
    for m in mids {
        levels.push((m.v, m.q, vec![m.lower], vec![m.upper]));
    }
    levels.push((v_top, q_top, top_edges.clone(), top_edges));

    let last = levels.len() - 2;
    let mut bands = Vec::with_capacity(levels.len() - 1 + notch_pieces.len());
    for (i, w) in levels.windows(2).enumerate() {
        let (va, qa, lower, _) = &w[0];
        let (vb, qb, _, upper) = &w[1];
        let (va, vb) = (*va, *vb);
        let mut wire = lower.clone();
        wire.push(mk_seam(va, vb)?);
        wire.extend(upper.iter().cloned());
        wire.push(mk_seam(vb, va)?);
        // An end band's sample stays below (above) the notches in its rim:
        // they bite into it from the rim, anywhere round it.
        let qa = if i == 0 {
            bot_reach.unwrap_or(*qa)
        } else {
            *qa
        };
        let qb = if i == last {
            top_reach.unwrap_or(*qb)
        } else {
            *qb
        };
        let interior = surface.evaluate(u_opposite, f64::midpoint(qa, qb))?;
        bands.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(interior),
        });
    }
    for (piece, inside) in notch_pieces {
        bands.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: piece,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(inside),
        });
    }
    Some(bands)
}

/// Open sections chained end to end, each chain open: `None` when a chain
/// closes on itself or three sections meet at a point.
fn chain_open_sections(
    sections: &[&SectionEdge],
    surface: &FaceSurface,
    rank: Rank,
    close_tol: f64,
) -> Option<Vec<Vec<OrientedPCurveEdge>>> {
    let near = |a: Point3, b: Point3| (a - b).length() < close_tol;
    let ends: Vec<Point3> = sections.iter().flat_map(|s| [s.start, s.end]).collect();
    if ends
        .iter()
        .any(|&p| ends.iter().filter(|&&q| near(p, q)).count() > 2)
    {
        return None;
    }
    let mut pool: Vec<OrientedPCurveEdge> = sections
        .iter()
        .map(|s| torus_section_to_edge(s, surface, rank))
        .collect();
    let mut chains = Vec::new();
    while let Some(first) = pool.pop() {
        let mut chain = std::collections::VecDeque::from([first]);
        loop {
            let tail = chain.back()?.end_3d;
            if let Some(i) = pool
                .iter()
                .position(|e| near(e.start_3d, tail) || near(e.end_3d, tail))
            {
                let e = pool.swap_remove(i);
                chain.push_back(if near(e.start_3d, tail) {
                    e
                } else {
                    reverse_loop(std::slice::from_ref(&e)).pop()?
                });
                continue;
            }
            let head = chain.front()?.start_3d;
            if let Some(i) = pool
                .iter()
                .position(|e| near(e.start_3d, head) || near(e.end_3d, head))
            {
                let e = pool.swap_remove(i);
                chain.push_front(if near(e.end_3d, head) {
                    e
                } else {
                    reverse_loop(std::slice::from_ref(&e)).pop()?
                });
                continue;
            }
            break;
        }
        if near(chain.front()?.start_3d, chain.back()?.end_3d) {
            return None;
        }
        chains.push(Vec::from(chain));
    }
    Some(chains)
}

/// A rim with notches cut into it by section chains from the rim back to it.
struct RimNotches {
    /// The rim from the seam round to the seam, each chain in place of the
    /// arc between its ends.
    edges: Vec<OrientedPCurveEdge>,
    /// Each notch: the rim's arc between the chain's ends, then the chain
    /// back, with a point inside it.
    pieces: Vec<(Vec<OrientedPCurveEdge>, Point3)>,
    /// The `v` the chains reach farthest from the rim.
    reach: f64,
}

/// Cut `chains`, each running from a closed circular `rim` (the stack's top
/// when `from_top`) back to it, into the rim. `None` unless every chain is
/// lines and conic arcs clear of the seam, its notch stays `close_tol` along
/// the rim from the seam and from every other notch, and a point is found
/// inside each notch.
fn notch_rim(
    surface: &FaceSurface,
    rim: &OrientedPCurveEdge,
    chains: Vec<Vec<OrientedPCurveEdge>>,
    from_top: bool,
    seam_u: f64,
    period: f64,
    close_tol: f64,
) -> Option<RimNotches> {
    use std::f64::consts::TAU;
    const SAMPLES: usize = 16;
    let EdgeCurve::Circle(circle) = &rim.curve_3d else {
        return None;
    };
    let (_, v_rim) = surface.project_point(rim.start_3d)?;
    // How far round the rim, in its own sense, from the seam.
    let theta0 = circle.project(rim.start_3d);
    let along = |p: Point3| -> f64 {
        let d = circle.project(p) - theta0;
        if rim.forward { d } else { -d }.rem_euclid(TAU)
    };
    let at = |t: f64| circle.evaluate(if rim.forward { theta0 + t } else { theta0 - t });
    // u grows or shrinks along the rim's sense; u is laid out from the seam.
    let (u_step, _) = surface.project_point(at(1e-3))?;
    let sense: f64 = if (u_step - seam_u + 0.5 * period).rem_euclid(period) - 0.5 * period > 0.0 {
        1.0
    } else {
        -1.0
    };
    let u_of = |p: Point3| -> Option<f64> {
        let (u, _) = surface.project_point(p)?;
        Some(sense.madd((sense * (u - seam_u)).rem_euclid(period), seam_u))
    };
    let uv_of =
        |p: Point3| -> Option<Point2> { Some(Point2::new(u_of(p)?, surface.project_point(p)?.1)) };
    // How far round from the seam, in the rim's sense, a point lies.
    let off_seam = |p: Point3| -> Option<f64> {
        let (u, _) = surface.project_point(p)?;
        Some((sense * (u - seam_u)).rem_euclid(period))
    };
    // The angle `close_tol` spans on the rim: what keeps two notches, or a
    // notch and the seam, apart.
    let clear = close_tol / circle.radius();

    // Each chain runs the rim's way round, clear of the seam; its reach.
    let mut spans: Vec<(f64, f64, Vec<OrientedPCurveEdge>)> = Vec::new();
    // A notch in the top rim reaches down the lateral, one in the bottom up.
    // The reach bounds every point of the chain, not just its samples: the
    // end band's own sample sits just past it.
    let mut reach = v_rim;
    for chain in chains {
        let (mut t0, mut t1) = (along(chain.first()?.start_3d), along(chain.last()?.end_3d));
        let mut chain = chain;
        if t0 > t1 {
            chain = reverse_loop(&chain);
            std::mem::swap(&mut t0, &mut t1);
        }
        // A line or conic arc on the lateral never turns back round the axis
        // along its length, and turns less than a full turn, so it keeps
        // clear of the seam just when its ends do and its middle lies between
        // them.
        // A NURBS section can swing across the seam and back between any
        // samples along it, so a chain with one is left to the generic path.
        for e in &chain {
            if matches!(e.curve_3d, EdgeCurve::NurbsCurve(_)) {
                return None;
            }
            let &[first, middle, last] = edge_samples(e, 2).as_slice() else {
                return None;
            };
            let (d0, d1) = (off_seam(first)?, off_seam(last)?);
            let (near, far) = (d0.min(d1), d0.max(d1));
            let dm = off_seam(middle)?;
            if near < clear || far > period - clear || dm < near - 1e-12 || dm > far + 1e-12 {
                return None;
            }
            let (lo, hi) = edge_v_span(surface, e)?;
            reach = if from_top {
                reach.min(lo)
            } else {
                reach.max(hi)
            };
        }
        for e in &mut chain {
            e.start_uv = uv_of(e.start_3d)?;
            e.end_uv = uv_of(e.end_3d)?;
        }
        spans.push((t0, t1, chain));
    }
    spans.sort_by(|a, b| a.0.total_cmp(&b.0));
    if spans.first()?.0 < clear
        || spans.last()?.1 > TAU - clear
        || spans.windows(2).any(|w| w[1].0 < w[0].1 + clear)
    {
        return None;
    }

    let arc = |from: Point3, to: Point3| -> Option<OrientedPCurveEdge> {
        let curve = EdgeCurve::Circle(circle.clone());
        let (stored_start, stored_end) = if rim.forward { (from, to) } else { (to, from) };
        let pcurve = super::super::pcurve_compute::compute_boundary_pcurve_on_surface(
            &curve,
            stored_start,
            stored_end,
            rim.forward,
            surface,
            &[],
            None,
        );
        let end_uv = uv_of(to)?;
        Some(OrientedPCurveEdge {
            curve_3d: curve,
            pcurve,
            start_uv: uv_of(from)?,
            // the arc back to the seam ends a whole turn on
            end_uv: if (to - rim.start_3d).length() < close_tol {
                Point2::new(sense.madd(period, seam_u), end_uv.y())
            } else {
                end_uv
            },
            start_3d: from,
            end_3d: to,
            forward: rim.forward,
            source_edge_idx: None,
            pave_block_id: None,
        })
    };
    let mut edges = Vec::new();
    let mut pieces = Vec::new();
    let mut from = rim.start_3d;
    for (t0, t1, chain) in spans {
        let (p, q) = (at(t0), at(t1));
        edges.push(arc(from, p)?);
        let mut piece = vec![arc(p, q)?];
        piece.extend(reverse_loop(&chain));
        // Each notch is read on its own outline, all of it clear of the
        // seam, so `u` laid out from the seam runs straight across it. The
        // generic sampler can fold an arc over half a turn onto the rest of
        // the turn, and can drop its point to mid-height, below the shallow
        // side of a stepped notch.
        let outline = piece
            .iter()
            .flat_map(|e| {
                let mut run = edge_samples(e, SAMPLES);
                run.pop();
                run
            })
            .map(&uv_of)
            .collect::<Option<Vec<_>>>()?;
        let mid = super::super::classify_2d::sample_interior_point(&outline);
        if !super::super::classify_2d::point_in_polygon_2d(mid, &outline) {
            return None;
        }
        pieces.push((piece, surface.evaluate(mid.x(), mid.y())?));
        edges.extend(chain);
        from = q;
    }
    edges.push(arc(from, rim.start_3d)?);
    Some(RimNotches {
        edges,
        pieces,
        reach,
    })
}

/// The lowest and highest `v` an edge reaches on a cylinder or cone. There
/// `v` grows with height along the axis at any point, on the surface or off
/// it, so they lie among the edge's ends, a conic arc's highest and lowest
/// points wherever those fall inside it, and a NURBS curve's control points,
/// whose hull holds the curve. `None` on any other surface, or for a NURBS
/// curve with a weight that is not positive.
fn edge_v_span(surface: &FaceSurface, e: &OrientedPCurveEdge) -> Option<(f64, f64)> {
    use brepkit_math::vec::Vec3;
    use std::f64::consts::{PI, TAU};
    let axis = match surface {
        FaceSurface::Cylinder(c) => c.axis(),
        FaceSurface::Cone(c) => c.axis(),
        FaceSurface::Plane { .. }
        | FaceSurface::Nurbs(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => return None,
    };
    let (from, to) = natural_endpoints(e);
    // The height of `c + a cos t x + b sin t y` is a sinusoid in `t`: its
    // highest at `atan2(b (axis . y), a (axis . x))`, its lowest half a turn on.
    let turning = |a: f64, b: f64, x: Vec3, y: Vec3| -> Vec<f64> {
        let (t0, t1) = e.curve_3d.domain_with_endpoints(from, to);
        let top = (b * axis.dot(y)).atan2(a * axis.dot(x));
        [top, top + PI]
            .into_iter()
            .map(|t| t0 + (t - t0).rem_euclid(TAU))
            .filter(|&t| t <= t1)
            .collect()
    };
    let mut points = vec![from, to];
    match &e.curve_3d {
        EdgeCurve::Line => {}
        EdgeCurve::Circle(c) => {
            let r = c.radius();
            let ts = turning(r, r, c.u_axis(), c.v_axis());
            points.extend(ts.into_iter().map(|t| c.evaluate(t)));
        }
        EdgeCurve::Ellipse(el) => {
            let ts = turning(el.semi_major(), el.semi_minor(), el.u_axis(), el.v_axis());
            points.extend(ts.into_iter().map(|t| el.evaluate(t)));
        }
        EdgeCurve::NurbsCurve(n) => {
            if n.weights().iter().any(|&w| w <= 0.0) {
                return None;
            }
            points.extend_from_slice(n.control_points());
        }
    }
    points
        .into_iter()
        .try_fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), p| {
            let (_, v) = surface.project_point(p)?;
            Some((lo.min(v), hi.max(v)))
        })
}

/// Split a u-periodic face (cylinder lateral) into angular SECTORS at its
/// full-height ruling sections (u = const lines from rim to rim).
///
/// The dual of [`split_periodic_face_into_bands`]: rulings partition the
/// strip angularly, with the seam as one more cut (a wall plane crossing the
/// cylinder yields two rulings; when one of them coincides with the seam its
/// per-face section copy is boundary-collinear and dropped, and the seam
/// itself supplies that cut). Each sector is bounded by a bottom rim arc, a
/// ruling (or seam) up, a top rim arc back, and a ruling (or seam) down. Rim
/// arcs are emitted as sub-arcs of the boundary circles; the assembly-stage
/// closed-rim refinement pairs them with the cap sides.
///
/// Preconditions (returns `None` so the caller can fall back otherwise):
/// - surface is a cylinder
/// - boundary is exactly 2 closed circle edges plus seam Line edges at one u
/// - every section is a straight Line with one endpoint on each rim at the
///   same u (a ruling); at least one ruling not coincident with the seam
#[allow(clippy::too_many_lines)]
pub(super) fn split_periodic_face_into_sectors(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    tol: f64,
) -> Option<Vec<SplitSubFace>> {
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::vec::{Point2, Vec2};
    use std::f64::consts::{PI, TAU};
    let apex = match surface {
        FaceSurface::Cylinder(_) => None,
        FaceSurface::Cone(cone) => Some(cone.apex()),
        _ => return None,
    };
    let close_tol = tol * 100.0;
    // The apex has no longitude: every u reading skips it.
    let at_apex = |p: Point3| apex.is_some_and(|a| (p - a).length() < close_tol);

    // A rim is a closed circle edge, or several arcs of one circle when
    // earlier booleans split it (a hinge barrel's rim after its journals were
    // cut): every circle edge lies on one of exactly two rims, told apart by
    // their axial v. The sectors mint their own rim arcs from the circle
    // geometry, so how the rim arrives fragmented does not matter here. A
    // pointed cone has one rim, its seam running up to the apex.
    let mut rim_edges: Vec<&OrientedPCurveEdge> = Vec::new();
    let mut seam_edges: Vec<&OrientedPCurveEdge> = Vec::new();
    for e in boundary_edges {
        let is_closed = (e.start_3d - e.end_3d).length() < close_tol;
        match (&e.curve_3d, is_closed) {
            (EdgeCurve::Circle(_), _) => rim_edges.push(e),
            (EdgeCurve::Line, false) => seam_edges.push(e),
            _ => return None,
        }
    }
    if rim_edges.is_empty() || seam_edges.is_empty() {
        return None;
    }
    let mut rim_levels: Vec<(f64, Option<&OrientedPCurveEdge>)> = Vec::new();
    for e in &rim_edges {
        let (_, v) = surface.project_point(e.start_3d)?;
        if !rim_levels.iter().any(|(lv, _)| (lv - v).abs() < close_tol) {
            rim_levels.push((v, Some(e)));
        }
    }
    let reaches_apex = seam_edges
        .iter()
        .any(|e| at_apex(e.start_3d) || at_apex(e.end_3d));
    match (rim_levels.len(), apex) {
        (2, _) if !reaches_apex => {}
        (1, Some(apex)) if reaches_apex => rim_levels.push((surface.project_point(apex)?.1, None)),
        _ => return None,
    }

    let seam_u = seam_edges
        .iter()
        .flat_map(|e| [e.start_3d, e.end_3d])
        .find(|&p| !at_apex(p))
        .and_then(|p| surface.project_point(p))?
        .0;
    for e in &seam_edges {
        for p in [e.start_3d, e.end_3d] {
            if at_apex(p) {
                continue;
            }
            let (u, _) = surface.project_point(p)?;
            let du = (u - seam_u + PI).rem_euclid(TAU) - PI;
            if du.abs() > 1e-6 {
                return None;
            }
        }
    }

    rim_levels.sort_by(|a, b| a.0.total_cmp(&b.0));
    let [(v_bot, bot_edge), (v_top, top_edge)] = rim_levels[..] else {
        return None;
    };
    if v_top - v_bot < close_tol {
        return None;
    }

    // Collect the rulings: each section must be a Line from one rim to the
    // other at a single u — stored as (u relative to the seam, section).
    let mut rulings: Vec<(f64, SectionEdge)> = Vec::new();
    for sec in sections {
        if !matches!(sec.curve_3d, EdgeCurve::Line) {
            return None;
        }
        let (us, vs) = surface.project_point(sec.start)?;
        let (ue, ve) = surface.project_point(sec.end)?;
        let us = if at_apex(sec.start) { ue } else { us };
        let du = (us - ue + PI).rem_euclid(TAU) - PI;
        if !at_apex(sec.end) && du.abs() > 1e-6 {
            return None;
        }
        let (v_lo, v_hi) = if vs < ve { (vs, ve) } else { (ve, vs) };
        if (v_lo - v_bot).abs() > close_tol || (v_hi - v_top).abs() > close_tol {
            return None;
        }
        let u_rel = (us - seam_u).rem_euclid(TAU);
        // A ruling riding the seam adds no cut beyond the seam itself.
        if u_rel < 1e-6 || (TAU - u_rel) < 1e-6 {
            continue;
        }
        rulings.push((u_rel, sec.clone()));
    }
    if rulings.is_empty() {
        return None;
    }
    rulings.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    if rulings.windows(2).any(|w| w[1].0 - w[0].0 < 1e-6) {
        return None;
    }

    // Cut positions CCW from the seam (u_rel = 0), wrapping back to TAU.
    let mut cuts: Vec<f64> = Vec::with_capacity(rulings.len() + 2);
    cuts.push(0.0);
    cuts.extend(rulings.iter().map(|r| r.0));
    cuts.push(TAU);

    // Vertical edge (ruling or seam) at relative angle `u_rel`, oriented
    // bottom -> top when `up`, top -> bottom otherwise.
    let mk_vertical = |u_rel: f64, up: bool| -> Option<OrientedPCurveEdge> {
        // 3D evaluation wraps the angle; the UV coordinate stays UNWRAPPED
        // (seam_u + u_rel) so it agrees with the rim arcs' monotone pcurves
        // at the u_rel = TAU boundary.
        let u3 = (seam_u + u_rel).rem_euclid(TAU);
        let u = seam_u + u_rel;
        let pa = surface.evaluate(u3, v_bot)?;
        let pb = surface.evaluate(u3, v_top)?;
        let (s3, e3, vs, ve) = if up {
            (pa, pb, v_bot, v_top)
        } else {
            (pb, pa, v_top, v_bot)
        };
        let dir = Vec2::new(0.0, if up { 1.0 } else { -1.0 });
        let pcurve = Curve2D::Line(Line2D::new(Point2::new(u, vs), dir).ok()?);
        // Reuse the matching ruling's pave block so cross-face edge sharing
        // works through resolve_edge_vertices (seam verticals have none).
        let pb_id = rulings
            .iter()
            .find(|r| (r.0 - u_rel).abs() < 1e-9)
            .and_then(|r| r.1.pave_block_id);
        Some(OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve,
            start_uv: Point2::new(u, vs),
            end_uv: Point2::new(u, ve),
            start_3d: s3,
            end_3d: e3,
            forward: true,
            source_edge_idx: None,
            pave_block_id: pb_id,
        })
    };

    // Rim arc between two relative angles at height `v`, traversed CCW when
    // `ccw` (bottom rim of an outward cylinder) and CW otherwise. UV runs on
    // the unwrapped angle so each sector's pcurve segment stays monotone.
    let rim_circle = |e: &OrientedPCurveEdge| -> Option<brepkit_math::curves::Circle3D> {
        match &e.curve_3d {
            EdgeCurve::Circle(c) => Some(c.clone()),
            _ => None,
        }
    };
    let bot_circle = bot_edge.map(rim_circle);
    let top_circle = top_edge.map(rim_circle);
    if bot_circle.as_ref().is_some_and(Option::is_none)
        || top_circle.as_ref().is_some_and(Option::is_none)
    {
        return None;
    }
    let (bot_circle, top_circle) = (bot_circle.flatten(), top_circle.flatten());
    let mk_arc = |circle: &brepkit_math::curves::Circle3D,
                  v: f64,
                  a_rel: f64,
                  b_rel: f64,
                  ccw: bool|
     -> Option<OrientedPCurveEdge> {
        let (from, to) = if ccw { (a_rel, b_rel) } else { (b_rel, a_rel) };
        let pa = surface.evaluate((seam_u + from).rem_euclid(TAU), v)?;
        let pb = surface.evaluate((seam_u + to).rem_euclid(TAU), v)?;
        // A stored arc edge spans the CCW range of ITS OWN circle frame from
        // start to end; a traversal running against that frame must carry
        // forward=false so emission un-swaps the vertices (otherwise the
        // edge flips to the complementary arc). The rims' circle frames need
        // not agree with the surface +u direction, so compare tangents.
        let step = if to > from { 1e-4 } else { -1e-4 };
        let near = surface.evaluate((seam_u + from + step).rem_euclid(TAU), v)?;
        let traversal_tan = near - pa;
        let circle_tan = circle.tangent(circle.project(pa));
        let forward = traversal_tan.dot(circle_tan) > 0.0;
        let dir = Vec2::new(if to > from { 1.0 } else { -1.0 }, 0.0);
        let pcurve = Curve2D::Line(Line2D::new(Point2::new(seam_u + from, v), dir).ok()?);
        Some(OrientedPCurveEdge {
            curve_3d: EdgeCurve::Circle(circle.clone()),
            pcurve,
            start_uv: Point2::new(seam_u + from, v),
            end_uv: Point2::new(seam_u + to, v),
            start_3d: pa,
            end_3d: pb,
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        })
    };

    // Sector loop orientation must match the original boundary traversal: a
    // loop counterclockwise in (u, v) runs its bottom rim toward +u and its
    // top rim toward -u, so either rim's traversal decides it.
    let (rim_edge, rim, rim_v, rim_is_bottom) = match (bot_edge, &bot_circle, top_edge, &top_circle)
    {
        (Some(e), Some(c), _, _) => (e, c, v_bot, true),
        (_, _, Some(e), Some(c)) => (e, c, v_top, false),
        _ => return None,
    };
    let rim_tangent = {
        let t = rim.tangent(rim.project(rim_edge.start_3d));
        if rim_edge.forward { t } else { -t }
    };
    let du_dir = {
        // Surface partial in +u where the representative rim edge starts (a
        // fragmented rim's piece need not start at the seam, and a circle's
        // tangent turns with u).
        let (u_s, _) = surface.project_point(rim_edge.start_3d)?;
        let p0 = surface.evaluate(u_s, rim_v)?;
        let p1 = surface.evaluate(u_s + 1e-4, rim_v)?;
        (p1 - p0).normalize().ok()?
    };
    let floor_ccw = (rim_tangent.dot(du_dir) > 0.0) == rim_is_bottom;

    let mut sectors = Vec::with_capacity(cuts.len() - 1);
    for w in cuts.windows(2) {
        let (a, b) = (w[0], w[1]);
        // A pointed cone's apex level has no arc: the rulings meet there.
        let arc = |circle: Option<&brepkit_math::curves::Circle3D>, v: f64, ccw: bool| match circle
        {
            None => Some(None),
            Some(c) => mk_arc(c, v, a, b, ccw).map(Some),
        };
        // floor: a->b (CCW) or b->a; then up at the far cut, ceiling back,
        // down at the near cut. Choose edge order so the loop is connected.
        let wire: Vec<OrientedPCurveEdge> = if floor_ccw {
            [
                arc(bot_circle.as_ref(), v_bot, true)?,
                Some(mk_vertical(b, true)?),
                arc(top_circle.as_ref(), v_top, false)?,
                Some(mk_vertical(a, false)?),
            ]
        } else {
            [
                arc(bot_circle.as_ref(), v_bot, false)?,
                Some(mk_vertical(a, true)?),
                arc(top_circle.as_ref(), v_top, true)?,
                Some(mk_vertical(b, false)?),
            ]
        }
        .into_iter()
        .flatten()
        .collect();
        let interior = surface.evaluate(
            (seam_u + f64::midpoint(a, b)).rem_euclid(TAU),
            f64::midpoint(v_bot, v_top),
        )?;
        sectors.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(interior),
        });
    }
    log::trace!("sectors: face {face_id:?} built {} sectors", sectors.len());
    Some(sectors)
}

/// Build an `OrientedPCurveEdge` (forward) from a section on this (torus) face.
fn torus_section_to_edge(
    section: &SectionEdge,
    surface: &FaceSurface,
    rank: Rank,
) -> OrientedPCurveEdge {
    let pcurve = match rank {
        Rank::A => &section.pcurve_a,
        Rank::B => &section.pcurve_b,
    };
    let (start_uv, end_uv) = match rank {
        Rank::A => section.start_uv_a.zip(section.end_uv_a),
        Rank::B => section.start_uv_b.zip(section.end_uv_b),
    }
    .unwrap_or_else(|| uv_endpoints_from_pcurve(pcurve, section.start, section.end, surface, &[]));
    OrientedPCurveEdge {
        curve_3d: section.curve_3d.clone(),
        pcurve: pcurve.clone(),
        start_uv,
        end_uv,
        start_3d: section.start,
        end_3d: section.end,
        forward: true,
        source_edge_idx: None,
        pave_block_id: section.pave_block_id,
    }
}

/// A loop on a torus that winds neither of its angles, as a polygon in
/// `(u, v)` unwrapped along its walk; `None` when it winds.
fn torus_loop_polygon(
    torus: &brepkit_math::surfaces::ToroidalSurface,
    loop_edges: &[OrientedPCurveEdge],
) -> Option<Vec<(f64, f64)>> {
    use std::f64::consts::{PI, TAU};
    let wrap = |d: f64| (d + PI).rem_euclid(TAU) - PI;
    let mut poly: Vec<(f64, f64)> = Vec::new();
    for e in loop_edges {
        for p in edge_samples(e, 32) {
            let (u, v) = torus.project_point(p);
            let next = poly
                .last()
                .map_or((u, v), |&(lu, lv)| (lu + wrap(u - lu), lv + wrap(v - lv)));
            poly.push(next);
        }
    }
    let (&first, &last) = (poly.first()?, poly.last()?);
    if (last.0 + wrap(first.0 - last.0) - first.0).abs() > PI
        || (last.1 + wrap(first.1 - last.1) - first.1).abs() > PI
    {
        return None;
    }
    Some(poly)
}

/// Where a torus loop's `(u, v)` polygon crosses the line of tube angle `v`,
/// in increasing `u`.
fn torus_polygon_crossings(poly: &[(f64, f64)], v: f64) -> Vec<f64> {
    let mut xs: Vec<f64> = (0..poly.len())
        .filter_map(|k| {
            let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
            ((a.1 <= v) != (b.1 <= v)).then(|| a.0 + (v - a.1) / (b.1 - a.1) * (b.0 - a.0))
        })
        .collect();
    xs.sort_by(f64::total_cmp);
    xs
}

/// Whether a point of a torus lies in a loop's `(u, v)` polygon: shifted by
/// whole turns to the loop's middle, a ray along +u from it crosses the loop
/// an odd number of times.
fn torus_polygon_holds(poly: &[(f64, f64)], u: f64, v: f64) -> bool {
    use std::f64::consts::{PI, TAU};
    let ((u_lo, v_lo), (u_hi, v_hi)) = poly.iter().fold(
        (
            (f64::INFINITY, f64::INFINITY),
            (f64::NEG_INFINITY, f64::NEG_INFINITY),
        ),
        |((a, b), (c, d)), &(pu, pv)| ((a.min(pu), b.min(pv)), (c.max(pu), d.max(pv))),
    );
    let near = |x: f64, mid: f64| x + TAU * ((mid - x + PI) / TAU).floor();
    let (u, v) = (
        near(u, f64::midpoint(u_lo, u_hi)),
        near(v, f64::midpoint(v_lo, v_hi)),
    );
    torus_polygon_crossings(poly, v)
        .iter()
        .filter(|&&x| x > u)
        .count()
        % 2
        == 1
}

/// Points inside the regions loops that wind neither of its angles split a
/// whole torus into: one in each loop's disc, midway across the widest span
/// the loop encloses on the line through its middle `v`, and one on the ring
/// outside every loop, at the grid point farthest from them. Each loop is
/// read as a polygon in `(u, v)`, unwrapped along its walk. `None` when a
/// loop winds.
fn torus_loop_interiors(
    torus: &brepkit_math::surfaces::ToroidalSurface,
    loops: &[Vec<OrientedPCurveEdge>],
) -> Option<(Vec<Point3>, Point3)> {
    use std::f64::consts::TAU;
    let mut polys: Vec<Vec<(f64, f64)>> = Vec::with_capacity(loops.len());
    let mut samples: Vec<Point3> = Vec::new();
    for loop_edges in loops {
        samples.extend(loop_edges.iter().flat_map(|e| edge_samples(e, 32)));
        polys.push(torus_loop_polygon(torus, loop_edges)?);
    }
    let crossings = torus_polygon_crossings;
    let mut discs = Vec::with_capacity(polys.len());
    for poly in &polys {
        let (lo, hi) = poly
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &(_, v)| {
                (lo.min(v), hi.max(v))
            });
        let v = f64::midpoint(lo, hi);
        let xs = crossings(poly, v);
        let (a, b) = xs
            .chunks_exact(2)
            .map(|pair| (pair[0], pair[1]))
            .max_by(|p, q| (p.1 - p.0).total_cmp(&(q.1 - q.0)))?;
        discs.push(torus.evaluate(f64::midpoint(a, b), v));
    }
    let inside = torus_polygon_holds;
    let mut best: Option<(f64, Point3)> = None;
    for i in 0..32_u32 {
        for j in 0..16_u32 {
            let (u, v) = (TAU * f64::from(i) / 32.0, TAU * (f64::from(j) + 0.5) / 16.0);
            if polys.iter().any(|poly| inside(poly, u, v)) {
                continue;
            }
            let at = torus.evaluate(u, v);
            let clear = samples
                .iter()
                .map(|&q| (q - at).length())
                .fold(f64::INFINITY, f64::min);
            if best.is_none_or(|(d, _)| clear > d) {
                best = Some((clear, at));
            }
        }
    }
    Some((discs, best?.1))
}

/// The loops whose polygon may hold every point of a given set, in index
/// order. An even-odd test reads a point outside a polygon's box as outside
/// the polygon, bar rounding in its crossing abscissa, which scales with the
/// polygon's own coordinates. So only loops whose box, widened by that
/// rounding, holds the set's box can, and a box query finds them without
/// testing every loop against every other.
struct LoopEnclosers {
    bvh: brepkit_math::bvh::Bvh,
    /// Each loop's box widened by its slack; `None` for a loop with fewer
    /// than one point or a coordinate that is not finite.
    boxes: Vec<Option<brepkit_math::aabb::Aabb3>>,
    /// The loops with no box, which every set is read against.
    unboxed: Vec<usize>,
}

impl LoopEnclosers {
    fn new(polygons: &[Vec<Point2>]) -> Self {
        let boxes: Vec<_> = polygons
            .iter()
            .map(|p| Self::flat_box(p).map(|(b, slack)| b.expanded(slack)))
            .collect();
        let indexed: Vec<_> = boxes
            .iter()
            .enumerate()
            .filter_map(|(i, b)| b.map(|b| (i, b)))
            .collect();
        let unboxed = boxes
            .iter()
            .enumerate()
            .filter(|(_, b)| b.is_none())
            .map(|(i, _)| i)
            .collect();
        Self {
            bvh: brepkit_math::bvh::Bvh::build(&indexed),
            boxes,
            unboxed,
        }
    }

    /// The points' box and the slack that covers rounding at their scale,
    /// or `None` when there are none or a coordinate is not finite.
    fn flat_box(points: &[Point2]) -> Option<(brepkit_math::aabb::Aabb3, f64)> {
        if !points
            .iter()
            .all(|p| p.x().is_finite() && p.y().is_finite())
        {
            return None;
        }
        let b = brepkit_math::aabb::Aabb3::try_from_points(
            points.iter().map(|p| Point3::new(p.x(), p.y(), 0.0)),
        )?;
        let reach = [b.min, b.max]
            .iter()
            .fold(1.0_f64, |m, p| m.max(p.x().abs()).max(p.y().abs()));
        Some((b, 1e-9 * reach))
    }

    fn candidates(&self, points: &[Point2]) -> Vec<usize> {
        let Some((inner, slack)) = Self::flat_box(points) else {
            return (0..self.boxes.len()).collect();
        };
        let mut found: Vec<usize> = self
            .bvh
            .query_overlap(&inner.expanded(slack))
            .into_iter()
            .filter(|&i| {
                self.boxes[i].is_some_and(|outer| {
                    outer.min.x() - slack <= inner.min.x()
                        && outer.min.y() - slack <= inner.min.y()
                        && inner.max.x() <= outer.max.x() + slack
                        && inner.max.y() <= outer.max.y() + slack
                })
            })
            .collect();
        found.extend_from_slice(&self.unboxed);
        found.sort_unstable();
        found
    }
}

/// Split a face when ALL section edges are interior (don't touch the boundary).
///
/// Groups section edges into closed loops by chaining shared 3D endpoints.
/// Each closed loop produces:
/// - An "inside" sub-face with the loop as outer wire
/// - A reversed copy added as an inner wire (hole) of the "outside" sub-face
///
/// The "outside" sub-face has the original boundary as outer wire with all
/// loops as holes.
///
/// The disc-loop interpretation is only correct for plane faces (and
/// sphere caps). Cylinder/cone laterals are routed to
/// [`split_periodic_face_into_bands`] first and only reach this fallback
/// when the band preconditions don't hold.
///
/// `None` when a plane face's loop chained from open sections crosses one of
/// the face's holes and could not be merged with it: the loop's disc and the
/// hole would overlap, so the caller hands the sections to the general
/// splitter, which trims them against the hole.
#[allow(clippy::too_many_arguments)]
pub(super) fn split_face_with_internal_loops(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    original_inner_wires: &[Vec<OrientedPCurveEdge>],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    wire_pts: &[Point3],
    clearance: f64,
) -> Option<Vec<SplitSubFace>> {
    let tol_3d = brepkit_math::tolerance::Tolerance::new().linear;

    // Stored UVs on section and hole wires can be fitted in a foreign frame;
    // build ONE local frame and project every 3D endpoint through it for all
    // 2D tests (the pcurve-convention lesson). This frame also decides the
    // disc/hole winding normalization below: stored UVs from the FF phase
    // live in the surface's own parameterization, whose handedness disagrees
    // with the local frame on a down-facing plane, and a signed area taken in
    // the wrong frame inverts the winding verdict (the z-interface pocket
    // ring of #1538: the bottom cap's hole wound backwards while the top
    // cap's was correct).
    let plane_frame = if let FaceSurface::Plane { normal, .. } = surface {
        Some(PlaneFrame::from_plane_face(*normal, wire_pts))
    } else {
        None
    };

    // Convert each section edge to an OrientedPCurveEdge, preserving the
    // original EdgeCurve (NURBS, Circle, etc.) without polyline approximation.
    let mut forward_edges: Vec<OrientedPCurveEdge> = Vec::new();

    for section in sections {
        let pcurve_on_face = match rank {
            Rank::A => &section.pcurve_a,
            Rank::B => &section.pcurve_b,
        };

        // A line on a plane comes with no UVs and, from a pave block, a
        // placeholder pcurve at the frame's origin; its UVs read off that
        // placeholder would all start there. Lay it out in the boundary's
        // frame, where the curved sections' pcurves were fitted.
        let line_on_plane = plane_frame
            .as_ref()
            .filter(|_| matches!(section.curve_3d, EdgeCurve::Line));
        let (pcurve, start_uv, end_uv) = if let Some(frame) = line_on_plane {
            (
                super::super::pcurve_compute::compute_pcurve_on_surface(
                    &section.curve_3d,
                    section.start,
                    section.end,
                    surface,
                    wire_pts,
                    Some(frame),
                ),
                frame.project(section.start),
                frame.project(section.end),
            )
        } else {
            let (start_uv, end_uv) = match rank {
                Rank::A => section.start_uv_a.zip(section.end_uv_a).unwrap_or_else(|| {
                    uv_endpoints_from_pcurve(
                        pcurve_on_face,
                        section.start,
                        section.end,
                        surface,
                        &[],
                    )
                }),
                Rank::B => section.start_uv_b.zip(section.end_uv_b).unwrap_or_else(|| {
                    uv_endpoints_from_pcurve(
                        pcurve_on_face,
                        section.start,
                        section.end,
                        surface,
                        &[],
                    )
                }),
            };
            (pcurve_on_face.clone(), start_uv, end_uv)
        };

        forward_edges.push(OrientedPCurveEdge {
            curve_3d: section.curve_3d.clone(),
            pcurve,
            start_uv,
            end_uv,
            start_3d: section.start,
            end_3d: section.end,
            forward: true,
            source_edge_idx: None,
            // Preserve the section's pave_block_id so cross-face edge
            // sharing (box face inner wire ↔ cylinder face outer wire)
            // works through `resolve_edge_vertices`'s PaveBlock path.
            pave_block_id: section.pave_block_id,
        });
    }

    // Group edges into closed loops by chaining: edge.end_3d approx next.start_3d.
    let mut used = vec![false; forward_edges.len()];
    let mut loops: Vec<Vec<OrientedPCurveEdge>> = Vec::new();
    let mut open_chains: Vec<(Point3, Point3)> = Vec::new();

    for start_idx in 0..forward_edges.len() {
        if used[start_idx] {
            continue;
        }
        used[start_idx] = true;
        let mut chain = vec![forward_edges[start_idx].clone()];
        let loop_start_3d = chain[0].start_3d;

        loop {
            let last_end = chain.last().map_or(loop_start_3d, |e| e.end_3d);

            // Check if the loop is closed (includes single-edge circles
            // where start ~= end).
            if (last_end - loop_start_3d).length() < tol_3d * 100.0 {
                break;
            }

            // Find the next unused edge connecting to last_end. Section
            // edges arrive with arbitrary orientation (each face-pair
            // emits its own direction), so reversed matches are accepted
            // and flipped into chain order.
            let next = forward_edges.iter().enumerate().find_map(|(i, e)| {
                if used[i] {
                    None
                } else if (e.start_3d - last_end).length() < tol_3d * 100.0 {
                    Some((i, false))
                } else if (e.end_3d - last_end).length() < tol_3d * 100.0 {
                    Some((i, true))
                } else {
                    None
                }
            });

            if let Some((idx, rev)) = next {
                used[idx] = true;
                let mut e = forward_edges[idx].clone();
                if rev {
                    std::mem::swap(&mut e.start_uv, &mut e.end_uv);
                    std::mem::swap(&mut e.start_3d, &mut e.end_3d);
                    e.forward = !e.forward;
                }
                chain.push(e);
            } else {
                break; // Can't continue -- open chain.
            }
        }

        // Accept only closed chains (single-edge circles or multi-edge
        // closed loops). Reject open chains from orphaned arcs.
        let chain_end = chain.last().map_or(loop_start_3d, |e| e.end_3d);
        if !chain.is_empty() && (chain_end - loop_start_3d).length() < tol_3d * 100.0 {
            loops.push(chain);
        } else if !chain.is_empty() {
            open_chains.push((loop_start_3d, chain_end));
        }
    }
    // An open chain meeting a loop's vertex is part of a chord across it,
    // or of the loop the chaining closed the other way (a tool's two faces
    // flush on a B-spline wall, the edge between them): the loops alone
    // would drop it, and the pieces on either side would not match the
    // faces lying on them. The general splitter takes it.
    let on_loop = |p: Point3| {
        loops
            .iter()
            .flatten()
            .any(|e| (e.start_3d - p).length() < tol_3d * 100.0)
    };
    if open_chains.iter().any(|&(a, b)| on_loop(a) || on_loop(b)) {
        log::debug!("split_face_with_internal_loops: face {face_id:?} has a chord across a loop");
        return None;
    }

    log::debug!(
        "split_face_with_internal_loops: face {face_id:?} {} sections -> {} loops (sizes {:?})",
        sections.len(),
        loops.len(),
        loops.iter().map(Vec::len).collect::<Vec<_>>()
    );

    // A loop inside one of the face's holes, touching its rim (a rod down a
    // wider bore, along its wall), runs through no part of the face.
    let clear = tol_3d * 100.0;
    let hole_outlines: Vec<ChordOutline> = plane_frame.as_ref().map_or_else(Vec::new, |frame| {
        original_inner_wires
            .iter()
            .map(|hole| chord_outline(hole, frame, CHORDS))
            .collect()
    });
    if let Some(frame) = plane_frame.as_ref()
        && !hole_outlines.is_empty()
    {
        loops.retain(|l| {
            let outline = chord_outline(l, frame, CHORDS);
            let mut holes = hole_outlines.iter().zip(original_inner_wires);
            !holes.any(|(hole, edges)| {
                loop_holds(hole, &outline, &[clear, tol_3d], |chords| {
                    [edges, l].map(|e| chord_outline(e, frame, chords))
                })
            })
        });
    }

    // Deepened-opening union: a later cut's internal loop can OVERLAP an
    // existing inner wire (the cutter re-opens an area an earlier cut already
    // opened, offset slightly — the snapClip slot stack's 0.01 ledge margins).
    // Emitting loop and hole as independent wires double-covers the overlap
    // band: both rims stay as unpaired edges and the collinear band pieces
    // trace twice. Merge each such pair instead: the frame keeps ONE union
    // outline, and the removable disc is bounded by the loop pieces outside
    // the hole plus the hole pieces inside the loop.
    let mut consumed_holes: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut union_hole_by_loop: Vec<Option<Vec<OrientedPCurveEdge>>> = vec![None; loops.len()];
    if let Some(frame) = plane_frame.as_ref() {
        let frame = frame.clone();
        for (li, loop_edges) in loops.iter_mut().enumerate() {
            let mut hit: Option<usize> = None;
            for (hi, hole) in original_inner_wires.iter().enumerate() {
                if consumed_holes.contains(&hi) {
                    continue;
                }
                if internal_loop_hole_interact(loop_edges, hole, &frame, tol_3d) {
                    if hit.is_some() {
                        hit = None; // >1 overlapping hole: bail to current behavior
                        break;
                    }
                    hit = Some(hi);
                }
            }
            if let Some(hi) = hit
                && let Some((disc, union_hole)) = union_internal_loop_with_hole(
                    loop_edges,
                    &original_inner_wires[hi],
                    &frame,
                    tol_3d,
                )
            {
                *loop_edges = disc;
                union_hole_by_loop[li] = Some(union_hole);
                consumed_holes.insert(hi);
            }
        }
    }

    // Multi-loop rim-tangent union: several rescued fence loops can each
    // touch the SAME hole along one rim-coincident connector arc (the
    // circleinsert slab: four foot rings, one pocket). The pairwise union
    // above cannot take them (chord-based, and it consumes the hole after
    // one loop). Weave ONE combined inner boundary instead: the rim spans
    // not covered by any connector, spliced with each tangent loop's ring
    // chain; the loops' own hole contributions are absorbed into it.
    let mut hole_absorbed: Vec<bool> = vec![false; loops.len()];
    if let Some(frame) = plane_frame.as_ref() {
        'hole: for (hi, hole) in original_inner_wires.iter().enumerate() {
            if consumed_holes.contains(&hi) {
                continue;
            }
            let Some(circle) = hole.iter().find_map(|e| {
                if let EdgeCurve::Circle(c) = &e.curve_3d {
                    Some(c.clone())
                } else {
                    None
                }
            }) else {
                continue;
            };
            if hole
                .iter()
                .any(|e| !matches!(e.curve_3d, EdgeCurve::Circle(_)))
            {
                continue;
            }
            let weld = tol_3d * 100.0;
            let on_rim =
                |p: Point3| ((p - circle.center()).length() - circle.radius()).abs() <= weld;
            // Tangent loops: exactly one edge with both endpoints and its own
            // midpoint on the rim; every other edge midpoint OFF the rim.
            // A reversed edge (forward == false) stores swapped endpoints;
            // its geometry is the stored CCW span sampled REVERSED, never the
            // complement — evaluate through the effective endpoint order.
            let eff = |e: &OrientedPCurveEdge| -> (Point3, Point3) {
                if e.forward {
                    (e.start_3d, e.end_3d)
                } else {
                    (e.end_3d, e.start_3d)
                }
            };
            let mid_of = |e: &OrientedPCurveEdge| -> Point3 {
                let (f, t) = eff(e);
                let (t0, t1) = e.curve_3d.domain_with_endpoints(f, t);
                e.curve_3d
                    .evaluate_with_endpoints(f64::midpoint(t0, t1), f, t)
            };
            // (loop idx, connector idx)
            let mut tangent: Vec<(usize, usize)> = Vec::new();
            for (li, loop_edges) in loops.iter().enumerate() {
                if union_hole_by_loop[li].is_some() {
                    continue;
                }
                let rim_edges: Vec<usize> = loop_edges
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| on_rim(e.start_3d) && on_rim(e.end_3d) && on_rim(mid_of(e)))
                    .map(|(i, _)| i)
                    .collect();
                if rim_edges.len() == 1
                    && loop_edges
                        .iter()
                        .enumerate()
                        .all(|(i, e)| i == rim_edges[0] || !on_rim(mid_of(e)))
                {
                    tangent.push((li, rim_edges[0]));
                }
            }
            log::debug!(
                "rim-tangent union: hole {hi} tangent loops {:?} of {}",
                tangent,
                loops.len()
            );
            if tangent.is_empty() {
                continue;
            }
            let ang_of = |p: Point3| circle.project(p);
            // Covered spans: (start angle, span, loop idx). The covered arc is
            // the connector's own geometry; its midpoint disambiguates which
            // way round the circle it runs.
            let mut covered: Vec<(f64, f64, usize)> = Vec::new();
            for &(li, ci) in &tangent {
                let e = &loops[li][ci];
                let (ef, et) = eff(e);
                let (a, b) = (ang_of(ef), ang_of(et));
                let m = ang_of(mid_of(e));
                let span_ab = (b - a).rem_euclid(std::f64::consts::TAU);
                let rel_m = (m - a).rem_euclid(std::f64::consts::TAU);
                if rel_m <= span_ab {
                    covered.push((a, span_ab, li));
                } else {
                    covered.push((b, std::f64::consts::TAU - span_ab, li));
                }
            }
            covered.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
            log::debug!("rim-tangent union: covered {covered:?}");
            // Overlapping covered spans: not this shape; leave everything as is.
            for w in covered.windows(2) {
                if w[0].0 + w[0].1 > w[1].0 + 1e-9 {
                    log::debug!("rim-tangent union: covered spans overlap");
                    continue 'hole;
                }
            }
            if let (Some(first), Some(last)) = (covered.first(), covered.last())
                && last.0 + last.1 > first.0 + std::f64::consts::TAU + 1e-9
            {
                log::debug!("rim-tangent union: covered spans wrap");
                continue 'hole;
            }
            // Weave the union wire: for each covered span, the loop's ring
            // chain (connector removed) traversed from the span's start
            // anchor to its end anchor; between spans, rim pieces cut from
            // the circle.
            let pt_at = |a: f64| circle.evaluate(a);
            let rim_piece = |a0: f64, a1: f64| -> Option<OrientedPCurveEdge> {
                let span = (a1 - a0).rem_euclid(std::f64::consts::TAU);
                if span * circle.radius() < tol_3d {
                    return None;
                }
                let (s3, e3) = (pt_at(a0), pt_at(a1));
                let pc = brepkit_math::curves2d::Circle2D::new(
                    frame.project(circle.center()),
                    circle.radius(),
                )
                .ok()?;
                Some(OrientedPCurveEdge {
                    curve_3d: EdgeCurve::Circle(circle.clone()),
                    pcurve: brepkit_math::curves2d::Curve2D::Circle(pc),
                    start_uv: frame.project(s3),
                    end_uv: frame.project(e3),
                    start_3d: s3,
                    end_3d: e3,
                    forward: true,
                    source_edge_idx: None,
                    pave_block_id: None,
                })
            };
            let mut union_wire: Vec<OrientedPCurveEdge> = Vec::new();
            let mut ok = true;
            for (k, &(a0, span, li)) in covered.iter().enumerate() {
                // Ring chain for this loop, from the anchor at angle a0
                // (span start) to the anchor at its end, connector removed.
                let ci = tangent.iter().find(|(l, _)| *l == li).map(|(_, c)| *c);
                let Some(ci) = ci else {
                    ok = false;
                    break;
                };
                let start_anchor = pt_at(a0);
                let mut chain: Vec<OrientedPCurveEdge> = loops[li]
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != ci)
                    .map(|(_, e)| e.clone())
                    .collect();
                // Orient the chain to run start_anchor -> end_anchor by
                // endpoint chaining.
                let mut ordered: Vec<OrientedPCurveEdge> = Vec::new();
                let mut cur = start_anchor;
                while !chain.is_empty() {
                    let Some(pos) = chain.iter().position(|e| {
                        (e.start_3d - cur).length() < weld || (e.end_3d - cur).length() < weld
                    }) else {
                        ok = false;
                        break;
                    };
                    let mut e = chain.remove(pos);
                    if (e.end_3d - cur).length() < weld {
                        std::mem::swap(&mut e.start_3d, &mut e.end_3d);
                        std::mem::swap(&mut e.start_uv, &mut e.end_uv);
                        e.forward = !e.forward;
                    }
                    cur = e.end_3d;
                    ordered.push(e);
                }
                if !ok {
                    break;
                }
                union_wire.extend(ordered);
                // Rim piece from this span's end to the next span's start.
                let end_a = a0 + span;
                let next_a = covered[(k + 1) % covered.len()].0
                    + if k + 1 == covered.len() {
                        std::f64::consts::TAU
                    } else {
                        0.0
                    };
                if let Some(piece) = rim_piece(
                    end_a.rem_euclid(std::f64::consts::TAU),
                    next_a.rem_euclid(std::f64::consts::TAU),
                ) {
                    union_wire.push(piece);
                }
            }
            if !ok || union_wire.is_empty() {
                log::debug!(
                    "rim-tangent union: weave failed ok={ok} n={}",
                    union_wire.len()
                );
                continue;
            }
            // Positional closure check.
            let closed = union_wire
                .windows(2)
                .all(|w| (w[0].end_3d - w[1].start_3d).length() < weld)
                && union_wire
                    .last()
                    .is_some_and(|l| (l.end_3d - union_wire[0].start_3d).length() < weld);
            if !closed {
                log::debug!("rim-tangent union: wire not closed");
                continue;
            }
            let first_li = tangent[0].0;
            union_hole_by_loop[first_li] = Some(union_wire);
            for &(li, _) in &tangent[1..] {
                hole_absorbed[li] = true;
            }
            consumed_holes.insert(hi);
        }
    }

    // A loop that still crosses a hole after both unions bounds no region of
    // this face: a slab bridging a boss's foot stamps its whole footprint on
    // the plate's top, but the strip over the foot belongs to the boss, so the
    // loop's disc would overlap the hole. The general splitter trims such
    // sections against the hole. A closed section curve stays here, since that
    // splitter leaves closed curves on a plane to this path.
    let outlines: Vec<ChordOutline> = plane_frame.as_ref().map_or_else(Vec::new, |frame| {
        loops
            .iter()
            .map(|l| chord_outline(l, frame, CHORDS))
            .collect()
    });
    for (li, (loop_edges, outline)) in loops.iter().zip(&outlines).enumerate() {
        if loop_edges.len() < 2 {
            continue;
        }
        for (hi, hole) in hole_outlines.iter().enumerate() {
            if !consumed_holes.contains(&hi) && loop_crosses_hole(outline, hole, tol_3d) {
                log::debug!(
                    "split_face_with_internal_loops: face {face_id:?} loop {li} crosses hole {hi}"
                );
                return None;
            }
        }
    }

    let mut result = Vec::new();

    // For each closed loop: create an "inside" sub-face.
    // The loop winding determines which region of the face is enclosed.
    // We want the SMALLER region (the Steinmetz lobe), so check signed area
    // in UV and reverse if the loop encloses the larger region.
    // Nested pre-existing holes: a section loop that ENCLOSES an original
    // hole (a coaxial counterbore's circle around a tube's bore) splits the
    // face into a ring-shaped disc that carries the hole and a remainder
    // that does not. Leaving the hole on the remainder double-books the band
    // between the two rims and strands the hole's rim on one owner.
    let mut nested_holes_by_loop: Vec<Vec<usize>> = vec![Vec::new(); loops.len()];
    let mut nested_holes: std::collections::HashSet<usize> = std::collections::HashSet::new();
    // A loop enclosed by another loop (a tube standing on a plate: its bore
    // circle inside its wall circle) is a hole of the enclosing disc, not of
    // the remainder; `parent_loop[j]` is the smallest loop enclosing loop j.
    let mut parent_loop: Vec<Option<usize>> = vec![None; loops.len()];
    if let Some(frame) = plane_frame.as_ref() {
        let area = |poly: &[Point2]| -> f64 {
            poly.iter()
                .zip(poly.iter().cycle().skip(1))
                .map(|(a, b)| a.x() * b.y() - b.x() * a.y())
                .sum::<f64>()
                .abs()
        };
        let reaches: Vec<Vec<Point2>> = outlines.iter().map(|o| o.reach(clear).to_vec()).collect();
        let enclosers = LoopEnclosers::new(&reaches);
        // The smallest loop other than `skip` that holds the wire.
        let smallest_around = |wire: &ChordOutline, edges: &[_], skip: Option<usize>| {
            let mut best: Option<(f64, usize)> = None;
            for li in enclosers.candidates(&wire.poly) {
                let finer =
                    |chords| [&loops[li], edges].map(|e: &[_]| chord_outline(e, frame, chords));
                if Some(li) == skip || !loop_holds(&outlines[li], wire, &[clear, tol_3d], finer) {
                    continue;
                }
                let a = area(&outlines[li].poly);
                if best.is_none_or(|(ba, _)| a < ba) {
                    best = Some((a, li));
                }
            }
            best.map(|(_, li)| li)
        };
        for lj in 0..loops.len() {
            if let Some(li) = smallest_around(&outlines[lj], &loops[lj], Some(lj)) {
                log::debug!(
                    "split_face_with_internal_loops: face {face_id:?} loop {li} encloses loop {lj}"
                );
                parent_loop[lj] = Some(li);
            }
        }
        // A hole belongs to the smallest loop enclosing it: a ring cut from
        // a ring-shaped face (a bin round a centre hole, less its cavity)
        // leaves the hole inside both section loops, and on the larger one
        // the inner rim strip comes out as a disc over the hole.
        for (hi, hole) in hole_outlines.iter().enumerate() {
            if consumed_holes.contains(&hi) {
                continue;
            }
            if let Some(li) = smallest_around(hole, &original_inner_wires[hi], None) {
                log::debug!(
                    "split_face_with_internal_loops: face {face_id:?} loop {li} encloses hole {hi}"
                );
                nested_holes_by_loop[li].push(hi);
                nested_holes.insert(hi);
            }
        }
    }
    // On a sphere a loop's disc is the smaller cap, on the side of its plane
    // away from the centre, and a loop whose samples all lie on that side is
    // a hole of that disc; the smallest enclosing cap is the one whose plane
    // lies farthest from the centre.
    if let FaceSurface::Sphere(sph) = surface {
        let caps: Vec<Option<(Point3, brepkit_math::vec::Vec3, f64)>> = loops
            .iter()
            .map(|l| {
                let (n, c) = loop_plane(&sample_edges_3d(l))?;
                let d = (c - sph.center()).dot(n);
                if d.abs() <= tol_3d * 100.0 {
                    return None;
                }
                Some((c, if d > 0.0 { n } else { -n }, d.abs()))
            })
            .collect();
        for lj in 0..loops.len() {
            let pts = sample_edges_3d(&loops[lj]);
            let mut best: Option<(f64, usize)> = None;
            for (li, cap) in caps.iter().enumerate() {
                let Some((c, n, d)) = cap else {
                    continue;
                };
                if li == lj || pts.is_empty() {
                    continue;
                }
                if pts.iter().all(|p| (*p - *c).dot(*n) > tol_3d * 100.0)
                    && best.is_none_or(|(bd, _)| *d > bd)
                {
                    best = Some((*d, li));
                }
            }
            if let Some((_, li)) = best {
                log::debug!(
                    "split_face_with_internal_loops: face {face_id:?} loop {li} encloses loop {lj}"
                );
                parent_loop[lj] = Some(li);
            }
        }
        // So is a hole of the face all on that side: a ball's hole where a
        // small ball stood, inside the loop of a third ball cut across it,
        // left on the remainder, lies inside the remainder's new hole. Only
        // a loop in one plane bounds its cap by that plane: the loop where a
        // rod meets the ball is not, and its mean plane can take in a hole
        // that lies outside it.
        let in_plane: Vec<bool> = loops
            .iter()
            .zip(&caps)
            .map(|(l, cap)| {
                cap.is_some_and(|(c, n, _)| {
                    sample_edges_3d(l)
                        .iter()
                        .all(|p| (*p - c).dot(n).abs() <= tol_3d * 100.0)
                })
            })
            .collect();
        for (hi, hole) in original_inner_wires.iter().enumerate() {
            if consumed_holes.contains(&hi) {
                continue;
            }
            let pts = sample_edges_3d(hole);
            let mut best: Option<(f64, usize)> = None;
            for (li, cap) in caps.iter().enumerate() {
                let Some((c, n, d)) = cap else {
                    continue;
                };
                if !in_plane[li] {
                    continue;
                }
                if !pts.is_empty()
                    && pts.iter().all(|p| (*p - *c).dot(*n) > tol_3d * 100.0)
                    && best.is_none_or(|(bd, _)| *d > bd)
                {
                    best = Some((*d, li));
                }
            }
            if let Some((_, li)) = best {
                log::debug!(
                    "split_face_with_internal_loops: face {face_id:?} loop {li} encloses hole {hi}"
                );
                nested_holes_by_loop[li].push(hi);
                nested_holes.insert(hi);
            }
        }
    }
    // On a cylinder or cone wall a loop that does not wind the axis lies
    // in one stretch of `(u, v)`, where the loops nest as they would on a
    // plane (a ring standing on the wall: its bore's section inside its
    // outer wall's).
    if matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_))
        && parent_loop.iter().all(Option::is_none)
    {
        let radius = wall_radius(surface, loops.iter());
        let winds: Vec<bool> = loops
            .iter()
            .map(|l| loop_winds_cylinder(surface, l))
            .collect();
        let outline = |li: usize, chords| {
            let edges: &[_] = if winds[li] { &[] } else { &loops[li] };
            wall_outline(edges, surface, radius, chords)
        };
        for (lj, parent) in
            wall_loops_nesting(loops.len(), std::f64::consts::TAU * radius, tol_3d, outline)
                .into_iter()
                .enumerate()
        {
            if let Some(li) = parent {
                log::debug!(
                    "split_face_with_internal_loops: face {face_id:?} loop {li} encloses loop {lj} on the wall"
                );
                parent_loop[lj] = Some(li);
            }
        }
    }
    let into_solid = |p: Point3| -> Point3 {
        match surface {
            FaceSurface::Plane { normal, .. } => {
                let n = if reversed { -*normal } else { *normal };
                Point3::new(
                    p.x() - n.x() * 1e-6,
                    p.y() - n.y() * 1e-6,
                    p.z() - n.z() * 1e-6,
                )
            }
            // A chord's midpoint lies inside the ball: push it back out.
            FaceSurface::Sphere(sph) => (p - sph.center())
                .normalize()
                .map_or(p, |d| sph.center() + d * sph.radius()),
            _ => p,
        }
    };
    let mut all_holes: Vec<Vec<OrientedPCurveEdge>> = Vec::new();
    for loop_edges in &mut loops {
        // Compute the loop's signed area. On a plane, take it in the LOCAL
        // frame from 3D points: the stored UVs come from the surface's own
        // parameterization, whose handedness can disagree with the frame on
        // a down-facing plane and invert this verdict.
        let signed_area = if let Some(frame) = plane_frame.as_ref() {
            let mut area = 0.0;
            for edge in loop_edges.iter() {
                let n = if matches!(edge.curve_3d, EdgeCurve::Line) {
                    1
                } else {
                    32
                };
                for w in edge_samples(edge, n).windows(2) {
                    let a = frame.project(w[0]);
                    let b = frame.project(w[1]);
                    area += (b.x() - a.x()) * (b.y() + a.y());
                }
            }
            area
        } else {
            // Curved faces: 3D samples projected into the surface's own
            // (u, v) and unwrapped along the loop, so a loop straddling a
            // parameter origin keeps its true winding. Every surface here
            // has its normal along ∂u × ∂v, so the sign reads like the
            // plane frame's.
            let (u_period, _) = parameter_periods(surface);
            let runs = loop_edges
                .iter()
                .map(|edge| {
                    let n = if matches!(edge.curve_3d, EdgeCurve::Line) {
                        1
                    } else {
                        16
                    };
                    (&edge.curve_3d, edge_samples(edge, n))
                })
                .collect();
            let mut uv: Vec<(f64, f64)> = lift_loop_runs(runs, surface)
                .into_iter()
                .flat_map(|run| {
                    let n = run.len().saturating_sub(1);
                    run.into_iter().take(n).map(|q| (q.x(), q.y()))
                })
                .collect();
            close_around_pole(surface, u_period, boundary_edges, &mut uv);
            uv.iter()
                .zip(uv.iter().cycle().skip(1))
                .map(|(a, b)| (b.0 - a.0) * (b.1 + a.1))
                .sum::<f64>()
        };
        // Normalize the disc's outer wire to the stored-wire convention: a
        // face reads its wires through its reversed flag (effective =
        // stored XOR reversed), so every stored outer wire runs
        // counter-clockwise about the SURFACE normal, flag or not. The
        // trapezoid form Σ(x1−x0)(y1+y0) is NEGATIVE for a CCW loop, and the
        // plane frame and every curved parameterization are right-handed
        // with the surface normal. The disc inherits the parent's flag, and
        // the hole built from its reverse below runs against the parent's
        // outer wire and the tool walls that share its edges.
        if signed_area >= 0.0 {
            loop_edges.reverse();
            for edge in loop_edges.iter_mut() {
                std::mem::swap(&mut edge.start_uv, &mut edge.end_uv);
                std::mem::swap(&mut edge.start_3d, &mut edge.end_3d);
                edge.forward = !edge.forward;
            }
        }
    }

    // A whole ring's disc and remainder interiors come from its (u, v): a
    // loop's centroid is off the surface, and the remainder has no boundary
    // to sample.
    let ring_interiors = match surface {
        FaceSurface::Torus(torus)
            if boundary_edges.iter().all(|e| {
                matches!(e.curve_3d, EdgeCurve::Line)
                    && (e.start_3d - e.end_3d).length() < tol_3d * 100.0
            }) && original_inner_wires.is_empty() =>
        {
            torus_loop_interiors(torus, &loops)
        }
        _ => None,
    };
    for (li, loop_edges) in loops.iter().enumerate() {
        // Compute the interior point for the disc sub-face.
        // For closed section curves (circles) that form internal loops,
        // the interior point on the plane can land ON the opposing solid's
        // coplanar boundary face, causing ambiguous ray-cast classification.
        // Offset the point slightly along the face normal to break the tie.
        let disc_interior = {
            // Sample 3D points along every loop edge to find the loop's
            // centroid (the circle center for single-circle loops, the
            // polygon centroid for multi-Line footprint loops).
            let n_samples = 16;
            let ring: Vec<Point3> = loop_edges
                .iter()
                .flat_map(|edge| edge_samples(edge, n_samples).into_iter().take(n_samples))
                .collect();
            let sum = ring
                .iter()
                .fold(brepkit_math::vec::Vec3::new(0.0, 0.0, 0.0), |s, p| {
                    s + brepkit_math::vec::Vec3::new(p.x(), p.y(), p.z())
                });
            #[allow(clippy::cast_precision_loss)]
            let count = ring.len().max(1) as f64;
            let centroid = Point3::new(sum.x() / count, sum.y() / count, sum.z() / count);
            // A loop that is not convex (a keyhole's outline, its chamber
            // bulging in) can put its centroid outside itself: take a point
            // of the loop's own polygon instead.
            let centroid = if let FaceSurface::Plane { normal, .. } = &surface {
                let frame = PlaneFrame::from_normal_and_point(*normal, centroid);
                let flat: Vec<Point2> = ring.iter().map(|&p| frame.project(p)).collect();
                let inner = super::super::classify_2d::sample_interior_point(&flat);
                frame.evaluate(inner.x(), inner.y())
            } else {
                let runs = loop_edges
                    .iter()
                    .map(|edge| (&edge.curve_3d, edge_samples(edge, n_samples)))
                    .collect();
                let runs = lift_loop_runs(runs, surface);
                let end = runs.iter().rev().find_map(|r| r.last().copied());
                let uv: Vec<Point2> = runs
                    .into_iter()
                    .flat_map(|run| run.into_iter().take(n_samples))
                    .collect();
                end.and_then(|end| curved_loop_interior_uv(surface, uv, end, centroid))
                    .unwrap_or(centroid)
            };
            // Offset along the face normal by a small amount to ensure
            // the point is clearly inside the opposing solid (not on the
            // coplanar boundary). Use the surface normal direction.
            let normal_offset = match &surface {
                FaceSurface::Plane { normal, .. } => {
                    let n = if reversed { -*normal } else { *normal };
                    // Offset INTO the solid (opposite to the face normal).
                    brepkit_math::vec::Vec3::new(-n.x(), -n.y(), -n.z()) * 1e-6
                }
                _ => brepkit_math::vec::Vec3::new(0.0, 0.0, 0.0),
            };
            let offset = Point3::new(
                centroid.x() + normal_offset.x(),
                centroid.y() + normal_offset.y(),
                centroid.z() + normal_offset.z(),
            );
            // A loop on a sphere encloses the smaller cap, whose middle lies
            // straight out from the centre through the loop's centroid; the
            // centroid itself is inside the ball, off the face.
            match &surface {
                FaceSurface::Sphere(sphere) => (offset - sphere.center())
                    .normalize()
                    .map_or(offset, |d| sphere.center() + d * sphere.radius()),
                _ => offset,
            }
        };

        // The loop as outer wire of the inside sub-face, with the holes it
        // encloses; a ring's interior lies between the loop and its holes,
        // not at the centroid.
        let mut nested: Vec<Vec<OrientedPCurveEdge>> = nested_holes_by_loop[li]
            .iter()
            .map(|&hi| original_inner_wires[hi].clone())
            .collect();
        for (lj, parent) in parent_loop.iter().enumerate() {
            if *parent == Some(li) {
                nested.push(reverse_loop_edges(&loops[lj]));
            }
        }
        // A plane's or a wall's ring with no point found on it leaves the
        // generic interior search to the classifier: the disc's own point lies
        // in its hole.
        let interior = if nested.is_empty() {
            Some(
                ring_interiors
                    .as_ref()
                    .map_or(disc_interior, |(discs, _)| discs[li]),
            )
        } else {
            match between_loop_and_holes(surface, loop_edges, &nested) {
                Some(p) => Some(into_solid(p)),
                None if matches!(
                    surface,
                    FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
                ) =>
                {
                    None
                }
                None => Some(disc_interior),
            }
        };
        // A loop winding a cylinder's axis separates the wall rather than
        // bounding a region of it, so it has no disc: the two touching loops
        // of equal crossing cylinders bound the pinched band between them.
        if loop_winds_cylinder(surface, loop_edges) {
            log::debug!(
                "split_face_with_internal_loops: face {face_id:?} loop {li} winds the axis, no disc"
            );
        } else {
            result.push(SplitSubFace {
                surface: surface.clone(),
                outer_wire: loop_edges.clone(),
                inner_wires: nested,
                reversed,
                parent: face_id,
                rank,
                precomputed_interior: interior,
            });
        }

        // Build the outside sub-face's hole: the merged union outline when
        // this loop consumed an overlapping pre-existing hole, otherwise the
        // reversed loop.
        if hole_absorbed[li] || parent_loop[li].is_some() {
            continue;
        }
        let hole: Vec<OrientedPCurveEdge> = if let Some(u) = union_hole_by_loop[li].take() {
            // Normalize to hole winding: stored CW about the surface normal
            // (positive trapezoid area), whatever the parent's flag. Same
            // local frame as the disc normalization: stored UVs can be
            // foreign.
            let area: f64 = if let Some(frame) = plane_frame.as_ref() {
                u.iter()
                    .map(|e| {
                        let a = frame.project(e.start_3d);
                        let b = frame.project(e.end_3d);
                        (b.x() - a.x()) * (b.y() + a.y())
                    })
                    .sum()
            } else {
                u.iter()
                    .map(|e| (e.end_uv.x() - e.start_uv.x()) * (e.end_uv.y() + e.start_uv.y()))
                    .sum()
            };
            let mut u = u;
            if area < 0.0 {
                u.reverse();
                for edge in &mut u {
                    std::mem::swap(&mut edge.start_uv, &mut edge.end_uv);
                    std::mem::swap(&mut edge.start_3d, &mut edge.end_3d);
                    edge.forward = !edge.forward;
                }
            }
            u
        } else {
            loop_edges
                .iter()
                .rev()
                .map(|e| OrientedPCurveEdge {
                    curve_3d: e.curve_3d.clone(),
                    pcurve: e.pcurve.clone(),
                    start_uv: e.end_uv,
                    end_uv: e.start_uv,
                    start_3d: e.end_3d,
                    end_3d: e.start_3d,
                    forward: !e.forward,
                    source_edge_idx: None,
                    pave_block_id: None,
                })
                .collect()
        };
        // Verify hole is closed.
        if let (Some(first), Some(last)) = (hole.first(), hole.last())
            && (last.end_3d - first.start_3d).length() < tol_3d * 100.0
        {
            all_holes.push(hole);
        }
    }

    // For all-Line hole loops, compute the frame interior point in 3D:
    // midway between the longest outer boundary edge's midpoint and its
    // projection onto the hole polyline. The UV-based hole avoidance in
    // `interior_point_3d` can miss multi-Line holes (sampled hole polygon
    // in a mismatched frame), which classifies the frame as inside the
    // opposing solid and silently drops the whole cap.
    let all_line_holes = !all_holes.is_empty()
        && all_holes
            .iter()
            .flatten()
            .all(|e| matches!(e.curve_3d, EdgeCurve::Line));
    let frame_interior = if all_line_holes {
        boundary_edges
            .iter()
            .map(|e| {
                let mid = e.start_3d + (e.end_3d - e.start_3d) * 0.5;
                ((e.end_3d - e.start_3d).length(), mid)
            })
            .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(_, outer_mid)| {
                let mut nearest: Option<(f64, Point3)> = None;
                for e in all_holes.iter().flatten() {
                    let dir = e.end_3d - e.start_3d;
                    let len2 = dir.dot(dir);
                    let t = if len2 > 1e-18 {
                        ((outer_mid - e.start_3d).dot(dir) / len2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let foot = e.start_3d + dir * t;
                    let d = (foot - outer_mid).length();
                    if nearest.is_none_or(|(dn, _)| d < dn) {
                        nearest = Some((d, foot));
                    }
                }
                match nearest {
                    Some((_, hp)) => outer_mid + (hp - outer_mid) * 0.5,
                    None => outer_mid,
                }
            })
    } else {
        None
    };

    // The "outside" sub-face: original boundary with all loops as holes.
    // Pre-existing holes (from earlier boolean operations) stay with the
    // outside sub-face — dropping them would leave the faces ringing those
    // holes with free edges. Holes consumed by a deepened-opening union are
    // already represented by their union outline.
    all_holes.extend(
        original_inner_wires
            .iter()
            .enumerate()
            .filter(|(hi, _)| !consumed_holes.contains(hi) && !nested_holes.contains(hi))
            .map(|(_, h)| h.clone()),
    );
    let frame_interior = frame_interior.or_else(|| {
        if let Some((_, remainder)) = &ring_interiors {
            Some(*remainder)
        } else if nested_holes.is_empty() && parent_loop.iter().all(Option::is_none) {
            None
        } else {
            between_loop_and_holes(surface, boundary_edges, &all_holes).map(into_solid)
        }
    });
    let remainder = SplitSubFace {
        surface: surface.clone(),
        outer_wire: boundary_edges.to_vec(),
        inner_wires: all_holes,
        reversed,
        parent: face_id,
        rank,
        precomputed_interior: frame_interior,
    };
    // A curved analytic lateral remainder (cylinder/cone) keeps its hole loops
    // as CURVED edges (e.g. the closed ellipses where two perpendicular
    // cylinders cross), so the all-Line `frame_interior` heuristic above leaves
    // `precomputed_interior` unset. Without it the classifier falls back to
    // sampling the WHOLE parent face — which lands at the axial midpoint inside
    // a lens hole and misclassifies the remainder (a Fuse then drops the entire
    // wall). The generic UV hole-avoidance can't help either: each lens loop is
    // a single closed edge with a degenerate start/end UV, so it forms no usable
    // hole polygon. Sample the wall on a (u,v) grid and pick the point whose
    // nearest 3D distance to every hole loop is greatest — guaranteed on the
    // kept wall, away from every lens.
    let mut remainder = remainder;
    if remainder.precomputed_interior.is_none()
        && matches!(
            remainder.surface,
            FaceSurface::Cylinder(_) | FaceSurface::Cone(_)
        )
        && !remainder.inner_wires.is_empty()
    {
        remainder.precomputed_interior = cylinder_cone_remainder_interior(&remainder, clearance);
    }
    // A sphere's holes can run through a pole, where their `(u, v)` has no
    // longitude and the generic hole test cannot read them: the face fails
    // rather than classify the remainder by a sample in a hole.
    if remainder.precomputed_interior.is_none()
        && matches!(remainder.surface, FaceSurface::Sphere(_))
        && !remainder.inner_wires.is_empty()
    {
        let Some(inside) = region_sample(surface, boundary_edges, &remainder.inner_wires) else {
            return Some(Vec::new());
        };
        remainder.precomputed_interior = Some(inside);
    }
    result.push(remainder);

    Some(result)
}

/// For each loop on a cylinder or cone wall, given by its samples' `(u, v)`
/// in order, the smallest other loop that encloses it; an empty loop (one
/// that winds the axis) takes no part. Each loop is unwrapped along itself
/// and a pair is compared with the inner loop moved by each whole turn that
/// brings it over the outer one: read in one window of `u`, a loop across
/// the window's edge spans the whole window, and a loop on its far side
/// reads as inside it. A loop that winds nothing can still span more than a
/// turn (a strip along a helix), so the nearest copy need not be the one it
/// holds.
#[cfg(test)]
fn wall_loop_parents(raw: &[Vec<(f64, f64)>]) -> Vec<Option<usize>> {
    use std::f64::consts::{PI, TAU};
    let outline = |li: usize, _| {
        let mut prev: Option<f64> = None;
        let points = raw[li].iter().map(|&(u, v)| {
            let u = prev.map_or(u, |p| p + (u - p + PI).rem_euclid(TAU) - PI);
            prev = Some(u);
            Point2::new(u, v)
        });
        ChordOutline::new(points.collect(), 0.0)
    };
    wall_loops_nesting(raw.len(), TAU, 1e-9, outline)
}

/// For each of `count` loops on a cylinder or cone wall the smallest other
/// loop that encloses it, touching it or not. `outline` reads a loop with a
/// number of chords an edge, along the loop, `u` as a length whose full
/// circle is `turn`; one with an empty outline takes no part. A pair is
/// compared with the inner loop moved by each whole turn that brings it over
/// the outer one.
fn wall_loops_nesting(
    count: usize,
    turn: f64,
    clear: f64,
    outline: impl Fn(usize, usize) -> ChordOutline,
) -> Vec<Option<usize>> {
    let outlines: Vec<ChordOutline> = (0..count).map(|li| outline(li, CHORDS)).collect();
    let area = |poly: &[Point2]| -> f64 {
        poly.iter()
            .zip(poly.iter().cycle().skip(1))
            .map(|(a, b)| a.x() * b.y() - b.x() * a.y())
            .sum::<f64>()
            .abs()
    };
    (0..count)
        .map(|lj| {
            let inner = &outlines[lj];
            if inner.poly.len() < 3 {
                return None;
            }
            let mut best: Option<(f64, usize)> = None;
            for (li, outer) in outlines.iter().enumerate() {
                if li == lj || outer.poly.len() < 3 {
                    continue;
                }
                let inside = turns_over(outer, inner, turn).any(|by| {
                    loop_holds(outer, &inner.moved(by), &[clear], |chords| {
                        [outline(li, chords), outline(lj, chords).moved(by)]
                    })
                });
                if inside {
                    let a = area(&outer.poly);
                    if best.is_none_or(|(ba, _)| a < ba) {
                        best = Some((a, li));
                    }
                }
            }
            best.map(|(_, li)| li)
        })
        .collect()
}

/// 3D samples along a wire's edges: two per line, 32 per curved edge, never
/// at an endpoint (a full circle's endpoints coincide).
fn sample_edges_3d(edges: &[OrientedPCurveEdge]) -> Vec<Point3> {
    let mut pts = Vec::new();
    for e in edges {
        let n = if matches!(e.curve_3d, EdgeCurve::Line) {
            2
        } else {
            32
        };
        let (from, to) = natural_endpoints(e);
        let (t0, t1) = e.curve_3d.domain_with_endpoints(from, to);
        let mut span: Vec<Point3> = (0..n)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let t = t0 + (t1 - t0) * ((k as f64 + 0.5) / n as f64);
                e.curve_3d.evaluate_with_endpoints(t, from, to)
            })
            .collect();
        if !e.forward {
            span.reverse();
        }
        pts.extend(span);
    }
    pts
}

/// A point of a curved `surface` inside the loop through `ring` (its samples
/// in traversal order). It is the surface point under the loop's
/// `centroid` when that lies inside the loop, and otherwise (in the notch of
/// an L- or V-shaped loop) a point of the loop's own `(u, v)` polygon. The
/// centroid itself lies off a curved surface, as far as a wide window's
/// sagitta, where it can fall outside a thin tool that holds the whole
/// loop. `None` when the loop winds a periodic direction of the surface and
/// so bounds no polygon in `(u, v)`.
#[cfg(test)]
fn curved_loop_interior(
    surface: &FaceSurface,
    ring: &[Point3],
    centroid: Point3,
) -> Option<Point3> {
    let (u_period, v_period) = parameter_periods(surface);
    let unwrap = |x: f64, prev: f64, period: Option<f64>| {
        period.map_or(x, |p| x - ((x - prev) / p).round() * p)
    };
    let mut uv: Vec<Point2> = Vec::with_capacity(ring.len());
    for &p in ring {
        let (u, v) = surface.project_point(p)?;
        let (u, v) = uv.last().map_or((u, v), |prev| {
            (unwrap(u, prev.x(), u_period), unwrap(v, prev.y(), v_period))
        });
        uv.push(Point2::new(u, v));
    }
    let (&first, &last) = (uv.first()?, uv.last()?);
    // The loop closes where its first point, read from its last, lands.
    let end = Point2::new(
        unwrap(first.x(), last.x(), u_period),
        unwrap(first.y(), last.y(), v_period),
    );
    curved_loop_interior_uv(surface, uv, end, centroid)
}

/// A point of a curved `surface` inside a loop, given by its `(u, v)`
/// samples `uv` read along it, with `end` where the loop comes back to its
/// first point that way. It is the surface point under the loop's
/// `centroid` when that lies inside the loop, and otherwise a point of the
/// loop's own `(u, v)` polygon. `None` when the loop winds a periodic
/// direction of the surface and so bounds no polygon in `(u, v)`.
fn curved_loop_interior_uv(
    surface: &FaceSurface,
    uv: Vec<Point2>,
    end: Point2,
    centroid: Point3,
) -> Option<Point3> {
    use super::super::classify_2d::{
        boundary_eps, distance_to_polygon_boundary, point_in_polygon_2d, sample_interior_point,
    };
    let (u_period, v_period) = parameter_periods(surface);
    let unwrap = |x: f64, prev: f64, period: Option<f64>| {
        period.map_or(x, |p| x - ((x - prev) / p).round() * p)
    };
    let first = *uv.first()?;
    let winds =
        |x: f64, to: f64, period: Option<f64>| period.is_some_and(|p| (to - x).abs() > 0.5 * p);
    if uv.len() < 3 || winds(first.x(), end.x(), u_period) || winds(first.y(), end.y(), v_period) {
        return None;
    }
    let mid = |coord: fn(Point2) -> f64| {
        let (lo, hi) = uv
            .iter()
            .copied()
            .map(coord)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                (lo.min(x), hi.max(x))
            });
        f64::midpoint(lo, hi)
    };
    let (cu, cv) = surface.project_point(centroid)?;
    let c = Point2::new(
        unwrap(cu, mid(Point2::x), u_period),
        unwrap(cv, mid(Point2::y), v_period),
    );
    let inner = if point_in_polygon_2d(c, &uv)
        && distance_to_polygon_boundary(c, &uv) > boundary_eps(&uv)
    {
        c
    } else {
        sample_interior_point(&uv)
    };
    if !point_in_polygon_2d(inner, &uv) {
        return None;
    }
    // Unwrapping can carry the point a period past the surface's domain,
    // where a NURBS surface extrapolates its end spans instead of wrapping.
    let (u_lo, v_lo) = match surface {
        FaceSurface::Nurbs(n) => (n.domain_u().0, n.domain_v().0),
        _ => (0.0, 0.0),
    };
    let wrap =
        |x: f64, lo: f64, period: Option<f64>| period.map_or(x, |p| lo + (x - lo).rem_euclid(p));
    surface.evaluate(
        wrap(inner.x(), u_lo, u_period),
        wrap(inner.y(), v_lo, v_period),
    )
}

/// The parameter period of each periodic direction of a curved surface.
fn parameter_periods(surface: &FaceSurface) -> (Option<f64>, Option<f64>) {
    let turn = Some(std::f64::consts::TAU);
    match surface {
        FaceSurface::Cylinder(_) | FaceSurface::Cone(_) | FaceSurface::Sphere(_) => (turn, None),
        FaceSurface::Torus(_) => (turn, turn),
        FaceSurface::Nurbs(n) => {
            let span = |(lo, hi): (f64, f64)| hi - lo;
            (
                n.is_periodic_u().then(|| span(n.domain_u())),
                n.is_periodic_v().then(|| span(n.domain_v())),
            )
        }
        FaceSurface::Plane { .. } => (None, None),
    }
}

/// The `(u, v)` of a loop's points on `surface`, given for each edge in
/// order as its curve and its 3D points from its start to its end. Each
/// edge's points are lifted along it ([`edge_uv_samples`] on a cylinder,
/// cone, sphere or torus; to the nearest copy of the surface's periods on a
/// spline surface), and the edge moves by whole periods to meet the edge
/// before at the vertex they share. Points that do not project are dropped.
///
/// [`edge_uv_samples`]: super::super::pcurve_compute::edge_uv_samples
fn lift_loop_runs(runs: Vec<(&EdgeCurve, Vec<Point3>)>, surface: &FaceSurface) -> Vec<Vec<Point2>> {
    let (u_period, v_period) = parameter_periods(surface);
    let by_surface = super::super::pcurve_compute::surface_periods(surface)
        .0
        .is_some();
    let near =
        |x: f64, to: f64, period: Option<f64>| period.map_or(x, |p| x + ((to - x) / p).round() * p);
    let mut out = Vec::with_capacity(runs.len());
    let mut end: Option<Point2> = None;
    for (curve, pts) in runs {
        let pts: Vec<Point3> = pts
            .into_iter()
            .filter(|&p| surface.project_point(p).is_some())
            .collect();
        let mut uv: Vec<Point2> = if by_surface {
            super::super::pcurve_compute::edge_uv_samples(curve, surface, &pts).unwrap_or_default()
        } else {
            let mut uv: Vec<Point2> = Vec::with_capacity(pts.len());
            for &p in &pts {
                let Some((u, v)) = surface.project_point(p) else {
                    continue;
                };
                let q = uv.last().map_or_else(
                    || Point2::new(u, v),
                    |prev| Point2::new(near(u, prev.x(), u_period), near(v, prev.y(), v_period)),
                );
                uv.push(q);
            }
            uv
        };
        if let (Some(at), Some(&first)) = (end, uv.first()) {
            let shift = Vec2::new(
                near(first.x(), at.x(), u_period) - first.x(),
                near(first.y(), at.y(), v_period) - first.y(),
            );
            for q in &mut uv {
                *q = *q + shift;
            }
        }
        end = uv.last().copied().or(end);
        out.push(uv);
    }
    out
}

/// Close a loop of unwrapped `(u, v)` samples that winds `u` once around a
/// pole of a sphere or the apex of a cone. Its own polygon telescopes to zero
/// area there, leaving the winding to rounding. The cap such a loop bounds
/// lies on the far side from the face's boundary, so the polygon is closed
/// through that pole: on to the first sample's image one winding on, then
/// back along the pole's row.
fn close_around_pole(
    surface: &FaceSurface,
    u_period: Option<f64>,
    boundary_edges: &[OrientedPCurveEdge],
    uv: &mut Vec<(f64, f64)>,
) {
    let (Some(period), Some(&(u0, v0)), Some(&(u1, _))) = (u_period, uv.first(), uv.last()) else {
        return;
    };
    let closing = (u0 - u1 + period / 2.0).rem_euclid(period) - period / 2.0;
    let winding = u1 - u0 + closing;
    if (winding.abs() - period).abs() > 0.25 * period {
        return;
    }
    let boundary_v: Vec<f64> = boundary_edges
        .iter()
        .flat_map(|e| edge_samples(e, 4))
        .filter_map(|p| surface.project_point(p).map(|(_, v)| v))
        .collect();
    if boundary_v.is_empty() {
        return;
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = |vs: &mut dyn Iterator<Item = f64>, n: usize| vs.sum::<f64>() / n as f64;
    let loop_v = mean(&mut uv.iter().map(|p| p.1), uv.len());
    let cap_above = mean(&mut boundary_v.iter().copied(), boundary_v.len()) < loop_v;
    let v_pole = match surface {
        FaceSurface::Sphere(_) if cap_above => std::f64::consts::FRAC_PI_2,
        FaceSurface::Sphere(_) => -std::f64::consts::FRAC_PI_2,
        FaceSurface::Cone(_) if !cap_above => 0.0,
        FaceSurface::Cone(_)
        | FaceSurface::Cylinder(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_)
        | FaceSurface::Plane { .. } => return,
    };
    uv.extend([(u0 + winding, v0), (u0 + winding, v_pole), (u0, v_pole)]);
}

/// An edge's endpoints in its curve's own direction. A reversed edge
/// (`forward == false`) stores them in traversal order, so its curve runs
/// from `end_3d` to `start_3d`; spanning a closed curve from `start_3d`
/// instead would take the complement arc.
fn natural_endpoints(e: &OrientedPCurveEdge) -> (Point3, Point3) {
    if e.forward {
        (e.start_3d, e.end_3d)
    } else {
        (e.end_3d, e.start_3d)
    }
}

/// [`edge_samples`], with a closed circle run from its vertex: its domain
/// starts at its frame's parameter 0, which an outline would leave from its
/// vertex and come back to.
fn outline_samples(e: &OrientedPCurveEdge, n: usize) -> Vec<Point3> {
    let EdgeCurve::Circle(c) = &e.curve_3d else {
        return edge_samples(e, n);
    };
    if (e.start_3d - e.end_3d).length() >= 1e-9 {
        return edge_samples(e, n);
    }
    let a0 = c.project(e.start_3d);
    let mut pts: Vec<Point3> = (0..=n)
        .map(|k| {
            #[allow(clippy::cast_precision_loss)]
            let t = std::f64::consts::TAU.madd(k as f64 / n as f64, a0);
            c.evaluate(t)
        })
        .collect();
    if !e.forward {
        pts.reverse();
    }
    pts
}

/// Whether a loop on a cylinder turns once round its axis. Each edge's angle
/// is followed from its knot spans by bisection until no step turns past an
/// eighth of a turn, so a parameterization crowded into one end of an edge
/// cannot hide a turn between two samples.
fn loop_winds_cylinder(surface: &FaceSurface, loop_edges: &[OrientedPCurveEdge]) -> bool {
    let FaceSurface::Cylinder(cyl) = surface else {
        return false;
    };
    let turn = std::f64::consts::TAU;
    let wrap = |d: f64| (d + turn / 2.0).rem_euclid(turn) - turn / 2.0;
    let mut swept = 0.0;
    for e in loop_edges {
        let (from, to) = natural_endpoints(e);
        let (t0, t1) = e.curve_3d.domain_with_endpoints(from, to);
        let angle = |t: f64| {
            cyl.project_point(e.curve_3d.evaluate_with_endpoints(t, from, to))
                .0
        };
        // Start from four pieces of each knot span (sixteen of a curve with
        // none): one span of a rational arc turns less than a half turn, so
        // no piece can hide a whole turn between its ends however crowded
        // the parameter is.
        let (lo, hi) = (t0.min(t1), t0.max(t1));
        let mut breaks: Vec<f64> = match &e.curve_3d {
            EdgeCurve::NurbsCurve(n) => n
                .knots()
                .iter()
                .copied()
                .filter(|&k| k > lo && k < hi)
                .collect(),
            EdgeCurve::Line | EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => Vec::new(),
        };
        breaks.push(lo);
        breaks.push(hi);
        breaks.sort_by(f64::total_cmp);
        breaks.dedup();
        let per_span: u32 = if breaks.len() > 2 { 4 } else { 16 };
        let mut stack = Vec::new();
        for w in breaks.windows(2) {
            for k in 0..per_span {
                let a = w[0] + (w[1] - w[0]) * f64::from(k) / f64::from(per_span);
                let b = w[0] + (w[1] - w[0]) * f64::from(k + 1) / f64::from(per_span);
                stack.push((a, angle(a), b, angle(b), 0_u32));
            }
        }
        // `lo` to `hi` runs with the curve's parameter; flip when its
        // domain runs the other way.
        let sense = if t1 >= t0 { 1.0 } else { -1.0 };
        let mut along = 0.0;
        while let Some((a, ua, b, ub, depth)) = stack.pop() {
            let m = 0.5 * (a + b);
            let um = angle(m);
            let (first, second) = (wrap(um - ua), wrap(ub - um));
            if depth >= 24 || (first.abs() <= turn / 8.0 && second.abs() <= turn / 8.0) {
                along += first + second;
            } else {
                stack.push((a, ua, m, um, depth + 1));
                stack.push((m, um, b, ub, depth + 1));
            }
        }
        swept += if e.forward {
            sense * along
        } else {
            -sense * along
        };
    }
    swept.abs() > turn / 2.0
}

/// `n + 1` samples along an edge's own span, in traversal order.
fn edge_samples(e: &OrientedPCurveEdge, n: usize) -> Vec<Point3> {
    let (from, to) = natural_endpoints(e);
    let (t0, t1) = e.curve_3d.domain_with_endpoints(from, to);
    let mut pts: Vec<Point3> = (0..=n)
        .map(|k| {
            #[allow(clippy::cast_precision_loss)]
            let t = t0 + (t1 - t0) * (k as f64 / n as f64);
            e.curve_3d.evaluate_with_endpoints(t, from, to)
        })
        .collect();
    if !e.forward {
        pts.reverse();
    }
    pts
}

/// The reversed copy of a disc loop: hole winding for the face that contains it.
fn reverse_loop_edges(loop_edges: &[OrientedPCurveEdge]) -> Vec<OrientedPCurveEdge> {
    loop_edges
        .iter()
        .rev()
        .map(|e| OrientedPCurveEdge {
            curve_3d: e.curve_3d.clone(),
            pcurve: e.pcurve.clone(),
            start_uv: e.end_uv,
            end_uv: e.start_uv,
            start_3d: e.end_3d,
            end_3d: e.start_3d,
            forward: !e.forward,
            source_edge_idx: None,
            pave_block_id: None,
        })
        .collect()
}

/// A point midway between a sample of `loop_edges` and the nearest sample of
/// any of `holes`: inside the ring the loop bounds around holes it encloses.
/// On a plane the midpoint is kept only on the ring, inside the loop and
/// outside every hole: across a non-convex ring (a glyph's "e", whose mouth
/// reaches in toward its counter) the way to the nearest hole point can
/// leave the ring. When no midpoint lands on it (a ring thinner than the
/// samples' spacing) a point stepped in from the loop is tried, and failing
/// that there is none. On a cylinder's or cone's wall it is
/// [`wall_ring_point`].
fn between_loop_and_holes(
    surface: &FaceSurface,
    loop_edges: &[OrientedPCurveEdge],
    holes: &[Vec<OrientedPCurveEdge>],
) -> Option<Point3> {
    if matches!(surface, FaceSurface::Cylinder(_) | FaceSurface::Cone(_)) {
        return wall_ring_point(surface, loop_edges, holes);
    }
    let hole_pts: Vec<Point3> = holes.iter().flat_map(|h| sample_edges_3d(h)).collect();
    let midpoint = |q: Point3| -> Option<Point3> {
        let h = hole_pts.iter().copied().min_by(|a, b| {
            (*a - q)
                .length()
                .partial_cmp(&(*b - q).length())
                .unwrap_or(std::cmp::Ordering::Equal)
        })?;
        Some(q + (h - q) * 0.5)
    };
    let samples = sample_edges_3d(loop_edges);
    let FaceSurface::Plane { normal, .. } = surface else {
        return midpoint(*samples.first()?);
    };
    let frame = PlaneFrame::from_normal_and_point(*normal, *samples.first()?);
    // A ring thinner than its curves' chord sag clears no point at the
    // coarse sampling: sample finer before giving up.
    for steps in [16, 64, 256] {
        let outer = FlatLoop::new(loop_edges, &frame, steps);
        let flat_holes: Vec<FlatLoop> = holes
            .iter()
            .map(|h| FlatLoop::new(h, &frame, steps))
            .collect();
        let on_ring = |uv: Point2| outer.holds(uv) && flat_holes.iter().all(|h| h.excludes(uv));
        if let Some(m) = samples
            .iter()
            .filter_map(|&q| midpoint(q))
            .find(|&m| on_ring(frame.project(m)))
        {
            return Some(m);
        }
        let (outer_pts, _) = loop_polygon_uv(loop_edges, &frame, steps);
        let seed = super::containment::find_point_outside_holes(&outer_pts, holes, Some(&frame));
        if on_ring(seed) {
            return Some(frame.evaluate(seed.x(), seed.y()));
        }
        if matches!(outer, FlatLoop::Exact(_))
            && flat_holes.iter().all(|h| matches!(h, FlatLoop::Exact(_)))
        {
            break;
        }
    }
    None
}

/// A point of a cylinder's or cone's wall between a loop on it and the holes
/// inside: halfway across where the ring is widest, clear of both rims. The
/// rims are read with more chords while the ring is no wider than these sag.
fn wall_ring_point(
    surface: &FaceSurface,
    loop_edges: &[OrientedPCurveEdge],
    holes: &[Vec<OrientedPCurveEdge>],
) -> Option<Point3> {
    let clear = super::containment::SEED_CLEARANCE;
    let radius = wall_radius(surface, std::iter::once(loop_edges));
    let turn = std::f64::consts::TAU * radius;
    let mut chords = CHORDS;
    while chords <= MOST_CHORDS {
        let outer = wall_outline(loop_edges, surface, radius, chords);
        let rims: Vec<ChordOutline> = holes
            .iter()
            .flat_map(|h| {
                let rim = wall_outline(h, surface, radius, chords);
                turns_over(&outer, &rim, turn).map(move |by| rim.moved(by))
            })
            .collect();
        let widest = outer
            .poly
            .iter()
            .filter_map(|&q| {
                rims.iter()
                    .filter_map(|rim| nearest_on_polygon(q, &rim.poly))
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .map(|(gap, p)| (gap, q + (p - q) * 0.5))
            })
            .filter(|&(_, m)| {
                outer.side(m, clear) == Some(true)
                    && rims.iter().all(|rim| rim.side(m, clear) == Some(false))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0));
        if let Some((_, m)) = widest {
            return surface.evaluate(m.x() / radius, m.y());
        }
        chords *= 4;
    }
    None
}

/// How far `q` lies from the polygon's sides, and the point nearest to it.
fn nearest_on_polygon(q: Point2, polygon: &[Point2]) -> Option<(f64, Point2)> {
    let sides = polygon.iter().zip(polygon.iter().cycle().skip(1));
    sides
        .map(|(&a, &b)| {
            let (ab, aq) = (b - a, q - a);
            let along = ab.dot(ab);
            let t = if along > 0.0 {
                (aq.dot(ab) / along).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let p = a + ab * t;
            ((q - p).length(), p)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

/// A loop seen in a plane frame: exact pieces when its edges are lines and
/// conic arcs, else a polygon through samples of its curves together with
/// how far those chords stand off the curves.
enum FlatLoop {
    Exact(Vec<brepkit_math::region2d::Boundary2>),
    Sampled(Vec<Point2>, f64),
}

impl FlatLoop {
    fn new(edges: &[OrientedPCurveEdge], frame: &PlaneFrame, steps: u32) -> Self {
        super::containment::exact_hole(edges, frame).map_or_else(
            || {
                let (poly, sag) = loop_polygon_uv(edges, frame, steps);
                Self::Sampled(poly, sag)
            },
            Self::Exact,
        )
    }

    /// Whether `p` lies inside the loop, clear of its boundary.
    fn holds(&self, p: Point2) -> bool {
        let clear = super::containment::SEED_CLEARANCE;
        match self {
            Self::Exact(pieces) => {
                brepkit_math::region2d::point_in_region(pieces, p, clear) == Some(true)
            }
            Self::Sampled(poly, sag) => {
                super::super::classify_2d::point_in_polygon_2d(p, poly)
                    && super::super::classify_2d::distance_to_polygon_boundary(p, poly)
                        > sag + clear
            }
        }
    }

    /// Whether `p` lies outside the loop, clear of its boundary.
    fn excludes(&self, p: Point2) -> bool {
        let clear = super::containment::SEED_CLEARANCE;
        match self {
            Self::Exact(pieces) => {
                brepkit_math::region2d::point_in_region(pieces, p, clear) == Some(false)
            }
            Self::Sampled(poly, sag) => {
                !super::super::classify_2d::point_in_polygon_2d(p, poly)
                    && super::super::classify_2d::distance_to_polygon_boundary(p, poly)
                        > sag + clear
            }
        }
    }
}

/// A loop's polygon in a plane frame, in traversal order, with its curved
/// edges sampled, and the farthest any of their chords stands off them. Every
/// point is the curve's own: a closed edge's span starts at its parameter
/// origin, not at the vertex the loop starts from.
fn loop_polygon_uv(
    edges: &[OrientedPCurveEdge],
    frame: &PlaneFrame,
    steps: u32,
) -> (Vec<Point2>, f64) {
    let mut poly = Vec::new();
    let mut sag = 0.0_f64;
    for e in edges {
        if matches!(e.curve_3d, EdgeCurve::Line) {
            poly.push(frame.project(e.start_3d));
            continue;
        }
        let (from, to) = natural_endpoints(e);
        let (t0, t1) = e.curve_3d.domain_with_endpoints(from, to);
        if let EdgeCurve::NurbsCurve(curve) = &e.curve_3d
            && let Some((mut pts, bound)) = nurbs_hull_polygon(curve, t0, t1, frame, steps)
        {
            if !e.forward {
                pts.reverse();
            }
            pts.pop();
            poly.extend(pts);
            sag = sag.max(bound);
            continue;
        }
        let mut pts: Vec<Point2> = (0..=2 * steps)
            .map(|k| {
                let t = (t1 - t0).madd(f64::from(k) / f64::from(2 * steps), t0);
                frame.project(e.curve_3d.evaluate_with_endpoints(t, from, to))
            })
            .collect();
        if !e.forward {
            pts.reverse();
        }
        // A circle's arc stands farthest off its chord at its midpoint; an
        // ellipse's need not, so its chords also take the sag of an arc at
        // its tightest radius of curvature.
        let tightest = match &e.curve_3d {
            EdgeCurve::Ellipse(el) => Some(el.semi_minor().powi(2) / el.semi_major()),
            _ => None,
        };
        for k in (1..pts.len() - 1).step_by(2) {
            sag = sag.max(super::super::classify_2d::distance_to_polygon_boundary(
                pts[k],
                &[pts[k - 1], pts[k + 1]],
            ));
            if let Some(r) = tightest {
                let half = 0.5 * (pts[k + 1] - pts[k - 1]).length();
                sag = sag.max(if half < r {
                    r - (r * r - half * half).sqrt()
                } else {
                    2.0 * half
                });
            }
        }
        poly.extend(pts.iter().step_by(2).take(steps as usize));
    }
    (poly, sag)
}

/// A NURBS edge's `[t0, t1]` span in a plane frame as a polygon through the
/// ends of its Bezier pieces, each piece cut into `steps` per edge or more,
/// from `t0` to `t1`, and a bound on how far the curve stands off it: a piece
/// lies in the hull of its control points (all weights positive), so off its
/// chord by no more than its farthest control point. `None` when a weight is
/// not positive or the span cannot be cut out.
fn nurbs_hull_polygon(
    curve: &brepkit_math::nurbs::curve::NurbsCurve,
    t0: f64,
    t1: f64,
    frame: &PlaneFrame,
    steps: u32,
) -> Option<(Vec<Point2>, f64)> {
    use brepkit_math::nurbs::decompose::curve_to_bezier_segments;
    use brepkit_math::nurbs::knot_ops::curve_split;

    if t1 <= t0 || curve.weights().iter().any(|&w| w <= 0.0) {
        return None;
    }
    let (d0, d1) = curve.domain();
    let eps = (d1 - d0).abs() * 1e-12;
    let mut span = curve.clone();
    if t1 < d1 - eps {
        span = curve_split(&span, t1).ok()?.0;
    }
    if t0 > d0 + eps {
        span = curve_split(&span, t0).ok()?.1;
    }
    let beziers = curve_to_bezier_segments(&span).ok()?;
    #[allow(clippy::cast_possible_truncation)]
    let per = (steps as usize).div_ceil(beziers.len().max(1)).max(1);
    let mut pts = Vec::new();
    let mut sag = 0.0_f64;
    for bezier in &beziers {
        let (b0, b1) = bezier.domain();
        let mut rest = bezier.clone();
        for k in 1..=per {
            let piece = if k == per {
                rest.clone()
            } else {
                #[allow(clippy::cast_precision_loss)]
                let at = (b1 - b0).madd(k as f64 / per as f64, b0);
                let (head, tail) = curve_split(&rest, at).ok()?;
                rest = tail;
                head
            };
            let hull: Vec<Point2> = piece
                .control_points()
                .iter()
                .map(|&p| frame.project(p))
                .collect();
            let (first, last) = (*hull.first()?, *hull.last()?);
            for &p in &hull {
                sag = sag.max(super::super::classify_2d::distance_to_polygon_boundary(
                    p,
                    &[first, last],
                ));
            }
            pts.push(first);
        }
    }
    pts.push(frame.project(span.control_points().last().copied()?));
    Some((pts, sag))
}

/// True when an internal section loop and a pre-existing inner wire (both
/// all-Line, in UV) overlap: a proper edge crossing, a vertex of one strictly
/// inside the other, or a collinear edge-overlap span. Disjoint pairs return
/// false and keep the independent-wires behavior.
fn internal_loop_hole_interact(
    loop_edges: &[OrientedPCurveEdge],
    hole: &[OrientedPCurveEdge],
    frame: &PlaneFrame,
    tol: f64,
) -> bool {
    let all_line =
        |es: &[OrientedPCurveEdge]| es.iter().all(|e| matches!(e.curve_3d, EdgeCurve::Line));
    if !all_line(loop_edges) || !all_line(hole) {
        return false;
    }
    let segs = |es: &[OrientedPCurveEdge]| -> Vec<(Point2, Point2)> {
        es.iter()
            .map(|e| (frame.project(e.start_3d), frame.project(e.end_3d)))
            .collect()
    };
    let (ls, hs) = (segs(loop_edges), segs(hole));
    let lp: Vec<Point2> = ls.iter().map(|s| s.0).collect();
    let hp: Vec<Point2> = hs.iter().map(|s| s.0).collect();
    // Weld-band proximity (100x the exact tolerance): junctions between two
    // independently minted openings agree only to weld scale, not 1e-7.
    let eps = tol * 100.0;
    for &(a0, a1) in &ls {
        for &(b0, b1) in &hs {
            let (rx, ry) = (a1.x() - a0.x(), a1.y() - a0.y());
            let (sx, sy) = (b1.x() - b0.x(), b1.y() - b0.y());
            let denom = rx.madd(sy, -(ry * sx));
            let scale = (rx.hypot(ry) * sx.hypot(sy)).max(f64::MIN_POSITIVE);
            if denom.abs() > 1e-9 * scale {
                let (qx, qy) = (b0.x() - a0.x(), b0.y() - a0.y());
                let t = qx.madd(sy, -(qy * sx)) / denom;
                let u = qx.madd(ry, -(qy * rx)) / denom;
                if t > 1e-6 && t < 1.0 - 1e-6 && u > 1e-6 && u < 1.0 - 1e-6 {
                    return true;
                }
            } else {
                // Parallel: collinear overlap counts as interaction.
                let la = rx.hypot(ry).max(f64::MIN_POSITIVE);
                let d0 = ((b0.x() - a0.x()) * ry - (b0.y() - a0.y()) * rx).abs() / la;
                if d0 < eps {
                    let proj =
                        |p: Point2| ((p.x() - a0.x()) * rx + (p.y() - a0.y()) * ry) / (la * la);
                    let (u0, u1) = (proj(b0), proj(b1));
                    let (lo, hi) = (u0.min(u1).max(0.0), u0.max(u1).min(1.0));
                    if hi - lo > eps / la {
                        return true;
                    }
                }
            }
        }
    }
    let strictly_inside = |p: Point2, poly: &[Point2], other: &[(Point2, Point2)]| -> bool {
        let on = other.iter().any(|&(s0, s1)| {
            let d = point_seg_dist_2d(p, s0, s1);
            d < eps
        });
        !on && super::super::classify_2d::point_in_polygon_2d(p, poly)
    };
    lp.iter().any(|&p| strictly_inside(p, &hp, &hs))
        || hp.iter().any(|&p| strictly_inside(p, &lp, &ls))
}

/// A wire's outline in a plane frame: its chord polygon, the most any chord
/// sags from its curve (none when every edge is a line), the polygon's
/// bounds, and the wire's own segments and arcs where no edge is a NURBS
/// curve.
struct ChordOutline {
    poly: Vec<Point2>,
    sag: f64,
    lo: Point2,
    hi: Point2,
    exact: Option<Vec<brepkit_math::region2d::Boundary2>>,
}

/// The chords a curved edge of an outline has at first.
const CHORDS: usize = 64;

/// The most it gets where fewer do not tell on which side a loop lies.
const MOST_CHORDS: usize = 1024;

fn chord_outline(edges: &[OrientedPCurveEdge], frame: &PlaneFrame, chords: usize) -> ChordOutline {
    let runs = edges.iter().map(|e| {
        let pts = chord_samples(e, chords).into_iter();
        pts.map(|p| frame.project(p)).collect()
    });
    ChordOutline {
        exact: super::containment::exact_hole(edges, frame),
        ..ChordOutline::along(runs)
    }
}

/// The radius at which `u` on a cylinder's or cone's wall is read as a length:
/// the farthest the loops reach from the axis.
fn wall_radius<'a, L: AsRef<[OrientedPCurveEdge]> + ?Sized + 'a>(
    surface: &FaceSurface,
    loops: impl Iterator<Item = &'a L>,
) -> f64 {
    match surface {
        FaceSurface::Cylinder(c) => c.radius(),
        FaceSurface::Cone(c) => loops
            .flat_map(|l| sample_edges_3d(l.as_ref()))
            .map(|p| c.radius_at(c.project_point(p).1).abs())
            .fold(0.0, f64::max),
        FaceSurface::Plane { .. }
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => 1.0,
    }
}

/// The moves along `u` by whole turns that bring `inner` over `outer`.
fn turns_over(
    outer: &ChordOutline,
    inner: &ChordOutline,
    turn: f64,
) -> impl Iterator<Item = f64> + use<> {
    #[allow(clippy::cast_possible_truncation)]
    let (first, last) = (
        ((outer.lo.x() - inner.hi.x()) / turn).floor() as i64,
        ((outer.hi.x() - inner.lo.x()) / turn).ceil() as i64,
    );
    #[allow(clippy::cast_precision_loss)]
    (first..=last).map(move |k| turn * k as f64)
}

/// The outline of a loop on a cylinder's or cone's wall, `u` read along the
/// loop and as a length at `radius`.
fn wall_outline(
    edges: &[OrientedPCurveEdge],
    surface: &FaceSurface,
    radius: f64,
    chords: usize,
) -> ChordOutline {
    let runs = edges
        .iter()
        .map(|e| (&e.curve_3d, chord_samples(e, chords)))
        .collect();
    let lifted = lift_loop_runs(runs, surface).into_iter();
    ChordOutline::along(lifted.map(|run| {
        run.into_iter()
            .map(|q| Point2::new(q.x() * radius, q.y()))
            .collect()
    }))
}

/// The ends of each of an edge's chords and the points of the edge halfway
/// between them: `chords` of them along a curve, one along a line.
fn chord_samples(e: &OrientedPCurveEdge, chords: usize) -> Vec<Point3> {
    let line = matches!(e.curve_3d, EdgeCurve::Line);
    edge_samples(e, 2 * if line { 1 } else { chords })
}

/// Whether the `outer` loop holds the `inner` one, touching it at most.
/// `clears` gives the clearances to read with, the widest first: the wide one
/// takes a touching loop that a file rounded a little outside, and the narrow
/// one tells a loop that lies whole within the wide one of the outer's.
/// While every point of the inner one lies nearer the outer one's chords
/// than these sag, as the bore of a tube of foil does, both are read again
/// with more chords, which `finer` gives.
fn loop_holds(
    outer: &ChordOutline,
    inner: &ChordOutline,
    clears: &[f64],
    finer: impl Fn(usize) -> [ChordOutline; 2],
) -> bool {
    let mut chords = CHORDS;
    let mut read_again: Option<[ChordOutline; 2]> = None;
    for &clear in clears {
        loop {
            let (outer, inner) = match &read_again {
                Some([outer, inner]) => (outer, inner),
                None => (outer, inner),
            };
            if let Some(holds) = outer.holds(inner, clear) {
                return holds;
            }
            if outer.exact.is_some() || outer.sag <= clear || chords >= MOST_CHORDS {
                break;
            }
            chords *= 4;
            read_again = Some(finer(chords));
        }
    }
    false
}

impl ChordOutline {
    fn new(poly: Vec<Point2>, sag: f64) -> Self {
        let far = f64::INFINITY;
        let (lo, hi) = poly.iter().fold(
            (Point2::new(far, far), Point2::new(-far, -far)),
            |(lo, hi), p| {
                (
                    Point2::new(lo.x().min(p.x()), lo.y().min(p.y())),
                    Point2::new(hi.x().max(p.x()), hi.y().max(p.y())),
                )
            },
        );
        Self {
            poly,
            sag,
            lo,
            hi,
            exact: None,
        }
    }

    /// The outline along each edge's [`chord_samples`].
    fn along(runs: impl Iterator<Item = Vec<Point2>>) -> Self {
        let mut poly = Vec::new();
        let mut sag = 0.0_f64;
        for run in runs {
            for chord in run.windows(3).step_by(2) {
                sag = sag.max(point_seg_dist_2d(chord[1], chord[0], chord[2]));
                poly.push(chord[0]);
            }
        }
        Self::new(poly, sag)
    }

    /// This outline moved along `u`, read against its chords.
    fn moved(&self, by: f64) -> Self {
        let poly = self.poly.iter().map(|p| Point2::new(p.x() + by, p.y()));
        Self::new(poly.collect(), self.sag)
    }

    /// Some(true) when `p` lies clearly inside, Some(false) clearly outside,
    /// None within `clear` of the boundary. Read against the wire's own
    /// curves where it has them, else against its chords less their sag.
    fn side(&self, p: Point2, clear: f64) -> Option<bool> {
        use super::super::classify_2d::{distance_to_polygon_boundary, point_in_polygon_2d};
        use brepkit_math::region2d::{distance_to_boundary, point_in_region};
        if let Some(pieces) = &self.exact {
            return (distance_to_boundary(pieces, p) > clear)
                .then(|| point_in_region(pieces, p, clear))?;
        }
        let clear = clear + self.sag;
        (distance_to_polygon_boundary(p, &self.poly) > clear)
            .then(|| point_in_polygon_2d(p, &self.poly))
    }

    /// Whether `wire` lies inside this one, touching it at most: no point of
    /// it clearly outside, and one clearly inside. Its chords' ends lie on its
    /// curves, and [`crossing_witnesses`] reads the chords between them.
    /// `None` where no point of it is clearly on either side.
    fn holds(&self, wire: &Self, clear: f64) -> Option<bool> {
        if self.poly.len() < 3 {
            return Some(false);
        }
        let [lo, hi] = self.reach(clear);
        if wire
            .poly
            .iter()
            .any(|p| p.x() < lo.x() || p.y() < lo.y() || p.x() > hi.x() || p.y() > hi.y())
        {
            return Some(false);
        }
        let mut some_inside = false;
        let mut stays = |points: &[Point2], clear: f64| {
            points.iter().all(|&p| {
                let side = self.side(p, clear);
                some_inside |= side == Some(true);
                side != Some(false)
            })
        };
        let all_stay = stays(&wire.poly, clear)
            && stays(&crossing_witnesses(&wire.poly, self), clear + wire.sag);
        if all_stay {
            some_inside.then_some(true)
        } else {
            Some(false)
        }
    }

    /// Two corners of a box that holds every point within `clear` of the
    /// wire's curves.
    fn reach(&self, clear: f64) -> [Point2; 2] {
        let by = self.sag + clear;
        [
            Point2::new(self.lo.x() - by, self.lo.y() - by),
            Point2::new(self.hi.x() + by, self.hi.y() + by),
        ]
    }
}

/// Whether a section loop runs into a hole or holds part of one: a point of
/// the loop lies clearly inside the hole, or the hole's rim lies partly
/// clearly inside the loop and partly clearly outside it. A hole wholly
/// inside the loop or wholly outside it, touching it or not, does not count.
/// Each outline's chords are cut where they cross the other wire, on its own
/// curves where it has them, and every piece between cuts, which lies wholly
/// on one side, is read at its quarter points; a crossing between any fixed
/// samples is found. A curved wire's chords stand off its curves by their
/// sag, which joins the clearance for points read along them.
fn loop_crosses_hole(lp: &ChordOutline, hole: &ChordOutline, tol: f64) -> bool {
    if lp.poly.len() < 3 || hole.poly.len() < 3 {
        return false;
    }
    let base = tol * 100.0;
    let reach = base + lp.sag.max(hole.sag);
    if lp.lo.x() > hole.hi.x() + reach
        || hole.lo.x() > lp.hi.x() + reach
        || lp.lo.y() > hole.hi.y() + reach
        || hole.lo.y() > lp.hi.y() + reach
    {
        return false;
    }
    if crossing_witnesses(&lp.poly, hole)
        .into_iter()
        .any(|p| hole.side(p, base + lp.sag) == Some(true))
    {
        return true;
    }
    let rim: Vec<Option<bool>> = crossing_witnesses(&hole.poly, lp)
        .into_iter()
        .map(|p| lp.side(p, base + hole.sag))
        .collect();
    rim.contains(&Some(true)) && rim.contains(&Some(false))
}

/// Points along the closed polygon `path` that show which side of `region`
/// each stretch of it lies on: each chord cut where it meets `region`, on
/// its own segments and arcs where it has them, else on its chords, and
/// every piece between cuts read at its quarter points.
fn crossing_witnesses(path: &[Point2], region: &ChordOutline) -> Vec<Point2> {
    let mut out = Vec::new();
    for i in 0..path.len() {
        let (a, b) = (path[i], path[(i + 1) % path.len()]);
        let ab = Point2::new(b.x() - a.x(), b.y() - a.y());
        let mut cuts = vec![0.0, 1.0];
        let (lo_x, hi_x) = (a.x().min(b.x()), a.x().max(b.x()));
        let (lo_y, hi_y) = (a.y().min(b.y()), a.y().max(b.y()));
        let reach = region.sag;
        if !(hi_x < region.lo.x() - reach
            || lo_x > region.hi.x() + reach
            || hi_y < region.lo.y() - reach
            || lo_y > region.hi.y() + reach)
        {
            if let Some(pieces) = &region.exact {
                for piece in pieces {
                    cuts.extend(segment_piece_crossings(a, b, piece));
                }
            } else {
                let ring = &region.poly;
                for j in 0..ring.len() {
                    let (c, d) = (ring[j], ring[(j + 1) % ring.len()]);
                    if c.x().max(d.x()) < lo_x
                        || c.x().min(d.x()) > hi_x
                        || c.y().max(d.y()) < lo_y
                        || c.y().min(d.y()) > hi_y
                    {
                        continue;
                    }
                    cuts.extend(segment_piece_crossings(
                        a,
                        b,
                        &brepkit_math::region2d::Boundary2::Segment(c, d),
                    ));
                }
            }
        }
        cuts.retain(|t| (0.0..=1.0).contains(t));
        cuts.sort_by(f64::total_cmp);
        for w in cuts.windows(2) {
            for f in [0.25, 0.5, 0.75] {
                let t = (w[1] - w[0]).madd(f, w[0]);
                out.push(Point2::new(ab.x().madd(t, a.x()), ab.y().madd(t, a.y())));
            }
        }
    }
    out
}

/// The parameters along the segment from `a` to `b` where it meets `piece`.
fn segment_piece_crossings(
    a: Point2,
    b: Point2,
    piece: &brepkit_math::region2d::Boundary2,
) -> Vec<f64> {
    use brepkit_math::region2d::Boundary2;
    let cross = |u: Vec2, v: Vec2| u.x().madd(v.y(), -(u.y() * v.x()));
    let ab = Vec2::new(b.x() - a.x(), b.y() - a.y());
    match *piece {
        Boundary2::Segment(c, d) => {
            let cd = Vec2::new(d.x() - c.x(), d.y() - c.y());
            let denom = cross(ab, cd);
            if denom.abs() <= f64::EPSILON * ab.length() * cd.length() {
                return Vec::new();
            }
            let ac = Vec2::new(c.x() - a.x(), c.y() - a.y());
            let (t, s) = (cross(ac, cd) / denom, cross(ac, ab) / denom);
            if (0.0..=1.0).contains(&s) {
                vec![t]
            } else {
                Vec::new()
            }
        }
        Boundary2::Arc {
            center,
            u,
            v,
            a: ra,
            b: rb,
            t0,
            t1,
        } => {
            // In the ellipse's own frame scaled to a unit circle the segment
            // is still straight: |p + t q|^2 = 1.
            let rel = Vec2::new(a.x() - center.x(), a.y() - center.y());
            let p = Vec2::new(rel.dot(u) / ra, rel.dot(v) / rb);
            let q = Vec2::new(ab.dot(u) / ra, ab.dot(v) / rb);
            let (qa, qb, qc) = (q.dot(q), 2.0 * p.dot(q), p.dot(p) - 1.0);
            if qa <= 0.0 {
                return Vec::new();
            }
            let disc = qb.madd(qb, -4.0 * qa * qc);
            if disc < 0.0 {
                return Vec::new();
            }
            let root = disc.sqrt();
            [(-qb - root) / (2.0 * qa), (-qb + root) / (2.0 * qa)]
                .into_iter()
                .filter(|&t| {
                    let x = p + q * t;
                    let angle = x.y().atan2(x.x());
                    let off = (angle - t0).rem_euclid(std::f64::consts::TAU);
                    off <= t1 - t0
                })
                .collect()
        }
    }
}

fn point_seg_dist_2d(p: Point2, a: Point2, b: Point2) -> f64 {
    let (dx, dy) = (b.x() - a.x(), b.y() - a.y());
    let len2 = dx.madd(dx, dy * dy);
    if len2 < 1e-30 {
        return (p.x() - a.x()).hypot(p.y() - a.y());
    }
    let t = ((p.x() - a.x()) * dx + (p.y() - a.y()) * dy) / len2;
    let t = t.clamp(0.0, 1.0);
    let (fx, fy) = (a.x() + dx * t, a.y() + dy * t);
    (p.x() - fx).hypot(p.y() - fy)
}

/// Merge an internal section loop with the pre-existing inner wire it
/// overlaps (both all-Line). Returns `(disc_outer, union_hole)`:
///
/// - `disc_outer` bounds the removable region `loop \ hole` — the loop pieces
///   outside the hole plus the hole pieces inside the loop;
/// - `union_hole` is the merged opening outline `loop ∪ hole` — the pieces of
///   both outside each other, with collinear overlap spans contributed once
///   (the hole's copy, so the pieces pair with the pave-split neighbor faces).
///
/// Any inconsistency (chain fails to close, either chain empty, leftover
/// pieces) returns None and the caller keeps the current independent-wires
/// emission.
#[allow(clippy::too_many_lines)]
fn union_internal_loop_with_hole(
    loop_edges: &[OrientedPCurveEdge],
    hole: &[OrientedPCurveEdge],
    frame: &PlaneFrame,
    tol: f64,
) -> Option<(Vec<OrientedPCurveEdge>, Vec<OrientedPCurveEdge>)> {
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::vec::Vec2;
    #[derive(PartialEq, Clone, Copy)]
    enum Verdict {
        In,
        On,
        Out,
    }
    // Weld-band proximity, matching `internal_loop_hole_interact`.
    let eps = tol * 100.0;
    let seg_of = |e: &OrientedPCurveEdge| (frame.project(e.start_3d), frame.project(e.end_3d));
    let lsegs: Vec<(Point2, Point2)> = loop_edges.iter().map(seg_of).collect();
    let hsegs: Vec<(Point2, Point2)> = hole.iter().map(seg_of).collect();
    let lp: Vec<Point2> = lsegs.iter().map(|s| s.0).collect();
    let hp: Vec<Point2> = hsegs.iter().map(|s| s.0).collect();

    let mk_piece = |e: &OrientedPCurveEdge, t0: f64, t1: f64| -> Option<OrientedPCurveEdge> {
        let lerp3 = |t: f64| e.start_3d + (e.end_3d - e.start_3d) * t;
        let (s3, e3) = (lerp3(t0), lerp3(t1));
        let (s_uv, e_uv) = (frame.project(s3), frame.project(e3));
        if (e3 - s3).length() < tol {
            return None;
        }
        let d = Vec2::new(e_uv.x() - s_uv.x(), e_uv.y() - s_uv.y());
        let len = d.x().hypot(d.y());
        let dir = if len > 1e-12 {
            Vec2::new(d.x() / len, d.y() / len)
        } else {
            Vec2::new(1.0, 0.0)
        };
        let pcurve = Curve2D::Line(
            Line2D::new(s_uv, dir)
                .or_else(|_| Line2D::new(s_uv, Vec2::new(1.0, 0.0)))
                .ok()?,
        );
        Some(OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve,
            start_uv: s_uv,
            end_uv: e_uv,
            start_3d: s3,
            end_3d: e3,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        })
    };

    // Split parameters on `edge` from proper crossings with the other set's
    // segments plus the other outline's vertices lying on the edge interior
    // (T-junctions and collinear overlap ends).
    let split_ts =
        |a0: Point2, a1: Point2, other: &[(Point2, Point2)], verts: &[Point2]| -> Vec<f64> {
            let (rx, ry) = (a1.x() - a0.x(), a1.y() - a0.y());
            let la = rx.hypot(ry).max(f64::MIN_POSITIVE);
            let mut ts = vec![0.0, 1.0];
            for &(b0, b1) in other {
                let (sx, sy) = (b1.x() - b0.x(), b1.y() - b0.y());
                let denom = rx.madd(sy, -(ry * sx));
                let scale = (la * sx.hypot(sy)).max(f64::MIN_POSITIVE);
                if denom.abs() <= 1e-9 * scale {
                    continue;
                }
                let (qx, qy) = (b0.x() - a0.x(), b0.y() - a0.y());
                let t = qx.madd(sy, -(qy * sx)) / denom;
                let u = qx.madd(ry, -(qy * rx)) / denom;
                if t > 1e-9 && t < 1.0 - 1e-9 && u > -1e-6 && u < 1.0 + 1e-6 {
                    ts.push(t);
                }
            }
            for &v in verts {
                if point_seg_dist_2d(v, a0, a1) < eps {
                    let t = ((v.x() - a0.x()) * rx + (v.y() - a0.y()) * ry) / (la * la);
                    if t > 1e-9 && t < 1.0 - 1e-9 {
                        ts.push(t);
                    }
                }
            }
            ts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            ts.dedup_by(|a, b| (*a - *b).abs() * la < tol * 10.0);
            ts
        };

    let classify = |mid: Point2, poly: &[Point2], segs: &[(Point2, Point2)]| -> Verdict {
        if segs
            .iter()
            .any(|&(s0, s1)| point_seg_dist_2d(mid, s0, s1) < eps)
        {
            Verdict::On
        } else if super::super::classify_2d::point_in_polygon_2d(mid, poly) {
            Verdict::In
        } else {
            Verdict::Out
        }
    };

    let mut union_pieces: Vec<OrientedPCurveEdge> = Vec::new();
    let mut disc_pieces: Vec<OrientedPCurveEdge> = Vec::new();
    for (e, &(s0, s1)) in loop_edges.iter().zip(&lsegs) {
        let ts = split_ts(s0, s1, &hsegs, &hp);
        for w in ts.windows(2) {
            let Some(piece) = mk_piece(e, w[0], w[1]) else {
                continue;
            };
            let mid = Point2::new(
                (piece.start_uv.x() + piece.end_uv.x()) * 0.5,
                (piece.start_uv.y() + piece.end_uv.y()) * 0.5,
            );
            if classify(mid, &hp, &hsegs) == Verdict::Out {
                union_pieces.push(piece.clone());
                disc_pieces.push(piece);
            }
            // In: air inside the old opening. On: the hole's copy is kept.
        }
    }
    for (e, &(s0, s1)) in hole.iter().zip(&hsegs) {
        let ts = split_ts(s0, s1, &lsegs, &lp);
        for w in ts.windows(2) {
            let Some(piece) = mk_piece(e, w[0], w[1]) else {
                continue;
            };
            let mid = Point2::new(
                (piece.start_uv.x() + piece.end_uv.x()) * 0.5,
                (piece.start_uv.y() + piece.end_uv.y()) * 0.5,
            );
            match classify(mid, &lp, &lsegs) {
                Verdict::In => disc_pieces.push(piece),
                Verdict::On | Verdict::Out => union_pieces.push(piece),
            }
        }
    }

    let disc = chain_single_closed_loop(disc_pieces, tol)?;
    let union_hole = chain_single_closed_loop(union_pieces, tol)?;
    Some((disc, union_hole))
}

/// Chain pieces into exactly one closed loop consuming every piece; None on
/// any leftover, open chain, or fewer than 3 pieces.
fn chain_single_closed_loop(
    mut pieces: Vec<OrientedPCurveEdge>,
    tol: f64,
) -> Option<Vec<OrientedPCurveEdge>> {
    let close = tol * 100.0;
    if pieces.len() < 3 {
        return None;
    }
    let mut chain = vec![pieces.swap_remove(0)];
    let start = chain[0].start_3d;
    while !pieces.is_empty() {
        let last_end = chain.last()?.end_3d;
        let next = pieces
            .iter()
            .position(|e| (e.start_3d - last_end).length() < close);
        let next_rev = if next.is_none() {
            pieces
                .iter()
                .position(|e| (e.end_3d - last_end).length() < close)
        } else {
            None
        };
        if let Some(i) = next {
            chain.push(pieces.swap_remove(i));
        } else if let Some(i) = next_rev {
            let mut e = pieces.swap_remove(i);
            std::mem::swap(&mut e.start_uv, &mut e.end_uv);
            std::mem::swap(&mut e.start_3d, &mut e.end_3d);
            e.forward = !e.forward;
            chain.push(e);
        } else {
            return None;
        }
    }
    ((chain.last()?.end_3d - start).length() < close).then_some(chain)
}

/// Interior point on a cylinder/cone lateral remainder face that carries
/// CURVED hole loops (the lens loops where another quadric crosses the wall).
///
/// The generic UV hole-avoidance fails for these — each lens is a single closed
/// edge whose start/end UV coincide, so it yields no point-in-polygon hole. This
/// instead samples the wall on a `(u, v)` grid (`u` over the full revolution,
/// `v` over the boundary's axial span) and returns the 3D point inside the
/// outline and out of every lens whose minimum distance to the hole loops and
/// the outline is largest: on the kept wall, well clear of its boundary.
/// Returns `None` if the surface evaluator or boundary v-range is unusable,
/// so the caller keeps the unset interior.
pub fn cylinder_cone_remainder_interior(
    remainder: &SplitSubFace,
    clearance: f64,
) -> Option<Point3> {
    // Every hole loop, sampled along its curve: a lens hole is one closed edge
    // whose start/end UV coincide, so its endpoint UVs bound nothing.
    let mut holes = Vec::new();
    for hole in &remainder.inner_wires {
        holes.push(loop_chords(&remainder.surface, hole, 48, edge_samples)?);
    }
    if holes.is_empty() {
        return None;
    }
    let hole_pts: Vec<Point3> = holes.iter().flat_map(|l| l.pts.iter().copied()).collect();
    let hole_chords: Vec<UvChord> = holes.into_iter().flat_map(|l| l.chords).collect();
    let hole_segs: Vec<UvSegment> = hole_chords.iter().map(|c| c.segment).collect();

    // Grid-search (u, v) for the wall point maximising the minimum 3D distance
    // to the hole loops and the outline, over the face's actual extent only,
    // accepting ONLY candidates on the face: out of every hole and inside the
    // outline where it closes, each by more than twice how far its curves
    // stray from the chords that stand for them. A point outside the sub-face
    // fed to classification would drop valid curved wall faces, so an
    // uncontained best is rejected. A strip too thin for the outline's chords
    // is searched again against finer ones.
    for per_edge in [16, 64, 256] {
        let outline = loop_chords(
            &remainder.surface,
            &remainder.outer_wire,
            per_edge,
            outline_samples,
        )?;
        // Angular (u) and axial (v) extent the boundary wire actually covers,
        // so a partial-arc face (a rounded-rect corner quarter-cylinder) is
        // searched only over its OWN span, not the full revolution. A
        // full-revolution wall covers the whole period and its samples span it.
        let (v_min, v_max) = outline.v_range;
        if !v_min.is_finite()
            || !v_max.is_finite()
            || (v_max - v_min) <= 0.0
            || outline.us.is_empty()
        {
            return None;
        }
        let (u_lo, u_span) = covered_u_interval(&outline.us);
        // An outline winding the axis bounds no region in the unwrapped
        // frame: only the box then holds the search in.
        let outer_chords: &[UvChord] = if outline.closes { &outline.chords } else { &[] };
        let outer_segs: Vec<UvSegment> = outer_chords.iter().map(|c| c.segment).collect();
        let clear =
            |u: f64, v: f64| stands_clear(hole_chords.iter().chain(outer_chords), u, v, clearance);
        let search = |n_u: u32, n_v: u32| -> Option<Point3> {
            let mut best: Option<(f64, Point3)> = None;
            for iu in 0..n_u {
                #[allow(clippy::cast_precision_loss)]
                let u = u_lo + u_span * f64::from(iu) / f64::from(n_u);
                for iv in 1..n_v {
                    #[allow(clippy::cast_precision_loss)]
                    let v = v_min + (v_max - v_min) * f64::from(iv) / f64::from(n_v);
                    if point_in_hole_loops_uv(&hole_segs, u, v)
                        || (!outer_segs.is_empty() && !point_in_hole_loops_uv(&outer_segs, u, v))
                        || !clear(u, v)
                    {
                        continue;
                    }
                    let Some(p) = remainder.surface.evaluate(u, v) else {
                        continue;
                    };
                    let min_d = hole_pts
                        .iter()
                        .chain(&outline.pts)
                        .map(|h| (*h - p).length())
                        .fold(f64::INFINITY, f64::min);
                    if best.is_none_or(|(bd, _)| min_d > bd) {
                        best = Some((min_d, p));
                    }
                }
            }
            best.map(|(_, p)| p)
        };
        // The standard density first; a thin kept strip or a close pair of
        // lens loops can leave nothing contained there, so one denser pass.
        if let Some(p) = search(48, 5).or_else(|| search(256, 17)) {
            return Some(p);
        }
        if !outline.closes {
            break;
        }
    }
    // No contained point even dense: the caller aborts the analytic split
    // rather than fall back to an uncontained generic interior point.
    None
}

/// A `(u, v)` segment, its lower-`u` end first.
type UvSegment = (f64, f64, f64, f64);

/// One chord of a loop sampled in an unwrapped `(u, v)` frame, with how far
/// its curve strays from it: the farthest of the curve's own samples at a
/// quarter, half and three quarters of the way between the chord's ends.
/// Past an inflection the curve crosses its chord near the middle, and the
/// quarter samples stand near its farthest.
struct UvChord {
    segment: UvSegment,
    stray: f64,
}

/// Whether `(u, v)` stands off every chord by twice its stray and
/// `clearance`, the caller's linear tolerance, so off a straight one too: a
/// point on a ruling is not inside the wall.
fn stands_clear<'a>(
    chords: impl IntoIterator<Item = &'a UvChord>,
    u: f64,
    v: f64,
    clearance: f64,
) -> bool {
    chords
        .into_iter()
        .all(|c| c.distance(u, v) > 2.0f64.madd(c.stray, clearance))
}

impl UvChord {
    /// The distance from `(u, v)`, moved by whole turns of `u` nearest the
    /// chord, to the chord.
    fn distance(&self, u: f64, v: f64) -> f64 {
        use std::f64::consts::TAU;
        let (au, av, bu, bv) = self.segment;
        let u = u + ((f64::midpoint(au, bu) - u) / TAU).round() * TAU;
        segment_distance_2d((u, v), (au, av), (bu, bv))
    }
}

/// A loop of edges sampled for a wall's interior search: its chords in one
/// unwrapped `(u, v)` frame, its 3D samples, the `u` of each sample, its `v`
/// range, and whether it closes in that frame (an outline winding the axis
/// does not). `None` when a sample does not project onto the surface.
struct LoopChords {
    chords: Vec<UvChord>,
    pts: Vec<Point3>,
    us: Vec<f64>,
    v_range: (f64, f64),
    closes: bool,
}

fn loop_chords(
    surface: &FaceSurface,
    edges: &[OrientedPCurveEdge],
    per_edge: usize,
    samples_of: fn(&OrientedPCurveEdge, usize) -> Vec<Point3>,
) -> Option<LoopChords> {
    use std::f64::consts::{PI, TAU};
    let ordered = |(au, av): (f64, f64), (bu, bv): (f64, f64)| {
        if au <= bu {
            (au, av, bu, bv)
        } else {
            (bu, bv, au, av)
        }
    };
    let mut out = LoopChords {
        chords: Vec::new(),
        pts: Vec::new(),
        us: Vec::new(),
        v_range: (f64::INFINITY, f64::NEG_INFINITY),
        closes: false,
    };
    let mut first: Option<(f64, f64)> = None;
    let mut prev: Option<(f64, f64)> = None;
    let lifted = super::super::pcurve_compute::surface_periods(surface)
        .0
        .is_some();
    for e in edges {
        // Four samples to a chord: the three between measure its stray.
        let mut uvs = Vec::with_capacity(4 * per_edge + 1);
        let pts = samples_of(e, 4 * per_edge);
        // Read along the edge ([`edge_uv_samples`]), each sample's own `u`
        // where the surface has no period of its own here.
        //
        // [`edge_uv_samples`]: super::super::pcurve_compute::edge_uv_samples
        let along: Vec<f64> = if lifted {
            super::super::pcurve_compute::edge_uv_samples(&e.curve_3d, surface, &pts)?
                .iter()
                .map(|q| q.x())
                .collect()
        } else {
            pts.iter()
                .map(|&p| surface.project_point(p).map(|(u, _)| u))
                .collect::<Option<_>>()?
        };
        // The edge moves by whole turns to meet the edge before at the
        // vertex they share, so a seam-crossing step is one continuous
        // segment; the containment test tries every turn, so a loop living
        // past the seam still closes.
        let shift = match (prev, along.first()) {
            (Some((pu, _)), Some(&u)) => ((pu - u) / TAU).round() * TAU,
            _ => 0.0,
        };
        for (k, p) in pts.into_iter().enumerate() {
            let (_, v) = surface.project_point(p)?;
            let u = if lifted {
                along[k] + shift
            } else {
                prev.map_or(along[k], |(pu, _)| {
                    pu + ((along[k] - pu + PI).rem_euclid(TAU) - PI)
                })
            };
            out.pts.push(p);
            out.us.push(u);
            out.v_range = (out.v_range.0.min(v), out.v_range.1.max(v));
            first.get_or_insert((u, v));
            if let Some(last) = prev
                && uvs.is_empty()
            {
                out.chords.push(UvChord {
                    segment: ordered(last, (u, v)),
                    stray: 0.0,
                });
            }
            uvs.push((u, v));
            prev = Some((u, v));
        }
        for w in uvs.windows(5).step_by(4) {
            let (a, b) = (w[0], w[4]);
            out.chords.push(UvChord {
                segment: ordered(a, b),
                stray: w[1..4]
                    .iter()
                    .map(|&m| segment_distance_2d(m, a, b))
                    .fold(0.0, f64::max),
            });
        }
    }
    let ((u0, v0), (u1, v1)) = first.zip(prev)?;
    out.closes = (u1 - u0).abs() < PI;
    if out.closes {
        out.chords.push(UvChord {
            segment: ordered((u1, v1), (u0, v0)),
            stray: 0.0,
        });
    }
    Some(out)
}

/// The distance from `p` to the segment `a`, `b`.
fn segment_distance_2d(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let len2 = dx.madd(dx, dy * dy);
    let t = if len2 > 0.0 {
        (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / len2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (p.0 - t.madd(dx, a.0)).hypot(p.1 - t.madd(dy, a.1))
}

/// Whether `(u, v)` lies inside the region bounded by the combined inner-loop
/// `(u, v)` segments — an even-odd vertical-ray test. Each segment is tested in
/// every 2π `u`-translate so a seam-wrapping lens loop is matched. A wall
/// interior point must be OUTSIDE every hole (this returns `false`) to lie in
/// the kept remainder region.
fn point_in_hole_loops_uv(hole_segs: &[(f64, f64, f64, f64)], u: f64, v: f64) -> bool {
    use std::f64::consts::TAU;
    let seg_u_min = hole_segs.iter().map(|s| s.0).fold(f64::INFINITY, f64::min);
    let seg_u_max = hole_segs
        .iter()
        .map(|s| s.2)
        .fold(f64::NEG_INFINITY, f64::max);
    if !seg_u_min.is_finite() {
        return false;
    }
    #[allow(clippy::cast_possible_truncation)]
    let k0 = ((seg_u_min - u) / TAU).floor() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let k1 = ((seg_u_max - u) / TAU).ceil() as i64;
    let mut crossings = 0u32;
    for k in k0..=k1 {
        #[allow(clippy::cast_precision_loss)]
        let uu = u + (k as f64) * TAU;
        for &(a_u, a_v, b_u, b_v) in hole_segs {
            if uu >= a_u && uu < b_u && (b_u - a_u) > 1e-15 {
                let t = (uu - a_u) / (b_u - a_u);
                if a_v + t * (b_v - a_v) > v {
                    crossings += 1;
                }
            }
        }
    }
    crossings % 2 == 1
}

/// Given angular samples (radians, any 2π window), return `(u_lo, u_span)` —
/// the contiguous interval the samples cover, computed as the complement of the
/// largest angular gap between consecutive sorted samples. A full revolution
/// returns `u_span ≈ TAU`; a partial arc returns its true (shorter) span.
fn covered_u_interval(u_samples: &[f64]) -> (f64, f64) {
    use std::f64::consts::TAU;
    let mut us: Vec<f64> = u_samples.iter().map(|u| u.rem_euclid(TAU)).collect();
    us.sort_by(f64::total_cmp);
    us.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    if us.len() < 2 {
        return (us.first().copied().unwrap_or(0.0), TAU);
    }
    // Largest gap between consecutive samples (including the wrap gap).
    let mut max_gap = us[0] + TAU - us[us.len() - 1]; // wrap-around gap
    let mut gap_after = us[us.len() - 1]; // the sample BEFORE the wrap gap
    for w in us.windows(2) {
        let gap = w[1] - w[0];
        if gap > max_gap {
            max_gap = gap;
            gap_after = w[0];
        }
    }
    // The covered interval starts just after the largest gap and spans the rest.
    let u_lo = (gap_after + max_gap).rem_euclid(TAU);
    (u_lo, TAU - max_gap)
}

/// Reorder and reverse boundary edges to form a closed chain.
#[allow(clippy::expect_used)]
pub(super) fn chain_boundary_edges(
    edges: Vec<OrientedPCurveEdge>,
    tol: f64,
) -> Vec<OrientedPCurveEdge> {
    if edges.len() < 2 {
        return edges;
    }
    let mut remaining: Vec<Option<OrientedPCurveEdge>> = edges.into_iter().map(Some).collect();
    let mut chain = Vec::with_capacity(remaining.len());
    chain.push(remaining[0].take().expect("first edge"));
    for _ in 0..remaining.len() {
        let tail = chain.last().expect("non-empty").end_3d;
        let mut best_idx = None;
        let mut best_reversed = false;
        let mut best_dist = f64::MAX;
        for (i, opt) in remaining.iter().enumerate() {
            let Some(e) = opt else { continue };
            let d_fwd = (tail - e.start_3d).length();
            if d_fwd < best_dist {
                best_dist = d_fwd;
                best_idx = Some(i);
                best_reversed = false;
            }
            let d_rev = (tail - e.end_3d).length();
            if d_rev < best_dist {
                best_dist = d_rev;
                best_idx = Some(i);
                best_reversed = true;
            }
        }
        if best_dist > tol * 100.0 {
            break;
        }
        if let Some(idx) = best_idx {
            let mut e = remaining[idx].take().expect("edge");
            if best_reversed {
                std::mem::swap(&mut e.start_uv, &mut e.end_uv);
                std::mem::swap(&mut e.start_3d, &mut e.end_3d);
                e.forward = !e.forward;
            }
            chain.push(e);
        }
    }
    for e in remaining.into_iter().flatten() {
        chain.push(e);
    }
    chain
}

/// Split a plane face with crossing section edges into 4 quadrant sub-faces.
///
/// The quadrants are bounded by straight edges from the crossing to the
/// sections' ends, so curved sections (the two lobes of a torus section
/// crossing at a node) are left to the general arrangement.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub(super) fn try_split_crossing_plane_face(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    frame: &PlaneFrame,
    tol: &brepkit_math::tolerance::Tolerance,
) -> Option<Vec<SplitSubFace>> {
    if !sections
        .iter()
        .all(|s| super::edge_curve_is_straight(&s.curve_3d))
    {
        return None;
    }
    let cross_3d;
    let section_endpoints: Vec<Point3>;

    if sections.len() == 2 {
        let (s0, s1) = (&sections[0], &sections[1]);
        let d0 = s0.end - s0.start;
        let d1 = s1.end - s1.start;
        if d0.length() < tol.linear || d1.length() < tol.linear {
            return None;
        }
        let normal = d0.cross(d1);
        let ptol = d0.length() * d1.length() * tol.linear;
        if normal.x().abs() < ptol && normal.y().abs() < ptol && normal.z().abs() < ptol {
            return None;
        }
        let d = s1.start - s0.start;
        let ax = normal.x().abs();
        let ay = normal.y().abs();
        let az = normal.z().abs();
        #[allow(clippy::similar_names)]
        let t0 = if az >= ax && az >= ay {
            let det = d0.x().madd(d1.y(), -(d0.y() * d1.x()));
            if det.abs() < ptol {
                return None;
            }
            d.x().madd(d1.y(), -(d.y() * d1.x())) / det
        } else if ay >= ax {
            let det = d0.x().madd(d1.z(), -(d0.z() * d1.x()));
            if det.abs() < ptol {
                return None;
            }
            d.x().madd(d1.z(), -(d.z() * d1.x())) / det
        } else {
            let det = d0.y().madd(d1.z(), -(d0.z() * d1.y()));
            if det.abs() < ptol {
                return None;
            }
            d.y().madd(d1.z(), -(d.z() * d1.y())) / det
        };
        cross_3d = s0.start + d0 * t0;
        let t1 = (cross_3d - s1.start).dot(d1) / d1.dot(d1);
        // The infinite lines must meet within both segments (endpoints allowed).
        if !(-0.01..=1.01).contains(&t0) || !(-0.01..=1.01).contains(&t1) {
            return None;
        }
        let mid = |t: f64| (0.01..=0.99).contains(&t);
        section_endpoints = if mid(t0) && mid(t1) {
            // X-crossing: both sections split mid-way → 4 regions.
            vec![s0.start, s0.end, s1.start, s1.end]
        } else if mid(t1) {
            // T-junction: s0's endpoint lands mid-way on s1 → 3 regions.
            // `cross_3d` is that endpoint; keep s0's far end + s1's two ends.
            let s0_far = if t0 < 0.5 { s0.end } else { s0.start };
            vec![s0_far, s1.start, s1.end]
        } else if mid(t0) {
            let s1_far = if t1 < 0.5 { s1.end } else { s1.start };
            vec![s1_far, s0.start, s0.end]
        } else {
            // L-junction (shared endpoint) or no interior crossing — no split.
            return None;
        };
    } else if sections.len() == 4 {
        let all_pts: Vec<Point3> = sections.iter().flat_map(|s| [s.start, s.end]).collect();
        let mut common = None;
        for &pt in &all_pts {
            let count = all_pts
                .iter()
                .filter(|&&o| (o - pt).length() < tol.linear * 10.0)
                .count();
            if count >= 4 {
                common = Some(pt);
                break;
            }
        }
        let cp = common?;
        cross_3d = cp;
        section_endpoints = all_pts
            .into_iter()
            .filter(|&pt| (pt - cp).length() > tol.linear * 10.0)
            .collect();
        if section_endpoints.len() != 4 {
            return None;
        }
        let dirs: Vec<_> = sections
            .iter()
            .map(|s| {
                let other = if (s.start - cp).length() < tol.linear * 10.0 {
                    s.end
                } else {
                    s.start
                };
                let d = other - cp;
                let l = d.length();
                if l > 1e-12 { d * (1.0 / l) } else { d }
            })
            .collect();
        let mut matched = [false; 4];
        let mut groups = 0u32;
        for i in 0..4 {
            if matched[i] {
                continue;
            }
            for j in (i + 1)..4 {
                if !matched[j] && dirs[i].dot(dirs[j]) < -0.9 {
                    matched[i] = true;
                    matched[j] = true;
                    groups += 1;
                    break;
                }
            }
        }
        if groups != 2 {
            return None;
        }
    } else {
        return None;
    }

    // Verify the crossing point is in the face INTERIOR (not on a boundary edge).
    // For fuse, sections meet at a boundary vertex — splitting would be wrong.
    let on_boundary = boundary_edges.iter().any(|e| {
        let to_pt = cross_3d - e.start_3d;
        let edge_dir = e.end_3d - e.start_3d;
        let edge_len = edge_dir.length();
        if edge_len < tol.linear {
            return (cross_3d - e.start_3d).length() < tol.linear;
        }
        let t = to_pt.dot(edge_dir) / (edge_len * edge_len);
        if !(-0.01..=1.01).contains(&t) {
            return false;
        }
        let closest = e.start_3d + edge_dir * t.clamp(0.0, 1.0);
        (cross_3d - closest).length() < tol.linear * 10.0
    });
    if on_boundary {
        return None;
    }

    let split_boundary = split_boundary_edges_at_3d_points(
        boundary_edges.to_vec(),
        &section_endpoints,
        Some(frame),
        surface,
        tol.linear,
    );
    let split_boundary = chain_boundary_edges(split_boundary, tol.linear);
    let find_idx = |pt: Point3| -> Option<usize> {
        split_boundary
            .iter()
            .position(|e| (e.start_3d - pt).length() < tol.linear * 100.0)
    };
    let mut section_indices = Vec::with_capacity(4);
    for &pt in &section_endpoints {
        section_indices.push(find_idx(pt)?);
    }
    section_indices.sort_unstable();
    section_indices.dedup();
    if section_indices.len() != section_endpoints.len() || section_indices.len() < 3 {
        return None;
    }

    let n = split_boundary.len();
    let make_edge = |start: Point3, end: Point3| -> OrientedPCurveEdge {
        use brepkit_math::curves2d::{Curve2D, Line2D};
        use brepkit_math::vec::Vec2;
        let su = frame.project(start);
        let eu = frame.project(end);
        let dir = eu - su;
        let len = dir.length();
        let direction = if len > 1e-12 {
            Vec2::new(dir.x() / len, dir.y() / len)
        } else {
            Vec2::new(1.0, 0.0)
        };
        #[allow(clippy::expect_used)]
        let pcurve = Curve2D::Line(
            Line2D::new(su, direction)
                .or_else(|_| Line2D::new(su, Vec2::new(1.0, 0.0)))
                .expect("unit direction"),
        );
        OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve,
            start_uv: su,
            end_uv: eu,
            start_3d: start,
            end_3d: end,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        }
    };

    let n_regions = section_indices.len();
    let mut result = Vec::new();
    for qi in 0..n_regions {
        let arc_start = section_indices[qi];
        let arc_end = section_indices[(qi + 1) % n_regions];
        let mut wire = Vec::new();
        let mut idx = arc_start;
        loop {
            wire.push(split_boundary[idx].clone());
            idx = (idx + 1) % n;
            if idx == arc_end || wire.len() > n {
                break;
            }
        }
        wire.push(make_edge(split_boundary[arc_end].start_3d, cross_3d));
        wire.push(make_edge(cross_3d, split_boundary[arc_start].start_3d));
        let wn = wire.len() as f64;
        let sum = wire.iter().fold(Point3::new(0.0, 0.0, 0.0), |acc, e| {
            acc + (e.start_3d - Point3::new(0.0, 0.0, 0.0))
        });
        result.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(Point3::new(sum.x() / wn, sum.y() / wn, sum.z() / wn)),
        });
    }
    Some(result)
}

/// Split a planar DISC face (outer boundary is a single closed circle) that is
/// cut by one or more straight-line chord sections, into its remnant regions.
///
/// The generic planar arrangement (`split_plane_face_by_arrangement`) represents
/// every boundary curve by its CHORD for crossing detection and its half-edge
/// turn angle. A disc whose boundary is split by chords into a MAJOR arc (> π)
/// has that arc's chord cut deep across the disc — spuriously crossing the very
/// section chords it should be disjoint from, and carrying a turn angle far from
/// the true tangent. The greedy wire builder likewise mis-traces or drops the
/// face. Both leave the disc's remnant (a cap disc minus a corner bite, or a
/// pocket-floor disc) unpaired and dropped.
///
/// This handles the disc natively: it builds the arrangement of the analytic
/// circle plus the chords, representing circle arcs by their angular span (no
/// chord approximation), traces the minimal faces with a tangent-aware turn
/// rule, drops the unbounded face, and emits each interior region as a
/// [`SplitSubFace`] with the true `Circle`/`Line` geometry and a classification
/// seed. Returns `None` (defer to the existing paths) unless the boundary is a
/// pure circle and every section is a chord — a tight gate that never fires on
/// mixed line/arc boundaries (rounded-rect walls, sectors).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(super) fn try_split_disk_by_chords(
    surface: &FaceSurface,
    boundary_edges: &[OrientedPCurveEdge],
    sections: &[SectionEdge],
    rank: Rank,
    reversed: bool,
    face_id: FaceId,
    frame: &PlaneFrame,
    tol: f64,
) -> Option<Vec<SplitSubFace>> {
    use brepkit_math::curves::Circle3D;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use std::collections::{HashMap, HashSet};
    use std::f64::consts::{PI, TAU};

    use crate::builder::classify_2d::{sample_interior_point, signed_area_2d};
    use crate::builder::pcurve_compute::compute_pcurve_on_surface;

    // A traced sub-edge: straight chord piece, or a circle arc gap (always
    // stored CCW from `lo` to `hi`; the reverse half-edge traverses it CW).
    enum Kind {
        Line,
        Arc { lo: f64, hi: f64 },
    }
    struct Sub {
        a: (i64, i64),
        b: (i64, i64),
        kind: Kind,
    }
    // Directed half-edges carry the outgoing tangent angle at `from` and the
    // incoming tangent angle at `to`; for arcs these differ (the tangent
    // rotates along the arc).
    struct He {
        from: (i64, i64),
        to: (i64, i64),
        out_ang: f64,
        in_ang: f64,
        kind: HeKind,
    }
    enum HeKind {
        Line,
        ArcCcw { lo: f64, hi: f64 },
        ArcCw { lo: f64, hi: f64 },
    }

    if !matches!(surface, FaceSurface::Plane { .. }) {
        return None;
    }

    // Gate 1: the whole outer boundary lies on ONE circle (a disc). Any Line /
    // ellipse / NURBS boundary edge means a sector or rounded shape — defer.
    let mut circle: Option<Circle3D> = None;
    for e in boundary_edges {
        let EdgeCurve::Circle(c) = &e.curve_3d else {
            return None;
        };
        match &circle {
            None => circle = Some(c.clone()),
            Some(c0) => {
                if (c0.center() - c.center()).length() > tol * 100.0
                    || (c0.radius() - c.radius()).abs() > tol * 100.0
                {
                    return None;
                }
            }
        }
    }
    let circle = circle?;
    let r = circle.radius();
    if r <= tol {
        return None;
    }

    // Gate 2: every section is a straight chord.
    if sections.is_empty()
        || sections
            .iter()
            .any(|s| !matches!(s.curve_3d, EdgeCurve::Line))
    {
        return None;
    }

    // Frame-space circle: aligned so its parameter angle equals the UV angle
    // around the projected centre (the frame is an isometry on the plane, so
    // the circle projects to a circle of the same radius). `aligned_rev` winds
    // the opposite way, used to reconstruct a CW-traversed arc as a forward
    // trimmed edge.
    let center3d = circle.center();
    let cu = frame.project(center3d);
    let ux = frame.u_axis();
    let vy = frame.v_axis();
    let aligned = Circle3D::with_axes(center3d, ux.cross(vy), r, ux, vy).ok()?;
    let aligned_rev =
        Circle3D::with_axes(center3d, (vy * -1.0).cross(ux), r, ux, vy * -1.0).ok()?;

    // Chords in UV; drop degenerate ones.
    let chords: Vec<(Point2, Point2)> = sections
        .iter()
        .map(|s| (frame.project(s.start), frame.project(s.end)))
        .filter(|(a, b)| (*a - *b).length() > tol)
        .collect();
    if chords.is_empty() {
        return None;
    }

    let qs = 1.0 / tol.max(1e-12);
    let qkey =
        |p: Point2| -> (i64, i64) { ((p.x() * qs).round() as i64, (p.y() * qs).round() as i64) };
    let mut vpos: HashMap<(i64, i64), Point2> = HashMap::new();
    let reg = |p: Point2, m: &mut HashMap<(i64, i64), Point2>| -> (i64, i64) {
        let k = qkey(p);
        m.entry(k).or_insert(p);
        k
    };

    // Proper/T crossing param of segment a->b with segment c->d (endpoints ok).
    let seg_param = |a: Point2, b: Point2, c: Point2, d: Point2| -> Option<f64> {
        let rr = b - a;
        let ss = d - c;
        let denom = rr.x().madd(ss.y(), -(rr.y() * ss.x()));
        if denom.abs() < 1e-12 {
            return None;
        }
        let ac = c - a;
        let t = ac.x().madd(ss.y(), -(ac.y() * ss.x())) / denom;
        let u = ac.x().madd(rr.y(), -(ac.y() * rr.x())) / denom;
        let unit = -1e-9..=1.0 + 1e-9;
        (unit.contains(&t) && unit.contains(&u)).then(|| t.clamp(0.0, 1.0))
    };

    // UV line×circle crossings (points on the circle within the segment).
    let line_circle = |a: Point2, b: Point2| -> Vec<Point2> {
        let d = b - a;
        let f = a - cu;
        let aa = d.dot(d);
        if aa < 1e-18 {
            return Vec::new();
        }
        let bb = 2.0 * f.dot(d);
        let cc = f.dot(f) - r * r;
        let disc = bb.madd(bb, -(4.0 * aa * cc));
        if disc < 0.0 {
            return Vec::new();
        }
        let sq = disc.sqrt();
        let mut out = Vec::new();
        for s in [(-bb - sq) / (2.0 * aa), (-bb + sq) / (2.0 * aa)] {
            if (-1e-9..=1.0 + 1e-9).contains(&s) {
                let sc = s.clamp(0.0, 1.0);
                out.push(Point2::new(a.x() + d.x() * sc, a.y() + d.y() * sc));
            }
        }
        out
    };

    let mut subs: Vec<Sub> = Vec::new();

    // Chord sub-segments: split each chord at every crossing (chord×chord and
    // chord×circle), keep the pieces whose midpoint lies inside the disc.
    let on_disc = |p: Point2| -> bool { (p - cu).length() <= r + tol * 10.0 };
    for (i, &(a, b)) in chords.iter().enumerate() {
        let d = b - a;
        let len = d.length();
        if len < tol {
            continue;
        }
        let mut breaks: Vec<f64> = vec![0.0, 1.0];
        for (j, &(c, e)) in chords.iter().enumerate() {
            if i == j {
                continue;
            }
            if let Some(t) = seg_param(a, b, c, e)
                && t > 1e-9
                && t < 1.0 - 1e-9
            {
                breaks.push(t);
            }
        }
        for p in line_circle(a, b) {
            let t = ((p - a).dot(d) / (len * len)).clamp(0.0, 1.0);
            breaks.push(t);
        }
        breaks.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
        breaks.dedup_by(|x, y| (*x - *y).abs() < 1e-9);
        for w in breaks.windows(2) {
            let (t0, t1) = (w[0], w[1]);
            if (t1 - t0) * len < tol {
                continue;
            }
            let p0 = Point2::new(a.x() + d.x() * t0, a.y() + d.y() * t0);
            let p1 = Point2::new(a.x() + d.x() * t1, a.y() + d.y() * t1);
            let mid = Point2::new((p0.x() + p1.x()) * 0.5, (p0.y() + p1.y()) * 0.5);
            if !on_disc(mid) {
                continue;
            }
            let ka = reg(p0, &mut vpos);
            let kb = reg(p1, &mut vpos);
            if ka != kb {
                subs.push(Sub {
                    a: ka,
                    b: kb,
                    kind: Kind::Line,
                });
            }
        }
    }

    // Circle nodes: every registered vertex lying on the circle. Consecutive
    // nodes (by angle, with wrap) bound one gap arc — no node lies inside a gap.
    let mut nodes: Vec<((i64, i64), f64)> = vpos
        .iter()
        .filter_map(|(k, p)| {
            let dv = *p - cu;
            let dist = dv.length();
            ((dist - r).abs() <= tol * 100.0).then(|| (*k, dv.y().atan2(dv.x()).rem_euclid(TAU)))
        })
        .collect();
    nodes.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    nodes.dedup_by(|a, b| (a.1 - b.1).abs() < 1e-9 || a.0 == b.0);
    if nodes.len() < 2 {
        return None;
    }

    // A minor-arc gap whose two endpoints are ALSO joined directly by a chord
    // (Line sub) forms a co-endpoint lens (a thin crescent: arc + chord sharing
    // both vertices). `merge_duplicate_edges` keys edges by endpoint pair alone,
    // so it would collapse the arc and chord into one edge and degenerate the
    // lens face (and, where the arc is a shared rim, fold in the adjacent face's
    // copies too). Splitting the arc at its angular midpoint adds an interior
    // on-circle vertex that breaks the shared-endpoint collision;
    // `split_arc_edges_at_collinear_vertices` then propagates the identical cut
    // to the coincident rim arc on the neighbouring (e.g. cylinder-wall) face,
    // keeping the shared rim consistent on both sides. Restricted to minor arcs
    // (< π): a crescent lens is always minor, while a semicircle/major-arc
    // partition (a diameter cut's half-discs, a corner bite's major remnant) is
    // a calibrated shape that carries its own interior vertices — left untouched.
    let mut chord_pairs: HashSet<((i64, i64), (i64, i64))> = HashSet::new();
    for s in &subs {
        if matches!(s.kind, Kind::Line) {
            chord_pairs.insert(if s.a <= s.b { (s.a, s.b) } else { (s.b, s.a) });
        }
    }

    let node_count = nodes.len();
    for idx in 0..node_count {
        let (k_lo, lo) = nodes[idx];
        let (k_hi, hi_raw) = nodes[(idx + 1) % node_count];
        let hi = if idx + 1 == node_count {
            hi_raw + TAU
        } else {
            hi_raw
        };
        if hi - lo < 1e-9 {
            continue;
        }
        let pair = if k_lo <= k_hi {
            (k_lo, k_hi)
        } else {
            (k_hi, k_lo)
        };
        if hi - lo < PI - 1e-6 && chord_pairs.contains(&pair) {
            let mid = 0.5 * (lo + hi);
            let mid_pt = Point2::new(cu.x() + r * mid.cos(), cu.y() + r * mid.sin());
            let before = vpos.len();
            let km = reg(mid_pt, &mut vpos);
            // Split only when the midpoint is a genuinely NEW on-circle vertex.
            // `reg` returns an EXISTING key on a quantization collision (e.g. a
            // chord-interior crossing sharing mid_pt's cell); that vertex is not
            // on this arc, so reusing it would break the `Arc { lo, hi }`
            // invariant (endpoint `a` at angle `lo`, `b` at `hi`) and miscompute
            // DCEL tangents. Defer to the whole arc in that rare case — the lens
            // stays a bigon (safe, never miswound), not degenerate geometry.
            if vpos.len() > before {
                subs.push(Sub {
                    a: k_lo,
                    b: km,
                    kind: Kind::Arc { lo, hi: mid },
                });
                subs.push(Sub {
                    a: km,
                    b: k_hi,
                    kind: Kind::Arc { lo: mid, hi },
                });
                continue;
            }
        }
        subs.push(Sub {
            a: k_lo,
            b: k_hi,
            kind: Kind::Arc { lo, hi },
        });
    }

    if subs.len() < 2 {
        return None;
    }

    // Reject a dangling interior chord endpoint (degree < 2 at a non-circle
    // vertex): a lone chord ending inside the disc does not partition it, and
    // its pendant would trace an out-and-back slit. The target cases (corner
    // bite: two chords meeting at an interior vertex; diametral cut) have no
    // such danglers.
    let on_circle = |k: (i64, i64)| -> bool {
        vpos.get(&k)
            .is_some_and(|p| ((*p - cu).length() - r).abs() <= tol * 100.0)
    };
    let mut degree: HashMap<(i64, i64), usize> = HashMap::new();
    for s in &subs {
        *degree.entry(s.a).or_insert(0) += 1;
        *degree.entry(s.b).or_insert(0) += 1;
    }
    if degree.iter().any(|(k, &deg)| deg < 2 && !on_circle(*k)) {
        return None;
    }

    // Directed half-edges: index 2k forward (a->b), 2k+1 reverse (b->a).
    let dir_angle = |from: (i64, i64), to: (i64, i64)| -> f64 {
        let a = vpos[&from];
        let b = vpos[&to];
        (b.y() - a.y()).atan2(b.x() - a.x())
    };
    let mut halfs: Vec<He> = Vec::with_capacity(subs.len() * 2);
    for s in &subs {
        match s.kind {
            Kind::Line => {
                let fa = dir_angle(s.a, s.b);
                halfs.push(He {
                    from: s.a,
                    to: s.b,
                    out_ang: fa,
                    in_ang: fa,
                    kind: HeKind::Line,
                });
                let ra = dir_angle(s.b, s.a);
                halfs.push(He {
                    from: s.b,
                    to: s.a,
                    out_ang: ra,
                    in_ang: ra,
                    kind: HeKind::Line,
                });
            }
            Kind::Arc { lo, hi } => {
                // a is the node at `lo`, b at `hi`.
                halfs.push(He {
                    from: s.a,
                    to: s.b,
                    out_ang: lo + PI * 0.5,
                    in_ang: hi + PI * 0.5,
                    kind: HeKind::ArcCcw { lo, hi },
                });
                halfs.push(He {
                    from: s.b,
                    to: s.a,
                    out_ang: hi - PI * 0.5,
                    in_ang: lo - PI * 0.5,
                    kind: HeKind::ArcCw { lo, hi },
                });
            }
        }
    }

    let mut out_at: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (hi, h) in halfs.iter().enumerate() {
        out_at.entry(h.from).or_default().push(hi);
    }

    // Trace minimal faces: from each unused half-edge, at each arrival pick the
    // next outgoing half-edge minimizing the CCW turn from the reverse of the
    // arriving tangent (hug left = minimal CCW-bounded face).
    let mut used = vec![false; halfs.len()];
    let mut faces: Vec<Vec<usize>> = Vec::new();
    for start in 0..halfs.len() {
        if used[start] {
            continue;
        }
        let mut face: Vec<usize> = Vec::new();
        let mut cur = start;
        let mut ok = true;
        loop {
            if used[cur] {
                ok = cur == start && !face.is_empty();
                break;
            }
            used[cur] = true;
            face.push(cur);
            let arrive_to = halfs[cur].to;
            if arrive_to == halfs[start].from && !face.is_empty() {
                break;
            }
            let back_angle = (halfs[cur].in_ang + PI).rem_euclid(TAU);
            let twin = cur ^ 1;
            let Some(cands) = out_at.get(&arrive_to) else {
                ok = false;
                break;
            };
            let mut best: Option<usize> = None;
            let mut best_off = f64::MAX;
            for &c in cands {
                if used[c] || c == twin {
                    continue;
                }
                let off = (halfs[c].out_ang - back_angle).rem_euclid(TAU);
                if off < best_off {
                    best_off = off;
                    best = Some(c);
                }
            }
            let next = best.or_else(|| cands.iter().copied().find(|&c| !used[c] && c == twin));
            let Some(next) = next else {
                ok = false;
                break;
            };
            if next == start {
                break;
            }
            cur = next;
            if face.len() > halfs.len() {
                ok = false;
                break;
            }
        }
        if ok && face.len() >= 2 {
            faces.push(face);
        }
    }
    if faces.len() < 2 {
        return None;
    }

    // Sampled UV polygon of a traced face (arcs densified) for area + seed.
    let arc_pt =
        |phi: f64| -> Point2 { Point2::new(cu.x() + r * phi.cos(), cu.y() + r * phi.sin()) };
    let face_poly = |face: &[usize]| -> Vec<Point2> {
        let mut pts = Vec::with_capacity(face.len() * 4);
        for &h in face {
            let he = &halfs[h];
            pts.push(vpos[&he.from]);
            match he.kind {
                HeKind::Line => {}
                HeKind::ArcCcw { lo, hi } => {
                    for k in 1..8 {
                        pts.push(arc_pt(lo + (hi - lo) * f64::from(k) / 8.0));
                    }
                }
                HeKind::ArcCw { lo, hi } => {
                    for k in 1..8 {
                        pts.push(arc_pt(hi + (lo - hi) * f64::from(k) / 8.0));
                    }
                }
            }
        }
        pts
    };
    let face_area = |face: &[usize]| -> f64 { signed_area_2d(&face_poly(face)) };

    let outer_idx = (0..faces.len()).max_by(|&a, &b| {
        face_area(&faces[a])
            .abs()
            .partial_cmp(&face_area(&faces[b]).abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    })?;
    let outer_area = face_area(&faces[outer_idx]).abs();
    if outer_area < tol * tol {
        return None;
    }

    // A clean tiling: the interior faces' areas sum to the unbounded face's
    // area. A mistrace (double-covered or dropped region) fails this — defer.
    let interior: Vec<usize> = (0..faces.len())
        .filter(|&i| i != outer_idx && face_area(&faces[i]).abs() > tol * tol)
        .collect();
    if interior.is_empty() {
        return None;
    }
    let interior_sum: f64 = interior.iter().map(|&i| face_area(&faces[i]).abs()).sum();
    if (interior_sum - outer_area).abs() > outer_area.madd(1e-4, tol * tol) {
        return None;
    }

    // Reconstruct one directed half-edge as a true Line / trimmed-arc edge.
    let mk_edge = |h: usize| -> Option<OrientedPCurveEdge> {
        let he = &halfs[h];
        let su = vpos[&he.from];
        let eu = vpos[&he.to];
        match he.kind {
            HeKind::Line => {
                let dir = eu - su;
                let len = dir.length();
                let direction = if len > 1e-12 {
                    Vec2::new(dir.x() / len, dir.y() / len)
                } else {
                    Vec2::new(1.0, 0.0)
                };
                let pcurve = Curve2D::Line(
                    Line2D::new(su, direction)
                        .or_else(|_| Line2D::new(su, Vec2::new(1.0, 0.0)))
                        .ok()?,
                );
                Some(OrientedPCurveEdge {
                    curve_3d: EdgeCurve::Line,
                    pcurve,
                    start_uv: su,
                    end_uv: eu,
                    start_3d: frame.evaluate(su.x(), su.y()),
                    end_3d: frame.evaluate(eu.x(), eu.y()),
                    forward: true,
                    source_edge_idx: None,
                    pave_block_id: None,
                })
            }
            HeKind::ArcCcw { lo, hi } | HeKind::ArcCw { lo, hi } => {
                // ArcCcw traverses lo->hi (from=lo node), ArcCw hi->lo (from=hi
                // node). `aligned` traces CCW; `aligned_rev` traces CW — either
                // way the trimmed span is the gap, oriented from->to.
                let ccw = matches!(he.kind, HeKind::ArcCcw { .. });
                let (from_phi, to_phi) = if ccw { (lo, hi) } else { (hi, lo) };
                let s3 = aligned.evaluate(from_phi);
                let e3 = aligned.evaluate(to_phi);
                let curve = if ccw {
                    EdgeCurve::Circle(aligned.clone())
                } else {
                    EdgeCurve::Circle(aligned_rev.clone())
                };
                let pcurve = compute_pcurve_on_surface(&curve, s3, e3, surface, &[], Some(frame));
                Some(OrientedPCurveEdge {
                    curve_3d: curve,
                    pcurve,
                    start_uv: frame.project(s3),
                    end_uv: frame.project(e3),
                    start_3d: s3,
                    end_3d: e3,
                    forward: true,
                    source_edge_idx: None,
                    pave_block_id: None,
                })
            }
        }
    };

    let mut result = Vec::with_capacity(interior.len());
    for &fi in &interior {
        let face = &faces[fi];
        let poly = face_poly(face);
        let seed = sample_interior_point(&poly);
        // Normalize to CCW (positive area). Reverse via twin half-edges so each
        // arc re-derives its own orientation rather than swapping endpoints
        // (which would flip an arc to its complement).
        let ordered: Vec<usize> = if signed_area_2d(&poly) >= 0.0 {
            face.clone()
        } else {
            face.iter().rev().map(|&h| h ^ 1).collect()
        };
        let mut wire = Vec::with_capacity(ordered.len());
        for h in ordered {
            wire.push(mk_edge(h)?);
        }
        result.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire: wire,
            inner_wires: Vec::new(),
            reversed,
            parent: face_id,
            rank,
            precomputed_interior: Some(frame.evaluate(seed.x(), seed.y())),
        });
    }
    (!result.is_empty()).then_some(result)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::{
        ChordOutline, FaceId, OrientedPCurveEdge, PlaneFrame, SectionEdge, SplitSubFace, UvChord,
        arc_covers_segment, between_loop_and_holes, curved_loop_interior,
        cylinder_cone_remainder_interior, loop_chords, loop_crosses_hole, loop_winds_cylinder,
        outline_samples, point_in_hole_loops_uv, segment_distance_2d, stands_clear,
    };
    use brepkit_math::curves::Circle3D;
    use brepkit_math::curves2d::{Curve2D, Line2D};
    use brepkit_math::madd::Madd;
    use brepkit_math::surfaces::CylindricalSurface;
    use brepkit_math::vec::{Point2, Point3, Vec2, Vec3};
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::face::FaceSurface;
    use std::f64::consts::{PI, TAU};

    fn dummy_pcurve() -> Curve2D {
        Curve2D::Line(Line2D::new(Point2::new(0.0, 0.0), Vec2::new(1.0, 0.0)).unwrap())
    }

    fn wall_edge(
        curve_3d: EdgeCurve,
        start_3d: Point3,
        end_3d: Point3,
        forward: bool,
    ) -> OrientedPCurveEdge {
        OrientedPCurveEdge {
            curve_3d,
            pcurve: dummy_pcurve(),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(0.0, 0.0),
            start_3d,
            end_3d,
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        }
    }

    /// The ellipse where the plane z = `height` + x meets the unit cylinder
    /// about z, starting at (1, 0, `height` + 1).
    fn slanted_rim(height: f64) -> brepkit_math::curves::Ellipse3D {
        let slant = std::f64::consts::SQRT_2;
        brepkit_math::curves::Ellipse3D::with_axes(
            Point3::new(0.0, 0.0, height),
            Vec3::new(-1.0, 0.0, 1.0) * (1.0 / slant),
            slant,
            1.0,
            Vec3::new(1.0, 0.0, 1.0) * (1.0 / slant),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap()
    }

    /// A straight chord, a ruling at u = 1, has no stray: a point on it is
    /// not clear of it, one 1e-6 off is. A curved chord straying 0.01 needs
    /// a point more than 0.02 off it.
    #[test]
    fn a_point_on_a_straight_chord_is_not_clear_of_it() {
        let ruling = UvChord {
            segment: (1.0, 0.0, 1.0, 10.0),
            stray: 0.0,
        };
        assert!(!stands_clear([&ruling], 1.0, 5.0, 1e-7));
        assert!(stands_clear([&ruling], 1.0 + 1e-6, 5.0, 1e-7));
        let arc = UvChord {
            segment: (0.0, 0.0, 1.0, 0.0),
            stray: 0.01,
        };
        assert!(!stands_clear([&arc], 0.5, 0.015, 1e-7));
        assert!(stands_clear([&arc], 0.5, 0.025, 1e-7));
    }

    /// The rim where the plane z = 2 + x meets the unit cylinder, seamed at
    /// u = 1.369446786 so that a chord of 16 to the turn centres on the
    /// inflection at u = 3pi/2, where the rim crosses the chord near its
    /// middle. Twice each chord's stray covers how far its curve strays from
    /// it, read at 32 points along each.
    #[test]
    fn a_wall_chords_stray_covers_its_curve() {
        use std::f64::consts::PI;
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let seam = 1.369_446_786_f64;
        let start = Point3::new(seam.cos(), seam.sin(), 2.0 + seam.cos());
        let rim = [wall_edge(
            EdgeCurve::Ellipse(slanted_rim(2.0)),
            start,
            start,
            true,
        )];
        let chords = loop_chords(&surface, &rim, 16, outline_samples).unwrap();
        let fine: Vec<(f64, f64)> = outline_samples(&rim[0], 16 * 32)
            .into_iter()
            .map(|p| surface.project_point(p).unwrap())
            .collect();
        let mut prev = fine[0].0;
        let fine: Vec<(f64, f64)> = fine
            .into_iter()
            .map(|(u, v)| {
                prev += (u - prev + PI).rem_euclid(2.0 * PI) - PI;
                (prev, v)
            })
            .collect();
        for (k, c) in chords.chords.iter().take(16).enumerate() {
            let (au, av, bu, bv) = c.segment;
            let off = fine[32 * k..=32 * (k + 1)]
                .iter()
                .map(|&p| segment_distance_2d(p, (au, av), (bu, bv)))
                .fold(0.0, f64::max);
            assert!(
                2.0 * c.stray >= off,
                "chord {k}: stray {} for {off}",
                c.stray
            );
        }
    }

    /// The unit cylinder's wall from u = 1 to 1.2 and z = 0 to 10, its sides
    /// straight rulings, with a lens hole 9 tall and 0.16 wide down its
    /// middle: the search finds a point between the lens and a side, off both
    /// rulings.
    #[test]
    fn a_narrow_patch_point_stands_off_its_rulings() {
        use brepkit_math::curves::Ellipse3D;
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let at = |a: f64, z: f64| Point3::new(a.cos(), a.sin(), z);
        let rim = |z: f64| {
            Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, z),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap()
        };
        let mid = 1.1_f64;
        let lens = Ellipse3D::with_axes(
            at(mid, 5.0),
            Vec3::new(mid.cos(), mid.sin(), 0.0),
            4.5,
            0.08,
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(-mid.sin(), mid.cos(), 0.0),
        )
        .unwrap();
        let lens_start = lens.evaluate(0.0);
        let patch = SplitSubFace {
            surface,
            outer_wire: vec![
                wall_edge(
                    EdgeCurve::Circle(rim(0.0)),
                    at(1.0, 0.0),
                    at(1.2, 0.0),
                    true,
                ),
                wall_edge(EdgeCurve::Line, at(1.2, 0.0), at(1.2, 10.0), true),
                wall_edge(
                    EdgeCurve::Circle(rim(10.0)),
                    at(1.2, 10.0),
                    at(1.0, 10.0),
                    false,
                ),
                wall_edge(EdgeCurve::Line, at(1.0, 10.0), at(1.0, 0.0), true),
            ],
            inner_wires: vec![vec![wall_edge(
                EdgeCurve::Ellipse(lens),
                lens_start,
                lens_start,
                true,
            )]],
            reversed: false,
            parent: dummy_face_id(),
            rank: crate::ds::Rank::A,
            precomputed_interior: None,
        };
        let p = cylinder_cone_remainder_interior(&patch, 1e-7).expect("a point on the patch");
        let a = p.y().atan2(p.x());
        assert!(a > 1.0 + 1e-7 && a < 1.2 - 1e-7, "{p:?} at angle {a}");
        assert!(p.z() > 0.0 && p.z() < 10.0, "{p:?}");
    }

    /// The unit cylinder's wall between its rims at z = 0 and 1e-7, with a lens
    /// hole of radius 1e-8 about (0, 1, 5e-8). At a tolerance of 1e-11 the
    /// search finds a point on the band; at 1e-7 no point stands that far off
    /// both rims, and it finds none.
    #[test]
    fn a_remainder_point_on_a_thin_band_honours_the_tolerance() {
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let rim = |z: f64| {
            Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, z),
                Vec3::new(0.0, 0.0, 1.0),
                1.0,
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap()
        };
        let (low, high) = (Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 0.0, 1e-7));
        let centre = Point3::new(0.0, 1.0, 5e-8);
        let lens = Circle3D::new(centre, Vec3::new(0.0, 1.0, 0.0), 1e-8).unwrap();
        let lens_start = lens.evaluate(0.0);
        let band = SplitSubFace {
            surface,
            outer_wire: vec![
                wall_edge(EdgeCurve::Circle(rim(0.0)), low, low, true),
                wall_edge(EdgeCurve::Line, low, high, true),
                wall_edge(EdgeCurve::Circle(rim(1e-7)), high, high, false),
                wall_edge(EdgeCurve::Line, high, low, true),
            ],
            inner_wires: vec![vec![wall_edge(
                EdgeCurve::Circle(lens),
                lens_start,
                lens_start,
                true,
            )]],
            reversed: false,
            parent: dummy_face_id(),
            rank: crate::ds::Rank::A,
            precomputed_interior: None,
        };
        let p = cylinder_cone_remainder_interior(&band, 1e-11).expect("a point on the band");
        assert!(p.z() > 0.0 && p.z() < 1e-7, "{p:?} off the band");
        assert!((p - centre).length() > 1e-8, "{p:?} in the lens");
        assert!(cylinder_cone_remainder_interior(&band, 1e-7).is_none());
    }

    /// The unit cylinder's wall between the planes z = 2 + x and
    /// z = 2.01 + x, with a lens hole of radius 0.002 about (0, 1, 2.005). A
    /// chord of 16 to an edge sags 0.02 off the band's curves, twice its
    /// width. The search finds a point on the band, off the lens.
    #[test]
    fn a_remainder_point_stays_on_a_thin_oblique_band() {
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let (low, high) = (Point3::new(1.0, 0.0, 3.0), Point3::new(1.0, 0.0, 3.01));
        let centre = Point3::new(0.0, 1.0, 2.005);
        let lens = Circle3D::new(centre, Vec3::new(0.0, 1.0, 0.0), 0.002).unwrap();
        let lens_start = lens.evaluate(0.0);
        let band = SplitSubFace {
            surface,
            outer_wire: vec![
                wall_edge(EdgeCurve::Ellipse(slanted_rim(2.0)), low, low, true),
                wall_edge(EdgeCurve::Line, low, high, true),
                wall_edge(EdgeCurve::Ellipse(slanted_rim(2.01)), high, high, false),
                wall_edge(EdgeCurve::Line, high, low, true),
            ],
            inner_wires: vec![vec![wall_edge(
                EdgeCurve::Circle(lens),
                lens_start,
                lens_start,
                true,
            )]],
            reversed: false,
            parent: dummy_face_id(),
            rank: crate::ds::Rank::A,
            precomputed_interior: None,
        };
        let p = cylinder_cone_remainder_interior(&band, 1e-7).expect("a point on the band");
        assert!(
            (p.x().hypot(p.y()) - 1.0).abs() < 1e-9,
            "{p:?} off the wall"
        );
        assert!(
            p.z() > 2.0 + p.x() && p.z() < 2.01 + p.x(),
            "{p:?} off the band"
        );
        assert!((p - centre).length() > 0.002, "{p:?} in the lens");
    }

    /// A unit cylinder's wall from its bottom rim up to the plane
    /// z = 2 + 1.5 x, seamed at (1, 0, 0), with a lens hole of radius 0.2
    /// about (1, 0, 1). The wall's (u, v) box reaches z = 3.5 everywhere; the
    /// point farthest from the hole in it stands above the plane on the far
    /// side. The point returned lies on the wall, under the plane.
    #[test]
    fn a_remainder_point_stays_under_an_oblique_outline() {
        use brepkit_math::curves::Ellipse3D;
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let rim = Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let slant = 3.25_f64.sqrt();
        let top = Ellipse3D::with_axes(
            Point3::new(0.0, 0.0, 2.0),
            Vec3::new(-1.5, 0.0, 1.0) * (1.0 / slant),
            slant,
            1.0,
            Vec3::new(1.0, 0.0, 1.5) * (1.0 / slant),
            Vec3::new(0.0, 1.0, 0.0),
        )
        .unwrap();
        let (low, high) = (Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 0.0, 3.5));
        let lens =
            Circle3D::new(Point3::new(1.0, 0.0, 1.0), Vec3::new(1.0, 0.0, 0.0), 0.2).unwrap();
        let lens_start = lens.evaluate(0.0);
        let wall = SplitSubFace {
            surface,
            outer_wire: vec![
                wall_edge(EdgeCurve::Circle(rim), low, low, true),
                wall_edge(EdgeCurve::Line, low, high, true),
                wall_edge(EdgeCurve::Ellipse(top), high, high, false),
                wall_edge(EdgeCurve::Line, high, low, true),
            ],
            inner_wires: vec![vec![wall_edge(
                EdgeCurve::Circle(lens),
                lens_start,
                lens_start,
                true,
            )]],
            reversed: false,
            parent: dummy_face_id(),
            rank: crate::ds::Rank::A,
            precomputed_interior: None,
        };
        let p = cylinder_cone_remainder_interior(&wall, 1e-7).unwrap();
        assert!(
            (p.x().hypot(p.y()) - 1.0).abs() < 1e-9,
            "{p:?} off the wall"
        );
        assert!(
            p.z() > 0.0 && p.z() < 1.5f64.madd(p.x(), 2.0),
            "{p:?} outside the wall's outline"
        );
    }

    fn arc_edge(
        circle: &Circle3D,
        start_angle: f64,
        end_angle: f64,
        forward: bool,
    ) -> OrientedPCurveEdge {
        OrientedPCurveEdge {
            curve_3d: EdgeCurve::Circle(circle.clone()),
            pcurve: dummy_pcurve(),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(0.0, 0.0),
            start_3d: circle.evaluate(start_angle),
            end_3d: circle.evaluate(end_angle),
            forward,
            source_edge_idx: None,
            pave_block_id: None,
        }
    }

    fn line_chord(start: Point3, end: Point3) -> OrientedPCurveEdge {
        OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve: dummy_pcurve(),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(0.0, 0.0),
            start_3d: start,
            end_3d: end,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        }
    }

    /// A whole circle round a cylinder's axis winds it however its parameter
    /// is spread: an exact rational circle whose last three quarters crowd
    /// into the last 3% of its knots, one whose first seven eighths crowd into
    /// the first 35%, each read either way, and a circle of two arcs read
    /// backwards. A loop beside the axis does not wind it.
    #[test]
    fn a_loop_round_the_axis_winds_whatever_its_parameterization() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let cyl = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0)
                .unwrap(),
        );
        let w = std::f64::consts::FRAC_1_SQRT_2;
        let corners = [
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (-1.0, 0.0),
            (-1.0, -1.0),
            (0.0, -1.0),
            (1.0, -1.0),
            (1.0, 0.0),
        ];
        let crowded = NurbsCurve::new(
            2,
            vec![
                0.0, 0.0, 0.0, 0.97, 0.97, 0.98, 0.98, 0.99, 0.99, 1.0, 1.0, 1.0,
            ],
            corners
                .iter()
                .map(|&(x, y)| Point3::new(x, y, 0.5))
                .collect(),
            vec![1.0, w, 1.0, w, 1.0, w, 1.0, w, 1.0],
        )
        .unwrap();
        // Eight arcs of 45 degrees, the first seven in the first 35% of the
        // parameter: at its middle the curve is already on its last arc.
        let eighth = (PI / 8.0).cos();
        let mut octants = Vec::new();
        let mut octant_weights = Vec::new();
        for k in 0..8 {
            let a = f64::from(k) * PI / 4.0;
            let m = a + PI / 8.0;
            octants.push(Point3::new(a.cos(), a.sin(), 0.5));
            octants.push(Point3::new(m.cos() / eighth, m.sin() / eighth, 0.5));
            octant_weights.extend([1.0, eighth]);
        }
        octants.push(Point3::new(1.0, 0.0, 0.5));
        octant_weights.push(1.0);
        let mut octant_knots = vec![0.0, 0.0, 0.0];
        for k in 1..8 {
            let t = 0.05 * f64::from(k);
            octant_knots.extend([t, t]);
        }
        octant_knots.extend([1.0, 1.0, 1.0]);
        let late = NurbsCurve::new(2, octant_knots, octants, octant_weights).unwrap();
        let start = Point3::new(1.0, 0.0, 0.5);
        for (curve, forward) in [
            (&crowded, true),
            (&crowded, false),
            (&late, true),
            (&late, false),
        ] {
            let edge = OrientedPCurveEdge {
                curve_3d: EdgeCurve::NurbsCurve(curve.clone()),
                pcurve: dummy_pcurve(),
                start_uv: Point2::new(0.0, 0.0),
                end_uv: Point2::new(0.0, 0.0),
                start_3d: start,
                end_3d: start,
                forward,
                source_edge_idx: None,
                pave_block_id: None,
            };
            assert!(
                loop_winds_cylinder(&cyl, &[edge]),
                "{} spans, forward {forward}",
                curve.knots().len()
            );
        }
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.5), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let backwards = [
            arc_edge(&circle, PI, TAU, false),
            arc_edge(&circle, 0.0, PI, false),
        ];
        assert!(loop_winds_cylinder(&cyl, &backwards));
        let p = |a: f64, z: f64| Point3::new(a.cos(), a.sin(), z);
        let beside = [
            line_chord(p(-0.2, 0.0), p(0.2, 0.0)),
            line_chord(p(0.2, 0.0), p(0.2, 1.0)),
            line_chord(p(0.2, 1.0), p(-0.2, 1.0)),
            line_chord(p(-0.2, 1.0), p(-0.2, 0.0)),
        ];
        assert!(!loop_winds_cylinder(&cyl, &beside));
    }

    /// A circular hole closer to the outline than its own chords' sag: the
    /// first midpoint lies between a hole chord and its arc, inside the hole.
    #[test]
    fn a_ring_point_stays_out_of_a_round_hole_near_the_outline() {
        let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let outer: Vec<OrientedPCurveEdge> = [
            (p(0.0, 0.0), p(10.0, 0.0)),
            (p(10.0, 0.0), p(10.0, 10.0)),
            (p(10.0, 10.0), p(0.0, 10.0)),
            (p(0.0, 10.0), p(0.0, 0.0)),
        ]
        .into_iter()
        .map(|(a, b)| line_chord(a, b))
        .collect();
        let center = p(2.5, 1.0);
        let hole = Circle3D::new(center, Vec3::new(0.0, 0.0, 1.0), 0.999).unwrap();
        let holes = vec![vec![arc_edge(&hole, 0.0, TAU, true)]];
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let q = between_loop_and_holes(&plane, &outer, &holes).expect("a point");
        assert!((q - center).length() > 0.999, "{q:?} is in the hole");
        assert!(q.x() > 0.0 && q.x() < 10.0 && q.y() > 0.0 && q.y() < 10.0);
    }

    /// A ring thinner than its NURBS curves' chord sag at the first
    /// sampling: concentric circles of radius 1 and 0.9999, each four
    /// rational quadratic arcs.
    #[test]
    fn a_ring_point_lands_on_a_ring_thinner_than_its_chords_sag() {
        let circle = |r: f64| -> Vec<OrientedPCurveEdge> {
            (0..4)
                .map(|k| {
                    let a = f64::from(k) * std::f64::consts::FRAC_PI_2;
                    let at = |t: f64| Point3::new(r * t.cos(), r * t.sin(), 0.0);
                    let corner = Point3::new(r * (a.cos() - a.sin()), r * (a.sin() + a.cos()), 0.0);
                    let (p0, p2) = (at(a), at(a + std::f64::consts::FRAC_PI_2));
                    let curve = brepkit_math::nurbs::curve::NurbsCurve::new(
                        2,
                        vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
                        vec![p0, corner, p2],
                        vec![1.0, std::f64::consts::FRAC_1_SQRT_2, 1.0],
                    )
                    .unwrap();
                    OrientedPCurveEdge {
                        curve_3d: EdgeCurve::NurbsCurve(curve),
                        pcurve: dummy_pcurve(),
                        start_uv: Point2::new(0.0, 0.0),
                        end_uv: Point2::new(0.0, 0.0),
                        start_3d: p0,
                        end_3d: p2,
                        forward: true,
                        source_edge_idx: None,
                        pave_block_id: None,
                    }
                })
                .collect()
        };
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let q = between_loop_and_holes(&plane, &circle(1.0), &[circle(0.9999)]).expect("a point");
        let r = (q - Point3::new(0.0, 0.0, 0.0)).length();
        assert!(r > 0.9999 && r < 1.0, "{q:?} is off the ring (r = {r})");
    }

    /// A NURBS edge whose bump lives in two short knot spans, which samples
    /// even in its parameter step over: the polygon and its bound still hold
    /// every point of the curve.
    #[test]
    fn a_loop_polygon_bounds_a_bump_between_its_samples() {
        let pt = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let bump = brepkit_math::nurbs::curve::NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 0.5, 0.505, 0.51, 1.0, 1.0, 1.0],
            vec![
                pt(0.0, 0.0),
                pt(0.4, 0.0),
                pt(0.505, 1.0),
                pt(0.51, 0.0),
                pt(0.6, 0.0),
                pt(1.0, 0.0),
            ],
            vec![1.0; 6],
        )
        .unwrap();
        let line = |a: Point3, b: Point3| OrientedPCurveEdge {
            curve_3d: EdgeCurve::Line,
            pcurve: dummy_pcurve(),
            start_uv: Point2::new(0.0, 0.0),
            end_uv: Point2::new(0.0, 0.0),
            start_3d: a,
            end_3d: b,
            forward: true,
            source_edge_idx: None,
            pave_block_id: None,
        };
        let edges = vec![
            OrientedPCurveEdge {
                curve_3d: EdgeCurve::NurbsCurve(bump.clone()),
                ..line(pt(0.0, 0.0), pt(1.0, 0.0))
            },
            line(pt(1.0, 0.0), pt(1.0, -1.0)),
            line(pt(1.0, -1.0), pt(0.0, -1.0)),
            line(pt(0.0, -1.0), pt(0.0, 0.0)),
        ];
        let frame = PlaneFrame::from_normal_and_point(Vec3::new(0.0, 0.0, 1.0), pt(0.0, 0.0));
        let (poly, sag) = super::loop_polygon_uv(&edges, &frame, 16);
        for k in 0..=4000 {
            let q = frame.project(bump.evaluate(f64::from(k) / 4000.0));
            let off = crate::builder::classify_2d::distance_to_polygon_boundary(q, &poly);
            assert!(
                off <= sag + 1e-12,
                "{q:?} stands {off} off the polygon, bound {sag}"
            );
        }
    }

    /// A one-edge round outline whose seam vertex sits half a turn from the
    /// circle's parameter origin still reads as the round region it bounds.
    #[test]
    fn a_ring_point_reads_a_round_outline_from_its_own_seam() {
        let z = Vec3::new(0.0, 0.0, 1.0);
        let outline = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 5.0).unwrap();
        let outer = vec![arc_edge(&outline, PI, PI + TAU, true)];
        let hole = Circle3D::new(Point3::new(0.0, 0.0, 0.0), z, 1.0).unwrap();
        let holes = vec![vec![arc_edge(&hole, 0.0, TAU, true)]];
        let plane = FaceSurface::Plane { normal: z, d: 0.0 };
        let q = between_loop_and_holes(&plane, &outer, &holes).expect("a point");
        let r = (q - Point3::new(0.0, 0.0, 0.0)).length();
        assert!(r > 1.0 && r < 5.0, "{q:?} is off the ring");
    }

    /// A ring whose outline has a mouth reaching in toward its hole, as a
    /// glyph's "e" does: from the mouth's foot, the midpoint toward the
    /// nearest hole point lies in the mouth, off the ring.
    #[test]
    fn a_ring_point_stays_off_its_mouth() {
        let p = |x: f64, y: f64| Point3::new(x, y, 0.0);
        let chain = |pts: &[Point3]| -> Vec<OrientedPCurveEdge> {
            (0..pts.len())
                .map(|i| line_chord(pts[i], pts[(i + 1) % pts.len()]))
                .collect()
        };
        let outer = chain(&[
            p(0.0, 4.0),
            p(6.0, 4.0),
            p(6.0, 6.0),
            p(0.0, 6.0),
            p(0.0, 10.0),
            p(10.0, 10.0),
            p(10.0, 0.0),
            p(0.0, 0.0),
        ]);
        let hole = chain(&[p(7.0, 4.0), p(7.0, 6.0), p(9.0, 6.0), p(9.0, 4.0)]);
        let plane = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let q = between_loop_and_holes(&plane, &outer, &[hole]).expect("a point");
        let in_mouth = q.x() < 6.0 && q.y() > 4.0 && q.y() < 6.0;
        let in_hole = q.x() > 7.0 && q.x() < 9.0 && q.y() > 4.0 && q.y() < 6.0;
        let in_square = q.x() > 0.0 && q.x() < 10.0 && q.y() > 0.0 && q.y() < 10.0;
        assert!(in_square && !in_mouth && !in_hole, "{q:?} is off the ring");
    }

    #[test]
    fn arc_covers_chord_within_270_degree_span() {
        // A 270° arc (0 → 3π/2, CCW). A chord whose endpoints lie within
        // that span is covered; a chord in the complementary 90° gap is not.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let arc = arc_edge(&circle, 0.0, 1.5 * PI, true);
        let tol = 1e-7;

        // Chord between angles 0.5π and π — inside the 270° sweep.
        let inside = line_chord(circle.evaluate(0.5 * PI), circle.evaluate(PI));
        assert!(arc_covers_segment(&arc, &inside, tol));

        // Chord between angles 1.6π and 1.9π — inside the complementary
        // 90° gap, which the arc does NOT cover. The old half-turn wrap
        // mistook this complementary short arc for the real one.
        let outside = line_chord(circle.evaluate(1.6 * PI), circle.evaluate(1.9 * PI));
        assert!(!arc_covers_segment(&arc, &outside, tol));
    }

    #[test]
    fn arc_covers_chord_on_reversed_arc() {
        // Same geometry traversed CW (forward = false): the swept region is
        // the complementary 90° arc, so the membership flips.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 1.0).unwrap();
        let arc = arc_edge(&circle, 0.0, 1.5 * PI, false);
        let tol = 1e-7;

        let in_gap = line_chord(circle.evaluate(1.6 * PI), circle.evaluate(1.9 * PI));
        assert!(arc_covers_segment(&arc, &in_gap, tol));

        let in_long = line_chord(circle.evaluate(0.5 * PI), circle.evaluate(PI));
        assert!(!arc_covers_segment(&arc, &in_long, tol));
    }

    #[test]
    fn band_interior_antipode_wraps_into_domain() {
        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);

        // Seam in (π, 2π): the unwrapped antipode seam_u + π exceeds 2π.
        for &seam_u in &[1.1 * PI, 1.5 * PI, 1.9 * PI] {
            let wrapped = (seam_u + PI).rem_euclid(TAU);
            assert!((0.0..TAU).contains(&wrapped));
            // The wrap is behavior-preserving on a periodic surface: the
            // in-domain parameter evaluates to the same 3D interior point.
            let a = surface.evaluate(seam_u + PI, 3.0).unwrap();
            let b = surface.evaluate(wrapped, 3.0).unwrap();
            assert!((a - b).length() < 1e-9);
        }
    }

    #[test]
    fn hole_containment_even_odd_inside_vs_outside() {
        // A square hole loop in (u, v) around (u=1.0, v=10.0), as the segment
        // list `cylinder_cone_remainder_interior` builds. The remainder
        // interior-point search rejects any candidate INSIDE this hole.
        let (uc, vc, h) = (1.0_f64, 10.0_f64, 0.5_f64);
        let corners = [
            (uc - h, vc - h),
            (uc + h, vc - h),
            (uc + h, vc + h),
            (uc - h, vc + h),
        ];
        let mut segs: Vec<(f64, f64, f64, f64)> = Vec::new();
        for i in 0..4 {
            let (mut a_u, mut a_v) = corners[i];
            let (mut b_u, mut b_v) = corners[(i + 1) % 4];
            if a_u > b_u {
                std::mem::swap(&mut a_u, &mut b_u);
                std::mem::swap(&mut a_v, &mut b_v);
            }
            segs.push((a_u, a_v, b_u, b_v));
        }
        // Centre of the hole → inside.
        assert!(
            point_in_hole_loops_uv(&segs, uc, vc),
            "hole centre is inside"
        );
        // Well outside the hole (different u and v) → outside.
        assert!(
            !point_in_hole_loops_uv(&segs, uc + 2.0, vc),
            "a point clear of the hole in u is outside"
        );
        assert!(
            !point_in_hole_loops_uv(&segs, uc, vc + 2.0),
            "a point clear of the hole in v is outside"
        );
        // No segments → never inside.
        assert!(!point_in_hole_loops_uv(&[], uc, vc));
    }

    #[test]
    fn hole_containment_handles_seam_crossing_loop() {
        // A square hole loop straddling the u-seam: its corners sit at u≈TAU−h
        // and u≈+h (i.e. the loop wraps across u=0). The projection unwraps each
        // step (|Δu| ≤ π) so the loop is a CLOSED boundary in an extended u-frame;
        // a point inside it (at the seam, u=0) must read inside, and a point on
        // the far side (u=π) must read outside. Before the seam-crossing fix the
        // wrap segment was dropped, leaving an open boundary that mis-classified.
        use std::f64::consts::{PI, TAU};
        let vc = 10.0_f64;
        let h = 0.5_f64;
        // Corners walked in order around the seam: (TAU−h, lo) → (h, lo) →
        // (h, hi) → (TAU−h, hi). Build segments by unwrapping like the
        // production projection does.
        let corners = [
            (TAU - h, vc - h),
            (h, vc - h),
            (h, vc + h),
            (TAU - h, vc + h),
        ];
        let mut segs: Vec<(f64, f64, f64, f64)> = Vec::new();
        let mut prev = corners[corners.len() - 1];
        for &(u, v) in &corners {
            let (pu, pv) = prev;
            let wrapped_delta = ((u - pu + PI).rem_euclid(TAU)) - PI;
            let u_un = pu + wrapped_delta;
            let seg = if pu <= u_un {
                (pu, pv, u_un, v)
            } else {
                (u_un, v, pu, pv)
            };
            segs.push(seg);
            prev = (u, v);
        }
        // At the seam (u=0, inside the wrapped loop) → inside.
        assert!(
            point_in_hole_loops_uv(&segs, 0.0, vc),
            "seam-crossing hole contains the seam point"
        );
        // Just inside on the +u side and the wrap side.
        assert!(point_in_hole_loops_uv(&segs, 0.25, vc));
        assert!(point_in_hole_loops_uv(&segs, TAU - 0.25, vc));
        // Far side of the cylinder (u=π) → outside.
        assert!(
            !point_in_hole_loops_uv(&segs, PI, vc),
            "the opposite side of the wall is outside the seam-crossing hole"
        );
        // Outside in v at the seam → outside.
        assert!(!point_in_hole_loops_uv(&segs, 0.0, vc + 2.0));
    }

    #[test]
    fn remainder_interior_point_is_outside_the_lens_hole() {
        // A full cylinder wall (z-axis, r=3, v∈[0,20]) with one closed-circle
        // hole on the wall near (u=0, v=10): the chosen interior point must be
        // OUTSIDE the hole (Finding B — an uncontained point would drop the
        // wall face at classification).
        use super::super::super::split_types::SplitSubFace;
        use crate::ds::Rank;
        use brepkit_topology::topology::Topology;

        // A real FaceId for the `parent` field (never read by the function under
        // test, but the struct requires a valid handle).
        let mut dummy_topo = Topology::new();
        let parent = brepkit_topology::test_utils::make_unit_square_face(&mut dummy_topo);

        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);

        // Outer wire: bottom rim (v=0), seam up (u=0), top rim (v=20), seam down.
        let bot = Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let top =
            Circle3D::new(Point3::new(0.0, 0.0, 20.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let outer = vec![
            arc_edge(&bot, 0.0, TAU, true),
            line_chord(Point3::new(3.0, 0.0, 0.0), Point3::new(3.0, 0.0, 20.0)),
            arc_edge(&top, 0.0, TAU, true),
            line_chord(Point3::new(3.0, 0.0, 20.0), Point3::new(3.0, 0.0, 0.0)),
        ];

        // Hole: a small circle ON the cylinder wall near (u≈0, v=10). Centre on
        // the surface at (3,0,10); the hole loop is a circle of radius 1 in the
        // tangent plane (u,z) — small enough to stay on the wall band.
        let hole_center = Point3::new(3.0, 0.0, 10.0);
        let hole_normal = Vec3::new(1.0, 0.0, 0.0); // wall outward normal at u=0
        let hole = Circle3D::new(hole_center, hole_normal, 1.0).unwrap();
        let inner = vec![vec![arc_edge(&hole, 0.0, TAU, true)]];

        let sub = SplitSubFace {
            surface,
            outer_wire: outer,
            inner_wires: inner,
            reversed: false,
            parent,
            rank: Rank::A,
            precomputed_interior: None,
        };

        let p = super::cylinder_cone_remainder_interior(&sub, 1e-7).unwrap();
        // The point is ON the cylinder (radius 3 from the axis).
        let radial = (p.x() * p.x() + p.y() * p.y()).sqrt();
        assert!((radial - 3.0).abs() < 1e-6, "interior point on the wall");
        // The point is CLEAR of the hole (well outside its 1-unit circle).
        assert!(
            (p - hole_center).length() > 1.5,
            "interior point must be clear of the hole, got dist {}",
            (p - hole_center).length()
        );
    }

    #[test]
    fn remainder_interior_found_for_thin_kept_strip() {
        // A narrow wall band v∈[8,12] mostly filled by a large lens hole centred
        // at v=10, leaving only thin kept strips near the rims. The two-pass grid
        // (coarse then dense) must still return an ON-WALL point CLEAR of the
        // hole — never `None`, which would abort the analytic split. Exercises
        // robustness of the contained-interior search on a thin remainder.
        use super::super::super::split_types::SplitSubFace;
        use crate::ds::Rank;
        use brepkit_topology::topology::Topology;

        let mut dummy_topo = Topology::new();
        let parent = brepkit_topology::test_utils::make_unit_square_face(&mut dummy_topo);

        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0)
                .unwrap();
        let surface = FaceSurface::Cylinder(cyl);

        // Narrow band v∈[8,12].
        let bot = Circle3D::new(Point3::new(0.0, 0.0, 8.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let top =
            Circle3D::new(Point3::new(0.0, 0.0, 12.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let outer = vec![
            arc_edge(&bot, 0.0, TAU, true),
            line_chord(Point3::new(3.0, 0.0, 8.0), Point3::new(3.0, 0.0, 12.0)),
            arc_edge(&top, 0.0, TAU, true),
            line_chord(Point3::new(3.0, 0.0, 12.0), Point3::new(3.0, 0.0, 8.0)),
        ];

        // Big hole centred at (3,0,10) nearly filling the 4-unit band.
        let hole_center = Point3::new(3.0, 0.0, 10.0);
        let hole = Circle3D::new(hole_center, Vec3::new(1.0, 0.0, 0.0), 1.9).unwrap();
        let inner = vec![vec![arc_edge(&hole, 0.0, TAU, true)]];

        let sub = SplitSubFace {
            surface,
            outer_wire: outer,
            inner_wires: inner,
            reversed: false,
            parent,
            rank: Rank::A,
            precomputed_interior: None,
        };

        // The two-pass search must find a contained point in the thin kept strip.
        let p = super::cylinder_cone_remainder_interior(&sub, 1e-7).unwrap();
        let radial = (p.x() * p.x() + p.y() * p.y()).sqrt();
        assert!((radial - 3.0).abs() < 1e-6, "interior point on the wall");
        assert!(
            (p - hole_center).length() > 1.9,
            "interior point must be outside the hole, got dist {}",
            (p - hole_center).length()
        );
    }

    // ── try_split_disk_by_chords ───────────────────────────────────────────

    fn disk_test_frame() -> PlaneFrame {
        PlaneFrame::from_normal_and_point(Vec3::new(0.0, 0.0, 1.0), Point3::new(0.0, 0.0, 0.0))
    }

    fn dummy_face_id() -> FaceId {
        let mut topo = brepkit_topology::topology::Topology::new();
        brepkit_topology::test_utils::make_unit_square_face(&mut topo)
    }

    fn section_chord(start: Point3, end: Point3) -> SectionEdge {
        SectionEdge {
            curve_3d: EdgeCurve::Line,
            pcurve_a: dummy_pcurve(),
            pcurve_b: dummy_pcurve(),
            start,
            end,
            start_uv_a: None,
            end_uv_a: None,
            start_uv_b: None,
            end_uv_b: None,
            target_face: None,
            pave_block_id: None,
        }
    }

    fn arc_span(e: &OrientedPCurveEdge) -> f64 {
        let (a, b) = e.curve_3d.domain_with_endpoints(e.start_3d, e.end_3d);
        (b - a).abs()
    }

    #[test]
    fn disk_cut_by_corner_chords_yields_two_analytic_regions() {
        use crate::ds::Rank;
        // r=8 disc on z=0, bitten at the +x+y corner by two chords meeting at the
        // interior vertex (5,5) and reaching the rim at (5,√39) and (√39,5). The
        // remnant (disc minus corner) has a ~347° major arc whose chord cuts
        // across the disc — the case the generic arrangement mistraces.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 8.0).unwrap();
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let boundary = vec![arc_edge(&circle, 0.0, TAU, true)];
        let rim = 39.0_f64.sqrt();
        let sections = vec![
            section_chord(Point3::new(5.0, 5.0, 0.0), Point3::new(5.0, rim, 0.0)),
            section_chord(Point3::new(5.0, 5.0, 0.0), Point3::new(rim, 5.0, 0.0)),
        ];

        let regions = super::try_split_disk_by_chords(
            &surface,
            &boundary,
            &sections,
            Rank::A,
            false,
            dummy_face_id(),
            &disk_test_frame(),
            1e-7,
        )
        .expect("disc + 2 corner chords must split into remnant regions");

        // The remnant + the removed corner wedge.
        assert_eq!(regions.len(), 2, "kept remnant + removed corner");

        let mut spans = Vec::new();
        for region in &regions {
            let circles = region
                .outer_wire
                .iter()
                .filter(|e| matches!(e.curve_3d, EdgeCurve::Circle(_)))
                .count();
            let lines = region
                .outer_wire
                .iter()
                .filter(|e| matches!(e.curve_3d, EdgeCurve::Line))
                .count();
            assert_eq!(circles, 1, "one true circle arc per region (not chorded)");
            assert_eq!(lines, 2, "two chord edges per region");
            assert!(matches!(region.surface, FaceSurface::Plane { .. }));
            for e in &region.outer_wire {
                if matches!(e.curve_3d, EdgeCurve::Circle(_)) {
                    spans.push(arc_span(e));
                }
            }
        }
        spans.sort_by(|a, b| a.partial_cmp(b).unwrap());
        // Complementary arcs: a ~12.6° corner minor arc and a ~347° major arc.
        assert!(spans[0] < 0.5, "minor corner arc, got {}", spans[0]);
        assert!(spans[1] > 5.0, "major remnant arc, got {}", spans[1]);
    }

    #[test]
    fn disk_cut_by_diameter_yields_two_half_discs() {
        use crate::ds::Rank;
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 8.0).unwrap();
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let boundary = vec![arc_edge(&circle, 0.0, TAU, true)];
        // A full diametral chord along the y-axis splits the disc into two halves.
        let sections = vec![section_chord(
            Point3::new(0.0, -8.0, 0.0),
            Point3::new(0.0, 8.0, 0.0),
        )];

        let regions = super::try_split_disk_by_chords(
            &surface,
            &boundary,
            &sections,
            Rank::A,
            false,
            dummy_face_id(),
            &disk_test_frame(),
            1e-7,
        )
        .expect("disc + diameter must split into two halves");

        assert_eq!(regions.len(), 2);
        for region in &regions {
            let circles = region
                .outer_wire
                .iter()
                .filter(|e| matches!(e.curve_3d, EdgeCurve::Circle(_)))
                .count();
            let lines = region
                .outer_wire
                .iter()
                .filter(|e| matches!(e.curve_3d, EdgeCurve::Line))
                .count();
            assert_eq!(circles, 1, "one semicircle arc");
            assert_eq!(lines, 1, "one diameter chord");
            for e in &region.outer_wire {
                if matches!(e.curve_3d, EdgeCurve::Circle(_)) {
                    assert!(
                        (arc_span(e) - PI).abs() < 1e-6,
                        "each half is a π semicircle, got {}",
                        arc_span(e)
                    );
                }
            }
        }
    }

    #[test]
    fn disk_lens_arc_is_split_to_break_coendpoint_collision() {
        use crate::ds::Rank;
        // r=8 disc on z=0, bitten by a single chord y=6 spanning the circle at
        // (-√28, 6) and (√28, 6). The thin crescent above y=6 is a LENS: its
        // ~83° minor rim arc and the straight chord share BOTH endpoints. Left
        // whole, `merge_duplicate_edges` (endpoint-pair keyed) would collapse
        // the arc into the chord and degenerate the lens. The splitter must
        // therefore emit the crescent's arc split at its midpoint (an interior
        // on-circle vertex), so the arc no longer shares both endpoints with the
        // chord — while the complementary major-arc region keeps its single arc.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 8.0).unwrap();
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let boundary = vec![arc_edge(&circle, 0.0, TAU, true)];
        let x = 28.0_f64.sqrt();
        let sections = vec![section_chord(
            Point3::new(-x, 6.0, 0.0),
            Point3::new(x, 6.0, 0.0),
        )];

        let regions = super::try_split_disk_by_chords(
            &surface,
            &boundary,
            &sections,
            Rank::A,
            false,
            dummy_face_id(),
            &disk_test_frame(),
            1e-7,
        )
        .expect("disc + chord must split into crescent + major remnant");
        assert_eq!(regions.len(), 2);

        // The crescent (minor-arc lens) must be the arc-split region: two arc
        // sub-edges + one chord, all endpoints distinct. The major remnant keeps
        // its single (major) arc + chord.
        let arc_counts: Vec<usize> = regions
            .iter()
            .map(|r| {
                r.outer_wire
                    .iter()
                    .filter(|e| matches!(e.curve_3d, EdgeCurve::Circle(_)))
                    .count()
            })
            .collect();
        assert!(
            arc_counts.contains(&2),
            "the lens crescent's minor arc is split into two, got {arc_counts:?}"
        );
        assert!(
            arc_counts.contains(&1),
            "the major remnant keeps one arc, got {arc_counts:?}"
        );

        // In the two-arc lens no arc shares both endpoints with the chord: every
        // edge in that region has a distinct endpoint pair.
        let lens = regions
            .iter()
            .find(|r| {
                r.outer_wire
                    .iter()
                    .filter(|e| matches!(e.curve_3d, EdgeCurve::Circle(_)))
                    .count()
                    == 2
            })
            .expect("lens region present");
        let q = |p: Point3| -> (i64, i64, i64) {
            (
                (p.x() * 1e5).round() as i64,
                (p.y() * 1e5).round() as i64,
                (p.z() * 1e5).round() as i64,
            )
        };
        let mut pairs = std::collections::HashSet::new();
        for e in &lens.outer_wire {
            let (a, b) = (q(e.start_3d), q(e.end_3d));
            let key = if a <= b { (a, b) } else { (b, a) };
            assert!(
                pairs.insert(key),
                "no two lens edges may share both endpoints"
            );
        }
    }

    #[test]
    fn non_disc_boundary_defers() {
        use crate::ds::Rank;
        // A boundary with a straight edge is not a pure disc — the gate returns
        // None so the calibrated arrangement/greedy paths keep the case.
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let boundary = vec![line_chord(
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.0),
        )];
        let sections = vec![
            section_chord(Point3::new(0.0, 0.0, 0.0), Point3::new(0.5, 1.0, 0.0)),
            section_chord(Point3::new(0.5, 1.0, 0.0), Point3::new(1.0, 0.0, 0.0)),
        ];
        assert!(
            super::try_split_disk_by_chords(
                &surface,
                &boundary,
                &sections,
                Rank::A,
                false,
                dummy_face_id(),
                &disk_test_frame(),
                1e-7,
            )
            .is_none()
        );
    }

    #[test]
    fn circle_section_defers() {
        use crate::ds::Rank;
        // A closed-circle section (not a chord) is a hole case, not a chord cut —
        // the gate returns None.
        let circle =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 8.0).unwrap();
        let inner =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 3.0).unwrap();
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let boundary = vec![arc_edge(&circle, 0.0, TAU, true)];
        let sections = vec![SectionEdge {
            curve_3d: EdgeCurve::Circle(inner.clone()),
            pcurve_a: dummy_pcurve(),
            pcurve_b: dummy_pcurve(),
            start: inner.evaluate(0.0),
            end: inner.evaluate(TAU),
            start_uv_a: None,
            end_uv_a: None,
            start_uv_b: None,
            end_uv_b: None,
            target_face: None,
            pave_block_id: None,
        }];
        assert!(
            super::try_split_disk_by_chords(
                &surface,
                &boundary,
                &sections,
                Rank::A,
                false,
                dummy_face_id(),
                &disk_test_frame(),
                1e-7,
            )
            .is_none()
        );
    }

    fn tube_loop(walk: Vec<(f64, f64)>) -> super::TubeLoop {
        super::TubeLoop {
            edges: Vec::new(),
            walk,
        }
    }

    fn straight_walk(u: f64) -> Vec<(f64, f64)> {
        (0..=62).map(|k| (0.1 * f64::from(k), u)).collect()
    }

    /// A sloped seam whose ends are walk samples, reached by different
    /// roundings (`0.1 * 3` is not `0.3`), stays inside: its ends lie on the
    /// loops by construction and must not count as crossings.
    #[test]
    fn seam_ending_on_walk_samples_stays_inside() {
        let (first, next) = (tube_loop(straight_walk(0.0)), tube_loop(straight_walk(2.0)));
        assert!(super::seam_inside(&first, &next, (0.0, 0.3), 2.0, 0.2));
        assert!(super::seam_inside(&first, &next, (0.0, 0.5), 2.0, -0.2));
    }

    /// A loop that pokes across the seam between the seam's even samples is
    /// caught at the walk sample where it turns.
    #[test]
    fn seam_crossed_between_its_samples_is_refused() {
        let next = tube_loop(straight_walk(2.0));
        let straight = tube_loop(straight_walk(0.0));
        assert!(super::seam_inside(&straight, &next, (0.0, 1.0), 2.0, 0.5));
        let mut walk = straight_walk(0.0);
        let at = walk.partition_point(|&(v, _)| v < 1.26);
        walk.splice(at..at, [(1.26, 0.0), (1.265, 1.2), (1.27, 0.0)]);
        let spiked = tube_loop(walk);
        assert!(!super::seam_inside(&spiked, &next, (0.0, 1.0), 2.0, 0.5));
    }

    /// A notch in a unit cylinder's top rim, clear of the seam at +x: down
    /// at 60 degrees, round two thirds of a turn at height 0.5, and back up
    /// at 300 degrees. Its long arc is traversed against its circle's own
    /// sense; the chain still reads as connected and clear of the seam, and
    /// the notch's point lies in the notch, not in the third of the turn
    /// beside it.
    #[test]
    fn a_rim_notch_over_half_a_turn_on_a_reversed_arc_is_cut() {
        let up = Vec3::new(0.0, 0.0, 1.0);
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), up, 1.0).unwrap(),
        );
        let at = |deg: f64, z: f64| {
            let a = deg.to_radians();
            Point3::new(a.cos(), a.sin(), z)
        };
        let top = Circle3D::new(Point3::new(0.0, 0.0, 1.0), up, 1.0).unwrap();
        let rim = OrientedPCurveEdge {
            start_3d: at(0.0, 1.0),
            end_3d: at(0.0, 1.0),
            ..arc_edge(&top, 0.0, TAU, true)
        };
        let clockwise = Circle3D::new(Point3::new(0.0, 0.0, 0.5), -up, 1.0).unwrap();
        let arc = OrientedPCurveEdge {
            start_3d: at(60.0, 0.5),
            end_3d: at(300.0, 0.5),
            ..arc_edge(&clockwise, 0.0, 0.0, false)
        };
        let chain = vec![
            line_chord(at(60.0, 1.0), at(60.0, 0.5)),
            arc,
            line_chord(at(300.0, 0.5), at(300.0, 1.0)),
        ];
        let (seam_u, _) = surface.project_point(at(0.0, 1.0)).unwrap();
        let notches =
            super::notch_rim(&surface, &rim, vec![chain], true, seam_u, TAU, 1e-5).expect("cut");
        assert!((notches.reach - 0.5).abs() < 1e-9, "{}", notches.reach);
        assert_eq!(notches.pieces.len(), 1);
        let (piece, inside) = &notches.pieces[0];
        assert_eq!(piece.len(), 4);
        let deg = inside.y().atan2(inside.x()).to_degrees().rem_euclid(360.0);
        assert!(
            (60.0..300.0).contains(&deg) && (0.5..1.0).contains(&inside.z()),
            "{inside:?} is outside the notch"
        );
    }

    /// A unit cylinder's lateral cut by a full circle just under 0.2 and
    /// notched at its top rim down to a tilted plane, z = 0.5 + 0.3x, from 120
    /// to 250 degrees. The notch's floor is lowest, 0.2, at 180 degrees,
    /// between any fixed samples along it, and the band under the notch is
    /// sampled there: below that lowest point, not inside the notch. A circle
    /// closer to the floor than the split's tolerance leaves no room to
    /// sample the band, and the split declines.
    #[test]
    fn a_band_under_a_tilted_rim_notch_is_sampled_below_its_floor() {
        use crate::ds::Rank;
        use brepkit_math::curves::Ellipse3D;

        let up = Vec3::new(0.0, 0.0, 1.0);
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), up, 1.0).unwrap(),
        );
        let ring = |z: f64| {
            Circle3D::new_with_ref(Point3::new(0.0, 0.0, z), up, 1.0, Vec3::new(1.0, 0.0, 0.0))
                .unwrap()
        };
        let seam = |z: f64| Point3::new(1.0, 0.0, z);
        let boundary = vec![
            arc_edge(&ring(0.0), 0.0, TAU, true),
            line_chord(seam(0.0), seam(1.0)),
            arc_edge(&ring(1.0), TAU, 0.0, false),
            line_chord(seam(1.0), seam(0.0)),
        ];
        let floor = Ellipse3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.5),
            Vec3::new(-0.3, 0.0, 1.0),
            1.09_f64.sqrt(),
            1.0,
            Vec3::new(1.0, 0.0, 0.3),
        )
        .unwrap();
        assert!((floor.v_axis() - Vec3::new(0.0, 1.0, 0.0)).length() < 1e-12);
        let (a, b) = (
            floor.evaluate(120.0_f64.to_radians()),
            floor.evaluate(250.0_f64.to_radians()),
        );
        let rim = |p: Point3| Point3::new(p.x(), p.y(), 1.0);
        let in_notch = |p: Point3| {
            let deg = p.y().atan2(p.x()).to_degrees().rem_euclid(360.0);
            (120.0..250.0).contains(&deg) && p.z() > 0.3_f64.madd(p.x(), 0.5)
        };
        for (z, splits) in [(0.19998, true), (0.199_995, false)] {
            let sections = vec![
                SectionEdge {
                    curve_3d: EdgeCurve::Circle(ring(z)),
                    ..section_chord(seam(z), seam(z))
                },
                section_chord(rim(a), a),
                SectionEdge {
                    curve_3d: EdgeCurve::Ellipse(floor.clone()),
                    ..section_chord(a, b)
                },
                section_chord(b, rim(b)),
            ];
            let pieces = super::split_periodic_face_into_bands(
                &surface,
                &boundary,
                &sections,
                Rank::A,
                false,
                dummy_face_id(),
                1e-7,
            );
            if !splits {
                assert!(pieces.is_none(), "circle at {z}: {pieces:?}");
                continue;
            }
            let samples: Vec<Point3> = pieces
                .expect("split")
                .iter()
                .map(|s| s.precomputed_interior.expect("a sample"))
                .collect();
            assert_eq!(samples.len(), 3, "two bands and the notch");
            assert_eq!(
                samples.iter().filter(|&&p| in_notch(p)).count(),
                1,
                "only the notch's own sample lies in the notch: {samples:?}"
            );
        }
    }

    /// A notch in the top rim of a cylinder of radius `r` on the z axis, its
    /// seam at +x: down at `from` degrees to height 0.5, round to `to`
    /// degrees on `floor`, and back up. `None` when the rim declines it.
    fn notch_a_rim(
        r: f64,
        from: f64,
        to: f64,
        floor: OrientedPCurveEdge,
    ) -> Option<super::RimNotches> {
        let up = Vec3::new(0.0, 0.0, 1.0);
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), up, r).unwrap(),
        );
        let at = |deg: f64, z: f64| {
            let a = deg.to_radians();
            Point3::new(r * a.cos(), r * a.sin(), z)
        };
        let top = Circle3D::new(Point3::new(0.0, 0.0, 1.0), up, r).unwrap();
        let rim = OrientedPCurveEdge {
            start_3d: at(0.0, 1.0),
            end_3d: at(0.0, 1.0),
            ..arc_edge(&top, 0.0, TAU, true)
        };
        let chain = vec![
            line_chord(at(from, 1.0), at(from, 0.5)),
            floor,
            line_chord(at(to, 0.5), at(to, 1.0)),
        ];
        let (seam_u, _) = surface.project_point(at(0.0, 1.0)).unwrap();
        super::notch_rim(&surface, &rim, vec![chain], true, seam_u, TAU, 1e-5)
    }

    /// A notch whose floor is a NURBS curve from 60 to 120 degrees that
    /// swings across the seam to 330 degrees and back within a fiftieth of
    /// its parameter span, between any samples along it: the rim declines a
    /// chain it cannot show stays clear of the seam.
    #[test]
    fn a_rim_notch_on_a_nurbs_floor_is_declined() {
        let at = |deg: f64, z: f64| {
            let a = f64::to_radians(deg);
            Point3::new(a.cos(), a.sin(), z)
        };
        let swing = brepkit_math::nurbs::curve::NurbsCurve::new(
            1,
            vec![0.0, 0.0, 0.01, 0.02, 1.0, 1.0],
            vec![at(60.0, 0.5), at(330.0, 0.5), at(60.0, 0.5), at(120.0, 0.5)],
            vec![1.0; 4],
        )
        .unwrap();
        let floor = OrientedPCurveEdge {
            curve_3d: EdgeCurve::NurbsCurve(swing),
            ..line_chord(at(60.0, 0.5), at(120.0, 0.5))
        };
        assert!(notch_a_rim(1.0, 60.0, 120.0, floor).is_none());
    }

    /// A notch in the rim of a cylinder of radius 0.01 that starts 1e-8
    /// radians past the seam: the rim's arc from the seam to it would be
    /// 1e-10 long, short enough to read as a whole circle, so the rim
    /// declines it as it does notches that close on each other.
    #[test]
    fn a_rim_notch_hard_by_the_seam_is_declined() {
        let r = 0.01;
        let from = 1e-8_f64.to_degrees();
        let circle = Circle3D::new_with_ref(
            Point3::new(0.0, 0.0, 0.5),
            Vec3::new(0.0, 0.0, 1.0),
            r,
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap();
        let floor = arc_edge(&circle, 1e-8, 1.0, true);
        assert!(notch_a_rim(r, from, 1.0_f64.to_degrees(), floor).is_none());
    }

    /// Every loop whose polygon holds all of a point set must be among the
    /// set's encloser candidates, in index order: nested rings, rings that
    /// share a box edge, far-off coordinates and degenerate loops included.
    #[test]
    fn loop_enclosers_hold_every_enclosing_loop() {
        use super::LoopEnclosers;
        use crate::builder::classify_2d::point_in_polygon_2d;
        use brepkit_math::vec::Point2;
        let ring = |cx: f64, cy: f64, r: f64, n: u32| -> Vec<Point2> {
            (0..n)
                .map(|k| {
                    let t = std::f64::consts::TAU * f64::from(k) / f64::from(n);
                    Point2::new(r.madd(t.cos(), cx), r.madd(t.sin(), cy))
                })
                .collect()
        };
        let mut polygons = Vec::new();
        for (i, base) in [0.0, 1.0e6].into_iter().enumerate() {
            for k in 0..6 {
                let c = base + f64::from(k) * 3.0;
                // Nested rings, the inner two sharing a box edge with the
                // outer square below them.
                polygons.push(ring(c, c, 1.0, 32));
                polygons.push(ring(c, c, 0.5, 16));
                polygons.push(ring(c + 0.25, c, 0.25, 8));
                let sq = vec![
                    Point2::new(c - 1.0, c - 1.0),
                    Point2::new(c + 1.0, c - 1.0),
                    Point2::new(c + 1.0, c + 1.0),
                    Point2::new(c - 1.0, c + 1.0),
                ];
                polygons.push(sq);
            }
            if i == 0 {
                polygons.push(vec![Point2::new(0.0, 0.0), Point2::new(1.0, 1.0)]);
                polygons.push(Vec::new());
            }
        }
        // A thin triangle reaching a trillion units out, whose crossings
        // round enough to take in a small box left of its own box, and a
        // polygon with a vertex that is not a number, beside a square.
        polygons.push(vec![
            Point2::new(1e-5, 0.0),
            Point2::new(1e12, 1e12),
            Point2::new(1e-5, 1e12),
        ]);
        polygons.push(vec![
            Point2::new(3e-6, 1e-6),
            Point2::new(6e-6, 1e-6),
            Point2::new(6e-6, 3e-6),
            Point2::new(3e-6, 3e-6),
        ]);
        polygons.push(vec![
            Point2::new(1.0, 0.0),
            Point2::new(2.0, 0.0),
            Point2::new(f64::NAN, f64::NAN),
            Point2::new(2.0, 2.0),
            Point2::new(1.0, 2.0),
        ]);
        polygons.push(vec![
            Point2::new(0.2, 0.8),
            Point2::new(0.4, 0.8),
            Point2::new(0.4, 1.2),
            Point2::new(0.2, 1.2),
        ]);
        let enclosers = LoopEnclosers::new(&polygons);
        let mut nested = 0;
        for (j, inner) in polygons.iter().enumerate() {
            let got = enclosers.candidates(inner);
            assert!(got.windows(2).all(|w| w[0] < w[1]));
            for (i, outer) in polygons.iter().enumerate() {
                if i == j || outer.len() < 3 || inner.is_empty() {
                    continue;
                }
                if inner.iter().all(|p| point_in_polygon_2d(*p, outer)) {
                    nested += 1;
                    assert!(
                        got.contains(&i),
                        "loop {i} encloses loop {j} but is no candidate"
                    );
                }
            }
        }
        assert!(nested >= 24, "too few nested pairs: {nested}");
    }

    /// An L-shaped loop on a periodic NURBS cylinder of radius 2 whose
    /// notch holds its centroid and whose (u, v) polygon, unwrapped from a
    /// sample just past the seam, runs below the domain's start. The point
    /// inside it lies in the L: evaluated unwrapped, past the domain, the
    /// end span's extrapolation put it at -0.218 of the u domain, outside.
    #[test]
    fn a_notched_loop_across_a_periodic_seam_samples_on_its_surface() {
        let cyl =
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 2.0)
                .unwrap();
        let nurbs = cyl.to_nurbs(0.0, 10.0).unwrap();
        assert!(nurbs.is_periodic_u());
        let (u0, u1) = nurbs.domain_u();
        let (v0, v1) = nurbs.domain_v();
        let (du, dv) = (u1 - u0, v1 - v0);
        // The L in (u, v), its first corner just past the seam so that the
        // walk from it unwraps the rest below `u0`.
        let corners = [
            (0.02, 0.1),
            (-0.45, 0.1),
            (-0.45, 0.6),
            (-0.35, 0.6),
            (-0.35, 0.15),
            (0.02, 0.15),
        ];
        let surface = FaceSurface::Nurbs(nurbs.clone());
        let at = |(fu, fv): (f64, f64)| nurbs.evaluate(u0 + (fu * du).rem_euclid(du), v0 + fv * dv);
        let mut ring = Vec::new();
        for (i, &a) in corners.iter().enumerate() {
            let b = corners[(i + 1) % corners.len()];
            for k in 0..8 {
                let f = f64::from(k) / 8.0;
                ring.push(at((a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f)));
            }
        }
        let n = f64::from(u32::try_from(ring.len()).unwrap());
        let sum = ring.iter().fold(Vec3::new(0.0, 0.0, 0.0), |acc, p| {
            acc + Vec3::new(p.x(), p.y(), p.z())
        });
        let centroid = Point3::new(sum.x() / n, sum.y() / n, sum.z() / n);
        let inner = curved_loop_interior(&surface, &ring, centroid).expect("a point inside");
        let radial = (inner.x() * inner.x() + inner.y() * inner.y()).sqrt();
        assert!(
            (radial - 2.0).abs() < 1e-9,
            "the point lies {radial} from the axis, off the cylinder"
        );
        // Back in the L's own (u, v), as fractions of the domain about the
        // seam.
        let (u, v) = surface.project_point(inner).unwrap();
        let fu = ((u - u0) / du + 0.5).rem_euclid(1.0) - 0.5;
        let fv = (v - v0) / dv;
        let mut inside = false;
        for (i, &(ax, ay)) in corners.iter().enumerate() {
            let (bx, by) = corners[(i + 1) % corners.len()];
            if (ay > fv) != (by > fv) && fu < (bx - ax) * (fv - ay) / (by - ay) + ax {
                inside = !inside;
            }
        }
        assert!(inside, "the point at ({fu}, {fv}) lies outside the L");
    }

    fn outline_of(
        poly: Vec<Point2>,
        sag: f64,
        exact: Option<Vec<brepkit_math::region2d::Boundary2>>,
    ) -> ChordOutline {
        ChordOutline {
            exact,
            ..ChordOutline::new(poly, sag)
        }
    }

    fn rect(x0: f64, x1: f64, y0: f64, y1: f64) -> ChordOutline {
        let poly = vec![
            Point2::new(x0, y0),
            Point2::new(x1, y0),
            Point2::new(x1, y1),
            Point2::new(x0, y1),
        ];
        let sides = (0..4)
            .map(|k| brepkit_math::region2d::Boundary2::Segment(poly[k], poly[(k + 1) % 4]))
            .collect();
        outline_of(poly, 0.0, Some(sides))
    }

    /// A circle of 64 chords, clockwise as a hole runs.
    fn circle(cx: f64, cy: f64, r: f64) -> ChordOutline {
        let poly = (0..64)
            .map(|k| {
                let a = -TAU * f64::from(k) / 64.0;
                Point2::new(r.madd(a.cos(), cx), r.madd(a.sin(), cy))
            })
            .collect();
        let arc = brepkit_math::region2d::Boundary2::Arc {
            center: Point2::new(cx, cy),
            u: Vec2::new(1.0, 0.0),
            v: Vec2::new(0.0, 1.0),
            a: r,
            b: r,
            t0: 0.0,
            t1: TAU,
        };
        outline_of(poly, r * (1.0 - (PI / 64.0).cos()), Some(vec![arc]))
    }

    fn section_along(edge: &OrientedPCurveEdge) -> SectionEdge {
        SectionEdge {
            curve_3d: edge.curve_3d.clone(),
            ..section_chord(edge.start_3d, edge.end_3d)
        }
    }

    fn polygon_edges(corners: &[(f64, f64)]) -> Vec<OrientedPCurveEdge> {
        let at = |k: usize| {
            let (x, y) = corners[k % corners.len()];
            Point3::new(x, y, 0.0)
        };
        (0..corners.len())
            .map(|k| line_chord(at(k), at(k + 1)))
            .collect()
    }

    /// A loop of sections on a plane, and inside it a hole of the face or
    /// another loop: near a corner of the loop, touching it, or in it by its
    /// corners alone. The loop's disc holds the inner wire, and the rest of
    /// the face does not. A wire past the loop's corner stays on the rest.
    #[test]
    fn a_wire_near_a_loops_corner_is_a_hole_of_the_loops_disc() {
        use crate::ds::Rank;
        let round = |x: f64, y: f64, r: f64| {
            let c = Circle3D::new(Point3::new(x, y, 0.0), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
            vec![arc_edge(&c, 0.0, TAU, true)]
        };
        let square = || polygon_edges(&[(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]);
        let diamond = polygon_edges(&[(2.0, 0.0), (0.0, 2.0), (-2.0, 0.0), (0.0, -2.0)]);
        let surface = FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        let edge = polygon_edges(&[
            (-100.0, -100.0),
            (100.0, -100.0),
            (100.0, 100.0),
            (-100.0, 100.0),
        ]);
        let corners: Vec<Point3> = edge.iter().map(|e| e.start_3d).collect();
        for (what, outer, inner, nested) in [
            ("near a corner", square(), round(5.0, 5.0, 2.0), true),
            ("in a corner", square(), round(2.1, 2.1, 2.0), true),
            ("touching a side", square(), round(2.0, 20.0, 2.0), true),
            (
                "touching a circle",
                round(0.0, 0.0, 2.0),
                round(1.0, 0.0, 1.0),
                true,
            ),
            ("inscribed", round(0.0, 0.0, 2.0), diamond, true),
            (
                "4e-6 inside a circle",
                round(0.0, 0.0, 2.0),
                round(0.0, 0.0, 2.0 - 4e-6),
                true,
            ),
            ("past a corner", square(), round(-3.0, -3.0, 2.0), false),
        ] {
            for as_hole in [true, false] {
                let what = format!("{what}, as a hole: {as_hole}");
                let mut sections: Vec<SectionEdge> = outer.iter().map(section_along).collect();
                let mut holes = Vec::new();
                if as_hole {
                    holes.push(super::reverse_loop_edges(&inner));
                } else {
                    sections.extend(inner.iter().map(section_along));
                }
                let pieces = super::split_face_with_internal_loops(
                    &surface,
                    &edge,
                    &holes,
                    &sections,
                    Rank::A,
                    false,
                    dummy_face_id(),
                    &corners,
                    1e-7,
                )
                .unwrap();
                assert_eq!(pieces.len(), if as_hole { 2 } else { 3 }, "{what}");
                let on_disc = usize::from(nested);
                assert_eq!(pieces[0].inner_wires.len(), on_disc, "{what}: the disc");
                let rest = pieces.last().unwrap();
                assert_eq!(rest.inner_wires.len(), 2 - on_disc, "{what}: the rest");
            }
        }
    }

    /// A rod's section inside a wider hole, touching its rim: no part of the
    /// face, which comes back whole.
    #[test]
    fn a_loop_inside_a_hole_touching_its_rim_leaves_the_face_whole() {
        use crate::ds::Rank;
        let round = |x: f64, r: f64| {
            let c = Circle3D::new(Point3::new(x, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), r).unwrap();
            arc_edge(&c, 0.0, TAU, true)
        };
        let edge = polygon_edges(&[(-9.0, -9.0), (9.0, -9.0), (9.0, 9.0), (-9.0, 9.0)]);
        let corners: Vec<Point3> = edge.iter().map(|e| e.start_3d).collect();
        let pieces = super::split_face_with_internal_loops(
            &FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
            &edge,
            &[super::reverse_loop_edges(&[round(0.0, 2.0)])],
            &[section_along(&round(1.0, 1.0))],
            Rank::A,
            false,
            dummy_face_id(),
            &corners,
            1e-7,
        )
        .unwrap();
        assert_eq!(pieces.len(), 1);
        assert_eq!(pieces[0].inner_wires.len(), 1);
    }

    /// A loop over a hole that leaves it between samples: a square by its
    /// corners alone, a strip where it runs over a notch. The general
    /// splitter takes both. A square in the hole, its corners on the rim or
    /// short of it, leaves the face whole.
    #[test]
    fn a_loop_that_leaves_a_hole_between_samples_is_not_inside_it() {
        use crate::ds::Rank;
        let edge = polygon_edges(&[(-30.0, -30.0), (30.0, -30.0), (30.0, 30.0), (-30.0, 30.0)]);
        let corners: Vec<Point3> = edge.iter().map(|e| e.start_3d).collect();
        let split = |hole: &[OrientedPCurveEdge], outline: &[(f64, f64)]| {
            let sections: Vec<SectionEdge> =
                polygon_edges(outline).iter().map(section_along).collect();
            super::split_face_with_internal_loops(
                &FaceSurface::Plane {
                    normal: Vec3::new(0.0, 0.0, 1.0),
                    d: 0.0,
                },
                &edge,
                &[super::reverse_loop_edges(hole)],
                &sections,
                Rank::A,
                false,
                dummy_face_id(),
                &corners,
                1e-7,
            )
        };
        let bore = Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 10.0);
        let bore = [arc_edge(&bore.unwrap(), 0.0, TAU, true)];
        let sixteen_wide = 8.0 * 2.0_f64.sqrt() - 10.0;
        for (past, whole) in [
            (sixteen_wide, false),
            (0.1, false),
            (1e-3, false),
            (0.0, true),
            (-1e-3, true),
            (-3.0, true),
        ] {
            for turn in [0.0, 0.3, PI / 4.0] {
                let square: Vec<(f64, f64)> = (0..4)
                    .map(|k| {
                        let (y, x) = (PI / 2.0).madd(f64::from(k), turn).sin_cos();
                        ((10.0 + past) * x, (10.0 + past) * y)
                    })
                    .collect();
                let pieces = split(&bore, &square);
                let holes = pieces.map(|p| p.iter().map(|p| p.inner_wires.len()).collect());
                let want = whole.then(|| vec![1]);
                assert_eq!(holes, want, "corners {past} past the rim, turned {turn}");
            }
        }
        let notched = polygon_edges(&[
            (0.0, 0.0),
            (12.0, 0.0),
            (12.0, 10.0),
            (8.0, 10.0),
            (8.0, 4.0),
            (4.0, 4.0),
            (4.0, 10.0),
            (0.0, 10.0),
        ]);
        let strip =
            |y0: f64, y1: f64| split(&notched, &[(1.0, y0), (11.0, y0), (11.0, y1), (1.0, y1)]);
        assert!(strip(6.0, 8.0).is_none(), "over the notch");
        assert_eq!(strip(1.0, 3.0).map(|p| p.len()), Some(1), "under the notch");
    }

    /// On a cylinder's wall, a small window in the corner of a tall one, or
    /// one 4e-6 inside another all round, bounded by arcs and rulings: a hole
    /// of the wider one's disc.
    #[test]
    fn a_window_inside_another_is_a_hole_of_its_disc_on_a_wall() {
        use crate::ds::Rank;
        let surface = FaceSurface::Cylinder(
            CylindricalSurface::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 10.0)
                .unwrap(),
        );
        let ring = |v: f64| {
            Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, v),
                Vec3::new(0.0, 0.0, 1.0),
                10.0,
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap()
        };
        let window = |(u0, u1): (f64, f64), (v0, v1): (f64, f64)| {
            let mut sides = vec![arc_edge(&ring(v0), u0, u1, true)];
            sides.push(line_chord(ring(v0).evaluate(u1), ring(v1).evaluate(u1)));
            sides.push(arc_edge(&ring(v1), u0, u1, true));
            sides.push(line_chord(ring(v1).evaluate(u0), ring(v0).evaluate(u0)));
            sides
        };
        let seam = line_chord(ring(0.0).evaluate(0.0), ring(40.0).evaluate(0.0));
        let mut back = seam.clone();
        std::mem::swap(&mut back.start_3d, &mut back.end_3d);
        back.forward = false;
        let edge = vec![
            arc_edge(&ring(0.0), 0.0, TAU, true),
            seam,
            arc_edge(&ring(40.0), 0.0, TAU, false),
            back,
        ];
        let thin = 4e-6;
        for (outer, inner) in [
            (((0.5, 1.5), (10.0, 30.0)), ((0.503, 0.51), (10.5, 11.0))),
            (
                ((0.5, 0.6), (10.0, 11.0)),
                (
                    (0.5 + thin / 10.0, 0.6 - thin / 10.0),
                    (10.0 + thin, 11.0 - thin),
                ),
            ),
        ] {
            let sections: Vec<SectionEdge> = [outer, inner]
                .into_iter()
                .flat_map(|(u, v)| window(u, v))
                .map(|side| section_along(&side))
                .collect();
            let pieces = super::split_face_with_internal_loops(
                &surface,
                &edge,
                &[],
                &sections,
                Rank::A,
                false,
                dummy_face_id(),
                &[],
                1e-7,
            )
            .unwrap();
            let holes: Vec<usize> = pieces.iter().map(|p| p.inner_wires.len()).collect();
            assert_eq!(holes, [1, 0, 1], "{inner:?} in {outer:?}");
        }
    }

    /// A strip 0.01 tall about the top of a hole of radius 5, its lower
    /// side 0.005 into the hole, less than the 0.006 its 64 chords sag: read
    /// against the hole's own arc, the strip crosses it.
    #[test]
    fn a_strip_grazing_into_a_hole_by_less_than_its_chords_sag_crosses_it() {
        let strip = rect(-50.0, 50.0, 4.995, 5.005);
        assert!(loop_crosses_hole(&strip, &circle(3.125, 0.0, 5.0), 1e-7));
    }

    /// A strip 0.1 tall across the top of a hole of radius 5 about
    /// (3.125, 0): its lower side runs inside the hole from x = 1.42 to
    /// 4.83, between samples 6.25 apart along it, and none of the rim's 16
    /// samples lands in the strip.
    #[test]
    fn a_thin_loop_across_a_holes_rim_crosses_it() {
        let strip = rect(-50.0, 50.0, 4.7, 4.8);
        assert!(loop_crosses_hole(&strip, &circle(3.125, 0.0, 5.0), 1e-7));
    }

    #[test]
    fn a_hole_inside_or_clear_of_a_loop_does_not_cross_it() {
        let hole = circle(3.125, 0.0, 5.0);
        assert!(!loop_crosses_hole(
            &rect(-10.0, 20.0, -10.0, 10.0),
            &hole,
            1e-7
        ));
        assert!(!loop_crosses_hole(
            &rect(-10.0, 20.0, 5.5, 6.0),
            &hole,
            1e-7
        ));
        assert!(loop_crosses_hole(&rect(2.0, 4.0, -1.0, 1.0), &hole, 1e-7));
    }

    #[test]
    fn wall_loops_nest_across_the_window_edge() {
        // A small loop first, about u = 0, then a larger loop across
        // u = pi with a smaller loop inside it. Read in one window of u
        // about the first loop's first sample, the larger loop spanned the
        // whole window and held the first loop.
        let ring = |u: f64, v: f64, r: f64| -> Vec<(f64, f64)> {
            (0..24)
                .map(|k| {
                    let a = f64::from(k) * std::f64::consts::TAU / 24.0;
                    let w = u + r * a.cos();
                    (w.rem_euclid(std::f64::consts::TAU), v + r * a.sin())
                })
                .collect()
        };
        let pi = std::f64::consts::PI;
        let raw = vec![
            ring(0.0, 0.0, 0.2),
            ring(pi, 0.0, 0.5),
            ring(pi + 0.1, 0.0, 0.2),
        ];
        assert_eq!(super::wall_loop_parents(&raw), vec![None, None, Some(1)]);
        let winding = vec![Vec::new(), ring(1.0, 0.0, 0.3), ring(1.0, 0.05, 0.1)];
        assert_eq!(
            super::wall_loop_parents(&winding),
            vec![None, None, Some(1)]
        );
    }

    /// A diamond in a square window on a wall, a turn away from it in `u`:
    /// inside it, touching any of its sides or not, and across that side.
    #[test]
    fn a_wall_loop_that_touches_its_window_is_inside_it() {
        let around = |(u, v): (f64, f64), corners: [(f64, f64); 4]| -> Vec<(f64, f64)> {
            corners.map(|(du, dv)| (u + du, v + dv)).to_vec()
        };
        let window = around(
            (1.0, 20.0),
            [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)],
        );
        for (du, dv) in [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)] {
            for (off, inside) in [(0.0, true), (0.29, true), (0.3, true), (0.31, false)] {
                let at = (1.0 + TAU + off * du, 20.0 + off * dv);
                let diamond = around(at, [(0.0, -0.2), (0.2, 0.0), (0.0, 0.2), (-0.2, 0.0)]);
                assert_eq!(
                    super::wall_loop_parents(&[window.clone(), diamond]),
                    [None, inside.then_some(0)],
                    "moved by {off} toward ({du}, {dv})"
                );
            }
        }
    }

    #[test]
    fn a_strip_along_a_helix_holds_a_ring_more_than_a_turn_from_its_middle() {
        // A strip from (0, -0.2) up to (8, 7.8) and (8, 8.2), back to
        // (0, 0.2): it winds nothing but spans more than a turn of u. A ring
        // at (0.5, 0.5) lies in it; the copy of the ring nearest the strip's
        // middle in u lies a turn away, off the strip.
        let tau = std::f64::consts::TAU;
        let corners = [(0.0, -0.2), (8.0, 7.8), (8.0, 8.2), (0.0, 0.2)];
        let mut strip = Vec::new();
        for (k, &(u0, v0)) in corners.iter().enumerate() {
            let (u1, v1) = corners[(k + 1) % corners.len()];
            for step in 0..64 {
                let t = f64::from(step) / 64.0;
                let (u, v) = (u0 + (u1 - u0) * t, v0 + (v1 - v0) * t);
                strip.push((u.rem_euclid(tau), v));
            }
        }
        let ring: Vec<(f64, f64)> = (0..24)
            .map(|k| {
                let a = f64::from(k) * tau / 24.0;
                (0.5 + 0.05 * a.cos(), 0.5 + 0.05 * a.sin())
            })
            .collect();
        assert_eq!(
            super::wall_loop_parents(&[strip, ring]),
            vec![None, Some(0)]
        );
    }
}
