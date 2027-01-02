//! Populate [`FaceInfo`] with classified pave blocks.
//!
//! For each face involved in the boolean, collects:
//! - `pave_blocks_on`: boundary edges that were split (from the face's wires)
//! - `pave_blocks_sc`: section edges from FF intersection curves
//! - `pave_blocks_in`: edges from the opposing solid that lie inside this face
//!
//! [`FaceInfo`]: crate::ds::FaceInfo

use brepkit_math::madd::Madd;
use std::collections::HashSet;

use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::vertex::VertexId;

use crate::ds::{GfaArena, Interference, PaveBlockId};
use crate::error::AlgoError;
use brepkit_math::tolerance::Tolerance;

/// Relative slack on a leaf pave block's parameter span when matching the
/// EF crossing parameter. The crossing `t` and the block endpoints are
/// computed by independent paths, so a few ULPs of rounding can push `t`
/// just outside an adjacent block; this widens each interval by that much.
const LEAF_PARAM_REL_EPS: f64 = 1e-9;

/// Weld-band multiple of the arena tolerance for the EF-IN on-surface test
/// (marched/fitted geometry sits up to ~100x linear tolerance off exact).
const ON_SURFACE_BAND_FACTOR: f64 = 100.0;

/// Maximum surface deviation of an EF-IN leaf as a fraction of its chord —
/// a dimensionless crossing-angle gate. A grazing (near-tangential) contact
/// hugs the surface (socket-loft corner arcs on box walls: 2-18% measured);
/// a transversal crossing's adjacent leaves swing away linearly (corner-pad
/// cap rims on the walls: 24-58% measured). Scale-free by design: absolute
/// bands cannot separate the two classes.
const IN_FACE_MAX_DEVIATION_RATIO: f64 = 0.2;

/// How near the nearest point of a B-spline surface is proved for the EF-IN
/// gate: a tenth of its weld band.
const NURBS_PROOF: f64 = 0.1 * ON_SURFACE_BAND_FACTOR * 1e-7;

/// The sine of the largest angle at which a circle or ellipse leaf leaving a
/// plane still grazes it rather than crosses it.
const CONIC_GRAZE_SIN: f64 = 1e-3;

/// Absolute ceiling on the ratio band. A LONG leaf crossing at a shallow
/// angle keeps a small deviation/chord ratio while sitting a macroscopic
/// distance off the face — the kumiko band's slope-bottom edge crosses a
/// wall plane 0.05 away at 2.7% of its 1.8 chord, and admitting it feeds
/// the wall's splitter an off-plane section that warps the partition. A
/// genuinely grazing contact hugs the surface in absolute terms as well;
/// beyond this the leaf is transversal regardless of ratio.
const IN_FACE_MAX_DEVIATION_ABS: f64 = 1e-2;

/// Populate [`FaceInfo`] for all faces with their classified pave blocks.
///
/// - `pave_blocks_on`: split boundary edges of each face
/// - `pave_blocks_sc`: section edges from FF intersections
/// - `pave_blocks_in`: edges from the other solid inside this face
///
/// # Errors
///
/// Returns [`AlgoError`] if a topology lookup fails.
pub fn perform(topo: &Topology, tol: Tolerance, arena: &mut GfaArena) -> Result<(), AlgoError> {
    fill_boundary_on(topo, arena)?;
    mark_section_blocks_off_faces(topo, tol, arena)?;
    fill_section_sc(arena);
    fill_ef_in(topo, arena);
    Ok(())
}

/// For each face, find its boundary edges and map their leaf pave blocks
/// into `pave_blocks_on`.
fn fill_boundary_on(topo: &Topology, arena: &mut GfaArena) -> Result<(), AlgoError> {
    let mut all_faces: HashSet<FaceId> = arena.face_info.keys().copied().collect();
    for interf in &arena.interference.ff {
        if let Interference::FF { f1, f2, .. } = interf {
            all_faces.insert(*f1);
            all_faces.insert(*f2);
        }
    }

    for fid in all_faces {
        let face = topo.face(fid)?;

        let mut boundary_edges: HashSet<EdgeId> = HashSet::new();

        let outer_wire = topo.wire(face.outer_wire())?;
        for oe in outer_wire.edges() {
            boundary_edges.insert(oe.edge());
        }
        for &inner_wid in face.inner_wires() {
            if let Ok(inner_wire) = topo.wire(inner_wid) {
                for oe in inner_wire.edges() {
                    boundary_edges.insert(oe.edge());
                }
            }
        }

        // Snapshot pave block data first to avoid aliasing arena borrows.
        let mut on_entries: Vec<(PaveBlockId, VertexId, VertexId)> = Vec::new();
        for eid in boundary_edges {
            if let Some(pb_ids) = arena.edge_pave_blocks.get(&eid).cloned() {
                let leaves = arena.collect_leaf_pave_blocks(&pb_ids);
                for leaf_id in leaves {
                    if let Some(pb) = arena.pave_blocks.get(leaf_id) {
                        let sv = arena.resolve_vertex(pb.start.vertex);
                        let ev = arena.resolve_vertex(pb.end.vertex);
                        on_entries.push((leaf_id, sv, ev));
                    }
                }
            }
        }
        let fi = arena.face_info_mut(fid);
        for (leaf_id, sv, ev) in on_entries {
            fi.pave_blocks_on.insert(leaf_id);
            fi.vertices_on.insert(sv);
            fi.vertices_on.insert(ev);
        }
    }

    Ok(())
}

/// Marks the leaf blocks of section curves that lie off one of their
/// curve's B-spline faces ([`GfaArena::section_blocks_off_face`]): a block
/// whose middle the face's trim proves off the face
/// ([`super::nurbs_trim::NurbsFaceTrim::holds`]). A B-spline face's surface
/// runs on past its trim, and a section of it found against the whole
/// surface does too: the bar's end against a tiny corner face cut from the
/// same surface runs the whole end, though the corner face holds a tenth of
/// it. A block of it past the trim splits neither face. A wall that closes
/// on itself has no such trim, and is read by its outline
/// ([`lies_off_closed_wall`]).
///
/// # Errors
///
/// Returns [`AlgoError`] if a topology lookup fails.
fn mark_section_blocks_off_faces(
    topo: &Topology,
    tol: Tolerance,
    arena: &mut GfaArena,
) -> Result<(), AlgoError> {
    use std::collections::HashMap;
    let mut trims: HashMap<FaceId, Option<super::nurbs_trim::NurbsFaceTrim>> = HashMap::new();
    let mut off = Vec::new();
    let size = |p: brepkit_math::vec::Point3| p.x().abs().max(p.y().abs()).max(p.z().abs());
    for curve in &arena.curves {
        let faces = [curve.face_a, curve.face_b];
        let nurbs: Vec<FaceId> = faces
            .into_iter()
            .filter(|&f| {
                topo.face(f)
                    .is_ok_and(|face| matches!(face.surface(), FaceSurface::Nurbs(_)))
            })
            .collect();
        if nurbs.is_empty() {
            continue;
        }
        for leaf in arena.collect_leaf_pave_blocks(&curve.pave_blocks) {
            let Some(pb) = arena.pave_blocks.get(leaf) else {
                continue;
            };
            let edge = topo.edge(pb.original_edge)?;
            let ends = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let middle = edge.curve().evaluate_with_endpoints(
                0.5 * (pb.start.parameter + pb.end.parameter),
                ends.0,
                ends.1,
            );
            for &fid in &nurbs {
                let trim = match trims.entry(fid) {
                    std::collections::hash_map::Entry::Occupied(read) => read.into_mut(),
                    std::collections::hash_map::Entry::Vacant(slot) => {
                        let face = topo.face(fid)?;
                        let trim = match face.surface() {
                            FaceSurface::Nurbs(sheet) => {
                                let reach = crate::nurbs_sides::face_reach(topo, face, tol)?;
                                super::nurbs_trim::NurbsFaceTrim::new(topo, fid, sheet, tol, reach)?
                            }
                            _ => None,
                        };
                        slot.insert(trim)
                    }
                };
                let clearance = (1e3 * tol.linear).max(1e-4 * size(middle));
                let clear = match trim {
                    Some(trim) => trim.lies_clear_of(
                        middle,
                        super::phase_ef::trim_reach(middle, tol),
                        clearance,
                        tol,
                    ),
                    None => lies_off_closed_wall(topo, fid, middle, clearance, tol)?,
                };
                if clear {
                    off.push(leaf);
                    break;
                }
            }
        }
    }
    arena.section_blocks_off_face.extend(off);
    Ok(())
}

/// Whether `p`, on the surface of a B-spline wall closed on itself, lies off
/// the wall: outside its outline, and farther from every edge than twice
/// `clearance`. The outline is a polygon in the surface's parameters, taken
/// only where its chords' middles lie within `clearance` of the edges.
///
/// # Errors
///
/// Returns [`AlgoError`] if a topology lookup fails.
fn lies_off_closed_wall(
    topo: &Topology,
    face_id: FaceId,
    p: brepkit_math::vec::Point3,
    clearance: f64,
    tol: Tolerance,
) -> Result<bool, AlgoError> {
    let face = topo.face(face_id)?;
    let FaceSurface::Nurbs(sheet) = face.surface() else {
        return Ok(false);
    };
    let (closed_u, closed_v) = {
        use brepkit_math::traits::ParametricSurface;
        (sheet.closed_u(), sheet.closed_v())
    };
    if !sheet.is_periodic_u() && !sheet.is_periodic_v() {
        return Ok(false);
    }
    let loops = crate::classifier::FaceLoops2d::new(topo, face_id)?;
    // The outline of a dome, whose seam runs to a pole, does not close up in
    // the parameters, and holds nothing there.
    let closes = |ring: &[brepkit_math::vec::Point2]| {
        let (Some(a), Some(b)) = (ring.first(), ring.last()) else {
            return false;
        };
        let half = |closed: Option<(f64, f64)>| closed.map_or(f64::MAX, |(lo, hi)| 0.5 * (hi - lo));
        (a.x() - b.x()).abs() < half(closed_u) && (a.y() - b.y()).abs() < half(closed_v)
    };
    if !std::iter::once(&loops.outer)
        .chain(&loops.holes)
        .all(|ring| closes(ring))
    {
        return Ok(false);
    }
    // The outline of a whole ball is its seam up and down again: it encloses
    // no area, and tells no side.
    let domain = {
        let ((u0, u1), (v0, v1)) = (sheet.domain_u(), sheet.domain_v());
        (u1 - u0) * (v1 - v0)
    };
    let area = crate::builder::classify_2d::signed_area_2d(&loops.outer);
    if area.abs() < 1e-6 * domain.abs() {
        return Ok(false);
    }
    // A seam that bends leaves the window a point is unwrapped into: the
    // wall then holds another copy of the point.
    let shifts =
        |closed: Option<(f64, f64)>| closed.map_or([0.0; 3], |(lo, hi)| [0.0, hi - lo, lo - hi]);
    let held = |q: brepkit_math::vec::Point2| {
        shifts(closed_u).iter().any(|du| {
            shifts(closed_v)
                .iter()
                .any(|dv| loops.contains(brepkit_math::vec::Point2::new(q.x() + du, q.y() + dv)))
        })
    };
    let outside = loops
        .to_uv(p)
        .and_then(|q| Some((q, loops.to_3d(q)?)))
        .is_some_and(|(q, foot)| {
            (foot - p).length() <= super::phase_ef::trim_reach(p, tol) && !held(q)
        });
    if !outside {
        return Ok(false);
    }
    let mut edges = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wid)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let ends = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            edges.push((edge.curve(), ends));
        }
    }
    let near = |q: brepkit_math::vec::Point3, reach: f64| {
        edges.iter().any(|&(curve, ends)| {
            super::phase_ef::near_the_edge(curve, ends, q, reach, tol) != Some(false)
        })
    };
    if near(p, 2.0 * clearance) {
        return Ok(false);
    }
    Ok(std::iter::once(&loops.outer)
        .chain(&loops.holes)
        .all(|ring| {
            (0..ring.len()).all(|k| {
                let (a, b) = (ring[k], ring[(k + 1) % ring.len()]);
                let middle = brepkit_math::vec::Point2::new(
                    f64::midpoint(a.x(), b.x()),
                    f64::midpoint(a.y(), b.y()),
                );
                loops.to_3d(middle).is_some_and(|q| near(q, clearance))
            })
        }))
}

/// Section edges from FF intersection curves go into `pave_blocks_sc`.
fn fill_section_sc(arena: &mut GfaArena) {
    // Snapshot curve data to avoid aliasing
    let mut curve_data: Vec<_> = arena
        .curves
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            // A face the curve does not section takes the other's place.
            let skipped = |f| {
                arena
                    .curve_skip_faces
                    .get(&idx)
                    .is_some_and(|faces| faces.contains(&f))
            };
            let face_a = if skipped(c.face_a) {
                c.face_b
            } else {
                c.face_a
            };
            let face_b = if skipped(c.face_b) {
                c.face_a
            } else {
                c.face_b
            };
            (face_a, face_b, c.pave_blocks.clone())
        })
        .collect();
    // A face a curve also sections takes its blocks as a section too (listed
    // as its own pair; the face sets absorb the repeat).
    curve_data.extend(arena.curve_extra_faces.iter().flat_map(|(&idx, faces)| {
        let pbs = arena.curves.get(idx).map(|c| c.pave_blocks.clone());
        faces
            .iter()
            .filter_map(move |&f| pbs.clone().map(|pbs| (f, f, pbs)))
    }));

    for (face_a, face_b, pb_ids) in curve_data {
        for &pb_id in &pb_ids {
            if arena.section_blocks_off_face.contains(&pb_id) {
                continue;
            }
            // Snapshot vertex IDs before borrowing face_info mutably
            let Some(pb) = arena.pave_blocks.get(pb_id) else {
                continue;
            };
            let sv = arena.resolve_vertex(pb.start.vertex);
            let ev = arena.resolve_vertex(pb.end.vertex);

            let fi_a = arena.face_info_mut(face_a);
            fi_a.pave_blocks_sc.insert(pb_id);
            fi_a.vertices_sc.insert(sv);
            fi_a.vertices_sc.insert(ev);

            let fi_b = arena.face_info_mut(face_b);
            fi_b.pave_blocks_sc.insert(pb_id);
            fi_b.vertices_sc.insert(sv);
            fi_b.vertices_sc.insert(ev);
        }
    }
}

/// Distance from `p` to the face's underlying surface (infinite extent).
///
/// A B-spline surface's distance is read short by the slack of the proof
/// of its nearest point, so that a leaf is dropped only where it is proved
/// off the surface. `None` where the measurement is not proved.
pub(super) fn dist_to_surface(
    surface: &brepkit_topology::face::FaceSurface,
    p: brepkit_math::vec::Point3,
) -> Option<f64> {
    use brepkit_topology::face::FaceSurface;
    match surface {
        FaceSurface::Plane { normal, d } => {
            Some((normal.dot(brepkit_math::vec::Vec3::new(p.x(), p.y(), p.z())) - d).abs())
        }
        FaceSurface::Nurbs(n) => {
            brepkit_math::nurbs::projection::distance_to_surface_at_least(n, p, NURBS_PROOF)
                .ok()
                .flatten()
        }
        other => other
            .project_point(p)
            .and_then(|(u, v)| other.evaluate(u, v))
            .map(|q| (q - p).length()),
    }
}

/// How far an edge's whole curve strays from `surface`: a line between the
/// edge's ends, a circle or an ellipse over its whole turn. A cone is read
/// with both its nappes, so a ruling that runs on through the apex stays on
/// it. `None` for a NURBS curve or a surface that cannot be measured.
fn whole_curve_off_surface(
    curve: &brepkit_topology::edge::EdgeCurve,
    start: brepkit_math::vec::Point3,
    end: brepkit_math::vec::Point3,
    surface: &FaceSurface,
) -> Option<f64> {
    use brepkit_topology::edge::EdgeCurve;
    const SAMPLES: u32 = 32;
    let at = |k: u32| {
        let f = f64::from(k) / f64::from(SAMPLES);
        match curve {
            EdgeCurve::Line => Some(start + (end - start) * f),
            EdgeCurve::Circle(c) => Some(c.evaluate(std::f64::consts::TAU * f)),
            EdgeCurve::Ellipse(e) => Some(e.evaluate(std::f64::consts::TAU * f)),
            EdgeCurve::NurbsCurve(_) => None,
        }
    };
    let off = |p: brepkit_math::vec::Point3| match surface {
        FaceSurface::Cone(cone) => Some(double_cone_distance(cone, p)),
        other => dist_to_surface(other, p),
    };
    let mut worst = 0.0_f64;
    for k in 0..=SAMPLES {
        worst = worst.max(off(at(k)?)?);
    }
    Some(worst)
}

/// The distance from `p` to the cone and its mirror through the apex: the
/// two rulings in `p`'s half-plane through the axis, each a ray from the
/// apex.
fn double_cone_distance(
    cone: &brepkit_math::surfaces::ConicalSurface,
    p: brepkit_math::vec::Point3,
) -> f64 {
    let w = p - cone.apex();
    let h = cone.axis().dot(w);
    let rho = (w - cone.axis() * h).length();
    let (sin_a, cos_a) = cone.half_angle().sin_cos();
    // Each ruling runs from the apex along (cos a, +-sin a) in (rho, h).
    [h, -h]
        .into_iter()
        .map(|h| {
            if rho.madd(cos_a, h * sin_a) >= 0.0 {
                rho.madd(sin_a, -(h * cos_a)).abs()
            } else {
                rho.hypot(h)
            }
        })
        .fold(f64::INFINITY, f64::min)
}

/// A planar face's boundary in its own plane, read on its lines and arcs.
pub(super) struct PlaneRegion {
    origin: brepkit_math::vec::Point3,
    x: brepkit_math::vec::Vec3,
    y: brepkit_math::vec::Vec3,
    pieces: Vec<brepkit_math::region2d::Boundary2>,
}

impl PlaneRegion {
    /// `None` for a face that is not a plane or has a NURBS edge.
    pub(super) fn of(topo: &Topology, face_id: FaceId) -> Option<Self> {
        let face = topo.face(face_id).ok()?;
        let brepkit_topology::face::FaceSurface::Plane { normal, .. } = face.surface() else {
            return None;
        };
        let first = *topo.wire(face.outer_wire()).ok()?.edges().first()?;
        let origin = topo
            .vertex(topo.edge(first.edge()).ok()?.start())
            .ok()?
            .point();
        let frame = brepkit_math::frame::Frame3::from_normal(origin, *normal).ok()?;
        let pieces =
            brepkit_topology::planar::face_boundary_2d(topo, face_id, origin, frame.x, frame.y)
                .ok()??;
        Some(Self {
            origin,
            x: frame.x,
            y: frame.y,
            pieces,
        })
    }

    /// Whether `p` lies within `tol` of the face's boundary.
    fn on_boundary(&self, p: brepkit_math::vec::Point3, tol: f64) -> bool {
        let d = p - self.origin;
        let flat = brepkit_math::vec::Point2::new(d.dot(self.x), d.dot(self.y));
        brepkit_math::region2d::on_boundary(&self.pieces, flat, tol)
    }

    /// Whether `p`, in the face's plane, lies in the face, and whether it
    /// lies within `near` of the face's boundary.
    fn reads(&self, p: brepkit_math::vec::Point3, near: f64) -> (bool, bool) {
        let d = p - self.origin;
        let flat = brepkit_math::vec::Point2::new(d.dot(self.x), d.dot(self.y));
        // `None` is a point near the boundary, or one whose every trial ray
        // grazed a piece: only the first holds the point.
        brepkit_math::region2d::point_in_region(&self.pieces, flat, near).map_or_else(
            || {
                let close = brepkit_math::region2d::on_boundary(&self.pieces, flat, near);
                (close, close)
            },
            |inside| (inside, false),
        )
    }

    /// Whether `p`, in the face's plane, lies on the face: within `near` of
    /// its boundary counts as on it.
    pub(super) fn holds(&self, p: brepkit_math::vec::Point3, near: f64) -> bool {
        let (on, close) = self.reads(p, near);
        on || close
    }

    /// Whether `p`, in the face's plane, lies inside the face farther than
    /// `near` from its boundary.
    pub(super) fn holds_clear(&self, p: brepkit_math::vec::Point3, near: f64) -> bool {
        let (on, close) = self.reads(p, near);
        on && !close
    }
}

/// Edges from EF interference go into the face's `pave_blocks_in`.
///
/// Only the leaf pave blocks adjacent to the crossing parameter are
/// inserted — the rest of the edge lies outside the face and would feed
/// out-of-face fragments into the splitter as degenerate inner wires.
fn fill_ef_in(topo: &Topology, arena: &mut GfaArena) {
    // Snapshot EF data
    let ef_data: Vec<_> = arena
        .interference
        .ef
        .iter()
        .filter_map(|interf| {
            if let Interference::EF {
                edge,
                face,
                parameter,
                run,
                ..
            } = interf
            {
                Some((*edge, *face, *parameter, *run))
            } else {
                None
            }
        })
        .collect();

    let mut regions: std::collections::HashMap<FaceId, Option<PlaneRegion>> =
        std::collections::HashMap::new();
    for (edge_id, face_id, parameter, run) in ef_data {
        let region = regions
            .entry(face_id)
            .or_insert_with(|| PlaneRegion::of(topo, face_id))
            .as_ref();
        if let Some(pb_ids) = arena.edge_pave_blocks.get(&edge_id).cloned() {
            let leaves = arena.collect_leaf_pave_blocks(&pb_ids);
            let periodic = topo.edge(edge_id).is_ok_and(|e| {
                matches!(
                    e.curve(),
                    brepkit_topology::edge::EdgeCurve::Circle(_)
                        | brepkit_topology::edge::EdgeCurve::Ellipse(_)
                )
            });
            let selected: Vec<PaveBlockId> = match (run, parameter) {
                // An edge lying in part of the face: every leaf within the
                // span, also those cut out of it after the span was found.
                (Some((lo, hi)), _) => leaves
                    .iter()
                    .copied()
                    .filter(|&leaf_id| {
                        arena.pave_blocks.get(leaf_id).is_some_and(|pb| {
                            let (a, b) = pb.parameter_range();
                            let (a, b) = (a.min(b), a.max(b));
                            let eps = (hi - lo).abs().max(1.0) * LEAF_PARAM_REL_EPS;
                            let shift = if periodic {
                                ((a - lo + eps) / std::f64::consts::TAU).floor()
                                    * std::f64::consts::TAU
                            } else {
                                0.0
                            };
                            a - shift >= lo - eps && b - shift <= hi + eps
                        })
                    })
                    .collect(),
                (None, Some(t)) => {
                    // A closed rim's leaves are seam-anchored (see
                    // `make_blocks`); bring the crossing angle into the
                    // same turn before testing containment.
                    let filtered: Vec<PaveBlockId> = leaves
                        .iter()
                        .copied()
                        .filter(|&leaf_id| {
                            arena.pave_blocks.get(leaf_id).is_some_and(|pb| {
                                let (a, b) = pb.parameter_range();
                                let lo = a.min(b);
                                let hi = a.max(b);
                                let eps = (hi - lo).abs().max(1.0) * LEAF_PARAM_REL_EPS;
                                let t = if periodic {
                                    let turn = (t - lo).rem_euclid(std::f64::consts::TAU);
                                    if turn > std::f64::consts::TAU - eps {
                                        lo
                                    } else {
                                        lo + turn
                                    }
                                } else {
                                    t
                                };
                                (lo - eps..=hi + eps).contains(&t)
                            })
                        })
                        .collect();
                    // If rounding pushed `t` outside every leaf interval,
                    // keep all leaves rather than silently dropping the
                    // interference (pre-PR behavior).
                    if filtered.is_empty() {
                        leaves
                    } else {
                        filtered
                    }
                }
                (None, None) => leaves,
            };
            // A leaf adjacent to a TRANSVERSAL crossing only touches the
            // face at the crossing point — it does not "lie in" the face,
            // and feeding it to the splitter plants off-surface section
            // edges whose pcurves collapse onto the boundary (the corner-
            // poking pad's cap-rim arcs on the wall planes). Keep a leaf
            // only when it actually hugs the face's surface: the pave
            // endpoints and interior curve samples must all sit within
            // max(weld band, deviation-ratio × chord).
            let on_band = ON_SURFACE_BAND_FACTOR * brepkit_math::tolerance::Tolerance::new().linear;
            let surface = match topo.face(face_id) {
                Ok(f) => f.surface().clone(),
                Err(_) => continue,
            };
            let fi_selected: Vec<PaveBlockId> = selected
                .into_iter()
                .filter(|&leaf_id| {
                    let Some(pb) = arena.pave_blocks.get(leaf_id) else {
                        return false;
                    };
                    let Ok(edge) = topo.edge(pb.original_edge) else {
                        return false;
                    };
                    let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end()))
                    else {
                        return false;
                    };
                    let (osp, oep) = (sv.point(), ev.point());
                    let (Ok(psv), Ok(pev)) =
                        (topo.vertex(pb.start.vertex), topo.vertex(pb.end.vertex))
                    else {
                        return false;
                    };
                    let (t0, t1) = pb.parameter_range();
                    let span = t1 - t0;
                    let interior = [0.25_f64, 0.5, 0.75].map(|f| {
                        edge.curve()
                            .evaluate_with_endpoints(f.madd(span, t0), osp, oep)
                    });
                    let mut ends: f64 = 0.0;
                    let mut middle: f64 = 0.0;
                    for (k, p) in [psv.point(), pev.point()]
                        .into_iter()
                        .chain(interior)
                        .enumerate()
                    {
                        match dist_to_surface(&surface, p) {
                            Some(d) if k < 2 => ends = ends.max(d),
                            Some(d) => middle = middle.max(d),
                            // A measurement that does not settle keeps the
                            // leaf rather than risk a false drop.
                            None => return true,
                        }
                    }
                    // Both ends on the plane and the middle off it: the leaf
                    // crosses the plane at its ends. Ending on the face's
                    // boundary, it stands in for a chord of that boundary (a
                    // box's corner arc against a faceted loft's facet), which
                    // the face needs; ending elsewhere it lies in no face (a
                    // rod's cap arc between two shallow crossings of a wall,
                    // one on either side of the wall's split).
                    if ends <= on_band
                        && middle > on_band
                        && region.is_some_and(|r| {
                            !r.on_boundary(psv.point(), on_band)
                                || !r.on_boundary(pev.point(), on_band)
                        })
                    {
                        return false;
                    }
                    // A circle or ellipse leaf with one end on a plane and the
                    // other off it crosses the plane at that end and lies in
                    // it nowhere else, unless its tangent there lies in the
                    // plane: then it grazes the plane. A rim of radius 249.25
                    // crossing a plane at 2.6 degrees stands 0.149 off it at
                    // 4% of its chord.
                    let conic = matches!(
                        edge.curve(),
                        brepkit_topology::edge::EdgeCurve::Circle(_)
                            | brepkit_topology::edge::EdgeCurve::Ellipse(_)
                    );
                    if conic
                        && ends > on_band
                        && middle > on_band
                        && let FaceSurface::Plane { normal, .. } = &surface
                        && let Ok(normal) = normal.normalize()
                        && [(t0, psv.point()), (t1, pev.point())]
                            .into_iter()
                            .any(|(t, p)| {
                                dist_to_surface(&surface, p).is_some_and(|d| d <= on_band)
                                    && edge
                                        .curve()
                                        .tangent_with_endpoints(t, osp, oep)
                                        .normalize()
                                        .is_ok_and(|u| u.dot(normal).abs() > CONIC_GRAZE_SIN)
                            })
                    {
                        return false;
                    }
                    let dev = ends.max(middle);
                    let chord = (pev.point() - psv.point()).length();
                    // The absolute ceiling applies to STRAIGHT leaves only: a
                    // line's deviation from a crossed plane grows linearly, so
                    // ratio-small + absolute-large means a long transversal
                    // crossing, never a graze. A curved contact (the
                    // calibrated socket-loft corner arcs) hugs via curvature
                    // and legitimately reaches larger absolute deviations at
                    // its span ends; it keeps the pure ratio gate.
                    //
                    // A straight leaf lies in a plane only within the weld
                    // scale its vertices were widened to: a short leaf
                    // between a lattice strut edge's crossings of a wall and
                    // a notch ceiling stands 0.0026 off the ceiling at 20% of
                    // its chord, crossing it at 11 degrees.
                    //
                    // A conic on a quadric is exact geometry on an exact
                    // surface, as a line on a plane is: it lies in the face
                    // only within the weld scale. One that only touches it
                    // (a cap's rim arc tangent to a wall at one end, leaving
                    // it quadratically) can hug it within the ratio at any
                    // size.
                    let straight = matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line);
                    //
                    // Any other leaf on an analytic curved face stays within
                    // the absolute ceiling too: a cylinder's rim arc that
                    // crosses another cylinder at its two ends (a pipe's end
                    // circle across a post) stands 18% of its chord off it.
                    let quadric = matches!(
                        surface,
                        FaceSurface::Cylinder(_)
                            | FaceSurface::Cone(_)
                            | FaceSurface::Sphere(_)
                            | FaceSurface::Torus(_)
                    );
                    let conic_on_quadric = quadric
                        && matches!(
                            edge.curve(),
                            brepkit_topology::edge::EdgeCurve::Circle(_)
                                | brepkit_topology::edge::EdgeCurve::Ellipse(_)
                        );
                    let band = if straight && matches!(surface, FaceSurface::Plane { .. })
                        || conic_on_quadric
                    {
                        (IN_FACE_MAX_DEVIATION_RATIO * chord).min(crate::ds::shape_store::MAX_WIDEN)
                    } else if straight || quadric {
                        (IN_FACE_MAX_DEVIATION_RATIO * chord).min(IN_FACE_MAX_DEVIATION_ABS)
                    } else {
                        IN_FACE_MAX_DEVIATION_RATIO * chord
                    };
                    let band = on_band.max(band);
                    if dev > band {
                        return false;
                    }
                    // A line, circle or ellipse lies on a quadric along its
                    // whole length or meets it at a few points only. A leaf
                    // hugging the face beside such a point (a rod's rim or
                    // seam by a second rod's wall, where the two walls touch)
                    // lies in no face, though it stays within the band. A
                    // circle or ellipse is exact over its whole turn; a line
                    // runs between its vertices, which stand off by as much
                    // as a leaf's ends.
                    let whole_band = if straight { band } else { on_band };
                    !quadric
                        || whole_curve_off_surface(edge.curve(), osp, oep, &surface)
                            .is_none_or(|off| off <= whole_band)
                })
                .collect();
            let fi = arena.face_info_mut(face_id);
            for leaf_id in fi_selected {
                fi.pave_blocks_in.insert(leaf_id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use crate::ds::{Pave, PaveBlock};
    use brepkit_math::vec::Point3;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::FaceSurface;
    use brepkit_topology::vertex::Vertex;

    /// An edge lying in part of a face, cut into pieces within that part
    /// after its run was found: every piece of the run lies in the face, and
    /// none outside it.
    #[test]
    fn a_plane_region_holds_its_inside_and_its_boundary_only() {
        let mut topo = Topology::new();
        let cube =
            brepkit_topology::test_utils::make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
        let bottom = brepkit_topology::explorer::solid_faces(&topo, cube)
            .unwrap()
            .into_iter()
            .find(|&f| {
                matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, .. } if normal.z() < -0.5)
            })
            .unwrap();
        let region = PlaneRegion::of(&topo, bottom).unwrap();
        let near = 1e-6;
        let inside = Point3::new(0.5, 0.5, 0.0);
        let on_edge = Point3::new(0.5, 0.0, 0.0);
        let outside = Point3::new(0.5, -0.5, 0.0);
        assert!(region.holds(inside, near) && region.holds_clear(inside, near));
        assert!(region.holds(on_edge, near) && !region.holds_clear(on_edge, near));
        assert!(!region.holds(outside, near) && !region.holds_clear(outside, near));
    }

    #[test]
    fn every_piece_of_a_run_lies_in_the_face() {
        let mut topo = Topology::new();
        let cube =
            brepkit_topology::test_utils::make_unit_cube_manifold_at(&mut topo, 0.0, 0.0, 0.0);
        let bottom = brepkit_topology::explorer::solid_faces(&topo, cube)
            .unwrap()
            .into_iter()
            .find(|&f| {
                matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, .. } if normal.z() < -0.5)
            })
            .unwrap();
        // x = -1 + 3t along y = 0.5 on z = 0: in the face for t in [1/3, 2/3].
        let at = |t: f64| Point3::new(3.0_f64.madd(t, -1.0), 0.5, 0.0);
        let ts = [0.0, 1.0 / 3.0, 0.4, 0.5, 0.6, 2.0 / 3.0, 1.0];
        let verts: Vec<_> = ts
            .iter()
            .map(|&t| topo.add_vertex(Vertex::new(at(t), 1e-7)))
            .collect();
        let edge = topo.add_edge(Edge::new(verts[0], verts[6], EdgeCurve::Line));
        let mut arena = GfaArena::new();
        let leaves: Vec<PaveBlockId> = (0..6)
            .map(|k| {
                arena.pave_blocks.alloc(PaveBlock::new(
                    edge,
                    Pave::new(verts[k], ts[k]),
                    Pave::new(verts[k + 1], ts[k + 1]),
                ))
            })
            .collect();
        arena.edge_pave_blocks.insert(edge, leaves.clone());
        arena.interference.ef.push(Interference::EF {
            edge,
            face: bottom,
            new_vertex: None,
            parameter: Some(0.5),
            run: Some((1.0 / 3.0, 2.0 / 3.0)),
        });

        fill_ef_in(&topo, &mut arena);

        let mut got: Vec<_> = arena
            .face_info(bottom)
            .unwrap()
            .pave_blocks_in
            .iter()
            .copied()
            .collect();
        got.sort_by_key(|pb| pb.index());
        assert_eq!(got, leaves[1..5].to_vec());
    }

    /// A line through a cone's apex along one of its rulings lies on the
    /// cone along its whole length, on both nappes: its piece on the face's
    /// nappe lies in the face, though the line runs on through the apex.
    #[test]
    fn a_ruling_through_a_cones_apex_lies_in_the_cone() {
        use brepkit_math::surfaces::ConicalSurface;
        use brepkit_math::vec::Vec3;
        use brepkit_topology::face::Face;
        use brepkit_topology::wire::{OrientedEdge, Wire};

        let mut topo = Topology::new();
        // The cone opens along +z from the origin at 45 degrees, so the line
        // from (-1, 0, -1) to (1, 0, 1) runs along it on both nappes.
        let cone = ConicalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            std::f64::consts::FRAC_PI_4,
        )
        .unwrap();
        let rim: Vec<_> = [(2.0, 0.0), (0.0, 2.0), (-2.0, 0.0)]
            .iter()
            .map(|&(x, y)| topo.add_vertex(Vertex::new(Point3::new(x, y, 2.0), 1e-7)))
            .collect();
        let rim_edges: Vec<_> = (0..3)
            .map(|k| topo.add_edge(Edge::new(rim[k], rim[(k + 1) % 3], EdgeCurve::Line)))
            .collect();
        let wire = topo.add_wire(
            Wire::new(
                rim_edges
                    .iter()
                    .map(|&e| OrientedEdge::new(e, true))
                    .collect(),
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Cone(cone)));

        let at = |t: f64| Point3::new(2.0_f64.madd(t, -1.0), 0.0, 2.0_f64.madd(t, -1.0));
        let ts = [0.0, 0.5, 1.0];
        let verts: Vec<_> = ts
            .iter()
            .map(|&t| topo.add_vertex(Vertex::new(at(t), 1e-7)))
            .collect();
        let edge = topo.add_edge(Edge::new(verts[0], verts[2], EdgeCurve::Line));
        let mut arena = GfaArena::new();
        let leaves: Vec<PaveBlockId> = (0..2)
            .map(|k| {
                arena.pave_blocks.alloc(PaveBlock::new(
                    edge,
                    Pave::new(verts[k], ts[k]),
                    Pave::new(verts[k + 1], ts[k + 1]),
                ))
            })
            .collect();
        arena.edge_pave_blocks.insert(edge, leaves.clone());
        arena.interference.ef.push(Interference::EF {
            edge,
            face,
            new_vertex: None,
            parameter: None,
            run: Some((0.5, 1.0)),
        });

        fill_ef_in(&topo, &mut arena);

        let got: Vec<_> = arena
            .face_info(face)
            .map(|info| info.pave_blocks_in.iter().copied().collect())
            .unwrap_or_default();
        assert_eq!(got, vec![leaves[1]]);
    }
}
