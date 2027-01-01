//! A closed B-spline wall notched from one of its rims, or cut from rim to rim.
//!
//! A wall that closes on itself (a prism's side on a closed spline, or the
//! band a round leaves along one) is laid out in its parameters with both
//! copies of its seam on one line, so the wire builders cannot walk it. Bands
//! round it and loops clear of its rims are split apart elsewhere; here the
//! sections run from a rim into the wall and back to the same rim, where a
//! boss stands across it. Each such chain cuts the wall's outline in two: the
//! piece with the seam, and the notch.
//!
//! A chain from one rim to the other leaves a copy of the seam on either side
//! of it, so two of them or more are needed: the pieces beside the two copies
//! are one piece of the wall, joined again along the seam.

use std::collections::{HashMap, HashSet};

use brepkit_math::curves2d::Curve2D;
use brepkit_math::vec::{Point2, Point3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};

use super::conversion::chain_images;
use super::{OrientedPCurveEdge, Rank, SectionEdge, SplitSubFace};
use crate::builder::classify_2d::point_in_polygon_2d;

/// Samples along each edge of a piece's outline in `(u, v)`.
const SAMPLES: u32 = 32;

/// One edge of an outline, as it is walked.
#[derive(Clone)]
struct Step {
    curve: EdgeCurve,
    /// The pcurve it came with, for a section.
    pcurve: Option<Curve2D>,
    from: Point3,
    to: Point3,
    forward: bool,
    seam: bool,
    pave_block_id: Option<usize>,
}

impl Step {
    fn back(&self) -> Self {
        Self {
            from: self.to,
            to: self.from,
            forward: !self.forward,
            ..self.clone()
        }
    }
}

/// The pieces of a closed B-spline wall whose `sections` all join into chains
/// that leave a rim and come back to it, or run on to the other rim, clear of
/// the seam. `None` for any other wall or sections.
#[allow(clippy::too_many_arguments)]
pub(super) fn split_closed_wall_by_rim_notches<S: std::hash::BuildHasher>(
    topo: &Topology,
    face_id: FaceId,
    sections: &[SectionEdge],
    rank: Rank,
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
    tol: f64,
) -> Option<Vec<SplitSubFace>> {
    let face = topo.face(face_id).ok()?;
    let surface = face.surface();
    let FaceSurface::Nurbs(sheet) = surface else {
        return None;
    };
    // Closed one way only: a wall has two rims and one seam.
    if sheet.is_periodic_u() == sheet.is_periodic_v()
        || !face.inner_wires().is_empty()
        || sections.is_empty()
    {
        return None;
    }
    let weld = tol * 100.0;
    let mut loops = vec![outline(topo, face.outer_wire(), edge_images)?];
    // A chain ends on a rim, where an edge other than the seam starts: one
    // that runs to the middle of the seam crosses it and is no notch.
    let on_outline = |p: Point3| {
        loops[0]
            .iter()
            .any(|s: &Step| !s.seam && (s.from - p).length() <= weld)
    };
    let mut through = false;
    for chain in chains(sections, rank, &on_outline, weld)? {
        let (from, to) = (chain.first()?.from, chain.last()?.to);
        let (k, (a, b)) = loops.iter().enumerate().find_map(|(k, steps)| {
            let at = |p: Point3| steps.iter().position(|s| (s.from - p).length() <= weld);
            at(from).zip(at(to)).map(|ends| (k, ends))
        })?;
        if a == b {
            return None;
        }
        let steps = loops.swap_remove(k);
        let run = |i: usize, j: usize| {
            let count = (j + steps.len() - i) % steps.len();
            steps.iter().cycle().skip(i).take(count).cloned()
        };
        let beside: Vec<Step> = run(a, b)
            .chain(chain.iter().rev().map(Step::back))
            .collect();
        let past: Vec<Step> = run(b, a).chain(chain.iter().cloned()).collect();
        // A chain from one rim to the other parts the two copies of the
        // seam.
        through |= [&beside, &past]
            .iter()
            .all(|steps| steps.iter().any(|s| s.seam));
        loops.push(beside);
        loops.push(past);
    }
    if through {
        loops = joined_at_the_seam(loops)?;
    }
    let whole = outlined(surface, &outline(topo, face.outer_wire(), edge_images)?)?.1;
    let mut pieces = Vec::with_capacity(loops.len());
    let mut covered = 0.0;
    for steps in &loops {
        let (outer_wire, uv) = outlined(surface, steps)?;
        let area = super::signed_area_2d(&uv);
        covered += area;
        let inside = super::point_inside_region_uv(&uv, &[])?;
        // A piece wound against its wall runs out of it.
        if area * super::signed_area_2d(&whole) <= 0.0 || !point_in_polygon_2d(inside, &uv) {
            return None;
        }
        let into = |t: f64, (lo, hi): (f64, f64)| {
            if t < lo || t > hi {
                lo + (t - lo).rem_euclid(hi - lo)
            } else {
                t
            }
        };
        let interior = sheet.evaluate(
            into(inside.x(), sheet.domain_u()),
            into(inside.y(), sheet.domain_v()),
        );
        pieces.push(SplitSubFace {
            surface: surface.clone(),
            outer_wire,
            inner_wires: Vec::new(),
            reversed: face.is_reversed(),
            parent: face_id,
            rank,
            precomputed_interior: Some(interior),
        });
    }
    let total = super::signed_area_2d(&whole);
    ((covered - total).abs() <= 1e-3 * total.abs()).then_some(pieces)
}

/// `loops` with the two that hold one copy of the seam each joined along it.
/// `None` where the seam is in pieces, and where the two are one piece of the
/// wall, cut open along a single chain from rim to rim.
fn joined_at_the_seam(loops: Vec<Vec<Step>>) -> Option<Vec<Vec<Step>>> {
    let (seamed, mut rest): (Vec<_>, Vec<_>) = loops
        .into_iter()
        .partition(|steps| steps.iter().any(|s| s.seam));
    let [first, second] = seamed.as_slice() else {
        return None;
    };
    let past_seam = |steps: &[Step]| {
        let at = steps.iter().position(|s| s.seam)?;
        let once = steps.iter().filter(|s| s.seam).count() == 1;
        let count = steps.len() - 1;
        once.then(|| {
            let run = steps.iter().cycle().skip(at + 1).take(count);
            run.cloned().collect::<Vec<_>>()
        })
    };
    let mut joined = past_seam(first)?;
    joined.extend(past_seam(second)?);
    let cut_open = joined.iter().enumerate().any(|(k, s)| {
        s.pcurve.is_some()
            && joined[k + 1..]
                .iter()
                .any(|t| t.pcurve.is_some() && t.from == s.to && t.to == s.from)
    });
    if cut_open {
        return None;
    }
    rest.push(joined);
    Some(rest)
}

/// The face's outer wire in the pieces its edges are cut into.
fn outline<S: std::hash::BuildHasher>(
    topo: &Topology,
    wire: brepkit_topology::wire::WireId,
    edge_images: &HashMap<EdgeId, Vec<EdgeId>, S>,
) -> Option<Vec<Step>> {
    let wire = topo.wire(wire).ok()?;
    let mut steps = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let seam = wire
            .edges()
            .iter()
            .filter(|other| other.edge() == oe.edge())
            .count()
            == 2;
        let from = topo.vertex(oe.oriented_start(edge)).ok()?.point();
        let pieces = match edge_images.get(&oe.edge()) {
            Some(images) if images.len() > 1 => {
                // Every piece of a closed rim starts where another ends, so
                // the walk reads which way it runs off the rim's own sense.
                if edge.start() == edge.end() {
                    let mut pieces: Vec<(EdgeId, bool)> =
                        images.iter().map(|&i| (i, oe.is_forward())).collect();
                    if !oe.is_forward() {
                        pieces.reverse();
                    }
                    pieces
                } else {
                    chain_images(topo, from, images)?
                }
            }
            Some(images) if images.len() == 1 => vec![(images[0], oe.is_forward())],
            _ => vec![(oe.edge(), oe.is_forward())],
        };
        for (id, forward) in pieces {
            let piece = topo.edge(id).ok()?;
            let start = topo.vertex(piece.start()).ok()?.point();
            let end = topo.vertex(piece.end()).ok()?.point();
            let (from, to) = if forward { (start, end) } else { (end, start) };
            steps.push(Step {
                curve: piece.curve().clone(),
                pcurve: None,
                from,
                to,
                forward,
                seam,
                pave_block_id: None,
            });
        }
    }
    let joined = (0..steps.len())
        .all(|k| (steps[k].to - steps[(k + 1) % steps.len()].from).length() <= 1e-5);
    joined.then_some(steps)
}

/// Every section in chains that leave the outline at one of its vertices and
/// meet it again at another. `None` if a section belongs to no such chain.
fn chains(
    sections: &[SectionEdge],
    rank: Rank,
    on_outline: &dyn Fn(Point3) -> bool,
    weld: f64,
) -> Option<Vec<Vec<Step>>> {
    let step = |s: &SectionEdge| Step {
        curve: s.curve_3d.clone(),
        pcurve: Some(match rank {
            Rank::A => s.pcurve_a.clone(),
            Rank::B => s.pcurve_b.clone(),
        }),
        from: s.start,
        to: s.end,
        forward: true,
        seam: false,
        pave_block_id: s.pave_block_id,
    };
    let steps: Vec<Step> = sections.iter().map(step).collect();
    let mut used: HashSet<usize> = HashSet::new();
    let mut out = Vec::new();
    while used.len() < steps.len() {
        let (first, mut at) = steps.iter().enumerate().find_map(|(k, s)| {
            if used.contains(&k) {
                None
            } else if on_outline(s.from) {
                Some((k, s.clone()))
            } else {
                on_outline(s.to).then(|| (k, s.back()))
            }
        })?;
        used.insert(first);
        let mut chain = vec![at.clone()];
        while !on_outline(at.to) {
            let mut next = steps.iter().enumerate().filter_map(|(k, s)| {
                if used.contains(&k) {
                    None
                } else if (s.from - at.to).length() <= weld {
                    Some((k, s.clone()))
                } else {
                    ((s.to - at.to).length() <= weld).then(|| (k, s.back()))
                }
            });
            let (k, found) = next.next()?;
            // Three sections at one point are no chain.
            if next.next().is_some() {
                return None;
            }
            used.insert(k);
            at = found;
            chain.push(at.clone());
        }
        out.push(chain);
    }
    Some(out)
}

/// The steps as a wire, and its outline in `(u, v)`, each carried on from the
/// one before across the surface's seam.
fn outlined(
    surface: &FaceSurface,
    steps: &[Step],
) -> Option<(Vec<OrientedPCurveEdge>, Vec<Point2>)> {
    use brepkit_math::traits::ParametricSurface;
    let FaceSurface::Nurbs(sheet) = surface else {
        return None;
    };
    let span = |closed: Option<(f64, f64)>| closed.map(|(lo, hi)| hi - lo);
    let periods = (span(sheet.closed_u()), span(sheet.closed_v()));
    let beside = |t: f64, anchor: f64, period: Option<f64>| {
        period.map_or(t, |p| t + p * ((anchor - t) / p).round())
    };
    // Begun on a step that leaves the seam, so its side of the seam is read
    // off the step's own middle and not its end.
    let first = steps.iter().position(|s| !s.seam)?;
    let mut uv: Vec<Point2> = Vec::new();
    let mut wire = Vec::with_capacity(steps.len());
    for s in steps.iter().cycle().skip(first).take(steps.len()) {
        let (stored_from, stored_to) = if s.forward {
            (s.from, s.to)
        } else {
            (s.to, s.from)
        };
        let (t0, t1) = s.curve.domain_with_endpoints(stored_from, stored_to);
        let mut run: Vec<Point2> = Vec::new();
        for k in 0..=SAMPLES {
            let f = f64::from(k) / f64::from(SAMPLES);
            let f = if s.forward { f } else { 1.0 - f };
            let p = s
                .curve
                .evaluate_with_endpoints(t0 + (t1 - t0) * f, stored_from, stored_to);
            let (u, v) = surface.project_point(p)?;
            let q = match run.last().or_else(|| uv.last()) {
                Some(a) => Point2::new(beside(u, a.x(), periods.0), beside(v, a.y(), periods.1)),
                None => Point2::new(u, v),
            };
            run.push(q);
        }
        let (start_uv, end_uv) = (*run.first()?, *run.last()?);
        let pcurve = match &s.pcurve {
            Some(pcurve) => pcurve.clone(),
            None => crate::builder::pcurve_compute::compute_pcurve_on_surface(
                &s.curve,
                s.from,
                s.to,
                surface,
                &[],
                None,
            ),
        };
        wire.push(OrientedPCurveEdge {
            curve_3d: s.curve.clone(),
            pcurve,
            start_uv,
            end_uv,
            start_3d: s.from,
            end_3d: s.to,
            forward: s.forward,
            source_edge_idx: None,
            pave_block_id: s.pave_block_id,
        });
        run.pop();
        uv.extend(run);
    }
    // A loop that winds the wall is no outline.
    let (a, b) = (*uv.first()?, wire.last()?.end_uv);
    ((a - b).length() <= 1e-4 * (1.0 + a.x().abs().max(a.y().abs()))).then_some((wire, uv))
}
