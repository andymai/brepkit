//! Rounds wider than a face beside them, cut off at the faces beyond.
//!
//! Where a round is wider than one of its two faces, its contact
//! leaves that face over a convex crease. The round stays tangent to the
//! face's surface carried on past the crease, and ends sharply where it
//! meets the faces beyond, the narrow face going there. In places the face
//! may be wide enough, and the contact lies on it as usual.
//!
//! The band is walked with its contact let past the face. Its free side is
//! then followed along the edge, section by section: where the contact lies
//! on the narrow face it is the contact, and elsewhere the point where the
//! section's arc, run from the other face's contact, leaves the part through
//! a face beyond. It passes from face to face where an edge of the part
//! crosses the band. Each face is then left with the parts of its outline
//! that the round does not take off, joined by the pieces of that side.
//!
//! An open round's band is carried on past both ends of its edge, and its
//! outline followed over the end faces as well.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};

use brepkit_math::aabb::Aabb3;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::fitting::interpolate;
use brepkit_math::nurbs::projection::project_point_to_curve;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::OrientedEdge;

use crate::BlendError;
use crate::fillet_plan::FilletPlan;
use crate::radius_law::RadiusLaw;
use crate::rim_roll_over::{
    Curve, add_face, along, arc, carry_pcurves, copy_face, edges_paired, flip, outward,
    outward_wires,
};
use crate::stripe::{Stripe, StripeResult};
use crate::walker::interpolate_blend_surface;

use super::tangent_hand_over;

/// How near two ends lie to be one.
const SAME: f64 = 1e-6;

/// Sections of each band a point's place along it is first looked for among.
const ALONG: u32 = 128;

/// Points of each edge of the part read for where it crosses the band.
const ON_EDGE: u32 = 128;

/// How far a followed side may lie off the one it is fitted to.
const FIT: f64 = 2e-7;

/// How far off it may lie where the part's own faces and edges lie that far
/// off one another: the edge then has that as its tolerance.
const LOOSE_FIT: f64 = 5e-5;

/// How far, for each unit of the radius, an edge of the part may pass from a
/// contact it crosses: an edge read from a file can lie off its faces.
const LOOSE: f64 = 2e-3;

/// How many radii from a band's centre line more is asked of a point.
const NEAR: f64 = 25.0;

/// How far past a band's end, for its whole width or length, a crossing with
/// a face is looked for.
const PAST: f64 = 1e-2;

/// How far, for each unit of the radius, a corner of the part may lie off the
/// held contact to be on it.
const CORNER: f64 = 1e-4;

/// Less far across the band than this is at the held contact.
const CONTACT: f64 = 1e-3;

/// How far back, for each run of the chain, the free side may step from one
/// edge it crosses to the next: two that meet near it can cross it a little
/// out of order.
const STEP_BACK: f64 = 1e-3;

thread_local! {
    /// Whether contacts may run past their faces, on the faces' surfaces.
    static PAST_FACES: Cell<bool> = const { Cell::new(false) };
}

/// Whether a round is being walked whose contacts may leave their faces.
pub(super) fn past_faces() -> bool {
    PAST_FACES.with(Cell::get)
}

/// Runs `walk` with contacts let past their faces.
fn letting_past<T>(walk: impl FnOnce() -> T) -> T {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            PAST_FACES.with(|p| p.set(self.0));
        }
    }
    let _back = Back(PAST_FACES.with(|p| p.replace(true)));
    walk()
}

fn failure(why: &str) -> BlendError {
    BlendError::PlanningFailure {
        reason: format!("cutting a round off at the faces beyond: {why}"),
    }
}

/// One section of a band: the ball's centre and the contacts on the face
/// that holds the round (`held`) and on the narrow one (`free`).
#[derive(Clone, Copy)]
struct Section {
    centre: Point3,
    held: Point3,
    free: Point3,
}

impl Section {
    fn radius(&self) -> f64 {
        (self.held - self.centre).length()
    }

    /// How far `q` stands inside each end of the arc's wedge, along the
    /// section: below zero past the held contact, and past the free one.
    fn inside(&self, q: Point3) -> [f64; 2] {
        let (a, b) = (self.held - self.centre, self.free - self.centre);
        let n = a.cross(b);
        let (size, r) = (n.length(), self.radius());
        if size <= 0.0 || r <= 0.0 {
            return [-1.0; 2];
        }
        let d = q - self.centre;
        [
            a.cross(d).dot(n) / (size * r),
            d.cross(b).dot(n) / (size * r),
        ]
    }

    /// How far off the section's plane `q` lies, and on which side.
    fn off_plane(&self, q: Point3) -> f64 {
        let n = (self.held - self.centre).cross(self.free - self.centre);
        (q - self.centre).dot(n) / n.length().max(f64::MIN_POSITIVE)
    }

    /// Whether the round takes off `q`, a point of the part, or one up to
    /// `slack` under the round.
    fn takes(&self, q: Point3, slack: f64) -> bool {
        let r = self.radius();
        let cos =
            ((self.held - self.centre).dot(self.free - self.centre) / (r * r)).clamp(-1.0, 1.0);
        // The corner between the two tangent planes is as far out as the
        // edge, near enough, for walls that bend little over the round.
        let corner = r / (0.5 * (1.0 + cos)).sqrt().max(0.05);
        let d = (q - self.centre).length();
        d > r - slack && d < 1.5 * corner && self.inside(q).iter().all(|&x| x > 0.0)
    }
}

/// One picked edge's band, run the way the chain does.
#[derive(Clone)]
struct Run {
    /// The face that holds the round, and the narrow one.
    held: FaceId,
    free: FaceId,
    /// The band, and the surface its face is given.
    band: NurbsSurface,
    surface: FaceSurface,
    /// Whether the band runs across from the narrow face, and along against
    /// the chain.
    across: bool,
    back: bool,
    sections: Vec<Section>,
    /// How far the centres of two sections next to each other lie apart.
    apart: f64,
    /// A box round all that is near the band.
    reach: Aabb3,
}

impl Run {
    /// The band's point `a` of the way from the held contact to the free
    /// one, `s` of the way along.
    fn at(&self, a: f64, s: f64) -> Point3 {
        let ((u0, u1), (v0, v1)) = (self.band.domain_u(), self.band.domain_v());
        let a = if self.across { 1.0 - a } else { a };
        let s = if self.back { 1.0 - s } else { s };
        self.band
            .evaluate((u1 - u0).madd(a, u0), (v1 - v0).madd(s, v0))
    }

    fn section(&self, s: f64) -> Section {
        let (held, free, top) = (self.at(0.0, s), self.at(1.0, s), self.at(0.5, s));
        // The circle through the three.
        let (a, b) = (held - top, free - top);
        let n = a.cross(b);
        let to = (n.cross(a) * b.dot(b) + b.cross(n) * a.dot(a)) * (0.5 / n.dot(n));
        Section {
            centre: top + to,
            held,
            free,
        }
    }

    /// The contact from `s0` to `s1`, run that way: the held one or the free.
    fn contact(&self, free: bool, s0: f64, s1: f64) -> Result<EdgeCurve, BlendError> {
        let last = self.band.control_points().len() - 1;
        let side = super::band_side(&self.band, if free == self.across { 0 } else { last })?;
        let (v0, v1) = side.domain();
        let (s0, s1) = if self.back {
            (1.0 - s1, 1.0 - s0)
        } else {
            (s0, s1)
        };
        let (lo, hi) = ((v1 - v0).madd(s0, v0), (v1 - v0).madd(s1, v0));
        let span = 1e-12 * (v1 - v0);
        let mut piece = side;
        if lo - v0 > span {
            piece = brepkit_math::nurbs::knot_ops::curve_split(&piece, lo)?.1;
        }
        if v1 - hi > span {
            piece = brepkit_math::nurbs::knot_ops::curve_split(&piece, hi)?.0;
        }
        let piece = EdgeCurve::NurbsCurve(piece);
        Ok(if self.back { piece.reversed()? } else { piece })
    }
}

/// A place along the chain: the run, and how far along it.
type Place = (usize, f64);

/// The chain of bands.
struct Chain {
    runs: Vec<Run>,
    closed: bool,
    /// The stretch of an open chain that the part's round takes up.
    span: (f64, f64),
}

impl Chain {
    /// Where `q` lies along the chain, and the section there.
    fn place(&self, q: Point3) -> (Place, Section) {
        let mut best = (f64::INFINITY, 0, 0);
        for (i, run) in self.runs.iter().enumerate() {
            for (k, s) in run.sections.iter().enumerate() {
                let d = (q - s.centre).length();
                if d < best.0 {
                    best = (d, i, k);
                }
            }
        }
        let (_, i, k) = best;
        let step = 1.0 / f64::from(ALONG);
        let n = self.runs.len();
        #[allow(clippy::cast_precision_loss)]
        let s = k as f64 * step;
        // At an end of its run the nearest section may be the next run's.
        let mut spans = vec![(i, (s - step).max(0.0), (s + step).min(1.0))];
        if k == 0 && (self.closed || i > 0) {
            spans.push(((i + n - 1) % n, 1.0 - step, 1.0));
        }
        if s >= 1.0 && (self.closed || i + 1 < n) {
            spans.push(((i + 1) % n, 0.0, step));
        }
        // Where the plane of the section holds `q`: how far off it `q` lies
        // changes sign there.
        let mut found = (f64::INFINITY, (i, s));
        for (i, mut lo, mut hi) in spans {
            let off = |s: f64| self.runs[i].section(s).off_plane(q);
            let side = off(lo) > 0.0;
            if (off(hi) > 0.0) != side {
                for _ in 0..50 {
                    let mid = f64::midpoint(lo, hi);
                    if (off(mid) > 0.0) == side {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
            }
            for s in [lo, hi] {
                let d = off(s).abs();
                if d < found.0 {
                    found = (d, (i, s));
                }
            }
        }
        let place = found.1;
        (place, self.runs[place.0].section(place.1))
    }

    /// Whether `q` is near enough to a band to ask more of it.
    fn near(&self, q: Point3) -> bool {
        self.runs.iter().any(|run| {
            run.reach.contains_point(q)
                && run
                    .sections
                    .iter()
                    .any(|s| (q - s.centre).length() < NEAR * s.radius())
        })
    }

    /// Whether `q` lies further than `by` outside every ball of the round:
    /// told from the sections alone, so at little cost.
    fn clear_of(&self, q: Point3, by: f64) -> bool {
        self.runs.iter().all(|run| {
            run.sections
                .iter()
                .all(|s| (q - s.centre).length() > s.radius() + run.apart + by)
        })
    }

    fn takes(&self, q: Point3, slack: f64) -> bool {
        if !self.near(q) {
            return false;
        }
        let ((run, s), section) = self.place(q);
        #[allow(clippy::cast_precision_loss)]
        let at = run as f64 + s;
        section.takes(q, slack)
            && (self.closed
                || (at >= self.span.0 && at <= self.span.1 && section.off_plane(q).abs() < 1e-6))
    }

    /// Whether `q` stands out past neither wall of `run` by more than `by`.
    fn within_walls(
        &self,
        topo: &Topology,
        run: usize,
        q: Point3,
        by: f64,
    ) -> Result<bool, BlendError> {
        let run = &self.runs[run];
        Ok(out_of(topo, run.held, q)? <= by && out_of(topo, run.free, q)? <= by)
    }

    /// Whether `q` lies further than `by` from all that the round takes off.
    fn leaves(&self, topo: &Topology, q: Point3, by: f64) -> Result<bool, BlendError> {
        let ((run, _), section) = self.place(q);
        let deep = section.radius() - (q - section.centre).length();
        Ok(deep > by
            || section.inside(q).iter().any(|&x| x < -by)
            || section.off_plane(q).abs() > by
            || !self.within_walls(topo, run, q, by)?)
    }
}

/// What an edge crosses: a contact (the held one, or the free) or the band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Side {
    Held,
    Free,
    Band,
}

/// Where an edge of the part crosses the band's outline, or a corner of the
/// part lies on the held contact.
#[derive(Clone)]
struct Node {
    place: Place,
    /// The edge, and how far along it; `None` at a corner.
    edge: Option<(EdgeId, f64)>,
    /// The faces that meet there.
    faces: Vec<FaceId>,
    side: Side,
    vertex: VertexId,
}

impl Node {
    fn on(&self, edge: EdgeId) -> bool {
        self.edge.is_some_and(|(e, _)| e == edge)
    }
}

/// One piece of a side of the band on one face.
#[derive(Clone)]
struct Piece {
    face: FaceId,
    edge: EdgeId,
    from: VertexId,
    to: VertexId,
    run: usize,
    /// Whether it is the held side.
    held: bool,
    /// Its middle, and the section there.
    middle: Point3,
    section: Section,
    ahead: Vec3,
}

/// A part rounded by [`round`].
pub struct Rounded {
    /// The part, its round made.
    pub solid: SolidId,
    /// The round's faces.
    pub bands: Vec<FaceId>,
    /// The edges rounded: a picked one with no angle is left alone.
    pub edges: Vec<EdgeId>,
    /// The faces of the part that went whole.
    pub gone: Vec<FaceId>,
    chain: Chain,
}

impl Rounded {
    /// Whether the round leaves `q`, a place on a face that went whole: it
    /// lies further than `by` from all that the round takes off. Such a face
    /// is the floor of a dimple whose mouth lies under the round, or the top
    /// of a pin.
    ///
    /// # Errors
    ///
    /// Topology lookups, and a place with no foot on a wall of the round.
    pub fn leaves(&self, topo: &Topology, q: Point3, by: f64) -> Result<bool, BlendError> {
        self.chain.leaves(topo, q, by)
    }
}

/// Why one way of building the round came to nothing.
enum Refused<E> {
    Built(BlendError),
    Checked(E),
    NotSound,
}

/// Rounds `edges`, one smooth chain of convex edges, at `radius`.
///
/// One of each edge's faces is narrower than the round and ends in a convex
/// crease, in places or all along. Either may be the one, so both are tried:
/// `sound` says whether what is built is a sound round of the part. `None`
/// where the edges are not that, and nothing is left of what was built.
///
/// # Errors
///
/// Topology lookups, and the errors of `sound`.
pub fn round<E: From<BlendError>>(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
    sound: impl Fn(&Topology, &Rounded) -> Result<bool, E>,
) -> Result<Option<Rounded>, E> {
    let stripes = match letting_past(|| stripes(topo, solid, edges, radius)) {
        Ok(stripes) => stripes,
        Err(error @ BlendError::Topology(_)) => return Err(error.into()),
        Err(error) => {
            log::debug!("{error}");
            return Ok(None);
        }
    };
    let edges: Vec<EdgeId> = stripes
        .iter()
        .flat_map(|sr| sr.stripe.spine_edges().iter().copied())
        .collect();
    for held in 0..2 {
        let made = topo.transaction(|topo| {
            let chain = chain(&stripes, held).map_err(Refused::Built)?;
            let (solid, bands, gone) = make(topo, solid, &edges, &chain).map_err(Refused::Built)?;
            let rounded = Rounded {
                solid,
                bands,
                edges: edges.clone(),
                gone,
                chain,
            };
            match sound(topo, &rounded) {
                Ok(true) => Ok(rounded),
                Ok(false) => Err(Refused::NotSound),
                Err(error) => Err(Refused::Checked(error)),
            }
        });
        match made {
            Ok(rounded) => return Ok(Some(rounded)),
            Err(Refused::Built(error @ BlendError::Topology(_))) => return Err(error.into()),
            Err(Refused::Checked(error)) => return Err(error),
            Err(Refused::Built(error)) => log::debug!("{error}"),
            Err(Refused::NotSound) => {}
        }
    }
    Ok(None)
}

fn stripes(
    topo: &Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Vec<StripeResult>, BlendError> {
    let plan = FilletPlan::build(
        topo,
        solid,
        &[(edges.to_vec(), RadiusLaw::Constant(radius))],
    )?;
    let adjacency = topo.build_adjacency(solid)?;
    let mut stripes: Vec<StripeResult> = Vec::with_capacity(plan.contours.len());
    for contour in &plan.contours {
        stripes.push(super::compute_stripe_for_contour(
            topo, &adjacency, contour,
        )?);
    }
    tangent_hand_over::hand_over_at_tangent_walls(topo, &plan, &mut stripes, 0.0, None, true)?;
    for sr in &mut stripes {
        if sr.stripe.spine.is_closed() {
            let vertex = topo.edge(sr.stripe.spine_edges()[0])?.start();
            crate::builder_utils::close_on_seam(topo, vertex, &mut sr.stripe)?;
        }
    }
    Ok(stripes)
}

/// The stripes end to end, the first one's `held` side the one that holds
/// the round.
fn chain(stripes: &[StripeResult], held: usize) -> Result<Chain, BlendError> {
    let run =
        |stripe: &Stripe, across: bool, back: bool, past: [bool; 2]| -> Result<Run, BlendError> {
            if !matches!(
                stripe.surface,
                FaceSurface::Nurbs(_) | FaceSurface::Cylinder(_)
            ) {
                return Err(failure("a round that is neither walked nor straight"));
            }
            // Carried on past an end of the chain, the way the chain runs.
            let past = if back { [past[1], past[0]] } else { past };
            let (band, surface) = if past == [false; 2] {
                let band = match &stripe.surface {
                    FaceSurface::Nurbs(band) => band.clone(),
                    _ => interpolate_blend_surface(&stripe.sections)?,
                };
                (band, stripe.surface.clone())
            } else {
                let mut sections = Vec::new();
                if past[0] {
                    sections.extend(stripe.beyond[0].iter().rev().cloned());
                }
                sections.extend(stripe.sections.iter().cloned());
                if past[1] {
                    sections.extend(stripe.beyond[1].iter().cloned());
                }
                let band = interpolate_blend_surface(&sections)?;
                let surface = match &stripe.surface {
                    FaceSurface::Nurbs(_) => FaceSurface::Nurbs(band.clone()),
                    other => other.clone(),
                };
                (band, surface)
            };
            let faces = if across {
                [stripe.face2, stripe.face1]
            } else {
                [stripe.face1, stripe.face2]
            };
            let mut run = Run {
                held: faces[0],
                free: faces[1],
                band,
                surface,
                across,
                back,
                sections: Vec::new(),
                apart: 0.0,
                reach: Aabb3::from_points([]),
            };
            run.sections = (0..=ALONG)
                .map(|k| run.section(f64::from(k) / f64::from(ALONG)))
                .collect();
            run.apart = run
                .sections
                .windows(2)
                .map(|pair| (pair[1].centre - pair[0].centre).length())
                .fold(0.0, f64::max);
            let widest = run.sections.iter().map(Section::radius).fold(0.0, f64::max);
            run.reach =
                Aabb3::from_points(run.sections.iter().map(|s| s.centre)).expanded(NEAR * widest);
            Ok(run)
        };
    let meet = |a: &Section, b: &Section| {
        (a.held - b.held).length() < SAME && (a.free - b.free).length() < SAME
    };
    let first = stripes.first().ok_or_else(|| failure("no round"))?;
    // Each stripe's place in the chain, and the way it is run.
    let whole = [false; 2];
    let mut runs = vec![run(&first.stripe, held == 1, false, whole)?];
    let mut order = vec![(0, held == 1, false)];
    let mut left: Vec<usize> = (1..stripes.len()).collect();
    while !left.is_empty() {
        let (start, end) = (runs[0].section(0.0), runs[runs.len() - 1].section(1.0));
        let mut next = None;
        'left: for (k, &at) in left.iter().enumerate() {
            for (across, back) in [(false, false), (false, true), (true, false), (true, true)] {
                let run = run(&stripes[at].stripe, across, back, whole)?;
                if meet(&end, &run.section(0.0)) {
                    next = Some((k, false, run, (at, across, back)));
                    break 'left;
                }
                if meet(&run.section(1.0), &start) {
                    next = Some((k, true, run, (at, across, back)));
                    break 'left;
                }
            }
        }
        let (k, before, run, how) =
            next.ok_or_else(|| failure("rounds that do not run on smoothly"))?;
        left.remove(k);
        let place = if before { 0 } else { runs.len() };
        runs.insert(place, run);
        order.insert(place, how);
    }
    let closed = meet(&runs[runs.len() - 1].section(1.0), &runs[0].section(0.0));
    if !closed {
        let last = runs.len() - 1;
        for place in [0, last] {
            let (at, across, back) = order[place];
            runs[place] = run(
                &stripes[at].stripe,
                across,
                back,
                [place == 0, place == last],
            )?;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let span = (0.0, runs.len() as f64);
    Ok(Chain { runs, closed, span })
}

/// How far `p` stands out of the part through `face`'s surface.
fn out_of(topo: &Topology, face: FaceId, p: Point3) -> Result<f64, BlendError> {
    let data = topo.face(face)?;
    if let FaceSurface::Plane { normal, d } = data.surface() {
        let h = normal.dot(p - Point3::new(0.0, 0.0, 0.0)) - d;
        return Ok(if data.is_reversed() { -h } else { h });
    }
    let (u, v) = data
        .surface()
        .project_point(p)
        .ok_or_else(|| failure("a point with no foot on a face"))?;
    let foot = data
        .surface()
        .evaluate(u, v)
        .ok_or_else(|| failure("a point with no foot on a face"))?;
    let n = data.surface().normal(u, v);
    let h = (p - foot).dot(n);
    Ok(if data.is_reversed() { -h } else { h })
}

/// How far across its arc the section at `s` leaves the part through
/// `face`'s surface, run from the held contact; `None` where it does not.
fn exit(topo: &Topology, face: FaceId, run: &Run, s: f64) -> Result<Option<f64>, BlendError> {
    const STEPS: u32 = 16;
    let f = |a: f64| out_of(topo, face, run.at(a, s));
    let mut lo = (0.0, f(0.0)?);
    if lo.1 > 0.0 {
        return Ok(None);
    }
    for k in 1..=STEPS {
        let a = f64::from(k) / f64::from(STEPS);
        let mut hi = (a, f(a)?);
        if hi.1 <= 0.0 {
            lo = hi;
            continue;
        }
        for turn in 0..80 {
            let a = if turn % 3 == 2 {
                f64::midpoint(lo.0, hi.0)
            } else {
                (hi.0 - lo.0).madd(-lo.1 / (hi.1 - lo.1), lo.0)
            };
            let h = f(a)?;
            if h <= 0.0 {
                lo = (a, h);
            } else {
                hi = (a, h);
            }
            if hi.0 - lo.0 < 1e-13 || h.abs() < 1e-12 {
                return Ok(Some(a));
            }
        }
        return Ok(Some(f64::midpoint(lo.0, hi.0)));
    }
    Ok(None)
}

/// The corners of the part on the held contact: a round that ended on the
/// round's own wall before, as wide, ends at such a one.
fn corners(
    topo: &Topology,
    chain: &Chain,
    order: &[EdgeId],
    beside: &HashMap<EdgeId, Vec<FaceId>>,
    picked: &HashSet<EdgeId>,
) -> Result<Vec<Node>, BlendError> {
    let held: HashSet<FaceId> = chain.runs.iter().map(|r| r.held).collect();
    let mut at: Vec<(VertexId, Vec<FaceId>)> = Vec::new();
    let mut ends: HashSet<VertexId> = HashSet::new();
    for &edge in order {
        let data = topo.edge(edge)?;
        for v in [data.start(), data.end()] {
            if picked.contains(&edge) {
                ends.insert(v);
            }
            let k = at.iter().position(|(u, _)| *u == v).unwrap_or_else(|| {
                at.push((v, Vec::new()));
                at.len() - 1
            });
            for &face in &beside[&edge] {
                if !at[k].1.contains(&face) {
                    at[k].1.push(face);
                }
            }
        }
    }
    let mut found = Vec::new();
    for (vertex, faces) in at {
        let q = topo.vertex(vertex)?.point();
        if ends.contains(&vertex) || !faces.iter().any(|f| held.contains(f)) || !chain.near(q) {
            continue;
        }
        let (place, section) = chain.place(q);
        let gap = (q - section.held).length();
        if gap < CORNER * section.radius() {
            log::debug!("cut off: corner {vertex:?} by {place:?}, gap {gap:e}");
            found.push(Node {
                place,
                edge: None,
                faces,
                side: Side::Held,
                vertex,
            });
        }
    }
    Ok(found)
}

/// Where `edge` crosses the band's outline, but at the `corners`.
fn crossings(
    topo: &mut Topology,
    chain: &Chain,
    (edge, faces): (EdgeId, &[FaceId]),
    side: Side,
    corners: &[Node],
) -> Result<Vec<Node>, BlendError> {
    let curve = Curve::read(topo, edge)?;
    let at = |s: f64| curve.at(curve.param(s));
    let off = |q: Point3| -> (Place, f64) {
        let (place, section) = chain.place(q);
        let [held, free] = section.inside(q);
        let h = match side {
            Side::Held => held,
            Side::Free => free,
            Side::Band => (q - section.centre).length() - section.radius(),
        };
        (place, h)
    };
    let points: Vec<(f64, Point3)> = (0..=ON_EDGE)
        .map(|k| f64::from(k) / f64::from(ON_EDGE))
        .map(|s| (s, at(s)))
        .collect();
    // Each side lies on the balls: an edge crosses none within two places
    // of one that is further off than these are apart.
    let step = points
        .windows(2)
        .map(|pair| (pair[1].1 - pair[0].1).length())
        .fold(0.0, f64::max);
    let mut read: Vec<(f64, Option<f64>)> = points
        .into_iter()
        .map(|(s, q)| {
            let near = !chain.clear_of(q, 3.0 * step) && chain.near(q);
            (s, near.then(|| off(q).1))
        })
        .collect();
    // Two crossings between two places read show as a place nearer the side
    // than both beside it.
    let mut between = Vec::new();
    for k in 0..read.len() {
        let (before, after) = (read[k.saturating_sub(1)], read[(k + 1).min(read.len() - 1)]);
        let (Some(h0), Some(h), Some(h1)) = (before.1, read[k].1, after.1) else {
            continue;
        };
        let inside = h > 0.0;
        if (h0 > 0.0) != inside || (h1 > 0.0) != inside {
            continue;
        }
        if h.abs() > h0.abs() || h.abs() > h1.abs() {
            continue;
        }
        if let Some(found) = dips((before.0, after.0), |s| {
            let h = off(at(s)).1;
            if inside { h } else { -h }
        }) {
            between.push((found, Some(off(at(found)).1)));
        }
    }
    read.extend(between);
    read.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut found = Vec::new();
    let mut last: Option<(f64, f64)> = None;
    for (s, h) in read {
        let Some(h) = h else {
            last = None;
            continue;
        };
        if let Some((s0, h0)) = last
            && (h0 > 0.0) != (h > 0.0)
        {
            let (mut lo, mut hi) = (s0, s);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                if (off(at(mid)).1 > 0.0) == (h0 > 0.0) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let s = f64::midpoint(lo, hi);
            let q = at(s);
            let (place, _) = off(q);
            let section = chain.runs[place.0].section(place.1);
            let gap = match side {
                Side::Held => (q - section.held).length(),
                Side::Free => (q - section.free).length(),
                Side::Band => ((q - section.centre).length() - section.radius()).abs(),
            };
            let on = match side {
                Side::Held | Side::Free => gap < LOOSE * section.radius(),
                Side::Band => {
                    gap < 10.0 * SAME
                        && section.inside(q).iter().all(|&x| x > 0.0)
                        && section.off_plane(q).abs() < SAME
                }
            };
            log::debug!(
                "cut off: {edge:?} at {s:.6} by {place:?} on {side:?}, gap {gap:e}: {}",
                if on { "crosses" } else { "passes" }
            );
            let mut at_corner = false;
            for corner in corners {
                let p = topo.vertex(corner.vertex)?.point();
                at_corner |= (p - q).length() < 2.0 * CORNER * section.radius();
            }
            if on && !at_corner {
                if !(1e-9..=1.0 - 1e-9).contains(&s) {
                    return Err(failure("a corner of the part on the round's side"));
                }
                let vertex = topo.add_vertex(Vertex::new(q, 1e-7_f64.max(2.0 * gap)));
                found.push(Node {
                    place,
                    edge: Some((edge, s)),
                    faces: faces.to_vec(),
                    side,
                    vertex,
                });
            }
        }
        last = Some((s, h));
    }
    Ok(found)
}

/// A place between `lo` and `hi` where `h`, above zero at both and lowest
/// between them, is below zero.
fn dips((mut lo, mut hi): (f64, f64), h: impl Fn(f64) -> f64) -> Option<f64> {
    const GOLDEN: f64 = 0.618_033_988_749_894_9;
    let inner = |lo: f64, hi: f64| ((lo - hi).madd(GOLDEN, hi), (hi - lo).madd(GOLDEN, lo));
    let (mut a, mut b) = inner(lo, hi);
    let (mut at_a, mut at_b) = (h(a), h(b));
    for _ in 0..40 {
        if at_a < 0.0 {
            return Some(a);
        }
        if at_b < 0.0 {
            return Some(b);
        }
        if at_a < at_b {
            (hi, b, at_b) = (b, a, at_a);
            a = inner(lo, hi).0;
            at_a = h(a);
        } else {
            (lo, a, at_a) = (a, b, at_b);
            b = inner(lo, hi).1;
            at_b = h(b);
        }
    }
    None
}

/// The place as one number along the closed chain of `n` runs, one at a join
/// read as the start of the run after it.
fn measure((run, s): Place, n: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let (at, n) = (run as f64 + s, n as f64);
    let near = at.round();
    let at = if (at - near).abs() < 1e-5 { near } else { at };
    if at >= n { at - n } else { at }
}

/// The curve through the points `on` gives from nought to one, `p0` and `p1`
/// for its ends, and how far off it they lie where that is more than `FIT`.
fn fit(
    on: impl Fn(f64) -> Result<Point3, BlendError>,
    (p0, p1): (Point3, Point3),
) -> Result<(EdgeCurve, Option<f64>), BlendError> {
    let mut tried: Vec<(f64, NurbsCurve)> = Vec::new();
    let mut count = 16_u32;
    let mut points = vec![p0];
    for k in 1..count {
        points.push(on(f64::from(k) / f64::from(count))?);
    }
    points.push(p1);
    while count <= 512 {
        let curve = interpolate(&points, 3)?;
        let mut worst = 0.0_f64;
        // The points halfway, which the next curve goes through too.
        let mut finer = Vec::with_capacity(2 * points.len());
        for (k, &p) in (0..count).zip(&points) {
            let half = on((f64::from(k) + 0.5) / f64::from(count))?;
            worst = worst.max(project_point_to_curve(&curve, half, 1e-10)?.distance);
            finer.extend([p, half]);
        }
        if worst <= FIT {
            return Ok((EdgeCurve::NurbsCurve(curve), None));
        }
        finer.push(p1);
        points = finer;
        tried.push((worst, curve));
        // Twice the points twice over, and no closer for it.
        if let [.., (before, _), _, (now, _)] = tried.as_slice()
            && *now > 0.5 * before
        {
            break;
        }
        count *= 2;
    }
    // The part itself is no closer: as few points as come near the best.
    let best = tried.iter().map(|t| t.0).fold(f64::INFINITY, f64::min);
    log::debug!("cut off: a side stays {best:e} off its fit");
    tried
        .into_iter()
        .find(|t| t.0 <= 1.5 * best && t.0 <= LOOSE_FIT)
        .map(|(worst, curve)| (EdgeCurve::NurbsCurve(curve), Some(worst)))
        .ok_or_else(|| failure("a side that cannot be followed closely"))
}

/// The side of the band on `face`, from `s0` to `s1` of `run`, through the
/// points where the sections leave the part by it.
fn follow(
    topo: &Topology,
    face: FaceId,
    run: &Run,
    (s0, s1): (f64, f64),
    (p0, p1): (Point3, Point3),
) -> Result<(EdgeCurve, Option<f64>), BlendError> {
    let point = |s: f64| -> Result<Point3, BlendError> {
        let a = exit(topo, face, run, s)?
            .ok_or_else(|| failure("a section that does not leave through its face"))?;
        Ok(run.at(a, s))
    };
    fit(|t| point((s1 - s0).madd(t, s0)), (p0, p1))
}

/// The vertex and point where each join of two runs ends, on the held side
/// and on the free one.
type Joins = Vec<[Option<(VertexId, Point3)>; 2]>;

/// The way a side runs at `s`.
fn ahead(run: &Run, s: f64, held: bool) -> Vec3 {
    let (a, b) = ((s - 1e-4).max(0.0), (s + 1e-4).min(1.0));
    let (a, b) = (run.section(a), run.section(b));
    if held {
        b.held - a.held
    } else {
        b.centre - a.centre
    }
}

/// The direction into `face` from `edge` at `q`, a point on it.
fn into(
    topo: &Topology,
    face: FaceId,
    edge: EdgeId,
    along: f64,
) -> Result<Option<Vec3>, BlendError> {
    let curve = Curve::read(topo, edge)?;
    let q = curve.at(curve.param(along));
    let step = curve.at(curve.param((along + 1e-5).min(1.0)))
        - curve.at(curve.param((along - 1e-5).max(0.0)));
    let forward = outward_wires(topo, face, false)?
        .into_iter()
        .flatten()
        .find(|oe| oe.edge() == edge)
        .map(|oe| oe.is_forward());
    let Some(forward) = forward else {
        return Ok(None);
    };
    let step = if forward { step } else { -step };
    Ok(outward(topo, face, q)?.cross(step).normalize().ok())
}

/// Whether `beyond` rises out of `narrow` over a concave crease, read at the
/// place nearest `p` of the edges they share.
fn rises(topo: &Topology, narrow: FaceId, beyond: FaceId, p: Point3) -> Result<bool, BlendError> {
    let edges = |face: FaceId| -> Result<Vec<EdgeId>, BlendError> {
        Ok(outward_wires(topo, face, false)?
            .into_iter()
            .flatten()
            .map(|oe| oe.edge())
            .collect())
    };
    let own = edges(narrow)?;
    let mut nearest: Option<(f64, EdgeId, f64, Point3)> = None;
    for edge in edges(beyond)?.into_iter().filter(|e| own.contains(e)) {
        let curve = Curve::read(topo, edge)?;
        for k in 1..ON_EDGE {
            let along = f64::from(k) / f64::from(ON_EDGE);
            let q = curve.at(curve.param(along));
            let off = (q - p).length();
            if nearest.is_none_or(|(least, ..)| off < least) {
                nearest = Some((off, edge, along, q));
            }
        }
    }
    let Some((_, edge, along, q)) = nearest else {
        return Ok(false);
    };
    let Some(way) = into(topo, beyond, edge, along)? else {
        return Ok(false);
    };
    Ok(way.dot(outward(topo, narrow, q)?) > 1e-6)
}

/// A stretch of a closed chain's free side over one face.
struct Stretch {
    face: FaceId,
    from: usize,
    to: usize,
    /// Where it starts along the chain, and how far on it ends.
    at: f64,
    gap: f64,
}

/// What [`route`] searches among.
struct Crossed<'a> {
    /// Each crossing of the free side: where along the chain, the node, and
    /// the faces that may lie ahead of it, the likelier first.
    side: Vec<(f64, &'a Node, Vec<FaceId>)>,
    round: f64,
}

impl Crossed<'_> {
    /// Carries `path` on from its end over `face` until it is back at its
    /// start, once round. An edge crossed passes from one of its faces to
    /// the other.
    fn carry_on(&self, path: &mut Vec<Stretch>, here: usize, face: FaceId, left: &mut u32) -> bool {
        if *left == 0 {
            return false;
        }
        *left -= 1;
        let start = path.first().map_or(here, |s| s.from);
        let gone: f64 = path.iter().map(|s| s.gap).sum();
        let at = self.side[here].0;
        let back = STEP_BACK * self.round;
        let mut next: Vec<(f64, usize)> = (0..self.side.len())
            .filter(|&k| self.side[k].1.faces.contains(&face))
            .filter(|&k| k == start || path.iter().all(|s| s.from != k) && k != here)
            .map(|k| {
                let gap = (self.side[k].0 - at).rem_euclid(self.round);
                let gap = if k == here {
                    self.round
                } else if gap > self.round - back {
                    gap - self.round
                } else {
                    gap
                };
                (gap, k)
            })
            .filter(|(gap, _)| gone + gap < self.round + back)
            .collect();
        next.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (gap, k) in next {
            path.push(Stretch {
                face,
                from: here,
                to: k,
                at,
                gap,
            });
            if k == start {
                if (gone + gap - self.round).abs() < 1e-6 && self.leaves(k, face) == path[0].face {
                    return true;
                }
            } else {
                let ahead = self.leaves(k, face);
                if self.side[k].2.contains(&ahead) && self.carry_on(path, k, ahead, left) {
                    return true;
                }
            }
            path.pop();
        }
        false
    }

    /// The face past the edge crossed at `k`, come to over `face`.
    fn leaves(&self, k: usize, face: FaceId) -> FaceId {
        self.side[k]
            .1
            .faces
            .iter()
            .copied()
            .find(|&f| f != face)
            .unwrap_or(face)
    }
}

/// The free side of a closed chain, from face to face all the way round.
/// Edges the band crosses past where its sections leave the part are never
/// come to.
fn route<'a>(
    topo: &Topology,
    chain: &Chain,
    nodes: &'a [Node],
) -> Result<(Vec<&'a Node>, Vec<Stretch>), BlendError> {
    let n = chain.runs.len();
    let mut side = Vec::new();
    for node in nodes.iter().filter(|node| node.side != Side::Held) {
        let run = &chain.runs[node.place.0];
        let ahead = ahead(run, node.place.1, false).normalize()?;
        let mut faces = Vec::new();
        let Some((edge, along)) = node.edge else {
            continue;
        };
        for &face in &node.faces {
            let on = into(topo, face, edge, along)?.map_or(0.0, |d| d.dot(ahead));
            faces.push((on, face));
        }
        // Which way the contact crosses the edge of its own face is certain,
        // but for a seam, which has the face on both sides.
        let own = faces
            .iter()
            .find(|f| f.1 == run.free && node.faces.len() > 1)
            .copied();
        if let Some((on, face)) = own
            && node.side == Side::Free
            && on.abs() > 1e-3
        {
            faces.retain(|f| (f.1 == face) == (on > 0.0));
        }
        faces.sort_by(|a, b| b.0.total_cmp(&a.0));
        side.push((
            measure(node.place, n),
            node,
            faces.into_iter().map(|f| f.1).collect::<Vec<_>>(),
        ));
    }
    side.sort_by(|a, b| a.0.total_cmp(&b.0));
    #[allow(clippy::cast_precision_loss)]
    let crossed = Crossed {
        side,
        round: n as f64,
    };
    let mut starts: Vec<usize> = (0..crossed.side.len()).collect();
    starts.sort_by_key(|&k| crossed.side[k].1.side != Side::Free);
    for start in starts {
        for &face in &crossed.side[start].2 {
            let mut path = Vec::new();
            if crossed.carry_on(&mut path, start, face, &mut 10_000) {
                for s in &path {
                    log::debug!(
                        "cut off: over {:?} from {:.6} on {:.6}",
                        s.face,
                        s.at,
                        s.gap
                    );
                }
                return Ok((crossed.side.iter().map(|s| s.1).collect(), path));
            }
        }
    }
    for (at, node, ahead) in &crossed.side {
        log::debug!(
            "cut off: {at:.6} {:?} between {:?}, ahead {ahead:?}",
            node.edge,
            node.faces
        );
    }
    Err(failure(
        "a free side that does not run on from face to face",
    ))
}

/// An end of a stretch: where along the chain, how far across the band, and
/// the vertex there.
type End = (f64, f64, VertexId);

/// Adds the pieces of the band's outline over `face` from `from` to `to`,
/// one for each run it passes, and the joins between.
fn over(
    topo: &mut Topology,
    chain: &Chain,
    face: FaceId,
    (from, to): (End, End),
    joins: &mut Joins,
    pieces: &mut Vec<Piece>,
) -> Result<(), BlendError> {
    let n = chain.runs.len();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut k = from.0.max(0.0).floor() as usize;
    if !chain.closed {
        k = k.min(n - 1);
    }
    let mut here = from;
    loop {
        #[allow(clippy::cast_precision_loss)]
        let start = k as f64;
        let run = &chain.runs[k % n];
        let last = to.0 <= start + 1.0 + 1e-9 || (!chain.closed && k + 1 == n);
        let end = if last {
            to
        } else {
            let share = (start + 1.0 - here.0) / (to.0 - here.0);
            let guess = (to.1 - here.1).madd(share, here.1);
            let a = if run.free == face {
                1.0
            } else {
                near(topo, face, run, (guess, 1.0), true)?.0
            };
            let p = run.at(a, 1.0);
            (start + 1.0, a, topo.add_vertex(Vertex::new(p, 1e-7)))
        };
        // A join where an edge is crossed is that crossing's vertex.
        for (place, vertex) in [(here.0, here.2), (end.0, end.2)] {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let join = place.round().max(0.0) as usize;
            #[allow(clippy::cast_precision_loss)]
            let on = (place - join as f64).abs() < 1e-9;
            if on && (chain.closed || (join > 0 && join < n)) {
                joins[join % n][1] = Some((vertex, topo.vertex(vertex)?.point()));
            }
        }
        let (s0, s1) = (here.0 - start, end.0 - start);
        if s0 < -1e-9 || s1 < -1e-9 {
            return Err(failure("a side that steps back over a join"));
        }
        let (s0, s1) = (s0.clamp(0.0, 1.0), s1.clamp(0.0, 1.0));
        let ends = (topo.vertex(here.2)?.point(), topo.vertex(end.2)?.point());
        let (curve, off, [middle, on], s) = if run.free == face {
            if s1 <= s0 {
                return Err(failure("a contact that runs back"));
            }
            let s = f64::midpoint(s0, s1);
            (
                run.contact(true, s0, s1)?,
                None,
                [run.at(1.0, s), run.at(1.0, (s1 - s0).madd(1e-3, s))],
                s,
            )
        } else {
            cross(topo, face, run, ((here.1, s0), (end.1, s1)), ends)?
        };
        let edge = topo.add_edge(Edge::with_tolerance(here.2, end.2, curve, off));
        pieces.push(Piece {
            face,
            edge,
            from: here.2,
            to: end.2,
            run: k % n,
            held: false,
            middle,
            section: run.section(s),
            ahead: on - middle,
        });
        if last {
            return Ok(());
        }
        here = end;
        k += 1;
    }
}

/// The two sides of a closed chain's band, a piece for each face and run.
#[allow(clippy::too_many_lines)]
fn closed_sides(
    topo: &mut Topology,
    chain: &Chain,
    nodes: &[Node],
    beside: &HashMap<EdgeId, Vec<FaceId>>,
) -> Result<(Vec<Piece>, Joins), BlendError> {
    let n = chain.runs.len();
    let free: HashSet<FaceId> = chain.runs.iter().map(|r| r.free).collect();
    let mut pieces: Vec<Piece> = Vec::new();
    // The held side, a piece for each run, cut where the face's edges cross.
    let mut joins: Vec<[Option<(VertexId, Point3)>; 2]> = vec![[None; 2]; n];
    for held in [true, false] {
        let mut stops: Vec<(f64, VertexId)> = nodes
            .iter()
            .filter(|node| (node.side == Side::Held) == held)
            .map(|node| (measure(node.place, n), node.vertex))
            .collect();
        if !held && !stops.is_empty() {
            let (side, path) = route(topo, chain, nodes)?;
            for stretch in path {
                let (from, to) = (side[stretch.from], side[stretch.to]);
                let (a0, _) = spot(topo, chain, from)?;
                let (a1, _) = spot(topo, chain, to)?;
                let from = (stretch.at, a0, from.vertex);
                let to = (stretch.at + stretch.gap, a1, to.vertex);
                over(
                    topo,
                    chain,
                    stretch.face,
                    (from, to),
                    &mut joins,
                    &mut pieces,
                )?;
            }
            continue;
        }
        let face_at = |topo: &Topology, at: f64| -> Result<FaceId, BlendError> {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i = (at.floor() as usize).min(n - 1);
            #[allow(clippy::cast_precision_loss)]
            let s = at - i as f64;
            let run = &chain.runs[i];
            if held {
                return Ok(run.held);
            }
            let mut may: Vec<FaceId> = Vec::new();
            {
                for &face in &free {
                    for oe in outward_wires(topo, face, false)?.into_iter().flatten() {
                        may.extend(beside[&oe.edge()].iter().copied());
                    }
                }
                may.push(run.free);
            }
            may.retain(|f| !chain.runs.iter().any(|r| r.held == *f));
            may.sort_unstable_by_key(|f| f.index());
            may.dedup();
            let mut first: Option<(f64, FaceId)> = None;
            for &face in &may {
                if free.contains(&face) {
                    continue;
                }
                if let Some(a) = exit(topo, face, run, s)?
                    && first.is_none_or(|(b, _)| a < b)
                {
                    first = Some((a, face));
                }
            }
            match first {
                Some((_, face)) => Ok(face),
                None if may.contains(&run.free) => Ok(run.free),
                None => Err(failure("a stretch of the round on no one face")),
            }
        };
        // The joins are stops too.
        #[allow(clippy::cast_precision_loss)]
        for i in 0..n {
            let at = i as f64;
            if let Some(stop) = stops.iter().find(|s| (s.0 - at).abs() < 1e-9) {
                let p = topo.vertex(stop.1)?.point();
                joins[i][usize::from(!held)] = Some((stop.1, p));
                continue;
            }
            let p = if held {
                chain.runs[i].section(0.0).held
            } else {
                // The stretch the join lies in.
                let face = face_at(topo, at)?;
                if free.contains(&face) {
                    chain.runs[i].section(0.0).free
                } else {
                    let a = exit(topo, face, &chain.runs[i], 0.0)?
                        .ok_or_else(|| failure("a join that does not leave the part"))?;
                    chain.runs[i].at(a, 0.0)
                }
            };
            let v = topo.add_vertex(Vertex::new(p, 1e-7));
            joins[i][usize::from(!held)] = Some((v, p));
            stops.push((at, v));
        }
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        for pair in stops.windows(2) {
            if (pair[0].0 - pair[1].0).abs() < 1e-9 {
                return Err(failure("two edges that cross the round at one place"));
            }
        }
        for k in 0..stops.len() {
            let (at0, from) = stops[k];
            let (at1, to) = stops.get(k + 1).map_or_else(
                #[allow(clippy::cast_precision_loss)]
                || (n as f64, stops[0].1),
                |next| (next.0, next.1),
            );
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i = (at0.floor() as usize).min(n - 1);
            #[allow(clippy::cast_precision_loss)]
            let (s0, s1) = (at0 - i as f64, at1 - i as f64);
            let run = &chain.runs[i];
            let middle_s = f64::midpoint(s0, s1);
            let face = face_at(topo, f64::midpoint(at0, at1))?;
            let (curve, off, middle) = if held || free.contains(&face) {
                let p = run.section(middle_s);
                (
                    run.contact(!held, s0, s1)?,
                    None,
                    if held { p.held } else { p.free },
                )
            } else {
                let ends = (topo.vertex(from)?.point(), topo.vertex(to)?.point());
                let a = exit(topo, face, run, middle_s)?
                    .ok_or_else(|| failure("a section that does not leave through its face"))?;
                let (curve, off) = follow(topo, face, run, (s0, s1), ends)?;
                (curve, off, run.at(a, middle_s))
            };
            let edge = topo.add_edge(Edge::with_tolerance(from, to, curve, off));
            pieces.push(Piece {
                face,
                edge,
                from,
                to,
                run: i,
                held,
                middle,
                section: run.section(middle_s),
                ahead: ahead(run, middle_s, held),
            });
        }
    }
    Ok((pieces, joins))
}

/// A place on a run's band: across from the held contact, and along.
type Spot = (f64, f64);

/// Where a node lies on its run's band.
fn spot(topo: &Topology, chain: &Chain, node: &Node) -> Result<Spot, BlendError> {
    let (i, s) = node.place;
    let a = match node.side {
        Side::Held => 0.0,
        Side::Free => 1.0,
        Side::Band => {
            let q = topo.vertex(node.vertex)?.point();
            let run = &chain.runs[i];
            let (mut lo, mut hi) = (0.0, 1.0);
            let held = run.at(0.0, s);
            let reach = (q - held).length();
            for _ in 0..50 {
                let mid = f64::midpoint(lo, hi);
                if (run.at(mid, s) - held).length() < reach {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            f64::midpoint(lo, hi)
        }
    };
    Ok((a, s))
}

/// The place nearest `base` where the band meets `face`'s surface: across
/// the band from it, or (not `across`) along.
fn near(
    topo: &Topology,
    face: FaceId,
    run: &Run,
    base: Spot,
    across: bool,
) -> Result<Spot, BlendError> {
    let at = |x: f64| if across { (x, base.1) } else { (base.0, x) };
    let f = |x: f64| -> Result<f64, BlendError> {
        let (a, s) = at(x);
        out_of(topo, face, run.at(a, s))
    };
    let x0 = if across { base.0 } else { base.1 };
    let f0 = f(x0)?;
    if f0 == 0.0 {
        return Ok(at(x0));
    }
    let mut step = 1.0 / 512.0;
    let mut bracket = None;
    while bracket.is_none() && step <= 1.0 {
        // The band's own ends first where a step goes past one: another round
        // can rise to this one's contact and fall away again past it.
        for x in [
            (x0 - step).max(0.0),
            (x0 + step).min(1.0),
            x0 - step,
            x0 + step,
        ] {
            // At an end, an edge that lies off its faces crosses the
            // band a little short of where they do.
            if (-PAST..=1.0 + PAST).contains(&x) {
                let h = f(x)?;
                if (h > 0.0) != (f0 > 0.0) {
                    bracket = Some((x, h));
                    break;
                }
            }
        }
        step *= 1.3;
    }
    let far = bracket.ok_or_else(|| failure("a band that does not meet a face it runs over"))?;
    // False position, the end that stays put weighed down.
    let (mut lo, mut hi) = ((x0, f0), far);
    for _ in 0..60 {
        let x = (hi.0 - lo.0).madd(lo.1 / (lo.1 - hi.1), lo.0);
        let h = f(x)?;
        if h.abs() < 1e-12 || (x - hi.0).abs() < 1e-14 || (hi.0 - lo.0).abs() < 1e-13 {
            return Ok(at(x));
        }
        if (h > 0.0) == (hi.1 > 0.0) {
            lo.1 *= 0.5;
        } else {
            lo = hi;
        }
        hi = (x, h);
    }
    Ok(at(hi.0))
}

/// A piece of the band's outline: its curve and that one's tolerance, two points on from one another
/// at its middle, and how far along the run that is.
type Crossing = (EdgeCurve, Option<f64>, [Point3; 2], f64);

/// The band's crossing with `face`'s surface from `from` to `to`, followed
/// along whichever of the two ways it runs further.
fn cross(
    topo: &Topology,
    face: FaceId,
    run: &Run,
    (from, to): (Spot, Spot),
    (p0, p1): (Point3, Point3),
) -> Result<Crossing, BlendError> {
    let length = (run.at(0.5, from.1) - run.at(0.5, to.1)).length();
    let width = (run.at(from.0, from.1) - run.at(to.0, from.1)).length();
    let first = length > width;
    cross_by(topo, face, run, (from, to), (p0, p1), first)
        .or_else(|_| cross_by(topo, face, run, (from, to), (p0, p1), !first))
}

/// [`cross`], followed along the chain, or across the band.
fn cross_by(
    topo: &Topology,
    face: FaceId,
    run: &Run,
    (from, to): (Spot, Spot),
    (p0, p1): (Point3, Point3),
    along: bool,
) -> Result<Crossing, BlendError> {
    // From the held contact, where the band is tangent to its own wall, a
    // crossing that runs on along the chain rises as a root does: the points
    // are taken closer there.
    let starts = along && from.0 < CONTACT && to.0 > CONTACT;
    let ends = along && to.0 < CONTACT && from.0 > CONTACT;
    let point = |t: f64| -> Result<Spot, BlendError> {
        let t = if starts {
            t * t
        } else if ends {
            (1.0 - t).madd(t - 1.0, 1.0)
        } else {
            t
        };
        let base = (
            (to.0 - from.0).madd(t, from.0),
            (to.1 - from.1).madd(t, from.1),
        );
        near(topo, face, run, base, along)
    };
    let on = |t: f64| point(t).map(|(a, s)| run.at(a, s));
    // The ends are on edges of the part, which can lie off its faces: the
    // side goes over from the one to the other all along.
    let stray = |t: f64, p: Point3| -> Result<Vec3, BlendError> {
        let stray = on(t).map_or_else(|_| Vec3::new(0.0, 0.0, 0.0), |q| p - q);
        if stray.length() > 2.0 * LOOSE * run.section(from.1).radius() {
            return Err(failure("a side that ends off its faces"));
        }
        Ok(stray)
    };
    let (d0, d1) = (stray(0.0, p0)?, stray(1.0, p1)?);
    let (curve, off) = fit(|t| Ok(on(t)? + d0 * (1.0 - t) + d1 * t), (p0, p1))?;
    let most = d0.length().max(d1.length());
    let off = if most > FIT {
        Some(off.unwrap_or(FIT) + most)
    } else {
        off
    };
    Ok((curve, off, [on(0.5)?, on(0.501)?], point(0.5)?.1))
}

/// The sides of an open chain's band: the held one, and the rest of its
/// outline from that one's end back to its start, over the end faces and
/// the faces beyond the narrow one. Every piece runs the way the held side
/// does, and the pieces come in that order.
#[allow(clippy::too_many_lines)]
fn open_sides(
    topo: &mut Topology,
    chain: &Chain,
    nodes: &[Node],
) -> Result<(Vec<Piece>, Joins), BlendError> {
    let n = chain.runs.len();
    let held: HashSet<FaceId> = chain.runs.iter().map(|r| r.held).collect();
    #[allow(clippy::cast_precision_loss)]
    let at = |node: &Node| node.place.0 as f64 + node.place.1;
    #[allow(clippy::cast_precision_loss)]
    let middle = 0.5 * n as f64;
    // Where the held contact leaves its faces, out from the middle.
    let leaves: Vec<&Node> = nodes
        .iter()
        .filter(|node| node.side == Side::Held && node.faces.iter().any(|f| !held.contains(f)))
        .collect();
    let none = || failure("an open round whose contact does not leave its face");
    let first = leaves
        .iter()
        .filter(|node| at(node) < middle)
        .max_by(|a, b| at(a).total_cmp(&at(b)))
        .ok_or_else(none)?;
    let last = leaves
        .iter()
        .filter(|node| at(node) > middle)
        .min_by(|a, b| at(a).total_cmp(&at(b)))
        .ok_or_else(none)?;
    let mut joins: Joins = vec![[None; 2]; n];
    let mut pieces = Vec::new();

    // The held side.
    let mut stops: Vec<(f64, VertexId)> = nodes
        .iter()
        .filter(|node| node.side == Side::Held)
        .map(|node| (at(node), node.vertex))
        .filter(|stop| (at(first)..=at(last)).contains(&stop.0))
        .collect();
    for (i, join) in joins.iter_mut().enumerate().skip(1) {
        let p = chain.runs[i].section(0.0).held;
        #[allow(clippy::cast_precision_loss)]
        let place = i as f64;
        if let Some(stop) = stops.iter_mut().find(|s| (s.0 - place).abs() < 1e-5) {
            stop.0 = place;
            join[0] = Some((stop.1, topo.vertex(stop.1)?.point()));
        } else {
            let v = topo.add_vertex(Vertex::new(p, 1e-7));
            stops.push((place, v));
            join[0] = Some((v, p));
        }
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    for pair in stops.windows(2) {
        let ((at0, from), (at1, to)) = (pair[0], pair[1]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i = (f64::midpoint(at0, at1).floor() as usize).min(n - 1);
        #[allow(clippy::cast_precision_loss)]
        let (s0, s1) = (at0 - i as f64, at1 - i as f64);
        let run = &chain.runs[i];
        let s = f64::midpoint(s0, s1);
        let edge = topo.add_edge(Edge::new(from, to, run.contact(false, s0, s1)?));
        let section = run.section(s);
        pieces.push(Piece {
            face: run.held,
            edge,
            from,
            to,
            run: i,
            held: true,
            middle: section.held,
            section,
            ahead: ahead(run, s, true),
        });
    }

    // From a corner of the part the side may go on over any of its faces.
    let mut off = none();
    for &face in first.faces.iter().filter(|f| !held.contains(f)) {
        let (mut joins, mut pieces) = (joins.clone(), pieces.clone());
        match rest(
            topo,
            chain,
            nodes,
            (first, last, face),
            &mut joins,
            &mut pieces,
        ) {
            Ok(()) => return Ok((pieces, joins)),
            Err(e) => {
                log::debug!("cut off: not over {face:?}: {e}");
                off = e;
            }
        }
    }
    Err(off)
}

/// The rest of an open chain's outline, from its held side's `first` end to
/// its `last`: across an edge on to the next face, and over that face to the
/// next edge the band crosses.
fn rest(
    topo: &mut Topology,
    chain: &Chain,
    nodes: &[Node],
    (first, last, mut face): (&Node, &Node, FaceId),
    joins: &mut Joins,
    pieces: &mut Vec<Piece>,
) -> Result<(), BlendError> {
    #[allow(clippy::cast_precision_loss)]
    let at = |node: &Node| node.place.0 as f64 + node.place.1;
    let mut used: HashSet<VertexId> = std::iter::once(first.vertex).collect();
    let mut here: &Node = first;
    loop {
        let next = nodes
            .iter()
            .filter(|node| !used.contains(&node.vertex) && node.faces.contains(&face))
            .filter(|node| node.side != Side::Held || node.vertex == last.vertex)
            .min_by(|a, b| {
                (at(a) - at(here))
                    .abs()
                    .total_cmp(&(at(b) - at(here)).abs())
            })
            .ok_or_else(|| failure("a face the round's side does not leave"))?;
        used.insert(next.vertex);
        log::debug!(
            "cut off: over {face:?} from {:?} to {:?}",
            here.place,
            next.place
        );
        let (a0, _) = spot(topo, chain, here)?;
        let (a1, _) = spot(topo, chain, next)?;
        let ends = ((at(here), a0, here.vertex), (at(next), a1, next.vertex));
        over(topo, chain, face, ends, joins, pieces)?;
        if next.vertex == last.vertex {
            return Ok(());
        }
        here = next;
        face = next
            .faces
            .iter()
            .copied()
            .find(|&f| f != face)
            .ok_or_else(|| failure("a seam the round's side crosses"))?;
    }
}

/// The seams of the faces beyond that end at a corner the round takes off,
/// each carried on along its line to the round's side, which is cut in two
/// there: the longer edge by the seam's.
fn carry_seams(
    topo: &mut Topology,
    chain: &Chain,
    nodes: &[Node],
    beside: &HashMap<EdgeId, Vec<FaceId>>,
    pieces: &mut Vec<Piece>,
) -> Result<HashMap<EdgeId, EdgeId>, BlendError> {
    let mut carried = HashMap::new();
    let mut faces: Vec<FaceId> = pieces
        .iter()
        .filter(|p| !p.held && chain.runs.iter().all(|r| r.free != p.face))
        .map(|p| p.face)
        .collect();
    faces.sort_unstable_by_key(|f| f.index());
    faces.dedup();
    for face in faces {
        let wires = outward_wires(topo, face, false)?;
        let mut times: HashMap<EdgeId, usize> = HashMap::new();
        for oe in wires.iter().flatten() {
            *times.entry(oe.edge()).or_default() += 1;
        }
        let mut seams: Vec<EdgeId> = times
            .iter()
            .filter(|(edge, times)| **times == 2 && !nodes.iter().any(|n| n.on(**edge)))
            .map(|(edge, _)| *edge)
            .collect();
        seams.sort_unstable_by_key(|e| e.index());
        for seam in seams {
            let data = topo.edge(seam)?.clone();
            if !matches!(data.curve(), EdgeCurve::Line) {
                continue;
            }
            for (near, far) in [(data.start(), data.end()), (data.end(), data.start())] {
                // Its corner goes where the round crosses an edge that
                // meets it there and takes off the end at the corner.
                let q = topo.vertex(near)?.point();
                if !chain.takes(q, 0.0) || !taken_at(topo, chain, nodes, beside, near)? {
                    continue;
                }
                let Some((k, at, p)) =
                    ahead_of(topo, chain, face, pieces, (topo.vertex(far)?.point(), q))?
                else {
                    continue;
                };
                let vertex = topo.add_vertex(Vertex::new(p, 1e-7));
                let whole = pieces[k].clone();
                let curve = Curve::read(topo, whole.edge)?;
                let tolerance = topo.edge(whole.edge)?.tolerance();
                let mut halves = Vec::with_capacity(2);
                for (from, to, a, b) in [(whole.from, vertex, 0.0, at), (vertex, whole.to, at, 1.0)]
                {
                    let edge = topo.add_edge(Edge::with_tolerance(
                        from,
                        to,
                        curve.piece(a, b)?,
                        tolerance,
                    ));
                    let half = f64::midpoint(a, b);
                    let middle = curve.at(curve.param(half));
                    halves.push(Piece {
                        edge,
                        from,
                        to,
                        middle,
                        section: chain.place(middle).1,
                        ahead: curve.at(curve.param((b - a).madd(1e-3, half))) - middle,
                        ..whole.clone()
                    });
                }
                pieces.splice(k..=k, halves);
                let (start, end) = if near == data.start() {
                    (vertex, far)
                } else {
                    (far, vertex)
                };
                let longer = topo.add_edge(Edge::with_tolerance(
                    start,
                    end,
                    EdgeCurve::Line,
                    data.tolerance(),
                ));
                carried.insert(seam, longer);
                break;
            }
        }
    }
    Ok(carried)
}

/// Whether the round takes off an end at `corner` of an edge beside its
/// narrow face.
fn taken_at(
    topo: &Topology,
    chain: &Chain,
    nodes: &[Node],
    beside: &HashMap<EdgeId, Vec<FaceId>>,
    corner: VertexId,
) -> Result<bool, BlendError> {
    for (&edge, on) in beside {
        let data = topo.edge(edge)?;
        let (start, end) = (data.start() == corner, data.end() == corner);
        if !(start || end) || !on.iter().any(|f| chain.runs.iter().any(|r| r.free == *f)) {
            continue;
        }
        let first = nodes
            .iter()
            .filter_map(|n| n.edge.filter(|(e, _)| *e == edge))
            .map(|(_, at)| if start { at } else { 1.0 - at })
            .fold(1.0, f64::min);
        let curve = Curve::read(topo, edge)?;
        let half = 0.5 * first;
        let half = if start { half } else { 1.0 - half };
        if chain.takes(curve.at(curve.param(half)), 0.0) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Where the line from `far` through `q`, a seam of `face`, carried on past
/// `q` first meets the round's side on the face: the piece, how far along
/// it, and the point.
fn ahead_of(
    topo: &Topology,
    chain: &Chain,
    face: FaceId,
    pieces: &[Piece],
    (far, q): (Point3, Point3),
) -> Result<Option<(usize, f64, Point3)>, BlendError> {
    let line = (q - far).normalize()?;
    let radius = chain.runs[0].sections[0].radius();
    let side = outward(topo, face, q)?.cross(line);
    let mut best: Option<(f64, usize, f64, Point3)> = None;
    for (k, piece) in pieces.iter().enumerate() {
        if piece.held || piece.face != face {
            continue;
        }
        let curve = Curve::read(topo, piece.edge)?;
        let point = |f: f64| curve.at(curve.param(f));
        let off = |f: f64| (point(f) - q).dot(side);
        for step in 0..ALONG {
            let [mut lo, mut hi] = [step, step + 1].map(|i| f64::from(i) / f64::from(ALONG));
            let below = off(lo) < 0.0;
            if below == (off(hi) < 0.0) {
                continue;
            }
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                if (off(mid) < 0.0) == below {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let at = f64::midpoint(lo, hi);
            let p = point(at);
            let on = (p - q).dot(line);
            // On the seam's line, and not the face's other side.
            if on <= 0.0
                || (p - q - line * on).length() > LOOSE * radius
                || best.is_some_and(|(b, ..)| b <= on)
            {
                continue;
            }
            best = Some((on, k, at, p));
        }
    }
    Ok(best.map(|(_, k, at, p)| (k, at, p)))
}

#[allow(clippy::too_many_lines)]
fn make(
    topo: &mut Topology,
    solid: SolidId,
    picked: &[EdgeId],
    chain: &Chain,
) -> Result<(SolidId, Vec<FaceId>, Vec<FaceId>), BlendError> {
    let n = chain.runs.len();
    let input = topo.solid(solid)?.clone();
    let faces = topo.shell(input.outer_shell())?.faces().to_vec();
    let picked: HashSet<EdgeId> = picked.iter().copied().collect();
    let held: HashSet<FaceId> = chain.runs.iter().map(|r| r.held).collect();
    let free: HashSet<FaceId> = chain.runs.iter().map(|r| r.free).collect();
    if !held.is_disjoint(&free) {
        return Err(failure("a face on both sides of the round"));
    }
    // Every edge of the part: where it crosses the round's outline.
    let mut beside: HashMap<EdgeId, Vec<FaceId>> = HashMap::new();
    let mut order = Vec::new();
    for &face in &faces {
        for oe in outward_wires(topo, face, false)?.into_iter().flatten() {
            let list = beside.entry(oe.edge()).or_insert_with(|| {
                order.push(oe.edge());
                Vec::new()
            });
            if !list.contains(&face) {
                list.push(face);
            }
        }
    }
    let corners = corners(topo, chain, &order, &beside, &picked)?;
    let mut nodes: Vec<Node> = corners.clone();
    for &edge in &order {
        if picked.contains(&edge) {
            continue;
        }
        let on = &beside[&edge];
        let side = match (
            on.iter().any(|f| held.contains(f)),
            on.iter().any(|f| free.contains(f)),
        ) {
            (true, true) => return Err(failure("an edge between the round's two faces")),
            (true, false) => Side::Held,
            (false, true) => Side::Free,
            (false, false) => Side::Band,
        };
        nodes.extend(crossings(topo, chain, (edge, on), side, &corners)?);
    }
    log::debug!("cut off: {} crossings", nodes.len());
    let (mut pieces, joins) = if chain.closed {
        closed_sides(topo, chain, &nodes, &beside)?
    } else {
        open_sides(topo, chain, &nodes)?
    };
    // Edges the band crosses past where the round ends are left whole.
    let (nodes, passed): (Vec<Node>, Vec<Node>) = nodes.into_iter().partition(|node| {
        pieces
            .iter()
            .any(|p| p.from == node.vertex || p.to == node.vertex)
    });
    // The round takes no more of an open edge than to its ends.
    let ended;
    let chain = if chain.closed {
        chain
    } else {
        let mut span = (f64::INFINITY, f64::NEG_INFINITY);
        let mut ends: Vec<Place> = nodes.iter().map(|node| node.place).collect();
        for &edge in &picked {
            let data = topo.edge(edge)?;
            for v in [data.start(), data.end()] {
                ends.push(chain.place(topo.vertex(v)?.point()).0);
            }
        }
        for (run, s) in ends {
            #[allow(clippy::cast_precision_loss)]
            let at = run as f64 + s;
            span = (span.0.min(at - 1e-6), span.1.max(at + 1e-6));
        }
        ended = Chain {
            runs: chain.runs.clone(),
            closed: false,
            span,
        };
        &ended
    };
    if !pieces.iter().any(|p| !p.held && !free.contains(&p.face)) {
        return Err(failure("a round no wider than its faces"));
    }

    let carried = carry_seams(topo, chain, &nodes, &beside, &mut pieces)?;

    let mut new_faces = Vec::new();
    // The bands.
    let mut arcs = Vec::with_capacity(n);
    for (k, (run, ends)) in chain.runs.iter().zip(&joins).enumerate() {
        let [Some((v0, p0)), Some((v1, p1))] = *ends else {
            if k == 0 && !chain.closed {
                arcs.push(None);
                continue;
            }
            return Err(failure("a join with no end"));
        };
        let edge = topo.add_edge(Edge::new(v0, v1, arc(run.section(0.0).centre, p0, p1)?));
        arcs.push(Some((edge, v1)));
    }
    for (i, run) in chain.runs.iter().enumerate() {
        let (start, end) = (arcs[i], arcs[(i + 1) % n]);
        let side = |held: bool| {
            let mut side: Vec<&Piece> = pieces
                .iter()
                .filter(|p| p.run == i && p.held == held)
                .collect();
            // From the join the run starts at: round a closed chain the free
            // side is followed from wherever an edge crosses it.
            if let Some((first, _)) = joins[i][usize::from(!held)]
                && let Some(k) = side.iter().position(|p| p.from == first)
            {
                side.rotate_left(k);
            }
            side.iter()
                .map(|p| OrientedEdge::new(p.edge, true))
                .collect::<Vec<_>>()
        };
        let mut wire = side(true);
        if let Some((end, _)) = end {
            wire.push(OrientedEdge::new(end, true));
        }
        wire.extend(flip(&side(false)));
        if let Some((start, far)) = start {
            wire.extend(along(topo, &[start], &[far])?);
        }
        let section = run.section(0.5);
        let p = run.at(0.25, 0.5);
        let out = p - section.centre;
        let ccw = ahead(run, 0.5, true)
            .cross(section.free - section.held)
            .dot(out)
            > 0.0;
        let wire = if ccw { wire } else { flip(&wire) };
        new_faces.push(add_face(
            topo,
            run.surface.clone(),
            &[wire],
            (p, out),
            false,
        )?);
    }

    let bands = new_faces.clone();

    // The parts of each edge the round leaves.
    let mut parts: HashMap<EdgeId, Vec<Option<EdgeId>>> = HashMap::new();
    for &edge in &order {
        if picked.contains(&edge) {
            parts.insert(edge, vec![None]);
            continue;
        }
        if let Some(&longer) = carried.get(&edge) {
            parts.insert(edge, vec![Some(longer)]);
            continue;
        }
        let curve = Curve::read(topo, edge)?;
        let data = topo.edge(edge)?.clone();
        let mut stops: Vec<(f64, VertexId)> = nodes
            .iter()
            .filter_map(|node| {
                node.edge
                    .filter(|n| n.0 == edge)
                    .map(|n| (n.1, node.vertex))
            })
            .collect();
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let whole = stops.is_empty();
        stops.insert(0, (0.0, data.start()));
        stops.push((1.0, data.end()));
        let beside_round = beside[&edge]
            .iter()
            .any(|f| held.contains(f) || free.contains(f));
        let mut made = Vec::new();
        for pair in stops.windows(2) {
            let taken = |f: f64| -> Result<bool, BlendError> {
                let q = curve.at(curve.param((pair[1].0 - pair[0].0).madd(f, pair[0].0)));
                let radius = chain.runs[0].sections[0].radius();
                let loose = LOOSE * radius;
                // An edge of the round's own faces lies off the ball all
                // along, but for how loosely it is held.
                if !chain.takes(q, if beside_round { loose } else { 0.0 }) {
                    return Ok(false);
                }
                // Past a concave crease the part reaches out of both walls.
                Ok(beside_round || chain.within_walls(topo, chain.place(q).0.0, q, loose)?)
            };
            let middle = taken(0.5)?;
            if taken(0.25)? != middle || taken(0.75)? != middle {
                return Err(failure("an edge that crosses the round unseen"));
            }
            // Taken off though it runs on past the band: a bore whose mouth
            // alone lies under the round.
            if middle && passed.iter().any(|node| node.on(edge)) {
                return Err(failure("an edge that runs out through the round"));
            }
            made.push(if middle {
                None
            } else if whole {
                Some(edge)
            } else {
                Some(topo.add_edge(Edge::with_tolerance(
                    pair[0].1,
                    pair[1].1,
                    curve.piece(pair[0].0, pair[1].0)?,
                    data.tolerance(),
                )))
            });
        }
        parts.insert(edge, made);
    }

    let mut gone = Vec::new();
    for &face in &faces {
        let mut on: Vec<(VertexId, VertexId, OrientedEdge, Point3)> = Vec::new();
        for piece in pieces.iter().filter(|p| p.face == face) {
            let out = outward(topo, face, piece.middle)?;
            // Away from what the round takes off: on a face it is tangent
            // to, on past the contact; on a face beyond, toward the ball.
            let kept = if piece.held {
                piece.section.held - piece.section.free
            } else if free.contains(&face) {
                piece.section.free - piece.section.held
            } else if rises(topo, chain.runs[piece.run].free, face, piece.middle)? {
                // Over a concave crease the face is carried on to the round
                // from where it is.
                piece.middle - piece.section.centre
            } else {
                piece.section.centre - piece.middle
            };
            let kept = kept - out * kept.dot(out);
            // With what stays on its left.
            if out.cross(piece.ahead).dot(kept) > 0.0 {
                on.push((
                    piece.from,
                    piece.to,
                    OrientedEdge::new(piece.edge, true),
                    piece.middle,
                ));
            } else {
                on.push((
                    piece.to,
                    piece.from,
                    OrientedEdge::new(piece.edge, false),
                    piece.middle,
                ));
            }
        }
        let loops = outward_wires(topo, face, false)?;
        let mut whole: Vec<Vec<OrientedEdge>> = Vec::new();
        let mut outline_whole = false;
        let mut runs: Vec<Vec<OrientedEdge>> = Vec::new();
        for (place, wire) in loops.iter().enumerate() {
            let mut items: Vec<Option<OrientedEdge>> = Vec::new();
            for oe in wire {
                let run = parts[&oe.edge()]
                    .iter()
                    .map(|p| p.map(|e| OrientedEdge::new(e, true)));
                if oe.is_forward() {
                    items.extend(run);
                } else {
                    items.extend(run.rev().map(|p| p.map(|oe| flip(&[oe])[0])));
                }
            }
            if items.iter().all(Option::is_some) {
                // Cut only where its parts are not one run: an edge crossed
                // at a seam is left in two kept pieces.
                let cut = items.len() != wire.len();
                if cut {
                    return Err(failure("an edge crossed but kept on both sides"));
                }
                outline_whole |= place == 0;
                whole.push(wire.clone());
                continue;
            }
            if items.iter().all(Option::is_none) {
                continue;
            }
            let gap = items.iter().position(Option::is_none).unwrap_or(0);
            items.rotate_left(gap);
            runs.extend(
                items
                    .split(Option::is_none)
                    .filter(|run| !run.is_empty())
                    .map(|run| run.iter().copied().flatten().collect()),
            );
        }
        if on.is_empty() && runs.is_empty() {
            if whole.len() == loops.len() {
                new_faces.push(copy_face(topo, face)?);
            } else if !whole.is_empty() {
                return Err(failure("a face with a hole taken off whole"));
            } else {
                gone.push(face);
            }
            continue;
        }
        let mut made: Vec<(Point3, Vec<OrientedEdge>)> = Vec::new();
        // Each loop takes pieces of the round's side and kept parts in turn.
        while let Some((begin, mut end, oe, middle)) = on.pop() {
            let mut wire = vec![oe];
            loop {
                // A kept part first: round a seam, the side of the round
                // comes back to where it began, and the seam goes on there.
                let mut next = None;
                for (k, run) in runs.iter().enumerate() {
                    if let Some(oe) = run.first()
                        && oe.oriented_start(topo.edge(oe.edge())?) == end
                    {
                        next = Some(k);
                    }
                }
                if let Some(k) = next {
                    let run = runs.swap_remove(k);
                    if let Some(oe) = run.last() {
                        end = oe.oriented_end(topo.edge(oe.edge())?);
                    }
                    wire.extend(run);
                }
                if end == begin {
                    break;
                }
                let k = on
                    .iter()
                    .position(|p| p.0 == end)
                    .ok_or_else(|| failure("a face the round's side does not meet"))?;
                let (_, to, oe, _) = on.swap_remove(k);
                wire.push(oe);
                end = to;
            }
            made.push((middle, wire));
        }
        if !runs.is_empty() {
            return Err(failure("a kept part of an outline that nothing closes"));
        }
        if made.len() > 1 && !whole.is_empty() {
            return Err(failure("a face left in pieces with holes in it"));
        }
        for (at, wire) in made {
            let mut loops = whole.clone();
            let place = if outline_whole { loops.len() } else { 0 };
            loops.insert(place, wire);
            let surface = topo.face(face)?.surface().clone();
            let out = outward(topo, face, at)?;
            let new = add_face(topo, surface, &loops, (at, out), false)?;
            carry_pcurves(topo, face, new)?;
            new_faces.push(new);
        }
    }
    let outer = topo.add_shell(Shell::new(new_faces)?);
    let inner = crate::builder_utils::copy_shells(topo, input.inner_shells())?;
    let result = topo.add_solid(Solid::new(outer, inner));
    if !edges_paired(topo, result)? {
        return Err(failure("the shell does not close round the round"));
    }
    Ok((result, bands, gone))
}
