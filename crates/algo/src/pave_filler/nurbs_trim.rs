//! A NURBS face's pcurves read in its surface's parameters: on which side of
//! the face's wires a point of the surface lies.

use brepkit_math::aabb::Aabb3;
use brepkit_math::curves2d::Curve2D;
use brepkit_math::madd::Madd;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point2, Point3};
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::FaceId;

use crate::error::AlgoError;

/// How many times a piece of a wire is halved before a point in its box
/// counts as on it: past this the pieces are no longer than the rounding of
/// their coordinates.
const MOST_HALVINGS: u32 = 56;

/// How many nodes and halvings of pieces one reading of a point may take,
/// and how many bounds of pieces one reading of their images may take.
const MOST_PIECES: usize = 1 << 12;

/// The longest arc of a circle or an ellipse that one piece takes, in
/// radians.
const ARC_STEP: f64 = std::f64::consts::FRAC_PI_4;

/// How many times the pieces of a face's pcurves are halved, at most, to
/// bound how far their images stand from the face's edges.
const IMAGE_HALVINGS: usize = 256;

/// How many parts of the loops' box of parameters one proof that a point
/// lies off a face may read ([`NurbsFaceTrim::clear_of`]).
const MOST_PARTS: usize = 512;

/// How many nodes and halvings of pieces that proof may take over all its
/// parts.
const MOST_CLEAR_ITEMS: usize = 1 << 15;

/// A pcurve run over its parameters from the first to the second, and the
/// place in a trim's list of the edge whose pcurve it is.
type Run<'a> = (&'a Curve2D, (f64, f64), usize);

/// A piece read for how far its image stands from its edge
/// ([`NurbsFaceTrim::image_reaches`]): the bound, the piece, and the places
/// of its halves where it is halved.
type Halved = (f64, Piece, Option<(usize, usize)>);

/// A box in a surface's parameters.
#[derive(Clone, Copy)]
struct Box2 {
    lo: [f64; 2],
    hi: [f64; 2],
}

impl Box2 {
    fn of(points: impl IntoIterator<Item = Point2>) -> Self {
        points.into_iter().fold(
            Self {
                lo: [f64::INFINITY; 2],
                hi: [f64::NEG_INFINITY; 2],
            },
            |b, p| Self {
                lo: [b.lo[0].min(p.x()), b.lo[1].min(p.y())],
                hi: [b.hi[0].max(p.x()), b.hi[1].max(p.y())],
            },
        )
    }

    fn grown(self, by: f64) -> Self {
        Self {
            lo: [self.lo[0] - by, self.lo[1] - by],
            hi: [self.hi[0] + by, self.hi[1] + by],
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            lo: [self.lo[0].min(other.lo[0]), self.lo[1].min(other.lo[1])],
            hi: [self.hi[0].max(other.hi[0]), self.hi[1].max(other.hi[1])],
        }
    }

    fn apart(self, other: Self) -> bool {
        self.lo[0] > other.hi[0]
            || other.lo[0] > self.hi[0]
            || self.lo[1] > other.hi[1]
            || other.lo[1] > self.hi[1]
    }
}

/// Takes one item from `budget`: `None` where none is left.
fn take(budget: &mut usize) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    Some(())
}

/// A node of the tree of one loop's pieces: the pieces `first` to `last`,
/// in order, the box that holds their boxes, and the nodes of its halves.
struct Node {
    first: usize,
    last: usize,
    held: Box2,
    halves: Option<(usize, usize)>,
}

/// Adds to `nodes` the node of the pieces `first` to `last` whose boxes are
/// `boxes`, after the nodes of its halves, and returns its place.
fn grow(nodes: &mut Vec<Node>, boxes: &[Box2], first: usize, last: usize) -> usize {
    let (held, halves) = if first == last {
        (boxes[first], None)
    } else {
        let middle = first + (last - first) / 2;
        let left = grow(nodes, boxes, first, middle);
        let right = grow(nodes, boxes, middle + 1, last);
        (
            nodes[left].held.union(nodes[right].held),
            Some((left, right)),
        )
    };
    nodes.push(Node {
        first,
        last,
        held,
        halves,
    });
    nodes.len() - 1
}

/// What holds a piece of a wire between its two ends.
#[derive(Clone)]
enum Hull {
    /// The straight segment between the ends.
    Segment,
    /// An arc of a circle or an ellipse over the parameters `t`, whose
    /// second derivative is never longer than `bend`: the arc lies within
    /// `bend Δt² / 8` of the chord between its ends.
    Conic {
        curve: Curve2D,
        t: (f64, f64),
        bend: f64,
    },
    /// A Bezier piece of a B-spline by its control points `[w x, w y, w]`,
    /// each weight positive: the piece lies in the box of the points.
    Bezier(Vec<[f64; 3]>),
}

/// A piece of a wire from `a` to `b`. Two pieces that meet share the one
/// computed point there, so the pieces of a wire run round a closed curve.
#[derive(Clone)]
struct Piece {
    a: Point2,
    b: Point2,
    hull: Hull,
    /// The edges the piece runs by, by their place in the trim's list: one
    /// edge twice for a piece of its pcurve, or the two edges a segment
    /// joins the pcurves of.
    owner: [usize; 2],
}

impl Piece {
    /// A box that holds the piece and its ends, grown by `slack`.
    fn bounds(&self, slack: f64) -> Box2 {
        let ends = Box2::of([self.a, self.b]);
        let held = match &self.hull {
            Hull::Segment => ends,
            Hull::Conic { t, bend, .. } => {
                let w = t.1 - t.0;
                ends.grown(bend * w * w / 8.0)
            }
            Hull::Bezier(net) => Box2::of(
                net.iter()
                    .map(|q| Point2::new(q[0] / q[2], q[1] / q[2]))
                    .chain([self.a, self.b]),
            ),
        };
        held.grown(slack)
    }

    /// The piece run the other way.
    fn reversed(&self) -> Self {
        Self {
            owner: [self.owner[1], self.owner[0]],
            a: self.b,
            b: self.a,
            hull: match &self.hull {
                Hull::Segment => Hull::Segment,
                Hull::Conic { curve, t, bend } => Hull::Conic {
                    curve: curve.clone(),
                    t: (t.1, t.0),
                    bend: *bend,
                },
                Hull::Bezier(net) => Hull::Bezier(net.iter().rev().copied().collect()),
            },
        }
    }

    /// The piece cut in two at the middle of its parameters.
    fn halves(&self) -> (Self, Self) {
        match &self.hull {
            Hull::Segment => {
                let m = Point2::new(
                    f64::midpoint(self.a.x(), self.b.x()),
                    f64::midpoint(self.a.y(), self.b.y()),
                );
                (
                    Self {
                        owner: self.owner,
                        a: self.a,
                        b: m,
                        hull: Hull::Segment,
                    },
                    Self {
                        owner: self.owner,
                        a: m,
                        b: self.b,
                        hull: Hull::Segment,
                    },
                )
            }
            Hull::Conic { curve, t, bend } => {
                let tm = f64::midpoint(t.0, t.1);
                let m = curve.evaluate(tm);
                (
                    Self {
                        owner: self.owner,
                        a: self.a,
                        b: m,
                        hull: Hull::Conic {
                            curve: curve.clone(),
                            t: (t.0, tm),
                            bend: *bend,
                        },
                    },
                    Self {
                        owner: self.owner,
                        a: m,
                        b: self.b,
                        hull: Hull::Conic {
                            curve: curve.clone(),
                            t: (tm, t.1),
                            bend: *bend,
                        },
                    },
                )
            }
            Hull::Bezier(net) => {
                let mut row = net.clone();
                let mut left = vec![row[0]];
                let mut right = vec![row[row.len() - 1]];
                for level in 1..row.len() {
                    for j in 0..row.len() - level {
                        let (p, q) = (row[j], row[j + 1]);
                        row[j] = [
                            f64::midpoint(p[0], q[0]),
                            f64::midpoint(p[1], q[1]),
                            f64::midpoint(p[2], q[2]),
                        ];
                    }
                    left.push(row[0]);
                    right.push(row[row.len() - 1 - level]);
                }
                right.reverse();
                let q = row[0];
                let m = Point2::new(q[0] / q[2], q[1] / q[2]);
                (
                    Self {
                        owner: self.owner,
                        a: self.a,
                        b: m,
                        hull: Hull::Bezier(left),
                    },
                    Self {
                        owner: self.owner,
                        a: m,
                        b: self.b,
                        hull: Hull::Bezier(right),
                    },
                )
            }
        }
    }
}

/// A NURBS face's wires in its surface's parameters, each the closed run of
/// its edges' pcurves ([`super::helpers::pcurve_loops`]), the end of each
/// joined to the start of the next by a segment. On a surface whose sides
/// keep apart, a point of the face is a point of the surface whose
/// parameters lie inside the loops.
///
/// A point's side is read by a ray from its parameters toward growing `v`:
/// each piece of a loop whose box lies past the point along `v` and across
/// its `u` is crossed an odd number of times where its ends lie on either
/// side of the point's `u`, and one whose box misses the ray is crossed by
/// it nowhere. A piece whose box holds the point is halved. Each box holds
/// its piece's own curve and the rounded points the pieces run through, so
/// the loops of the rounded points wind round the point as the face's wires
/// do, wherever the point lies outside the boxes.
///
/// The loops are the pcurves' images on the surface, which stand off the
/// face's edges by as much as the pcurves stray from them: a pcurve need
/// meet its edge only at its ends. How far each image can stand from its
/// edge is bounded from the surface's control points over the boxes of the
/// pcurve's pieces ([`Self::image_reaches`]), and a point outside the loops
/// is off the face only farther than that from every edge.
pub(super) struct NurbsFaceTrim {
    surface: NurbsSurface,
    pieces: Vec<Piece>,
    /// The trees of the loops' pieces, and the root of each loop's tree.
    nodes: Vec<Node>,
    roots: Vec<usize>,
    /// How far a computed point of a piece, a control point of a half or the
    /// end of a run can stand from where it lies exactly.
    slack: f64,
    /// The face's edges, by the place the pieces' owners name.
    edges: Vec<TrimEdge>,
    /// How far the image of each edge's pcurve can stand from the edge, read
    /// the first time a point is read outside the loops; `None` where it
    /// cannot be bounded.
    image_reaches: std::cell::OnceCell<Option<Vec<f64>>>,
    /// The box of the loops' parameters, which holds the parameters of every
    /// point of the face.
    bounds: Box2,
    /// A box holding the surface over each joint of the loops, where a joint
    /// of small pieces can wind round its own region and the parity read is
    /// not proved ([`loops_are_simple`]).
    joints: Vec<Aabb3>,
}

/// An edge of a face read by its trim.
struct TrimEdge {
    curve: EdgeCurve,
    start: Point3,
    end: Point3,
    /// How near the edge a point counts as on it ([`super::phase_ef::edge_reach`]).
    reach: f64,
    /// Whether the wire runs the edge from its start to its end.
    forward: bool,
}

impl NurbsFaceTrim {
    /// The trim of face `face_id` on `surface`. `None` on a periodic
    /// surface, or where [`super::helpers::pcurve_loops`] reads no loops
    /// within `reach`.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if a topology lookup fails.
    pub(super) fn new(
        topo: &Topology,
        face_id: FaceId,
        surface: &NurbsSurface,
        tol: Tolerance,
        reach: f64,
    ) -> Result<Option<Self>, AlgoError> {
        if surface.is_periodic_u() || surface.is_periodic_v() {
            return Ok(None);
        }
        let Some(loops) = super::helpers::pcurve_loops(topo, face_id, surface, tol, reach)? else {
            return Ok(None);
        };
        // An edge run twice, out and back as along a slit, leaves its loop
        // no simple curve.
        let mut seen = std::collections::HashSet::new();
        if !loops
            .loops
            .iter()
            .flatten()
            .all(|(_, _, eid)| seen.insert(*eid))
        {
            return Ok(None);
        }
        let mut edges = Vec::new();
        let mut runs: Vec<Vec<Run<'_>>> = Vec::new();
        for wire in &loops.loops {
            let mut run = Vec::with_capacity(wire.len());
            for (pcurve, forward, eid) in wire {
                let edge = topo.edge(*eid)?;
                let (sv, ev) = (topo.vertex(edge.start())?, topo.vertex(edge.end())?);
                edges.push(TrimEdge {
                    curve: edge.curve().clone(),
                    start: sv.point(),
                    end: ev.point(),
                    reach: super::phase_ef::edge_reach(edge, sv, ev, tol),
                    forward: *forward,
                });
                let along = if *forward {
                    (pcurve.t_start(), pcurve.t_end())
                } else {
                    (pcurve.t_end(), pcurve.t_start())
                };
                run.push((pcurve.curve(), along, edges.len() - 1));
            }
            runs.push(run);
        }
        let mut budget = MOST_LOOP_ITEMS;
        Ok(Self::of_runs(surface, &runs, edges, &mut budget))
    }

    /// The trim on `surface` of loops each of which runs along its curves
    /// over their parameters, in order, each curve the pcurve of the edge
    /// in `edges` that it names. `None` where a B-spline's piece cannot be
    /// read, the loops hold no piece, or they are not proved simple within
    /// `budget` items ([`loops_are_simple`]).
    fn of_runs(
        surface: &NurbsSurface,
        loops: &[Vec<Run<'_>>],
        edges: Vec<TrimEdge>,
        budget: &mut usize,
    ) -> Option<Self> {
        let mut pieces: Vec<Piece> = Vec::new();
        let mut spans: Vec<(usize, usize)> = Vec::with_capacity(loops.len());
        let (mut size, mut degree) = (0.0_f64, 2_usize);
        for wire in loops {
            let first = pieces.len();
            for &(curve, run, edge) in wire {
                let mut found = pcurve_pieces(curve, run, &mut size, &mut degree)?;
                for piece in &mut found {
                    piece.owner = [edge; 2];
                }
                if let (Some(last), Some(next)) =
                    (pieces.get(first..).and_then(<[_]>::last), found.first())
                {
                    pieces.push(Piece {
                        owner: [last.owner[1], edge],
                        a: last.b,
                        b: next.a,
                        hull: Hull::Segment,
                    });
                }
                pieces.extend(found);
            }
            if let (Some(start), Some(end)) = (pieces.get(first), pieces.last()) {
                let (a, b) = (end.b, start.a);
                pieces.push(Piece {
                    owner: [end.owner[1], start.owner[0]],
                    a,
                    b,
                    hull: Hull::Segment,
                });
            }
            spans.push((first, pieces.len()));
        }
        if pieces.is_empty() || !size.is_finite() {
            return None;
        }
        // A halving rounds each coordinate of a net it blends by half a unit
        // of the net's largest; a projection divides by a weight, which a
        // net's sizes carry as the ratio of its weights; and a point of a
        // line or a conic is a few products and sums.
        #[allow(clippy::cast_precision_loss)]
        let roundings = (8 * (MOST_HALVINGS as usize + 4) * (degree + 2)) as f64;
        let slack = roundings * f64::EPSILON * size.max(f64::MIN_POSITIVE);
        let ((u0, u1), (v0, v1)) = (surface.domain_u(), surface.domain_v());
        let joint = 2e-6 * ((u1 - u0) + (v1 - v0)) + 4.0 * slack;
        let rounding = super::helpers::net_rounding(surface);
        let joints = loops_are_simple(&pieces, &spans, slack, joint, budget)?
            .into_iter()
            .filter_map(|b| {
                let wider = |x: f64| 4.0 * f64::EPSILON * (1.0 + x.abs());
                let range = [
                    b.lo[0] - wider(b.lo[0]),
                    b.hi[0] + wider(b.hi[0]),
                    b.lo[1] - wider(b.lo[1]),
                    b.hi[1] + wider(b.hi[1]),
                ];
                let points = super::helpers::cut_net_points(surface, range)?;
                Some(Aabb3::try_from_points(points)?.expanded(rounding))
            })
            .collect();
        let boxes: Vec<Box2> = pieces.iter().map(|piece| piece.bounds(slack)).collect();
        let bounds = boxes.iter().copied().reduce(Box2::union)?;
        let mut nodes = Vec::with_capacity(2 * boxes.len());
        let roots = spans
            .iter()
            .filter(|&&(first, end)| first < end)
            .map(|&(first, end)| grow(&mut nodes, &boxes, first, end - 1))
            .collect();
        Some(Self {
            surface: surface.clone(),
            pieces,
            nodes,
            roots,
            slack,
            edges,
            image_reaches: std::cell::OnceCell::new(),
            bounds,
            joints,
        })
    }

    /// Whether `p`, a point within `near` of the face's surface, lies on the
    /// face: `Some(true)` where its parameters, where the surface's point
    /// there lies within `near` of it, lie inside the loops; `Some(false)`
    /// where they lie outside them, `p` lies farther from every edge than
    /// the edge's reach, how far its pcurve's image can stand from it, and
    /// how far `p` lies from the surface, and no point of the surface over
    /// the loops lies within the tolerance and that distance of `p`
    /// ([`Self::clear_of`]): a surface that runs back by `p` (a hairpin) can
    /// give it parameters off the face though the face runs by it too.
    /// `None` where no such parameters are found, they lie in the box of a
    /// piece of a loop halved as far as it goes, an image's reach cannot be
    /// bounded, `p` lies within those of an edge, or the surface over the
    /// loops cannot be proved clear of it.
    pub(super) fn holds(&self, p: Point3, near: f64, tol: Tolerance) -> Option<bool> {
        let foot =
            brepkit_math::nurbs::projection::project_point_to_surface(&self.surface, p, tol.linear)
                .ok()?;
        let off = (self.surface.evaluate(foot.u, foot.v) - p).length();
        if off.is_nan() || off > near {
            return None;
        }
        if self.holds_parameters(Point2::new(foot.u, foot.v))? {
            return Some(true);
        }
        let images = self
            .image_reaches
            .get_or_init(|| self.image_reaches(tol))
            .as_ref()?;
        for (edge, image) in self.edges.iter().zip(images) {
            let reach = edge.reach + image + off;
            if super::phase_ef::near_the_edge(&edge.curve, (edge.start, edge.end), p, reach, tol)? {
                return None;
            }
        }
        let around =
            tol.linear + off + 64.0 * f64::EPSILON * (p.x().abs() + p.y().abs() + p.z().abs());
        if self
            .joints
            .iter()
            .any(|j| j.expanded(around).contains_point(p))
        {
            return None;
        }
        self.clear_of(p, tol.linear + off).then_some(false)
    }

    /// Whether `p`, a point within `near` of the face's surface, lies off
    /// the face and farther than `clearance` from each of its edges: its
    /// parameters lie outside the loops, `p` lies farther from every edge
    /// than the edge's reach, `clearance` and how far `p` lies from the
    /// surface, off the loops' joints, and no point of the surface over the
    /// loops lies within the tolerance and that distance of `p`
    /// ([`Self::clear_of`]).
    ///
    /// [`Self::holds`] reads how far each pcurve's image can stand from its
    /// edge, which it cannot bound where an edge is a B-spline; this reads
    /// `clearance` in its place, for a point that lies well away from the
    /// face's edges.
    pub(super) fn lies_clear_of(
        &self,
        p: Point3,
        near: f64,
        clearance: f64,
        tol: Tolerance,
    ) -> bool {
        let Ok(foot) =
            brepkit_math::nurbs::projection::project_point_to_surface(&self.surface, p, tol.linear)
        else {
            return false;
        };
        let off = (self.surface.evaluate(foot.u, foot.v) - p).length();
        if off.is_nan() || off > near {
            return false;
        }
        if self.holds_parameters(Point2::new(foot.u, foot.v)) != Some(false) {
            return false;
        }
        for edge in &self.edges {
            let reach = edge.reach + clearance + off;
            if super::phase_ef::near_the_edge(&edge.curve, (edge.start, edge.end), p, reach, tol)
                != Some(false)
            {
                return false;
            }
        }
        let around =
            tol.linear + off + 64.0 * f64::EPSILON * (p.x().abs() + p.y().abs() + p.z().abs());
        if self
            .joints
            .iter()
            .any(|j| j.expanded(around).contains_point(p))
        {
            return false;
        }
        self.clear_of(p, tol.linear + off)
    }

    /// Whether every point of the surface over the loops lies farther than
    /// `reach` from `p`. The box of the loops' parameters is halved, its
    /// longer side first, and a part is dropped where the hull of the
    /// surface's control points cut to it ([`super::helpers::cut_net_points`])
    /// keeps farther than `reach` from `p` past a plane ([`parted`]), or where
    /// the part lies outside the loops ([`Self::outside_loops`]); a part that
    /// holds no area of the domain holds no point. Each plane is read with
    /// the rounding of the cut and of the coordinates' size. `false` where a
    /// part is left after [`MOST_PARTS`] are read, or the reads of the loops
    /// take [`MOST_CLEAR_ITEMS`].
    fn clear_of(&self, p: Point3, reach: f64) -> bool {
        let rounding = super::helpers::net_rounding(&self.surface)
            + 64.0 * f64::EPSILON * (p.x().abs() + p.y().abs() + p.z().abs());
        let mut parts = vec![self.bounds];
        let mut read = 0_usize;
        let mut budget = MOST_CLEAR_ITEMS;
        while let Some(part) = parts.pop() {
            if read == MOST_PARTS || budget == 0 {
                return false;
            }
            read += 1;
            let range = [part.lo[0], part.hi[0], part.lo[1], part.hi[1]];
            let Some(points) = super::helpers::cut_net_points(&self.surface, range) else {
                continue;
            };
            if parted(&points, p, reach + rounding) || self.outside_loops(part, &mut budget) {
                continue;
            }
            let (du, dv) = (part.hi[0] - part.lo[0], part.hi[1] - part.lo[1]);
            let (first, second) = if du >= dv {
                let mid = f64::midpoint(part.lo[0], part.hi[0]);
                (
                    Box2 {
                        lo: part.lo,
                        hi: [mid, part.hi[1]],
                    },
                    Box2 {
                        lo: [mid, part.lo[1]],
                        hi: part.hi,
                    },
                )
            } else {
                let mid = f64::midpoint(part.lo[1], part.hi[1]);
                (
                    Box2 {
                        lo: part.lo,
                        hi: [part.hi[0], mid],
                    },
                    Box2 {
                        lo: [part.lo[0], mid],
                        hi: part.hi,
                    },
                )
            };
            parts.extend([first, second]);
        }
        true
    }

    /// Whether every point of the box of parameters `part` lies outside the
    /// loops: no piece of a loop meets it, halved where its box does, so the
    /// loops wind round each point of the part alike, and its middle reads
    /// outside them. Each node of the loops' trees read and each halving
    /// takes one of `budget`; `false` where it runs out.
    fn outside_loops(&self, part: Box2, budget: &mut usize) -> bool {
        if !self
            .roots
            .iter()
            .all(|&root| self.keeps_out(root, part, budget))
        {
            return false;
        }
        let middle = Point2::new(
            f64::midpoint(part.lo[0], part.hi[0]),
            f64::midpoint(part.lo[1], part.hi[1]),
        );
        self.parity(middle, budget) == Some(false)
    }

    /// Whether the pieces of `node` keep out of the box `part`: all do where
    /// the node's box does, else each half's do, and a piece's where it
    /// misses the part ([`Self::misses`]).
    fn keeps_out(&self, node: usize, part: Box2, budget: &mut usize) -> bool {
        if take(budget).is_none() {
            return false;
        }
        let Some(n) = self.nodes.get(node) else {
            return false;
        };
        if n.held.apart(part) {
            return true;
        }
        match n.halves {
            Some((left, right)) => {
                self.keeps_out(left, part, budget) && self.keeps_out(right, part, budget)
            }
            None => self
                .pieces
                .get(n.first)
                .is_some_and(|piece| self.misses(piece, part, budget, 0)),
        }
    }

    /// Whether `piece` keeps out of the box `part`, halved where its box
    /// meets it.
    fn misses(&self, piece: &Piece, part: Box2, budget: &mut usize, depth: u32) -> bool {
        if piece.bounds(self.slack).apart(part) {
            return true;
        }
        if depth >= MOST_HALVINGS || *budget == 0 {
            return false;
        }
        *budget -= 1;
        let (left, right) = piece.halves();
        self.misses(&left, part, budget, depth + 1) && self.misses(&right, part, budget, depth + 1)
    }

    /// How far the image on the surface of each edge's pcurve can stand
    /// from the edge, and the segments that join the pcurves from either
    /// edge they join. Over the box of a piece of a pcurve, the surface lies
    /// in the hull of its control points cut to the box
    /// ([`super::helpers::cut_net_points`]), and the distance to a segment
    /// is convex, so it is no more than its most at those points: to a line
    /// edge itself, and to the chord of a circle or an ellipse between the
    /// places nearest the piece's ends, within the edge's range, which the
    /// arc between them stands off by no more than its second derivative's
    /// bound times the span squared over eight. Each bound is grown by the
    /// rounding of the cut and of the distances. The piece with the widest
    /// bound is halved until each is within half the tolerance, or
    /// [`IMAGE_HALVINGS`] halvings are spent. Each bound read takes one of
    /// [`MOST_PIECES`].
    ///
    /// Near is not enough: a pcurve that runs out along its edge and back
    /// stays near it but does not wind as it does. So each pcurve's pieces,
    /// in order, must run along their edge in order from its start to its
    /// end, once ([`runs_along`]); each piece then stays near its own part
    /// of the edge, and the image winds as the edge does about each point
    /// farther than those bounds from it. `None` where an edge is a
    /// B-spline, a piece's box holds no area of the surface's domain, or a
    /// pcurve does not run along its edge so.
    fn image_reaches(&self, tol: Tolerance) -> Option<Vec<f64>> {
        let mut budget = MOST_PIECES;
        let mut bound = |piece: &Piece| -> Option<f64> {
            take(&mut budget)?;
            let [a, b] = piece.owner;
            let mut most = self.image_bound(piece, self.edges.get(a)?)?;
            if a != b {
                most = most.min(self.image_bound(piece, self.edges.get(b)?)?);
            }
            (most.is_finite() && most >= 0.0).then_some(most.abs())
        };
        // Each piece and each half, its bound, and the places of its halves;
        // the widest first by its bound's bits, which order as the bounds
        // do as none is negative.
        let mut halved: Vec<Halved> = Vec::with_capacity(self.pieces.len() + 2 * IMAGE_HALVINGS);
        let mut widest = std::collections::BinaryHeap::new();
        for piece in &self.pieces {
            let most = bound(piece)?;
            widest.push((most.to_bits(), halved.len()));
            halved.push((most, piece.clone(), None));
        }
        for _ in 0..IMAGE_HALVINGS {
            let Some((_, k)) = widest.pop() else {
                break;
            };
            if halved[k].0 <= 0.5 * tol.linear {
                break;
            }
            let (left, right) = halved[k].1.halves();
            halved[k].2 = Some((halved.len(), halved.len() + 1));
            for half in [left, right] {
                let most = bound(&half)?;
                widest.push((most.to_bits(), halved.len()));
                halved.push((most, half, None));
            }
        }
        // The pieces left whole, in order, each edge's bound their most, and
        // the points of the surface at their ends along each edge.
        let mut reaches = vec![0.0_f64; self.edges.len()];
        let mut ends: Vec<Vec<Point3>> = vec![Vec::new(); self.edges.len()];
        let mut stack: Vec<usize> = (0..self.pieces.len()).rev().collect();
        while let Some(k) = stack.pop() {
            let (most, piece, halves) = &halved[k];
            if let &Some((left, right)) = halves {
                stack.extend([right, left]);
                continue;
            }
            for &e in &piece.owner {
                let reach = reaches.get_mut(e)?;
                *reach = reach.max(*most);
            }
            if piece.owner[0] == piece.owner[1] {
                ends.get_mut(piece.owner[0])?
                    .extend([piece.a, piece.b].map(|q| self.surface.evaluate(q.x(), q.y())));
            }
        }
        for ((edge, reach), along) in self.edges.iter().zip(&reaches).zip(&ends) {
            if !runs_along(edge, along, edge.reach + reach) {
                return None;
            }
        }
        Some(reaches)
    }

    /// A bound on how far a point of the surface over the box of `piece`
    /// can stand from `edge` ([`Self::image_reaches`]).
    fn image_bound(&self, piece: &Piece, edge: &TrimEdge) -> Option<f64> {
        use std::f64::consts::TAU;
        let b = piece.bounds(self.slack);
        // A piece along `u` or `v` has a box of no width but its slack.
        let wider = |x: f64| 4.0 * f64::EPSILON * (1.0 + x.abs());
        let range = [
            b.lo[0] - wider(b.lo[0]),
            b.hi[0] + wider(b.hi[0]),
            b.lo[1] - wider(b.lo[1]),
            b.hi[1] + wider(b.hi[1]),
        ];
        let points = super::helpers::cut_net_points(&self.surface, range)?;
        let size = |q: Point3| q.x().abs() + q.y().abs() + q.z().abs();
        let farthest = |a: Point3, z: Point3| {
            points
                .iter()
                .map(|&q| super::phase_ef::point_to_segment(q, a, z))
                .fold(0.0_f64, f64::max)
        };
        let ends = [piece.a, piece.b].map(|q| self.surface.evaluate(q.x(), q.y()));
        let (far, scale) = match &edge.curve {
            EdgeCurve::Line => (
                farthest(edge.start, edge.end),
                size(edge.start).max(size(edge.end)),
            ),
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                let (bend, scale) = match &edge.curve {
                    EdgeCurve::Circle(c) => (
                        super::phase_ef::conic_reach(
                            c.radius(),
                            c.radius(),
                            c.u_axis(),
                            c.v_axis(),
                        ),
                        size(c.center()) + c.radius(),
                    ),
                    EdgeCurve::Ellipse(e) => (
                        super::phase_ef::conic_reach(
                            e.semi_major(),
                            e.semi_minor(),
                            e.u_axis(),
                            e.v_axis(),
                        ),
                        size(e.center()) + e.semi_major().max(e.semi_minor()),
                    ),
                    EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => return None,
                };
                let at = |t: f64| match &edge.curve {
                    EdgeCurve::Circle(c) => c.evaluate(t),
                    EdgeCurve::Ellipse(e) => e.evaluate(t),
                    EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => edge.start,
                };
                let place = |q: Point3| match &edge.curve {
                    EdgeCurve::Circle(c) => c.project(q),
                    EdgeCurve::Ellipse(e) => e.project(q),
                    EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => 0.0,
                };
                let (t0, t1) = edge.curve.domain_with_endpoints(edge.start, edge.end);
                let (lo, hi) = (t0.min(t1), t0.max(t1));
                let whole = hi - lo >= TAU * (1.0 - 1e-12);
                // A place within the arc: on a whole turn any place, else
                // the place round from the arc's start, or the nearer end.
                let within = |t: f64| {
                    if whole {
                        return t;
                    }
                    let t = lo + (t - lo).rem_euclid(TAU);
                    if t <= hi {
                        t
                    } else if t - hi <= lo + TAU - t {
                        hi
                    } else {
                        lo
                    }
                };
                let (s0, mut s1) = (within(place(ends[0])), within(place(ends[1])));
                if whole {
                    let turn = s1 - s0;
                    s1 = s0 + (turn - (turn / TAU).round() * TAU);
                }
                let span = s1 - s0;
                (farthest(at(s0), at(s1)) + bend * span * span / 8.0, scale)
            }
            EdgeCurve::NurbsCurve(_) => return None,
        };
        let largest = points.iter().map(|&q| size(q)).fold(scale, f64::max);
        Some(far + super::helpers::net_rounding(&self.surface) + 64.0 * f64::EPSILON * largest)
    }

    /// Whether the parameters `q` lie inside the loops, or `None` where they
    /// lie in the box of a piece halved as far as it goes, or the read takes
    /// [`MOST_PIECES`] nodes and halvings ([`Self::parity`]).
    fn holds_parameters(&self, q: Point2) -> Option<bool> {
        let mut budget = MOST_PIECES;
        self.parity(q, &mut budget)
    }

    /// Whether the parameters `q` lie inside the loops, read down each
    /// loop's tree: the ray from `q` toward growing `v` crosses the pieces
    /// of a node whose box it misses nowhere, and those of a node whose box
    /// lies past `q` along `v` an odd number of times where the start of the
    /// first and the end of the last lie on either side of `q`'s `u`, as the
    /// pieces share their ends in order. Each node read and each halving
    /// takes one of `budget`; `None` where it runs out, or `q` lies in the
    /// box of a piece halved as far as it goes.
    fn parity(&self, q: Point2, budget: &mut usize) -> Option<bool> {
        let mut odd = false;
        for &root in &self.roots {
            odd ^= self.crosses(root, q, budget)?;
        }
        Some(odd)
    }

    /// Whether the ray from `q` toward growing `v` crosses the pieces of
    /// `node` an odd number of times ([`Self::parity`]).
    fn crosses(&self, node: usize, q: Point2, budget: &mut usize) -> Option<bool> {
        take(budget)?;
        let n = self.nodes.get(node)?;
        let b = n.held;
        if b.lo[0] > q.x() || b.hi[0] < q.x() || b.hi[1] < q.y() {
            return Some(false);
        }
        if b.lo[1] > q.y() {
            let (a, z) = (self.pieces.get(n.first)?.a, self.pieces.get(n.last)?.b);
            return Some((a.x() >= q.x()) != (z.x() >= q.x()));
        }
        match n.halves {
            Some((left, right)) => {
                Some(self.crosses(left, q, budget)? != self.crosses(right, q, budget)?)
            }
            None => self.crossed(self.pieces.get(n.first)?, q, budget, 0),
        }
    }

    /// Whether the ray from `q` toward growing `v` crosses `piece` an odd
    /// number of times, a point read on the side of growing `u` where its
    /// `u` is that of `q`.
    fn crossed(&self, piece: &Piece, q: Point2, budget: &mut usize, depth: u32) -> Option<bool> {
        let b = piece.bounds(self.slack);
        if b.lo[0] > q.x() || b.hi[0] < q.x() || b.hi[1] < q.y() {
            return Some(false);
        }
        if b.lo[1] > q.y() {
            return Some((piece.a.x() >= q.x()) != (piece.b.x() >= q.x()));
        }
        if depth >= MOST_HALVINGS || *budget == 0 {
            return None;
        }
        *budget -= 1;
        let (left, right) = piece.halves();
        Some(
            self.crossed(&left, q, budget, depth + 1)?
                != self.crossed(&right, q, budget, depth + 1)?,
        )
    }
}

/// Whether `ends`, the points of the surface at the ends of the pieces of
/// an edge's pcurve in order (each piece's start, then its end), run along
/// the edge in order from where the wire enters it to where it leaves it,
/// once: their places along the edge, read on a line as the share of the
/// way from its start to its end, and on a circle or an ellipse as the
/// angle nearest the place before, start within `reach` of the edge's
/// entry, end within it of its exit, a whole turn round for a closed one,
/// and never step back more than it. A point edge runs along itself.
fn runs_along(edge: &TrimEdge, ends: &[Point3], reach: f64) -> bool {
    let (from, to) = (edge.start, edge.end);
    let (start, end, place, speed): (f64, f64, Box<dyn Fn(Point3) -> f64 + '_>, f64) =
        match &edge.curve {
            EdgeCurve::Line => {
                let d = to - from;
                let length = d.length();
                if length.is_nan() {
                    return false;
                }
                if length <= reach {
                    return true;
                }
                let place = move |q: Point3| (q - from).dot(d) / (length * length);
                (0.0, 1.0, Box::new(place), length)
            }
            EdgeCurve::Circle(c) => {
                let (t0, t1) = edge.curve.domain_with_endpoints(from, to);
                (t0, t1, Box::new(move |q: Point3| c.project(q)), c.radius())
            }
            EdgeCurve::Ellipse(e) => {
                let (t0, t1) = edge.curve.domain_with_endpoints(from, to);
                let least = e.semi_major().min(e.semi_minor());
                (t0, t1, Box::new(move |q: Point3| e.project(q)), least)
            }
            EdgeCurve::NurbsCurve(_) => return false,
        };
    let turns = !matches!(edge.curve, EdgeCurve::Line);
    // A whole turn starts and ends where its vertex lies, whatever its
    // curve's own origin.
    let (start, end) = if turns && (end - start).abs() >= std::f64::consts::TAU * (1.0 - 1e-9) {
        let at = place(from);
        (at, at + std::f64::consts::TAU.copysign(end - start))
    } else {
        (start, end)
    };
    let (start, end) = if edge.forward {
        (start, end)
    } else {
        (end, start)
    };
    let slip = reach / speed.max(f64::MIN_POSITIVE);
    let way = (end - start).signum();
    let mut at = start;
    for (k, &q) in ends.iter().enumerate() {
        let raw = place(q);
        let next = if turns {
            let turn = raw - at;
            at + (turn - (turn / std::f64::consts::TAU).round() * std::f64::consts::TAU)
        } else {
            raw
        };
        if !next.is_finite() || (k == 0 && (next - start).abs() > slip) || (next - at) * way < -slip
        {
            return false;
        }
        at = next;
    }
    (at - end).abs() <= slip
}

/// How many items one proof that a trim's loops are simple may take
/// ([`loops_are_simple`]): a piece read or halved, a part read in a pass, a
/// pair of items read in the sweep, a pair of a joint's parts set to read,
/// and a pair of parts read.
const MOST_LOOP_ITEMS: usize = 1 << 17;

/// How many times a piece is halved, at most, in that proof.
const MOST_LOOP_DEPTH: u32 = 40;

/// The angle, in radians, by which the rounding of a direction's
/// coordinates can move the angle between two directions read by `acos`.
const ANGLE_SLACK: f64 = 1e-7;

/// How a pair of parts read in [`loops_are_simple`] meets at an end: not at
/// all, at the one point where the first starts and the second starts, or
/// across a joint from two starts apart. Each of the two runs from that
/// end.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Corner {
    No,
    Shared,
    Apart,
}

/// An item of the sweep in [`loops_are_simple`]: a part past the joints, by
/// its place, or a joint, by its place in the list of joints.
#[derive(Clone, Copy)]
enum Item {
    Part(usize),
    Joint(usize),
}

/// A joint of a loop: the box that holds its parts' boxes, its parts, and
/// the parts past joints it lies between.
struct JointRun {
    held: Box2,
    parts: Vec<usize>,
    ends: [usize; 2],
}

/// Whether each of the loops (`spans`, ranges of `pieces`) is a simple
/// curve and no two meet: no piece crosses itself, and no two pieces meet
/// but two that follow each other in a loop, at their joint. A parity read
/// of loops that are each simple reads every point inside the outer loop
/// and no hole as inside, whatever the holes do; a loop that runs round a
/// region twice reads it outside.
///
/// A Bezier piece is halved until each part runs one way ([`one_way`]): a
/// line or a conic arc of under half a turn already does. A run of pieces
/// whose box lies within `joint` of a point is read as the joint of the
/// pieces on either side of it: each piece of the run may meet those two
/// and the rest of the run, and no other. The parts past joints and the
/// joints, each as one item with the box of its parts, are swept in order
/// of their boxes along `u`; a joint whose box meets an item other than the
/// two parts it lies between has each of its parts read against that item.
/// Two parts that do not follow each other are apart where their boxes,
/// grown by `slack`, keep apart, halved, the larger first, as far as
/// needed. Two that follow each other at one point each lie in a cone from
/// it ([`cone2`]): where the cones meet only there, the parts do too; else
/// they are halved, the halves at the joint read so again. Two that follow
/// each other across a joint whose ends lie farther than `2 slack` apart
/// can cross a little past the joint: each lies in a cone from its own end,
/// and where the cones are apart they can meet only within a reach of
/// those ends ([`meeting_reach`]). Where that reach is within `joint`, its
/// box about the two ends joins the joints' boxes, and a loop tangled only
/// inside small boxes reads its parity outside them as a simple loop does;
/// else the two are halved, the halves at the joint read so again. Two ends
/// of parts within `2 slack` of each other away from a joint show the parts
/// meet.
///
/// Each item read takes one of `budget` before it is read. A loop of fewer
/// than three parts past its joints, a spent budget, or a part halved
/// [`MOST_LOOP_DEPTH`] times reads as not simple: `None`. Else the boxes of
/// the joints' parameters, inside which a joint can wind round its own
/// small region; a parity read there is not proved.
#[allow(clippy::too_many_lines)]
fn loops_are_simple(
    pieces: &[Piece],
    spans: &[(usize, usize)],
    slack: f64,
    joint: f64,
    budget: &mut usize,
) -> Option<Vec<Box2>> {
    let mut joints: Vec<Box2> = Vec::new();
    // The loops' pieces, each running one way, and each loop's range.
    let mut parts: Vec<Piece> = Vec::new();
    let mut loops: Vec<(usize, usize)> = Vec::with_capacity(spans.len());
    for &(first, end) in spans {
        let start = parts.len();
        for piece in pieces.get(first..end)? {
            if !one_way(piece.clone(), slack, 0, budget, &mut parts) {
                return None;
            }
        }
        loops.push((start, parts.len()));
    }
    let size = |b: Box2| (b.hi[0] - b.lo[0]).hypot(b.hi[1] - b.lo[1]);
    // Whether each part lies in a joint, and the parts past joints before
    // and after it round its loop: for a part of a joint, those its joint
    // lies between.
    let count = parts.len();
    let mut in_joint = vec![false; count];
    let mut before = vec![0_usize; count];
    let mut after = vec![0_usize; count];
    for &(start, end) in &loops {
        let n = end - start;
        let mut small = Vec::with_capacity(n);
        for part in &parts[start..end] {
            take(budget)?;
            small.push(size(part.bounds(0.0)) <= joint);
        }
        // A run of small parts is a joint where its whole box is small too.
        // A run that wraps past the loop's start is read in two halves,
        // each of which must be small.
        let mut k = 0;
        while k < n {
            if !small[k] {
                k += 1;
                continue;
            }
            let mut stop = k;
            while stop + 1 < n && small[stop + 1] {
                stop += 1;
            }
            let held = parts[start + k..=start + stop]
                .iter()
                .map(|part| part.bounds(0.0))
                .reduce(Box2::union);
            if let Some(b) = held.filter(|&b| size(b) <= joint) {
                joints.push(b);
                in_joint[start + k..=start + stop].fill(true);
            }
            k = stop + 1;
        }
        let free = &in_joint[start..end];
        if free.iter().filter(|&&j| !j).count() < 3 {
            return None;
        }
        let mut last = (0..n).rev().find(|&m| !free[m])?;
        for m in 0..n {
            take(budget)?;
            before[start + m] = start + last;
            if !free[m] {
                last = m;
            }
        }
        let mut next = (0..n).find(|&m| !free[m])?;
        for m in (0..n).rev() {
            take(budget)?;
            after[start + m] = start + next;
            if !free[m] {
                next = m;
            }
        }
    }
    // The items of the sweep: each part past the joints, and each joint,
    // known by the part past it, as one.
    let mut runs: Vec<JointRun> = Vec::new();
    let mut run_of: std::collections::HashMap<usize, usize> = std::collections::HashMap::new();
    let mut items: Vec<(Box2, Item)> = Vec::new();
    for (k, part) in parts.iter().enumerate() {
        take(budget)?;
        let b = part.bounds(slack);
        if !in_joint[k] {
            items.push((b, Item::Part(k)));
            continue;
        }
        let r = *run_of.entry(after[k]).or_insert_with(|| {
            runs.push(JointRun {
                held: b,
                parts: Vec::new(),
                ends: [before[k], after[k]],
            });
            runs.len() - 1
        });
        runs[r].held = runs[r].held.union(b);
        runs[r].parts.push(k);
    }
    items.extend(
        runs.iter()
            .enumerate()
            .map(|(r, run)| (run.held, Item::Joint(r))),
    );
    items.sort_by(|x, y| x.0.lo[0].total_cmp(&y.0.lo[0]));
    let meet = |a: Point2, b: Point2| (a.x() - b.x()).hypot(a.y() - b.y()) <= 2.0 * slack;
    let mut work: Vec<(Piece, Piece, Corner, u32)> = Vec::new();
    for (place, &(bx, x)) in items.iter().enumerate() {
        for &(by, y) in &items[place + 1..] {
            take(budget)?;
            if by.lo[0] > bx.hi[0] {
                break;
            }
            if by.lo[1] > bx.hi[1] || by.hi[1] < bx.lo[1] {
                continue;
            }
            match (x, y) {
                (Item::Part(x), Item::Part(y)) => {
                    // Two parts past joints that follow each other, read
                    // from their joint.
                    let (px, py) = (&parts[x], &parts[y]);
                    let corner = |b: Point2, a: Point2| {
                        if meet(b, a) {
                            Corner::Shared
                        } else {
                            Corner::Apart
                        }
                    };
                    if after[x] == y {
                        work.push((px.reversed(), py.clone(), corner(px.b, py.a), 0));
                    } else if after[y] == x {
                        work.push((py.reversed(), px.clone(), corner(py.b, px.a), 0));
                    } else {
                        work.push((px.clone(), py.clone(), Corner::No, 0));
                    }
                }
                (Item::Joint(r), Item::Part(o)) | (Item::Part(o), Item::Joint(r)) => {
                    // A joint's parts may meet the two parts it lies
                    // between.
                    if runs[r].ends.contains(&o) {
                        continue;
                    }
                    for &k in &runs[r].parts {
                        take(budget)?;
                        work.push((parts[k].clone(), parts[o].clone(), Corner::No, 0));
                    }
                }
                (Item::Joint(r), Item::Joint(s)) => {
                    for &k in &runs[r].parts {
                        for &m in &runs[s].parts {
                            take(budget)?;
                            work.push((parts[k].clone(), parts[m].clone(), Corner::No, 0));
                        }
                    }
                }
            }
        }
    }
    while let Some((x, y, corner, depth)) = work.pop() {
        take(budget)?;
        let (bx, by) = (x.bounds(slack), y.bounds(slack));
        if bx.apart(by) || (corner == Corner::Shared && cones2_apart(&x, &y, slack)) {
            continue;
        }
        if corner == Corner::Apart
            && let Some(reach) = meeting_reach(&x, &y, slack).filter(|&r| r <= joint)
            && let (Some(p), Some(q)) = (apex(&x), apex(&y))
        {
            joints.push(Box2::of([p, q]).grown(reach));
            continue;
        }
        let ends_meet = [x.a, x.b].into_iter().any(|p| meet(p, y.a) || meet(p, y.b));
        if (corner == Corner::No && ends_meet) || depth >= MOST_LOOP_DEPTH {
            return None;
        }
        let at_end = corner != Corner::No;
        let (cut_x, cut_y) = (
            at_end || size(bx) >= size(by),
            at_end || size(by) > size(bx),
        );
        let xs = if cut_x {
            let (l, r) = x.halves();
            vec![l, r]
        } else {
            vec![x]
        };
        let ys = if cut_y {
            let (l, r) = y.halves();
            vec![l, r]
        } else {
            vec![y]
        };
        for (i, xx) in xs.iter().enumerate() {
            for (j, yy) in ys.iter().enumerate() {
                let corner = if i == 0 && j == 0 { corner } else { Corner::No };
                work.push((xx.clone(), yy.clone(), corner, depth + 1));
            }
        }
    }
    Some(joints)
}

/// Adds `piece` to `out` in parts that each run one way: a line, or a
/// conic arc of under half a turn, whole; a Bezier piece whole where the
/// directions between its control points, each from one to a later one,
/// lie in a cone of half-angle under a right angle, else halved. Its
/// derivative is a blend of those directions with weights that are not
/// negative, where its weights are positive, so it moves along the cone's
/// axis all along and cannot cross itself. Each piece and each part read
/// takes one of `budget` before it is read; `false` where it runs out, a
/// part is halved [`MOST_LOOP_DEPTH`] times, or a direction is too short to
/// read.
fn one_way(piece: Piece, slack: f64, depth: u32, budget: &mut usize, out: &mut Vec<Piece>) -> bool {
    if take(budget).is_none() {
        return false;
    }
    let Hull::Bezier(net) = &piece.hull else {
        out.push(piece);
        return true;
    };
    let points: Vec<(f64, f64)> = net.iter().map(|q| (q[0] / q[2], q[1] / q[2])).collect();
    let mut directions = Vec::new();
    for (i, p) in points.iter().enumerate() {
        for q in &points[i + 1..] {
            directions.push((q.0 - p.0, q.1 - p.1));
        }
    }
    if narrow_cone(&directions, slack).is_some() {
        out.push(piece);
        return true;
    }
    if depth >= MOST_LOOP_DEPTH {
        return false;
    }
    let (left, right) = piece.halves();
    one_way(left, slack, depth + 1, budget, out) && one_way(right, slack, depth + 1, budget, out)
}

/// The axis and half-angle of a cone that holds `directions`, each read to
/// an angle of its rounding over its length. `None` where a direction is no
/// longer than a few `slack`, or the half-angle reaches a right angle.
fn narrow_cone(directions: &[(f64, f64)], slack: f64) -> Option<((f64, f64), f64)> {
    let units: Vec<((f64, f64), f64)> = directions
        .iter()
        .map(|&(x, y)| {
            let length = x.hypot(y);
            (length > 4.0 * slack && length.is_finite())
                .then(|| ((x / length, y / length), 4.0 * slack / length))
        })
        .collect::<Option<_>>()?;
    let sum = units
        .iter()
        .fold((0.0, 0.0), |s, ((x, y), _)| (s.0 + x, s.1 + y));
    let length = sum.0.hypot(sum.1);
    if units.is_empty() || length.is_nan() || length <= 0.0 {
        return None;
    }
    let axis = (sum.0 / length, sum.1 / length);
    let half = units
        .iter()
        .map(|((x, y), err)| x.madd(axis.0, y * axis.1).clamp(-1.0, 1.0).acos() + err)
        .fold(0.0_f64, f64::max);
    (half < std::f64::consts::FRAC_PI_2).then_some((axis, half))
}

/// The axis and half-angle of a cone from a piece's start that holds the
/// piece: a segment's direction; the sector between a conic arc's tangent
/// at its start and its chord, which holds the arc, as it turns by less
/// than half a turn; or the directions to a Bezier piece's control points
/// from its first, as each point of the piece blends them with weights
/// that are not negative. Each direction is read to an angle of its
/// rounding over its length. `None` where a direction is no longer than a
/// few `slack`, or the half-angle reaches a right angle.
fn cone2(piece: &Piece, slack: f64) -> Option<((f64, f64), f64)> {
    let unit = |(x, y): (f64, f64), err: f64| -> Option<((f64, f64), f64)> {
        let length = x.hypot(y);
        (length > 4.0 * slack && length.is_finite())
            .then(|| ((x / length, y / length), err + 4.0 * slack / length))
    };
    let chord = (piece.b.x() - piece.a.x(), piece.b.y() - piece.a.y());
    let directions: Vec<((f64, f64), f64)> = match &piece.hull {
        Hull::Segment => vec![unit(chord, 0.0)?],
        Hull::Conic { curve, t, .. } => {
            let along = curve.tangent(t.0) * (t.1 - t.0).signum();
            vec![unit((along.x(), along.y()), 1e-9)?, unit(chord, 0.0)?]
        }
        Hull::Bezier(net) => {
            let first = net.first()?;
            let apex = (first[0] / first[2], first[1] / first[2]);
            net[1..]
                .iter()
                .map(|q| unit((q[0] / q[2] - apex.0, q[1] / q[2] - apex.1), 0.0))
                .collect::<Option<_>>()?
        }
    };
    let sum = directions
        .iter()
        .fold((0.0, 0.0), |s, ((x, y), _)| (s.0 + x, s.1 + y));
    let length = sum.0.hypot(sum.1);
    if length.is_nan() || length <= 0.0 {
        return None;
    }
    let axis = (sum.0 / length, sum.1 / length);
    let half = directions
        .iter()
        .map(|((x, y), err)| x.madd(axis.0, y * axis.1).clamp(-1.0, 1.0).acos() + err)
        .fold(0.0_f64, f64::max);
    (half < std::f64::consts::FRAC_PI_2).then_some((axis, half))
}

/// Whether two pieces that start at one joint leave it in cones that meet
/// only there ([`cone2`]).
fn cones2_apart(a: &Piece, b: &Piece, slack: f64) -> bool {
    let (Some((x, hx)), Some((y, hy))) = (cone2(a, slack), cone2(b, slack)) else {
        return false;
    };
    x.0.madd(y.0, x.1 * y.1).clamp(-1.0, 1.0).acos() > hx + hy + ANGLE_SLACK
}

/// The point a piece's cone starts from ([`cone2`]): a Bezier piece's first
/// control point, else the piece's start.
fn apex(piece: &Piece) -> Option<Point2> {
    match &piece.hull {
        Hull::Bezier(net) => net.first().map(|q| Point2::new(q[0] / q[2], q[1] / q[2])),
        Hull::Segment | Hull::Conic { .. } => Some(piece.a),
    }
}

/// How far from where they start two pieces that start a little apart can
/// meet: each lies in a cone from its start ([`cone2`]), and where the
/// angle between the cones' axes passes their half-angles by `g`, a point
/// `s` along one and a point `t` along the other stand `d` apart, the
/// distance between the starts, only where `max(s, t)` is at most
/// `d / sqrt(1 - max(cos g, 0))`. `None` where the cones are not apart.
fn meeting_reach(a: &Piece, b: &Piece, slack: f64) -> Option<f64> {
    let ((x, hx), (y, hy)) = (cone2(a, slack)?, cone2(b, slack)?);
    let gap = x.0.madd(y.0, x.1 * y.1).clamp(-1.0, 1.0).acos() - hx - hy - ANGLE_SLACK;
    if gap.is_nan() || gap <= 0.0 {
        return None;
    }
    let (p, q) = (apex(a)?, apex(b)?);
    let apart = (p.x() - q.x()).hypot(p.y() - q.y()) + 4.0 * slack;
    let reach = apart / (1.0 - gap.cos().max(0.0)).sqrt() + 4.0 * slack;
    reach.is_finite().then_some(reach)
}

/// Whether a plane keeps every one of `points`, and so their convex hull,
/// farther than `reach` from `p`: one square to an axis, to the points'
/// middle from `p`, or to the point nearest `p`.
fn parted(points: &[Point3], p: Point3, reach: f64) -> bool {
    use brepkit_math::vec::Vec3;
    let Some(nearest) = points
        .iter()
        .copied()
        .min_by(|a, b| (*a - p).length().total_cmp(&(*b - p).length()))
    else {
        return true;
    };
    #[allow(clippy::cast_precision_loss)]
    let share = 1.0 / points.len() as f64;
    let middle = points
        .iter()
        .fold(Vec3::new(0.0, 0.0, 0.0), |sum, &q| sum + (q - p) * share);
    let axes = [
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
    ];
    let toward = [middle, nearest - p]
        .into_iter()
        .filter_map(|d| d.normalize().ok());
    axes.into_iter()
        .flat_map(|a| [a, -a])
        .chain(toward)
        .any(|d| points.iter().all(|&q| d.dot(q - p) > reach))
}

/// The pieces of `curve` from parameter `run.0` to `run.1`, in that order:
/// a line whole, a circle or an ellipse in arcs of at most [`ARC_STEP`], and
/// a B-spline in its Bezier pieces, each between two of its knots. `size`
/// takes the largest coordinate the pieces' points reach, a B-spline's
/// scaled by the ratio of its weights, and `degree` the B-spline's degree.
/// `None` where a B-spline's piece cannot be read.
fn pcurve_pieces(
    curve: &Curve2D,
    run: (f64, f64),
    size: &mut f64,
    degree: &mut usize,
) -> Option<Vec<Piece>> {
    let largest = |p: Point2| p.x().abs().max(p.y().abs());
    match curve {
        Curve2D::Line(line) => {
            *size = size.max(largest(line.origin()) + run.0.abs().max(run.1.abs()));
            Some(vec![Piece {
                owner: [0; 2],
                a: curve.evaluate(run.0),
                b: curve.evaluate(run.1),
                hull: Hull::Segment,
            }])
        }
        Curve2D::Circle(_) | Curve2D::Ellipse(_) => {
            let (centre, bend) = match curve {
                Curve2D::Circle(c) => (c.center(), c.radius()),
                Curve2D::Ellipse(e) => (e.center(), e.semi_major().max(e.semi_minor())),
                Curve2D::Line(_) | Curve2D::Nurbs(_) => return None,
            };
            *size = size.max(largest(centre) + bend);
            let count = ((run.1 - run.0).abs() / ARC_STEP).ceil().max(1.0);
            if !count.is_finite() || count > 1e6 {
                return None;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let count = count as usize;
            #[allow(clippy::cast_precision_loss)]
            let at = |k: usize| {
                if k == count {
                    run.1
                } else {
                    (run.1 - run.0).madd(k as f64 / count as f64, run.0)
                }
            };
            let points: Vec<(f64, Point2)> = (0..=count)
                .map(|k| {
                    let t = at(k);
                    (t, curve.evaluate(t))
                })
                .collect();
            Some(
                points
                    .windows(2)
                    .map(|w| Piece {
                        owner: [0; 2],
                        a: w[0].1,
                        b: w[1].1,
                        hull: Hull::Conic {
                            curve: curve.clone(),
                            t: (w[0].0, w[1].0),
                            bend,
                        },
                    })
                    .collect(),
            )
        }
        Curve2D::Nurbs(spline) => {
            let weights = spline.weights();
            let (least, most) = weights
                .iter()
                .fold((f64::INFINITY, 0.0_f64), |(lo, hi), &w| {
                    (lo.min(w), hi.max(w))
                });
            if !(least > 0.0 && least.is_normal()) {
                return None;
            }
            let ratio = most / least;
            for p in spline.control_points() {
                *size = size.max(largest(*p) * ratio);
            }
            *degree = (*degree).max(spline.degree());
            let lifted = brepkit_math::nurbs::curve::NurbsCurve::new(
                spline.degree(),
                spline.knots().to_vec(),
                spline
                    .control_points()
                    .iter()
                    .map(|p| Point3::new(p.x(), p.y(), 0.0))
                    .collect(),
                weights.to_vec(),
            )
            .ok()?;
            let (lo, hi) = (run.0.min(run.1), run.0.max(run.1));
            let mut breaks: Vec<f64> = std::iter::once(lo)
                .chain(spline.knots().iter().copied().filter(|&k| lo < k && k < hi))
                .chain(std::iter::once(hi))
                .collect();
            breaks.dedup_by(|a, b| a <= b);
            if run.0 > run.1 {
                breaks.reverse();
            }
            let mut pieces: Vec<Piece> = Vec::with_capacity(breaks.len());
            for w in breaks.windows(2) {
                let net: Vec<[f64; 3]> =
                    brepkit_math::nurbs::decompose::curve_bezier_between(&lifted, w[0], w[1])
                        .ok()?
                        .into_iter()
                        .map(|q| [q[0], q[1], q[3]])
                        .collect();
                let (first, last) = (net.first()?, net.last()?);
                if !net.iter().all(|q| q[2] > 0.0 && q[2].is_normal()) {
                    return None;
                }
                let a = pieces.last().map_or_else(
                    || Point2::new(first[0] / first[2], first[1] / first[2]),
                    |p| p.b,
                );
                let b = Point2::new(last[0] / last[2], last[1] / last[2]);
                pieces.push(Piece {
                    owner: [0; 2],
                    a,
                    b,
                    hull: Hull::Bezier(net),
                });
            }
            (!pieces.is_empty()).then_some(pieces)
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use brepkit_math::curves2d::{Circle2D, Ellipse2D, Line2D, NurbsCurve2D};
    use brepkit_math::vec::Vec2;

    fn sheet() -> NurbsSurface {
        let rows = [0.0, 1.0]
            .iter()
            .map(|&x| [0.0, 1.0].iter().map(|&y| Point3::new(x, y, 0.0)).collect())
            .collect();
        let knots = vec![0.0, 0.0, 1.0, 1.0];
        NurbsSurface::new(1, 1, knots.clone(), knots, rows, vec![vec![1.0; 2]; 2]).unwrap()
    }

    /// The trim on [`sheet`] of `loops`, with no edges.
    fn sheet_trim(loops: &[Vec<Run<'_>>]) -> Option<NurbsFaceTrim> {
        let mut budget = MOST_LOOP_ITEMS;
        NurbsFaceTrim::of_runs(&sheet(), loops, Vec::new(), &mut budget)
    }

    /// The circle about `c` of radius `r` as a rational quadratic B-spline
    /// over `[0, 1]`.
    fn spline_circle(c: Point2, r: f64) -> NurbsCurve2D {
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
        NurbsCurve2D::new(
            2,
            vec![
                0.0, 0.0, 0.0, 0.25, 0.25, 0.5, 0.5, 0.75, 0.75, 1.0, 1.0, 1.0,
            ],
            corners
                .iter()
                .map(|&(x, y)| Point2::new(x.madd(r, c.x()), y.madd(r, c.y())))
                .collect(),
            (0..9).map(|k| if k % 2 == 1 { w } else { 1.0 }).collect(),
        )
        .unwrap()
    }

    /// The unit square less a round hole bounded by a B-spline and an
    /// elliptic hole, each run either way, read at a grid of points and at
    /// points `1e-3`, `1e-6` and `1e-9` to either side of each wire: each
    /// point is read on its own side of every wire, a point on the square's
    /// border, which the reading may put on either side, aside.
    #[test]
    fn parameters_read_inside_loops_of_lines_splines_and_ellipses_as_they_lie() {
        let (c, r) = (Point2::new(0.3, 0.3), 0.15);
        let (e, a, b, turn) = (Point2::new(0.7, 0.65), 0.2, 0.08, 0.5_f64);
        let round = Curve2D::Nurbs(spline_circle(c, r));
        let oval = Curve2D::Ellipse(Ellipse2D::new(e, a, b, turn).unwrap());
        let corners = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)];
        let sides: Vec<Curve2D> = (0..4)
            .map(|k| {
                let (p, q) = (corners[k], corners[(k + 1) % 4]);
                Curve2D::Line(
                    Line2D::new(Point2::new(p.0, p.1), Vec2::new(q.0 - p.0, q.1 - p.1)).unwrap(),
                )
            })
            .collect();
        let inside_oval = |q: Point2| {
            let (s, co) = turn.sin_cos();
            let (dx, dy) = (q.x() - e.x(), q.y() - e.y());
            let (x, y) = (dx.madd(co, dy * s), dy.madd(co, -(dx * s)));
            (x / a).powi(2) + (y / b).powi(2) < 1.0
        };
        let truth = |q: Point2| {
            (0.0..1.0).contains(&q.x())
                && (0.0..1.0).contains(&q.y())
                && (q - c).length() > r
                && !inside_oval(q)
        };
        let mut points: Vec<Point2> = (0..=100)
            .flat_map(|i| (0..=100).map(move |j| (i, j)))
            .map(|(i, j)| {
                Point2::new(
                    0.011f64.madd(f64::from(i), -0.05),
                    0.011f64.madd(f64::from(j), -0.05),
                )
            })
            .collect();
        for k in 0..64 {
            let t = std::f64::consts::TAU * f64::from(k) / 64.0;
            for off in [1e-3, 1e-6, 1e-9, -1e-3, -1e-6, -1e-9] {
                points.push(Point2::new(
                    (r + off).madd(t.cos(), c.x()),
                    (r + off).madd(t.sin(), c.y()),
                ));
                let (s, co) = turn.sin_cos();
                let (x, y) = (a * t.cos(), b * t.sin());
                let normal = Vec2::new(b * t.cos(), a * t.sin());
                let n = normal * (1.0 / normal.length());
                let (nx, ny) = (n.x().madd(co, -(n.y() * s)), n.x().madd(s, n.y() * co));
                points.push(Point2::new(
                    x.madd(co, -(y * s)) + e.x() + nx * off,
                    x.madd(s, y * co) + e.y() + ny * off,
                ));
            }
        }
        let tau = std::f64::consts::TAU;
        for (round_run, oval_run) in [((0.0, 1.0), (0.0, tau)), ((1.0, 0.0), (tau, 0.0))] {
            let loops: Vec<Vec<Run<'_>>> = vec![
                sides.iter().map(|side| (side, (0.0, 1.0), 0)).collect(),
                vec![(&round, round_run, 0)],
                vec![(&oval, oval_run, 0)],
            ];
            let trim = sheet_trim(&loops).unwrap();
            let misread: Vec<(Point2, Option<bool>)> = points
                .iter()
                .filter(|q| {
                    let border = q
                        .x()
                        .abs()
                        .min(q.y().abs())
                        .min((1.0 - q.x()).abs())
                        .min((1.0 - q.y()).abs())
                        < 1e-12;
                    !border
                })
                .map(|&q| (q, trim.holds_parameters(q)))
                .filter(|&(q, read)| read != Some(truth(q)))
                .collect();
            assert!(misread.is_empty(), "{round_run:?}: {misread:?}");
        }
    }

    /// A circle read over a quarter turn, then on round the rest of it, as
    /// two pcurves: the gap closer between them and the arcs' boxes leave
    /// the reading of a point at its centre and just outside it unchanged.
    #[test]
    fn a_circle_in_two_runs_reads_its_inside() {
        let circle = Curve2D::Circle(Circle2D::new(Point2::new(0.5, 0.5), 0.25).unwrap());
        let quarter = std::f64::consts::FRAC_PI_2;
        let loops = vec![vec![
            (&circle, (0.0, quarter), 0),
            (&circle, (quarter, std::f64::consts::TAU), 0),
        ]];
        let trim = sheet_trim(&loops).unwrap();
        assert_eq!(trim.holds_parameters(Point2::new(0.5, 0.5)), Some(true));
        assert_eq!(
            trim.holds_parameters(Point2::new(0.75 + 1e-9, 0.5)),
            Some(false)
        );
        assert_eq!(
            trim.holds_parameters(Point2::new(0.75 - 1e-9, 0.5)),
            Some(true)
        );
        assert_eq!(
            trim.holds_parameters(Point2::new(0.5, 0.75 + 1e-9)),
            Some(false)
        );
    }

    /// A rectangle whose pcurves meet at its two top corners 1e-10 apart,
    /// each side run on past the start of the next, as the pcurves of a cut
    /// wall fitted edge by edge can meet: the right side runs up to `v = h`
    /// and the top starts at `v = h - 1e-10` back along it, so the two touch
    /// 1e-10 short of the right side's end. Two sides that leave a joint
    /// from ends apart can meet only within a reach of those ends, about
    /// 1e-10 here, so the loop takes a trim: it reads the rectangle's inside
    /// and outside up to 1e-3 from each corner, and keeps a box about each
    /// corner unproved.
    #[test]
    fn a_loop_whose_sides_run_past_its_corners_by_a_hair_takes_a_trim() {
        let (h, gap) = (0.595_360_402_637_849_7, 1e-10);
        let trim = trim_of_pieces(&[vec![
            vec![(0.0, 0.0), (1.0, 0.0)],
            vec![(1.0, 0.0), (1.0, h)],
            vec![(1.0, h - gap), (0.0, h - gap)],
            vec![(0.0, h), (0.0, 0.0)],
        ]]);
        assert!(trim.is_some());
        let trim = trim.unwrap();
        for (q, inside) in [
            ((0.5, 0.3), true),
            ((0.999, h - 1e-3), true),
            ((0.001, h - 1e-3), true),
            ((0.5, h + 1e-3), false),
            ((1.001, h - 1e-3), false),
            ((-0.001, h + 1e-3), false),
        ] {
            let read = trim.holds_parameters(Point2::new(q.0, q.1));
            assert_eq!(read, Some(inside), "{q:?}");
        }
        for corner in [Point3::new(1.0, h, 0.0), Point3::new(0.0, h, 0.0)] {
            assert!(
                trim.joints.iter().any(|j| j.contains_point(corner)),
                "{corner:?}"
            );
        }
    }

    /// A loop of 10^4 tiny pieces is proved simple within a count of items
    /// that grows as its pieces do, not as their pairs, and a point is read
    /// down the loop's tree in few. The pieces are those of a B-spline of
    /// degree one along the bottom of a square: a zigzag 1e-6 long at its
    /// corner, which the loop reads as one joint, or the side's whole
    /// length, each piece 8e-5 long.
    #[test]
    fn a_loop_of_ten_thousand_tiny_pieces_is_read_in_few_items() {
        const COUNT: u32 = 10_000;
        let line = |p: (f64, f64), q: (f64, f64)| {
            let along = Vec2::new(q.0 - p.0, q.1 - p.1);
            let line = Line2D::new(Point2::new(p.0, p.1), along).unwrap();
            (Curve2D::Line(line), (0.0, along.length()))
        };
        for (name, width, zig) in [("zigzag", 1e-6, 1e-7), ("side", 0.8, 0.0)] {
            let points: Vec<Point2> = (0..=COUNT)
                .map(|k| {
                    let x = width.madd(f64::from(k) / f64::from(COUNT), 0.1);
                    Point2::new(x, 0.1 + if k % 2 == 1 { zig } else { 0.0 })
                })
                .collect();
            let mut knots = vec![0.0, 0.0];
            knots.extend((1..COUNT).map(|k| f64::from(k) / f64::from(COUNT)));
            knots.extend([1.0, 1.0]);
            let weights = vec![1.0; points.len()];
            let spline = NurbsCurve2D::new(1, knots, points, weights).unwrap();
            let mut curves = vec![(Curve2D::Nurbs(spline), (0.0, 1.0))];
            if width < 0.8 {
                curves.push(line((0.1 + width, 0.1), (0.9, 0.1)));
            }
            curves.extend([
                line((0.9, 0.1), (0.9, 0.9)),
                line((0.9, 0.9), (0.1, 0.9)),
                line((0.1, 0.9), (0.1, 0.1)),
            ]);
            let loops = vec![curves.iter().map(|(c, run)| (c, *run, 0)).collect()];
            let mut budget = MOST_LOOP_ITEMS;
            let trim = NurbsFaceTrim::of_runs(&sheet(), &loops, Vec::new(), &mut budget);
            let taken = MOST_LOOP_ITEMS - budget;
            assert!(trim.is_some(), "{name}: no trim after {taken} items");
            assert!(taken <= 12 * COUNT as usize, "{name}: {taken} items");
            let trim = trim.unwrap();
            for (q, inside) in [
                ((0.5, 0.5), true),
                ((0.95, 0.5), false),
                ((0.5, 0.95), false),
                ((0.100_000_5, 0.05), false),
                ((0.100_000_5, 0.5), true),
            ] {
                let mut read = MOST_PIECES;
                let got = trim.parity(Point2::new(q.0, q.1), &mut read);
                let taken = MOST_PIECES - read;
                assert_eq!(got, Some(inside), "{name} at {q:?}");
                assert!(taken <= 100, "{name} at {q:?}: {taken} items");
            }
        }
    }

    /// Loops that are no simple curves take no trim: a figure eight, whose
    /// sides cross at its middle, and a square hole that crosses the outer
    /// square's side. The outer square with a hole inside it takes one.
    #[test]
    fn loops_that_cross_take_no_trim() {
        // Each wire's sides as lines read over their lengths.
        let sides = |corners: &[(f64, f64)]| -> Vec<(Curve2D, f64)> {
            (0..corners.len())
                .map(|k| {
                    let (p, q) = (corners[k], corners[(k + 1) % corners.len()]);
                    let along = Vec2::new(q.0 - p.0, q.1 - p.1);
                    let line = Line2D::new(Point2::new(p.0, p.1), along).unwrap();
                    (Curve2D::Line(line), along.length())
                })
                .collect()
        };
        let trimmed = |wires: &[&[(f64, f64)]]| {
            let lines: Vec<Vec<(Curve2D, f64)>> = wires.iter().map(|w| sides(w)).collect();
            let loops: Vec<Vec<Run<'_>>> = lines
                .iter()
                .map(|w| w.iter().map(|(c, len)| (c, (0.0, *len), 0)).collect())
                .collect();
            sheet_trim(&loops).is_some()
        };
        let outer: &[(f64, f64)] = &[(0.1, 0.1), (0.9, 0.1), (0.9, 0.9), (0.1, 0.9)];
        let eight: &[(f64, f64)] = &[(0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9)];
        let across: &[(f64, f64)] = &[(0.8, 0.4), (0.8, 0.6), (0.95, 0.6), (0.95, 0.4)];
        let inside: &[(f64, f64)] = &[(0.4, 0.4), (0.4, 0.6), (0.6, 0.6), (0.6, 0.4)];
        assert!(!trimmed(&[eight]));
        assert!(!trimmed(&[outer, across]));
        assert!(trimmed(&[outer, inside]));
    }

    /// The trim of loops of the given pieces, each a line between two
    /// points or a cubic B-spline over `[0, 1]` by its four control points,
    /// on the unit sheet.
    fn trim_of_pieces(wires: &[Vec<Vec<(f64, f64)>>]) -> Option<NurbsFaceTrim> {
        let curves: Vec<Vec<(Curve2D, (f64, f64))>> = wires
            .iter()
            .map(|wire| {
                wire.iter()
                    .map(|points| {
                        let at = |k: usize| Point2::new(points[k].0, points[k].1);
                        if points.len() == 2 {
                            let along = at(1) - at(0);
                            let line = Line2D::new(at(0), along).unwrap();
                            (Curve2D::Line(line), (0.0, along.length()))
                        } else {
                            let cubic = NurbsCurve2D::new(
                                3,
                                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                                (0..4).map(at).collect(),
                                vec![1.0; 4],
                            )
                            .unwrap();
                            (Curve2D::Nurbs(cubic), (0.0, 1.0))
                        }
                    })
                    .collect()
            })
            .collect();
        let loops: Vec<Vec<Run<'_>>> = curves
            .iter()
            .map(|w| w.iter().map(|(c, run)| (c, *run, 0)).collect())
            .collect();
        sheet_trim(&loops)
    }

    /// A loop whose cubic curls once round itself the way the square round
    /// it turns: the point `(0.5, 0.47)` inside the curl is wound twice, so a
    /// parity read of the loop reads it outside. The cubic's control points'
    /// directions span more than half a turn, and its halves that run one
    /// way cross each other, so the loop takes no trim. The cubic opened out
    /// so it does not curl, peaking at `(0.5, 0.5)`, takes one, which reads
    /// the points above the peak inside and below it outside.
    #[test]
    fn a_loop_whose_cubic_curls_round_itself_takes_no_trim() {
        let square = |cubic: Vec<(f64, f64)>| {
            vec![vec![
                cubic,
                vec![(0.8, 0.2), (0.9, 0.2)],
                vec![(0.9, 0.2), (0.9, 0.9)],
                vec![(0.9, 0.9), (0.1, 0.9)],
                vec![(0.1, 0.9), (0.1, 0.2)],
                vec![(0.1, 0.2), (0.2, 0.2)],
            ]]
        };
        let curl = square(vec![(0.2, 0.2), (0.9, 0.6), (0.1, 0.6), (0.8, 0.2)]);
        assert!(trim_of_pieces(&curl).is_none());
        let open = square(vec![(0.2, 0.2), (0.4, 0.6), (0.6, 0.6), (0.8, 0.2)]);
        let trim = trim_of_pieces(&open).unwrap();
        assert_eq!(trim.holds_parameters(Point2::new(0.5, 0.6)), Some(true));
        assert_eq!(trim.holds_parameters(Point2::new(0.5, 0.4)), Some(false));
    }

    /// An outer square whose bottom side runs through four pieces of 5e-7,
    /// read as one joint, and a thin hole whose two long sides cross that
    /// side only there: the loops cross, so they take no trim. The hole
    /// moved a thousandth clear of the bottom side takes one.
    #[test]
    fn a_loop_crossing_through_a_run_of_tiny_pieces_takes_no_trim() {
        let mut outer = vec![vec![(0.1, 0.1), (0.5, 0.1)]];
        for k in 0..4 {
            let x = 0.5 + 5e-7 * f64::from(k);
            outer.push(vec![(x, 0.1), (x + 5e-7, 0.1)]);
        }
        outer.extend([
            vec![(0.500_002, 0.1), (0.9, 0.1)],
            vec![(0.9, 0.1), (0.9, 0.9)],
            vec![(0.9, 0.9), (0.1, 0.9)],
            vec![(0.1, 0.9), (0.1, 0.1)],
        ]);
        let hole = |low: f64| {
            vec![
                vec![(0.500_000_5, low), (0.500_001, 0.3)],
                vec![(0.500_001, 0.3), (0.500_001_5, low)],
                vec![(0.500_001_5, low), (0.7, low - 0.03)],
                vec![(0.7, low - 0.03), (0.3, low - 0.03)],
                vec![(0.3, low - 0.03), (0.500_000_5, low)],
            ]
        };
        assert!(trim_of_pieces(&[outer.clone(), hole(0.05)]).is_none());
        assert!(trim_of_pieces(&[outer, hole(0.15)]).is_some());
    }
}
