//! Robust 2D boolean operations on simple polygons (union, intersection,
//! difference).
//!
//! # Approach
//!
//! Rather than weaving a doubly-linked list through coincident vertices
//! (the classic Greiner–Hormann hazard), this implementation builds a planar
//! arrangement and classifies *directed sub-edges* by their **midpoints**:
//!
//! 1. Every edge of `A` is split where it meets `B`, and every edge of `B`
//!    where it meets `A`, both at the same points: the vertices of either
//!    that lie on the other, and the crossings.
//! 2. Points within the tolerance of each other are welded into one vertex,
//!    and a sub-edge whose ends became one is dropped. This is what
//!    eliminates sliver artifacts from near-coincident edges.
//! 3. A sub-edge both polygons have, between the same two vertices, is a
//!    shared boundary, with its relative direction. Any other is `Outside`
//!    or `Inside` the *other* polygon by its midpoint.
//! 4. Sub-edges are selected per the operation, then traced into closed loops
//!    from vertex to vertex.
//! 5. Loops are classified as outer (CCW) or hole (CW) by signed area and
//!    assembled into a [`PolygonBooleanResult`].
//!
//! Deciding inside/outside on a midpoint — a point in the *relative interior*
//! of a sub-edge, away from the singular intersection vertices — is what makes
//! the degenerate cases (collinear overlap, T-junctions, shared edges, corner
//! touches) robust: the classification never has to disambiguate behaviour
//! *at* a shared vertex.
//!
//! # Tolerance model
//!
//! `tol` is an absolute linear tolerance in the polygons' coordinate units.
//! Two points within `tol` of each other are treated as identical, and so are
//! points joined by a run of such points; a point within `tol` of an edge is
//! treated as lying on it. Pass the same `tol` you use elsewhere for
//! the geometry in question (e.g. `Tolerance::default().linear`, or a looser
//! value for coarse data).

use std::collections::{HashMap, HashSet};

use crate::madd::Madd;
use crate::predicates::winding_number;
use crate::vec::Point2;

/// Which boolean operation to perform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BooleanOp {
    /// `A ∪ B` — points in either polygon.
    Union,
    /// `A ∩ B` — points in both polygons.
    Intersection,
    /// `A \ B` — points in `A` but not `B`.
    Difference,
}

/// The result of a polygon boolean operation.
///
/// Winding convention: every `outer` loop is counter-clockwise (positive
/// signed area) and every `hole` loop is clockwise (negative signed area).
/// A point is "in" the result when it is inside an odd nesting of these loops
/// per the even-odd rule; equivalently, inside some `outer` and not inside any
/// `hole` contained by that outer.
///
/// A disjoint union yields multiple `outer` loops and no holes; a union that
/// encloses a void yields one `outer` and one `hole`; a fully-degenerate or
/// empty result yields both vectors empty.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PolygonBooleanResult {
    /// Counter-clockwise outer boundary loops.
    pub outer: Vec<Vec<Point2>>,
    /// Clockwise hole loops (voids).
    pub holes: Vec<Vec<Point2>>,
}

impl PolygonBooleanResult {
    /// `true` when the operation produced no geometry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.outer.is_empty() && self.holes.is_empty()
    }

    /// Total signed area: sum of outer-loop areas minus hole-loop areas.
    ///
    /// Because outers are CCW (positive) and holes CW (negative), this is the
    /// plain sum of every loop's signed area, and equals the covered area.
    #[must_use]
    pub fn area(&self) -> f64 {
        let mut total = 0.0;
        for loop_pts in &self.outer {
            total += signed_area(loop_pts);
        }
        for loop_pts in &self.holes {
            total += signed_area(loop_pts);
        }
        total
    }
}

/// Union of two simple polygons.
///
/// Both inputs should be simple (non-self-intersecting) polygons; orientation
/// is normalized internally, so either winding is accepted. Returns the outer
/// loop(s) of the union; holes (if the union encloses a void) are dropped from
/// this convenience wrapper — use [`polygon_boolean`] if you need them.
///
/// Returns an empty `Vec` if either input is degenerate (fewer than 3
/// non-collinear vertices) or the arrangement could not be traced.
#[must_use]
pub fn polygon_union(a: &[Point2], b: &[Point2], tol: f64) -> Vec<Vec<Point2>> {
    polygon_boolean(a, b, BooleanOp::Union, tol).outer
}

/// General boolean of two simple polygons.
///
/// Orientation of the inputs is normalized internally (either winding is
/// accepted). For [`BooleanOp::Difference`] the operation is `A \ B`.
///
/// Returns an empty [`PolygonBooleanResult`] if an input is degenerate or the
/// arrangement could not be traced into closed loops; it never panics and
/// never returns a silently-wrong partial result.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn polygon_boolean(
    a: &[Point2],
    b: &[Point2],
    op: BooleanOp,
    tol: f64,
) -> PolygonBooleanResult {
    let tol = if tol > 0.0 && tol.is_finite() {
        tol
    } else {
        return PolygonBooleanResult::default();
    };

    let poly_a = match Polygon::normalized(a, tol) {
        Some(p) => p,
        None => return degenerate_fallback(a, b, op, tol),
    };
    let poly_b = match Polygon::normalized(b, tol) {
        Some(p) => p,
        None => return degenerate_fallback(a, b, op, tol),
    };

    let mut weld = Weld::new(tol, &[&poly_a.verts, &poly_b.verts]);
    let mut ring_a = weld.ring(&poly_a);
    let mut ring_b = weld.ring(&poly_b);
    let mut outlines = (Vec::new(), Vec::new());
    for _ in 0..CUTTING_PASSES {
        let known = weld.points.len();
        let (cuts_a, cuts_b) = mutual_cuts(&ring_a, &ring_b, &mut weld);
        let settled = crosses_only([&cuts_a, &cuts_b], known, &weld);
        let cut_a = cut_ring(&ring_a, cuts_a, &weld);
        let cut_b = cut_ring(&ring_b, cuts_b, &weld);
        let settled = settled || (cut_a == ring_a && cut_b == ring_b);
        outlines = if settled {
            (ring_a, ring_b)
        } else {
            (cut_a.clone(), cut_b.clone())
        };
        (ring_a, ring_b) = (cut_a, cut_b);
        if settled {
            break;
        }
    }
    let (pieces_a, pieces_b) = (pieces(&ring_a), pieces(&ring_b));

    let mut selected: Vec<Piece> = Vec::new();
    let points = |ring: &[usize]| ring.iter().map(|&k| weld.points[k]).collect::<Vec<_>>();
    let (outline_a, outline_b) = (points(&outlines.0), points(&outlines.1));
    let pick = |own, others, outline: &[Point2], source, out: &mut Vec<Piece>| {
        select_pieces(own, others, outline, &weld, op, source, out);
    };
    pick(&pieces_a, &pieces_b, &outline_b, Source::A, &mut selected);
    pick(&pieces_b, &pieces_a, &outline_a, Source::B, &mut selected);

    classify_loops(trace_loops(&selected, &weld, tol), tol)
}

// ===========================================================================
// Geometry helpers
// ===========================================================================

/// Signed area via the shoelace formula. Positive for CCW, negative for CW.
#[must_use]
pub fn signed_area(polygon: &[Point2]) -> f64 {
    let n = polygon.len();
    if n < 3 {
        return 0.0;
    }
    // Taken from the first vertex: far from the origin the products of raw
    // coordinates round away a small polygon's whole area.
    let origin = polygon[0];
    let mut sum = 0.0;
    for i in 0..n {
        let p = polygon[i] - origin;
        let q = polygon[(i + 1) % n] - origin;
        sum += p.x().madd(q.y(), -(q.x() * p.y()));
    }
    sum * 0.5
}

fn dist_sq(a: Point2, b: Point2) -> f64 {
    let dx = a.x() - b.x();
    let dy = a.y() - b.y();
    dx.madd(dx, dy * dy)
}

/// Distance squared from `p` to the *segment* `[a, b]` (clamped to the
/// segment, unlike the infinite-line variant in `polygon2d`).
fn point_segment_dist_sq(p: Point2, a: Point2, b: Point2) -> f64 {
    let abx = b.x() - a.x();
    let aby = b.y() - a.y();
    let len_sq = abx.madd(abx, aby * aby);
    if len_sq < f64::MIN_POSITIVE {
        return dist_sq(p, a);
    }
    let t = (((p.x() - a.x()) * abx) + ((p.y() - a.y()) * aby)) / len_sq;
    let t = t.clamp(0.0, 1.0);
    let proj = Point2::new(a.x() + t * abx, a.y() + t * aby);
    dist_sq(p, proj)
}

/// Squared distance from `p` to the *infinite line* through `[a, b]`.
fn point_line_dist_sq(p: Point2, a: Point2, b: Point2) -> f64 {
    let dx = b.x() - a.x();
    let dy = b.y() - a.y();
    let len_sq = dx.madd(dx, dy * dy);
    if len_sq < f64::MIN_POSITIVE {
        return dist_sq(p, a);
    }
    let cross = (p.x() - a.x()).madd(dy, -((p.y() - a.y()) * dx));
    (cross * cross) / len_sq
}

/// Whether the boxes round two segments lie more than `tol` apart.
fn boxes_apart(a: [Point2; 2], b: [Point2; 2], tol: f64) -> bool {
    let apart = |[a1, a2]: [f64; 2], [b1, b2]: [f64; 2]| {
        a1.min(a2) > b1.max(b2) + tol || b1.min(b2) > a1.max(a2) + tol
    };
    apart(a.map(Point2::x), b.map(Point2::x)) || apart(a.map(Point2::y), b.map(Point2::y))
}

/// Parameter of the projection of `p` onto the infinite line through `[a, b]`,
/// expressed in `[0, 1]` over the segment (may fall outside `[0, 1]`).
fn project_param(p: Point2, a: Point2, b: Point2) -> f64 {
    let abx = b.x() - a.x();
    let aby = b.y() - a.y();
    let len_sq = abx.madd(abx, aby * aby);
    if len_sq < f64::MIN_POSITIVE {
        return 0.0;
    }
    (((p.x() - a.x()) * abx) + ((p.y() - a.y()) * aby)) / len_sq
}

fn lerp(a: Point2, b: Point2, t: f64) -> Point2 {
    Point2::new(a.x() + t * (b.x() - a.x()), a.y() + t * (b.y() - a.y()))
}

// ===========================================================================
// Welding
// ===========================================================================

/// The vertices and crossings of both polygons, each run of points within
/// `tol` of the next made one vertex. Nearness is measured, not read from the
/// grid that finds what is near: two points next to each other can lie in two
/// cells, whatever the cells' size.
struct Weld {
    tol: f64,
    points: Vec<Point2>,
    origin: Point2,
    width: f64,
    /// The points in each cell, `width` wide, of a grid from `origin`.
    cells: HashMap<[i64; 2], Vec<usize>>,
    /// The point each point is welded to, itself where it is a vertex.
    joined: Vec<usize>,
}

impl Weld {
    /// A weld for points no farther out than `rings`. Its cells are `tol` wide,
    /// or wider where the rings reach so far that a cell's number would pass
    /// what a float counts one by one.
    fn new(tol: f64, rings: &[&[Point2]]) -> Self {
        let mut points = rings.iter().copied().flatten();
        let origin = points.next().copied().unwrap_or(Point2::new(0.0, 0.0));
        let reach = points.fold(0.0_f64, |reach, &p| {
            let off = p - origin;
            reach.max(off.x().abs()).max(off.y().abs())
        });
        Self {
            tol,
            points: Vec::new(),
            origin,
            width: tol.max(1e-15 * reach),
            cells: HashMap::new(),
            joined: Vec::new(),
        }
    }

    fn cell(&self, p: Point2) -> [i64; 2] {
        let off = p - self.origin;
        #[allow(clippy::cast_possible_truncation)]
        [off.x(), off.y()].map(|x| (x / self.width).floor() as i64)
    }

    /// The points that can lie within `tol` of `p`.
    fn near(&self, p: Point2) -> Vec<usize> {
        let [column, row] = self.cell(p);
        (0..9)
            .map(|k| [column + k % 3 - 1, row + k / 3 - 1])
            .filter_map(|cell| self.cells.get(&cell))
            .flatten()
            .copied()
            .collect()
    }

    fn add(&mut self, p: Point2) -> usize {
        let index = self.points.len();
        self.points.push(p);
        self.joined.push(index);
        for other in self.near(p) {
            if dist_sq(self.points[other], p) <= self.tol * self.tol {
                let (one, two) = (self.vertex(other), self.vertex(index));
                self.joined[one.max(two)] = one.min(two);
            }
        }
        self.cells.entry(self.cell(p)).or_default().push(index);
        index
    }

    fn ring(&mut self, polygon: &Polygon) -> Vec<usize> {
        polygon.verts.iter().map(|&p| self.add(p)).collect()
    }

    fn vertex(&self, mut index: usize) -> usize {
        while self.joined[index] != index {
            index = self.joined[index];
        }
        index
    }
}

// ===========================================================================
// Normalized polygon
// ===========================================================================

/// A CCW, duplicate-free simple polygon ready for arrangement.
struct Polygon {
    /// Vertices in CCW order, no two consecutive within `tol`.
    verts: Vec<Point2>,
}

impl Polygon {
    /// Clean and orient an input ring. Returns `None` if it is degenerate
    /// (fewer than 3 distinct vertices or zero signed area).
    fn normalized(input: &[Point2], tol: f64) -> Option<Self> {
        if input.len() < 3 {
            return None;
        }
        // Drop consecutive (and wrap-around) near-duplicates.
        let mut verts: Vec<Point2> = Vec::with_capacity(input.len());
        for &p in input {
            if let Some(&last) = verts.last()
                && dist_sq(p, last) <= tol * tol
            {
                continue;
            }
            verts.push(p);
        }
        while verts.len() >= 2 {
            let first = verts[0];
            let last = verts[verts.len() - 1];
            if dist_sq(first, last) <= tol * tol {
                verts.pop();
            } else {
                break;
            }
        }
        if verts.len() < 3 {
            return None;
        }

        let area = signed_area(&verts);
        if area.abs() <= tol * tol {
            return None;
        }
        if area < 0.0 {
            verts.reverse();
        }
        Some(Self { verts })
    }
}

// ===========================================================================
// Edge splitting
// ===========================================================================

/// Cutting an edge at a vertex beside it bends it through that vertex, which
/// can bring it within `tol` of another. Few rings need more than the second
/// pass, which finds nothing left to cut.
const CUTTING_PASSES: usize = 4;

/// Where an edge is cut: the parameter along it, and the point.
type Cut = (f64, usize);

/// The cuts of each edge of two rings: each at the other's vertices within
/// `tol` of it, and both at one point where they cross. Both rings then have
/// the same vertices along a stretch they share. Two edges on one line within
/// `tol` have no crossing: rounding alone would place it.
fn mutual_cuts(
    ring_a: &[usize],
    ring_b: &[usize],
    weld: &mut Weld,
) -> (Vec<Vec<Cut>>, Vec<Vec<Cut>>) {
    let mut cuts_a = vec![Vec::new(); ring_a.len()];
    let mut cuts_b = vec![Vec::new(); ring_b.len()];
    let tol_sq = weld.tol * weld.tol;
    for (i, edge_a) in cuts_a.iter_mut().enumerate() {
        let ends_a = [ring_a[i], ring_a[(i + 1) % ring_a.len()]];
        let [a1, a2] = ends_a.map(|k| weld.points[k]);
        for (j, edge_b) in cuts_b.iter_mut().enumerate() {
            let ends_b = [ring_b[j], ring_b[(j + 1) % ring_b.len()]];
            let [b1, b2] = ends_b.map(|k| weld.points[k]);
            if boxes_apart([a1, a2], [b1, b2], weld.tol) {
                continue;
            }
            for (index, p) in [(ends_b[0], b1), (ends_b[1], b2)] {
                if point_segment_dist_sq(p, a1, a2) <= tol_sq {
                    edge_a.push((project_param(p, a1, a2), index));
                }
            }
            for (index, p) in [(ends_a[0], a1), (ends_a[1], a2)] {
                if point_segment_dist_sq(p, b1, b2) <= tol_sq {
                    edge_b.push((project_param(p, b1, b2), index));
                }
            }
            let along = |ends: [Point2; 2], from: Point2, to: Point2| {
                ends.iter()
                    .all(|&p| point_line_dist_sq(p, from, to) <= tol_sq)
            };
            if along([a1, a2], b1, b2) || along([b1, b2], a1, a2) {
                continue;
            }
            if let Some((ta, tb)) = segment_intersection_params(a1, a2, b1, b2)
                && (0.0..=1.0).contains(&ta)
            {
                let index = weld.add(lerp(a1, a2, ta));
                edge_a.push((ta, index));
                edge_b.push((tb, index));
            }
        }
    }
    (cuts_a, cuts_b)
}

/// Whether the cuts leave every edge where it was: each is a crossing, one of
/// the points from `known` on, that is a vertex of its own. No edge then bends,
/// so another pass has nothing to find, and the rings without their cuts have
/// the same outlines.
fn crosses_only(cuts: [&[Vec<Cut>]; 2], known: usize, weld: &Weld) -> bool {
    let bends = |&(t, index): &Cut| index < known && t > 0.0 && t < 1.0;
    !cuts.into_iter().flatten().flatten().any(bends)
        && (known..weld.points.len()).all(|k| weld.vertex(k) == k)
}

/// A directed sub-edge between two welded vertices.
#[derive(Clone, Copy)]
struct Piece {
    start: usize,
    end: usize,
}

/// `ring` with its cuts as vertices, none twice in a row.
fn cut_ring(ring: &[usize], cuts: Vec<Vec<Cut>>, weld: &Weld) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for (&start, mut cuts) in ring.iter().zip(cuts) {
        cuts.retain(|&(t, _)| t > 0.0 && t < 1.0);
        cuts.sort_by(|x, y| x.0.total_cmp(&y.0));
        let along = std::iter::once(start).chain(cuts.into_iter().map(|(_, index)| index));
        for vertex in along.map(|index| weld.vertex(index)) {
            if out.last() != Some(&vertex) {
                out.push(vertex);
            }
        }
    }
    while out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// The sub-edges of `ring`. Two that run to and fro between the same vertices
/// are left out, where the ring turns back at a corner cut by the other's.
fn pieces(ring: &[usize]) -> Vec<Piece> {
    let mut out: Vec<Piece> = (0..ring.len())
        .map(|i| Piece {
            start: ring[i],
            end: ring[(i + 1) % ring.len()],
        })
        .filter(|piece| piece.start != piece.end)
        .collect();
    let mut unmatched: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    let mut kept = vec![true; out.len()];
    for (index, piece) in out.iter().enumerate() {
        let back = unmatched.get_mut(&(piece.end, piece.start));
        if let Some(other) = back.and_then(Vec::pop) {
            (kept[index], kept[other]) = (false, false);
        } else {
            unmatched
                .entry((piece.start, piece.end))
                .or_default()
                .push(index);
        }
    }
    let mut kept = kept.into_iter();
    out.retain(|_| kept.next().unwrap_or(false));
    out
}

/// Parameters `(ta, tb)` of a proper line-line intersection, or `None` when
/// the segments are parallel/collinear (handled separately).
fn segment_intersection_params(
    a1: Point2,
    a2: Point2,
    b1: Point2,
    b2: Point2,
) -> Option<(f64, f64)> {
    let dax = a2.x() - a1.x();
    let day = a2.y() - a1.y();
    let dbx = b2.x() - b1.x();
    let dby = b2.y() - b1.y();
    let denom = dax.madd(dby, -(day * dbx));
    if denom.abs() < f64::MIN_POSITIVE {
        return None;
    }
    let rx = b1.x() - a1.x();
    let ry = b1.y() - a1.y();
    let ta = rx.madd(dby, -(ry * dbx)) / denom;
    let tb = rx.madd(day, -(ry * dax)) / denom;
    if (0.0..=1.0).contains(&tb) {
        Some((ta, tb))
    } else {
        None
    }
}

// ===========================================================================
// Classification + selection
// ===========================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    A,
    B,
}

/// Position of a sub-edge relative to the other polygon.
enum Place {
    Inside,
    Outside,
    /// The other polygon has the same sub-edge; `same_dir` is true when both
    /// boundaries run in the same direction along it.
    OnBoundary {
        same_dir: bool,
    },
}

fn select_pieces(
    own: &[Piece],
    others: &[Piece],
    outline: &[Point2],
    weld: &Weld,
    op: BooleanOp,
    source: Source,
    out: &mut Vec<Piece>,
) {
    let shared: HashSet<(usize, usize)> = others.iter().map(|p| (p.start, p.end)).collect();
    for &piece in own {
        let middle = lerp(weld.points[piece.start], weld.points[piece.end], 0.5);
        let place = if shared.contains(&(piece.start, piece.end)) {
            Place::OnBoundary { same_dir: true }
        } else if shared.contains(&(piece.end, piece.start)) {
            Place::OnBoundary { same_dir: false }
        } else if winding_number(middle, outline) != 0 {
            Place::Inside
        } else {
            Place::Outside
        };
        let keep = match (op, source, &place) {
            // --- Union: boundary of A∪B = parts of each outside the other,
            // plus each shared edge once (counted on A, same direction). ---
            (BooleanOp::Union, _, Place::Outside) => Keep::Forward,
            (BooleanOp::Union, Source::A, Place::OnBoundary { same_dir: true }) => Keep::Forward,
            (BooleanOp::Union, _, _) => Keep::Drop,

            // --- Intersection: boundary = parts of each inside the other,
            // plus each shared (same-direction) edge once (on A). ---
            (BooleanOp::Intersection, _, Place::Inside) => Keep::Forward,
            (BooleanOp::Intersection, Source::A, Place::OnBoundary { same_dir: true }) => {
                Keep::Forward
            }
            (BooleanOp::Intersection, _, _) => Keep::Drop,

            // --- Difference A\B: A's parts outside B (forward), B's parts
            // inside A (reversed, so the hole winds CW), plus opposite-
            // direction shared edges (on A, forward). ---
            (BooleanOp::Difference, Source::A, Place::Outside) => Keep::Forward,
            (BooleanOp::Difference, Source::B, Place::Inside) => Keep::Reverse,
            (BooleanOp::Difference, Source::A, Place::OnBoundary { same_dir: false }) => {
                Keep::Forward
            }
            (BooleanOp::Difference, _, _) => Keep::Drop,
        };

        match keep {
            Keep::Forward => out.push(piece),
            Keep::Reverse => out.push(Piece {
                start: piece.end,
                end: piece.start,
            }),
            Keep::Drop => {}
        }
    }
}

enum Keep {
    Forward,
    Reverse,
    Drop,
}

// ===========================================================================
// Loop tracing
// ===========================================================================

/// Trace selected sub-edges into closed loops from vertex to vertex. At a
/// junction shared by several outgoing edges (a pinch vertex, e.g. two
/// polygons touching at a corner) the next edge is chosen by the most
/// counter-clockwise turn from the incoming direction; this hugs one face at a
/// time and separates the faces meeting at the pinch instead of weaving them
/// into a figure-eight. A walk that does not come back to its first edge is
/// dropped.
fn trace_loops(edges: &[Piece], weld: &Weld, tol: f64) -> Vec<Vec<Point2>> {
    let mut leaving: HashMap<usize, Vec<usize>> = HashMap::new();
    for (index, edge) in edges.iter().enumerate() {
        leaving.entry(edge.start).or_default().push(index);
    }
    let direction = |edge: &Piece| weld.points[edge.end] - weld.points[edge.start];

    let mut used = vec![false; edges.len()];
    let mut loops: Vec<Vec<Point2>> = Vec::new();
    for first in 0..edges.len() {
        if used[first] {
            continue;
        }
        let mut loop_pts: Vec<Point2> = Vec::new();
        let mut current = first;
        let closed = loop {
            used[current] = true;
            loop_pts.push(weld.points[edges[current].start]);
            let incoming = direction(&edges[current]);
            let next = leaving
                .get(&edges[current].end)
                .into_iter()
                .flatten()
                .copied()
                .filter(|&next| next == first || !used[next])
                .max_by(|&x, &y| {
                    let turn = |edge: usize| turn_score(incoming, direction(&edges[edge]));
                    turn(x).total_cmp(&turn(y))
                });
            match next {
                Some(next) if next == first => break true,
                Some(next) => current = next,
                None => break false,
            }
        };
        if closed && loop_pts.len() >= 3 && signed_area(&loop_pts).abs() > tol * tol {
            loops.push(loop_pts);
        }
    }

    loops
}

/// Signed turn angle (radians, in `(-pi, pi]`) from the `incoming` direction to
/// the `outgoing` direction. Larger = more counter-clockwise; the tracer picks
/// the maximum so it consistently takes the leftmost branch at a junction.
fn turn_score(incoming: crate::vec::Vec2, outgoing: crate::vec::Vec2) -> f64 {
    let inx = incoming.x();
    let iny = incoming.y();
    let outx = outgoing.x();
    let outy = outgoing.y();
    let dot = inx.madd(outx, iny * outy);
    let cross = inx.madd(outy, -(iny * outx));
    cross.atan2(dot)
}

// ===========================================================================
// Loop classification
// ===========================================================================

/// Split traced loops into CCW outers and CW holes per their signed area.
fn classify_loops(loops: Vec<Vec<Point2>>, tol: f64) -> PolygonBooleanResult {
    let mut result = PolygonBooleanResult::default();
    for loop_pts in loops {
        let area = signed_area(&loop_pts);
        if area.abs() <= tol * tol {
            continue;
        }
        if area > 0.0 {
            result.outer.push(loop_pts);
        } else {
            result.holes.push(loop_pts);
        }
    }
    result
}

// ===========================================================================
// Degenerate fallbacks
// ===========================================================================

/// When one input is degenerate (collapses to < 3 vertices / zero area), the
/// boolean reduces to a trivial case rather than failing outright.
fn degenerate_fallback(
    a: &[Point2],
    b: &[Point2],
    op: BooleanOp,
    tol: f64,
) -> PolygonBooleanResult {
    let pa = Polygon::normalized(a, tol);
    let pb = Polygon::normalized(b, tol);
    match (pa, pb) {
        (None, None) => PolygonBooleanResult::default(),
        (Some(p), None) => {
            // B is empty: A∪∅ = A, A∩∅ = ∅, A\∅ = A.
            match op {
                BooleanOp::Union | BooleanOp::Difference => single_outer(p),
                BooleanOp::Intersection => PolygonBooleanResult::default(),
            }
        }
        (None, Some(p)) => {
            // A is empty: ∅∪B = B, ∅∩B = ∅, ∅\B = ∅.
            match op {
                BooleanOp::Union => single_outer(p),
                BooleanOp::Intersection | BooleanOp::Difference => PolygonBooleanResult::default(),
            }
        }
        // Both valid: caller should not have routed here, but be safe.
        (Some(_), Some(_)) => PolygonBooleanResult::default(),
    }
}

fn single_outer(p: Polygon) -> PolygonBooleanResult {
    PolygonBooleanResult {
        outer: vec![p.verts],
        holes: Vec::new(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::float_cmp)]
mod tests {
    use super::*;

    fn sq(x0: f64, y0: f64, s: f64) -> Vec<Point2> {
        vec![
            Point2::new(x0, y0),
            Point2::new(x0 + s, y0),
            Point2::new(x0 + s, y0 + s),
            Point2::new(x0, y0 + s),
        ]
    }

    fn rect(x0: f64, y0: f64, w: f64, h: f64) -> Vec<Point2> {
        vec![
            Point2::new(x0, y0),
            Point2::new(x0 + w, y0),
            Point2::new(x0 + w, y0 + h),
            Point2::new(x0, y0 + h),
        ]
    }

    const TOL: f64 = 1e-9;

    fn assert_area_close(got: f64, expected: f64, eps: f64) {
        assert!(
            (got - expected).abs() <= eps,
            "area mismatch: got {got}, expected {expected}"
        );
    }

    /// Each vertex is measured against the few beside it, not against every
    /// one before it, on either side of the origin.
    #[test]
    fn a_long_outline_is_welded_vertex_by_vertex() {
        for centre in [0.0, 1e12] {
            let rim = |k: u32, r: f64| {
                let a = std::f64::consts::TAU * f64::from(k) / 10_000.0;
                Point2::new(r.madd(a.cos(), centre), r.madd(a.sin(), centre))
            };
            let outline: Vec<Point2> = (0..10_000).map(|k| rim(k, 50.0)).collect();
            let mut weld = Weld::new(1e-7, &[&outline]);
            for (k, &p) in outline.iter().enumerate() {
                assert_eq!(weld.near(p), [], "vertex {k} about {centre}");
                weld.add(p);
            }
            for k in 0..10_000 {
                let again = weld.add(rim(k, 50.0 + 0.9e-7));
                assert_eq!(weld.vertex(again), weld.vertex(k as usize), "vertex {k}");
            }
            assert_eq!(weld.vertex(9_999), 9_999);
        }
    }

    /// A ring that reaches farther than its tolerance can count still has each
    /// vertex beside another measured once.
    #[test]
    fn a_weld_reaches_as_far_as_its_rings() {
        for far in [1e12, 1e200, f64::MAX] {
            let ring = [(0.0, 0.0), (far, far), (0.0, far)].map(|(x, y)| Point2::new(x, y));
            let mut weld = Weld::new(1e-7, &[&ring]);
            for p in ring {
                weld.add(p);
            }
            for (k, p) in ring.into_iter().enumerate() {
                assert_eq!(weld.near(p), [k], "{far}");
            }
        }
    }

    #[test]
    fn overlapping_squares_union_area() {
        // A = [0,2]^2, B = [1,3]^2; overlap = [1,2]^2 (area 1).
        let a = sq(0.0, 0.0, 2.0);
        let b = sq(1.0, 1.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, TOL);
        assert_eq!(res.outer.len(), 1, "expected one merged outer loop");
        assert!(res.holes.is_empty(), "no holes expected");
        assert_area_close(res.area(), 4.0 + 4.0 - 1.0, 1e-7);
    }

    #[test]
    fn overlapping_squares_intersection_area() {
        let a = sq(0.0, 0.0, 2.0);
        let b = sq(1.0, 1.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Intersection, TOL);
        assert_eq!(res.outer.len(), 1);
        assert_area_close(res.area(), 1.0, 1e-7);
    }

    #[test]
    fn overlapping_squares_difference_area() {
        let a = sq(0.0, 0.0, 2.0);
        let b = sq(1.0, 1.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Difference, TOL);
        // A minus the overlap [1,2]^2 → area 4 - 1 = 3, L-shaped, no hole.
        assert!(res.holes.is_empty());
        assert_area_close(res.area(), 3.0, 1e-7);
    }

    #[test]
    fn disjoint_squares_union_two_loops() {
        let a = sq(0.0, 0.0, 1.0);
        let b = sq(5.0, 5.0, 1.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, TOL);
        assert_eq!(res.outer.len(), 2, "disjoint union → two outer loops");
        assert!(res.holes.is_empty());
        assert_area_close(res.area(), 2.0, 1e-7);
    }

    #[test]
    fn disjoint_squares_intersection_empty() {
        let a = sq(0.0, 0.0, 1.0);
        let b = sq(5.0, 5.0, 1.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Intersection, TOL);
        assert!(res.is_empty(), "disjoint intersection is empty");
    }

    #[test]
    fn nested_union_is_outer() {
        // B fully inside A; union = A.
        let a = sq(0.0, 0.0, 10.0);
        let b = sq(3.0, 3.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, TOL);
        assert_eq!(res.outer.len(), 1);
        assert!(res.holes.is_empty());
        assert_area_close(res.area(), 100.0, 1e-6);
    }

    #[test]
    fn nested_intersection_is_inner() {
        let a = sq(0.0, 0.0, 10.0);
        let b = sq(3.0, 3.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Intersection, TOL);
        assert_eq!(res.outer.len(), 1);
        assert_area_close(res.area(), 4.0, 1e-7);
    }

    #[test]
    fn nested_difference_makes_hole() {
        // A with B punched out → outer = A, hole = B, net area 96.
        let a = sq(0.0, 0.0, 10.0);
        let b = sq(3.0, 3.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Difference, TOL);
        assert_eq!(res.outer.len(), 1, "outer boundary preserved");
        assert_eq!(res.holes.len(), 1, "punched void is a hole");
        assert_area_close(res.area(), 96.0, 1e-6);
    }

    /// A wedge whose slant side runs beside its base, crossed by a slab's edge
    /// that also runs beside both: each crossing lies within the tolerance of
    /// the other side, which stays where it is.
    #[test]
    fn a_wedge_crossed_beside_both_its_sides_keeps_its_tip() {
        let p = Point2::new;
        let wedge = [p(-10.0, 0.0), p(10.0, 0.0), p(8.0, 0.005), p(-10.0, 0.11)];
        let slab = [p(-9.0, -0.18), p(9.0, 0.18), p(0.0, 5.0)];
        let union = polygon_boolean(&slab, &wedge, BooleanOp::Union, 0.05);
        let shared = polygon_boolean(&slab, &wedge, BooleanOp::Intersection, 0.05);
        assert_eq!((union.outer.len(), union.holes.len()), (1, 0));
        let apart = signed_area(&slab) + signed_area(&wedge);
        assert_area_close(union.area() + shared.area(), apart, 1e-9);
    }

    #[test]
    fn shared_partial_edge_sliver_no_artifacts() {
        // The snapClip case: two rectangles sharing a partial edge with a
        // ~0.01 overlap. A = [0,10]x[0,5]; B = [0,10]x[5,8] but lifted down by
        // 0.01 so its bottom edge y=4.99 overlaps A's top region by a sliver.
        // The union must be a single clean polygon with no micro-edges.
        let a = rect(0.0, 0.0, 10.0, 5.0);
        let b = rect(0.0, 4.99, 10.0, 3.01); // top at y=8.0
        let res = polygon_boolean(&a, &b, BooleanOp::Union, 0.02);
        assert_eq!(res.outer.len(), 1, "sliver overlap → one merged rectangle");
        assert!(res.holes.is_empty(), "no sliver holes");
        // Merged rectangle is [0,10]x[0,8] = 80; overlap area ~0.1 removed once.
        assert_area_close(res.area(), 80.0, 0.2);
        // No degenerate micro-edges in the output.
        for loop_pts in &res.outer {
            for i in 0..loop_pts.len() {
                let p = loop_pts[i];
                let q = loop_pts[(i + 1) % loop_pts.len()];
                assert!(
                    dist_sq(p, q) > (0.02 * 0.02),
                    "found a sliver micro-edge of length {}",
                    dist_sq(p, q).sqrt()
                );
            }
        }
    }

    #[test]
    fn shared_full_edge_union() {
        // Two unit squares sharing a full edge (x=1) exactly → merged 1x2.
        let a = sq(0.0, 0.0, 1.0);
        let b = sq(1.0, 0.0, 1.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, TOL);
        assert_eq!(res.outer.len(), 1, "shared-edge union is one rectangle");
        assert!(res.holes.is_empty());
        assert_area_close(res.area(), 2.0, 1e-7);
    }

    #[test]
    fn t_junction_vertex_on_edge() {
        // B's bottom edge midpoint vertex sits on A's top edge (T-junction):
        // A = [0,4]x[0,2]; B = [1,3]x[2,4] shares the segment y=2, x∈[1,3].
        let a = rect(0.0, 0.0, 4.0, 2.0);
        let b = rect(1.0, 2.0, 2.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, TOL);
        assert_eq!(res.outer.len(), 1, "T-junction union is one polygon");
        assert!(res.holes.is_empty());
        assert_area_close(res.area(), 8.0 + 4.0, 1e-7);
    }

    #[test]
    fn touching_at_corner_union() {
        // Squares meeting only at the corner (2,2). Topologically they join
        // at a pinch point; the covered area is simply the sum, and no
        // spurious hole is introduced at the pinch.
        let a = sq(0.0, 0.0, 2.0);
        let b = sq(2.0, 2.0, 2.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, TOL);
        assert_area_close(res.area(), 8.0, 1e-7);
        assert!(
            res.holes.is_empty(),
            "corner pinch must not fabricate a hole"
        );
        // Every returned outer must enclose positive area (no zero-area pinch
        // loops leaking through).
        for loop_pts in &res.outer {
            assert!(
                signed_area(loop_pts) > 1e-7,
                "degenerate outer loop emitted"
            );
        }
    }

    #[test]
    fn identical_polygons_union_is_same() {
        let a = sq(0.0, 0.0, 3.0);
        let res = polygon_boolean(&a, &a, BooleanOp::Union, TOL);
        assert_eq!(res.outer.len(), 1, "self-union is the polygon");
        assert!(res.holes.is_empty());
        assert_area_close(res.area(), 9.0, 1e-7);
    }

    #[test]
    fn identical_polygons_intersection_is_same() {
        let a = sq(0.0, 0.0, 3.0);
        let res = polygon_boolean(&a, &a, BooleanOp::Intersection, TOL);
        assert_eq!(res.outer.len(), 1);
        assert_area_close(res.area(), 9.0, 1e-7);
    }

    #[test]
    fn identical_polygons_difference_is_empty() {
        let a = sq(0.0, 0.0, 3.0);
        let res = polygon_boolean(&a, &a, BooleanOp::Difference, TOL);
        assert!(res.is_empty(), "A \\ A is empty");
    }

    #[test]
    fn degenerate_input_too_few_points() {
        let a = vec![Point2::new(0.0, 0.0), Point2::new(1.0, 0.0)];
        let b = sq(0.0, 0.0, 1.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, TOL);
        // A is empty → union is just B.
        assert_eq!(res.outer.len(), 1);
        assert_area_close(res.area(), 1.0, 1e-9);
    }

    #[test]
    fn degenerate_zero_tolerance_rejected() {
        let a = sq(0.0, 0.0, 1.0);
        let b = sq(0.5, 0.5, 1.0);
        let res = polygon_boolean(&a, &b, BooleanOp::Union, 0.0);
        assert!(res.is_empty(), "non-positive tolerance returns empty");
    }

    #[test]
    fn union_wrapper_returns_outer_only() {
        let a = sq(0.0, 0.0, 2.0);
        let b = sq(1.0, 1.0, 2.0);
        let loops = polygon_union(&a, &b, TOL);
        assert_eq!(loops.len(), 1);
        assert_area_close(signed_area(&loops[0]), 7.0, 1e-7);
    }

    #[test]
    fn cw_input_is_normalized() {
        // A clockwise square should be accepted (orientation normalized).
        let a_cw = vec![
            Point2::new(0.0, 0.0),
            Point2::new(0.0, 2.0),
            Point2::new(2.0, 2.0),
            Point2::new(2.0, 0.0),
        ];
        let b = sq(1.0, 1.0, 2.0);
        let res = polygon_boolean(&a_cw, &b, BooleanOp::Union, TOL);
        assert_eq!(res.outer.len(), 1);
        assert_area_close(res.area(), 7.0, 1e-7);
    }

    use proptest::prelude::*;

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(200))]

        /// Union area never exceeds the sum of the parts (overlap is not
        /// double-counted) and is at least the larger of the two.
        #[test]
        fn prop_union_area_bounded(
            ax in -3.0f64..3.0, ay in -3.0f64..3.0, asz in 0.5f64..4.0,
            bx in -3.0f64..3.0, by in -3.0f64..3.0, bsz in 0.5f64..4.0,
        ) {
            let a = sq(ax, ay, asz);
            let b = sq(bx, by, bsz);
            let area_a = asz * asz;
            let area_b = bsz * bsz;
            let res = polygon_boolean(&a, &b, BooleanOp::Union, 1e-9);
            if !res.is_empty() {
                let u = res.area();
                prop_assert!(
                    u <= area_a + area_b + 1e-6,
                    "union {u} exceeds sum {}", area_a + area_b
                );
                prop_assert!(
                    u >= area_a.max(area_b) - 1e-6,
                    "union {u} smaller than larger part {}", area_a.max(area_b)
                );
            }
        }

        /// Intersection area never exceeds either part.
        #[test]
        fn prop_intersection_area_bounded(
            ax in -3.0f64..3.0, ay in -3.0f64..3.0, asz in 0.5f64..4.0,
            bx in -3.0f64..3.0, by in -3.0f64..3.0, bsz in 0.5f64..4.0,
        ) {
            let a = sq(ax, ay, asz);
            let b = sq(bx, by, bsz);
            let area_a = asz * asz;
            let area_b = bsz * bsz;
            let res = polygon_boolean(&a, &b, BooleanOp::Intersection, 1e-9);
            let i = res.area();
            prop_assert!(
                i <= area_a.min(area_b) + 1e-6,
                "intersection {i} exceeds smaller part {}", area_a.min(area_b)
            );
        }

        /// Inclusion–exclusion: |A∪B| + |A∩B| == |A| + |B| for axis-aligned
        /// squares (areas are exact regardless of overlap topology).
        #[test]
        fn prop_inclusion_exclusion(
            ax in -3.0f64..3.0, ay in -3.0f64..3.0, asz in 0.5f64..4.0,
            bx in -3.0f64..3.0, by in -3.0f64..3.0, bsz in 0.5f64..4.0,
        ) {
            let a = sq(ax, ay, asz);
            let b = sq(bx, by, bsz);
            let area_a = asz * asz;
            let area_b = bsz * bsz;
            let u = polygon_boolean(&a, &b, BooleanOp::Union, 1e-9);
            let i = polygon_boolean(&a, &b, BooleanOp::Intersection, 1e-9);
            if !u.is_empty() {
                let lhs = u.area() + i.area();
                prop_assert!(
                    (lhs - (area_a + area_b)).abs() <= 1e-4,
                    "inclusion-exclusion off: {lhs} vs {}", area_a + area_b
                );
            }
        }

        /// Difference partition: |A\B| + |A∩B| == |A| for axis-aligned squares.
        #[test]
        fn prop_difference_partitions_a(
            ax in -3.0f64..3.0, ay in -3.0f64..3.0, asz in 0.5f64..4.0,
            bx in -3.0f64..3.0, by in -3.0f64..3.0, bsz in 0.5f64..4.0,
        ) {
            let a = sq(ax, ay, asz);
            let b = sq(bx, by, bsz);
            let area_a = asz * asz;
            let d = polygon_boolean(&a, &b, BooleanOp::Difference, 1e-9);
            let i = polygon_boolean(&a, &b, BooleanOp::Intersection, 1e-9);
            let lhs = d.area() + i.area();
            prop_assert!(
                (lhs - area_a).abs() <= 1e-4,
                "difference partition off: {lhs} vs {area_a}"
            );
        }
    }

    #[test]
    fn diagonal_triangle_square_intersection() {
        // A triangle overlapping a square with genuinely diagonal edges, so the
        // arrangement must cut edges off the snapping grid (not just at integer
        // coordinates). Square [0,4]^2; triangle (2,-1)-(6,3)-(2,7) — a
        // rightward wedge whose left vertex sits inside the square.
        let square = sq(0.0, 0.0, 4.0);
        let tri = vec![
            Point2::new(2.0, -1.0),
            Point2::new(6.0, 3.0),
            Point2::new(2.0, 7.0),
        ];
        let inter = polygon_boolean(&square, &tri, BooleanOp::Intersection, TOL);
        assert!(!inter.is_empty(), "diagonal overlap must intersect");
        // Cross-check against the convex-clip result (both convex here).
        let clipped = crate::polygon2d::sutherland_hodgman_clip(&square, &tri);
        let expected = signed_area(&clipped).abs();
        assert!(expected > 0.0, "sanity: clip area positive");
        assert_area_close(inter.area(), expected, 1e-6);
    }

    #[test]
    fn rotated_square_overlap_union_intersection() {
        // A 45-degree diamond overlapping an axis-aligned square: every
        // intersection lands at a non-integer coordinate. Verify inclusion-
        // exclusion holds, proving the off-grid arrangement is exact.
        let square = sq(0.0, 0.0, 4.0);
        let diamond = vec![
            Point2::new(2.0, -1.0),
            Point2::new(5.0, 2.0),
            Point2::new(2.0, 5.0),
            Point2::new(-1.0, 2.0),
        ];
        let area_sq = 16.0;
        let area_di = signed_area(&diamond).abs();
        let u = polygon_boolean(&square, &diamond, BooleanOp::Union, TOL);
        let i = polygon_boolean(&square, &diamond, BooleanOp::Intersection, TOL);
        assert!(!u.is_empty() && !i.is_empty());
        assert_area_close(u.area() + i.area(), area_sq + area_di, 1e-6);
    }

    #[test]
    fn a_small_polygon_far_from_the_origin_keeps_its_area() {
        let far = 1e8;
        let triangle = [
            Point2::new(far, far),
            Point2::new(far + 1.0, far),
            Point2::new(far, far + 1.0),
        ];
        assert_area_close(signed_area(&triangle), 0.5, 1e-12);
        let mut clockwise = triangle;
        clockwise.reverse();
        assert_area_close(signed_area(&clockwise), -0.5, 1e-12);
    }

    /// Every operation on `a` and `b`, against the areas worked out from the
    /// overlap they are known to have.
    fn assert_areas(a: &[Point2], b: &[Point2], overlap: f64, tol: f64, slack: f64, what: &str) {
        let (whole_a, whole_b) = (signed_area(a), signed_area(b));
        for (op, area) in [
            (BooleanOp::Intersection, overlap),
            (BooleanOp::Union, whole_a + whole_b - overlap),
            (BooleanOp::Difference, whole_a - overlap),
        ] {
            let got = polygon_boolean(a, b, op, tol).area();
            assert!(
                (got - area).abs() <= slack,
                "{what}, {op:?}: {got}, not {area}"
            );
        }
    }

    #[test]
    fn edges_within_tol_are_one_edge_wherever_they_lie() {
        let tol = 1e-7;
        for base in [0.0, 3.0, -7.25, 1234.5] {
            for step in 0..40 {
                let y = base + f64::from(step) * 1e-8;
                for apart in [2e-8, -5e-8, 9e-8] {
                    let a = rect(0.0, y, 10.0, 10.0);
                    let b = rect(2.0, y + apart, 10.0, 10.0);
                    let what = format!("{y} and {apart} on");
                    assert_areas(&a, &b, 80.0, tol, 1e-5, &what);
                }
            }
        }
    }

    #[test]
    fn a_chain_of_near_points_is_one_corner() {
        let tol = 1e-7;
        let a = rect(0.0, 0.0, 10.0, 10.0);
        for k in 0..16 {
            let turn = f64::from(k) * std::f64::consts::TAU / 16.0;
            for off in [0.6 * tol, 0.95 * tol, 1.3 * tol, 2.5 * tol] {
                let (x, y) = (off * turn.cos(), off * turn.sin());
                let b = rect(x, y, 4.0, 4.0);
                let what = format!("a corner {off} off towards {turn}");
                assert_areas(&a, &b, 16.0, tol, 1e-5, &what);
                let c = rect(x + 6.0, y + 6.0, 4.0, 4.0);
                assert_areas(&a, &c, 16.0, tol, 1e-5, &what);
            }
        }
    }

    /// The part of `subject` inside the convex `clip`, cut by one side after
    /// another.
    fn clipped_area(subject: &[Point2], clip: &[Point2]) -> f64 {
        let mut kept = subject.to_vec();
        for k in 0..clip.len() {
            let (p, q) = (clip[k], clip[(k + 1) % clip.len()]);
            let side =
                |r: Point2| (q.x() - p.x()) * (r.y() - p.y()) - (q.y() - p.y()) * (r.x() - p.x());
            let ring = std::mem::take(&mut kept);
            for i in 0..ring.len() {
                let (r, s) = (ring[i], ring[(i + 1) % ring.len()]);
                let (at, to) = (side(r), side(s));
                if at >= 0.0 {
                    kept.push(r);
                }
                if (at > 0.0 && to < 0.0) || (at < 0.0 && to > 0.0) {
                    kept.push(lerp(r, s, at / (at - to)));
                }
            }
        }
        signed_area(&kept)
    }

    fn random_numbers() -> impl FnMut() -> f64 {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 12) as f64 / (1_u64 << 52) as f64
        }
    }

    #[test]
    fn a_concave_polygon_overlaps_its_near_copy_whole() {
        let mut random = random_numbers();
        let tol = 1e-7;
        for round in 0..2000 {
            let corners = 5 + (random() * 8.0) as usize;
            let ring: Vec<Point2> = (0..corners)
                .map(|k| {
                    let angle = std::f64::consts::TAU * k as f64 / corners as f64;
                    let reach = 2.0 + 3.0 * random();
                    Point2::new(40.0 + reach * angle.cos(), reach * angle.sin())
                })
                .collect();
            let reach = [0.0, 0.5, 1.0, 1.5, 3.0][round % 5] * tol;
            let near: Vec<Point2> = ring
                .iter()
                .map(|&p| {
                    p + crate::vec::Vec2::new(
                        reach * (2.0 * random() - 1.0),
                        reach * (2.0 * random() - 1.0),
                    )
                })
                .collect();
            let what = format!("round {round}: {corners} corners, {reach} off");
            assert_areas(&ring, &near, signed_area(&ring), tol, 1e-4, &what);
        }
    }

    #[test]
    fn near_coincident_convex_polygons_agree_with_a_clip() {
        let mut random = random_numbers();
        let tol = 1e-7;
        for round in 0..4000 {
            let sides = 3 + (random() * 5.0) as usize;
            let turn = random() * std::f64::consts::TAU;
            let centre = Point2::new(200.0 * random() - 100.0, 200.0 * random() - 100.0);
            let ring: Vec<Point2> = (0..sides)
                .map(|k| {
                    let angle = turn + std::f64::consts::TAU * k as f64 / sides as f64;
                    Point2::new(
                        centre.x() + 5.0 * angle.cos(),
                        centre.y() + 5.0 * angle.sin(),
                    )
                })
                .collect();
            let reach = [0.0, 0.5, 1.0, 1.5, 3.0, 50.0][round % 6] * tol;
            let along = if round % 2 == 0 { random() * 3.0 } else { 0.0 };
            let side = ring[1] - ring[0];
            let step = side * (along / side.length());
            let near: Vec<Point2> = ring
                .iter()
                .map(|&p| {
                    let jitter = crate::vec::Vec2::new(
                        reach * (2.0 * random() - 1.0),
                        reach * (2.0 * random() - 1.0),
                    );
                    p + step + jitter
                })
                .collect();
            let overlap = clipped_area(&ring, &near);
            let what = format!("round {round}: {sides} sides, {reach} off, {along} along");
            assert_areas(&ring, &near, overlap, tol, 1e-4, &what);
        }
    }
}
