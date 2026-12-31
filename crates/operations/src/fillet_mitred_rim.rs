//! Rounds on the corners of a rim that was rounded before them.
//!
//! The part's rim, round a plane `P`, was rounded at `r`, and at a corner of
//! the rim the rounds of its two sides (cylinders of radius `r`) meet in a
//! mitre, half an ellipse's quarter from `P` down to the edge between the two
//! sides. That edge and the mitre are now rounded at `R`. Where `R` is more
//! than `r`, a ball of radius `R` does not fit in the rim's rounds: it cannot
//! roll up the mitre, and the walking engine refuses it.
//!
//! The corner is made as if its edge had been rounded first and the rim run
//! round it after: the edge's round is a cylinder of radius `R`, and the
//! rim's round follows it as a torus, its tube `r` and its ring `R - r`. The
//! torus meets the rim's cylinders on their own sections, and `P` on an arc
//! of radius `R - r`, tangent to all of them. An edge may run from one rim
//! to another, or end on a plane square to it.
//!
//! The result is returned only when it is a valid solid and what it takes
//! off (or fills, at an inside corner) is what these rounds hold. At a depth
//! `x` below `P` the rim's round stands `r - u` in from the sides, where
//! `u = sqrt(r² - (r - x)²)`, and the corner there is an arc of radius
//! `R - r + u`, which leaves `k (R - r + u)²` outside it,
//! `k = cot(θ/2) - (π - θ)/2` for sides at an angle `θ`.

use std::collections::{HashMap, HashSet};
use std::f64::consts::PI;

use brepkit_math::curves::Circle3D;
use brepkit_math::madd::Madd;
use brepkit_math::surfaces::{CylindricalSurface, ToroidalSurface};
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{edge_to_face_map, solid_edges};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

use crate::OperationsError;

/// How far a point may stand off where the corner's shape puts it.
const NEAR: f64 = 1e-7;
/// How far two directions may stand off square or parallel.
const ANGLE: f64 = 1e-8;

/// What a corner's edge ends on.
#[derive(Clone, Copy)]
enum Ending {
    /// A plane square to it.
    Square { plane: FaceId },
    /// The mitre of a rim rounded at `r`, up to the plane `cap`; the rim's
    /// edges on the cap run on from the mitre along the two sides.
    Rim {
        mitre: EdgeId,
        r: f64,
        cap: FaceId,
        rounds: [FaceId; 2],
        on_cap: [EdgeId; 2],
    },
}

/// One end of a corner's edge.
#[derive(Clone, Copy)]
struct End {
    vertex: VertexId,
    /// The way out along the edge.
    out: Vec3,
    /// The edge each side goes on along from here.
    sides: [EdgeId; 2],
    ending: Ending,
}

/// A straight edge between two planes, to be rounded.
struct Corner {
    edge: EdgeId,
    faces: [FaceId; 2],
    /// The ways the two sides go from the edge.
    ways: [Vec3; 2],
    /// Half the angle between them.
    half: f64,
    length: f64,
    ends: [End; 2],
}

/// The edges at each vertex and the faces of each edge.
pub struct Around {
    pub at: HashMap<VertexId, Vec<EdgeId>>,
    faces: HashMap<usize, Vec<FaceId>>,
}

impl Around {
    pub fn read(topo: &Topology, solid: SolidId) -> Result<Self, OperationsError> {
        let mut at: HashMap<VertexId, Vec<EdgeId>> = HashMap::new();
        for id in solid_edges(topo, solid)? {
            let edge = topo.edge(id)?;
            at.entry(edge.start()).or_default().push(id);
            if edge.end() != edge.start() {
                at.entry(edge.end()).or_default().push(id);
            }
        }
        let mut faces = HashMap::new();
        for (edge, found) in edge_to_face_map(topo, solid)? {
            faces.insert(edge, found.to_vec());
        }
        Ok(Self { at, faces })
    }

    /// The two faces of `edge`.
    pub fn pair(&self, edge: EdgeId) -> Option<[FaceId; 2]> {
        match self.faces.get(&edge.index())?.as_slice() {
            &[a, b] if a != b => Some([a, b]),
            _ => None,
        }
    }

    /// The one edge at `vertex` between `a` and `b`, but for `but`.
    fn between(&self, vertex: VertexId, a: FaceId, b: FaceId, but: EdgeId) -> Option<EdgeId> {
        let mut found = self.at.get(&vertex)?.iter().copied().filter(|&edge| {
            edge != but
                && self
                    .pair(edge)
                    .is_some_and(|pair| pair == [a, b] || pair == [b, a])
        });
        let edge = found.next()?;
        found.next().is_none().then_some(edge)
    }

    /// The face past `edge` from `face`.
    pub fn past(&self, edge: EdgeId, face: FaceId) -> Option<FaceId> {
        let [a, b] = self.pair(edge)?;
        if a == face {
            Some(b)
        } else {
            (b == face).then_some(a)
        }
    }
}

/// Whether an edge is a line, or a B-spline that runs along one, as a round's
/// contact on a plane does.
pub fn is_straight(topo: &Topology, edge: &Edge) -> Result<bool, OperationsError> {
    let (start, end) = (
        topo.vertex(edge.start())?.point(),
        topo.vertex(edge.end())?.point(),
    );
    Ok(match edge.curve() {
        EdgeCurve::Line => true,
        EdgeCurve::NurbsCurve(_) => {
            (end - start).length() > NEAR && edge.curve().is_straight_between(start, end, NEAR)
        }
        EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => false,
    })
}

/// Where a straight edge goes from its end `vertex`, and how far.
pub fn way_from(
    topo: &Topology,
    edge: EdgeId,
    vertex: VertexId,
) -> Result<Option<(Vec3, f64)>, OperationsError> {
    let edge = topo.edge(edge)?;
    if !is_straight(topo, edge)? {
        return Ok(None);
    }
    let far = if edge.start() == vertex {
        edge.end()
    } else {
        edge.start()
    };
    let way = topo.vertex(far)?.point() - topo.vertex(vertex)?.point();
    Ok(way.normalize().ok().map(|unit| (unit, way.length())))
}

/// Whether `face` is a plane square to `along`.
fn square_plane(topo: &Topology, face: FaceId, along: Vec3) -> Result<bool, OperationsError> {
    Ok(match topo.face(face)?.surface() {
        FaceSurface::Plane { normal, .. } => normal.cross(along).length() < ANGLE,
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_)
        | FaceSurface::Nurbs(_) => false,
    })
}

/// Reads the end `vertex` of `edge`, between the planes `faces`.
fn read_end(
    topo: &Topology,
    around: &Around,
    edge: EdgeId,
    faces: [FaceId; 2],
    vertex: VertexId,
    picked: &HashSet<EdgeId>,
) -> Result<Option<End>, OperationsError> {
    let Some((along, _)) = way_from(topo, edge, vertex)? else {
        return Ok(None);
    };
    let out = -along;
    let Some(at) = around.at.get(&vertex) else {
        return Ok(None);
    };
    // The edge each side goes on along, and the face past it.
    let mut sides = Vec::with_capacity(2);
    let mut beyond = Vec::with_capacity(2);
    for face in faces {
        let mut found = at
            .iter()
            .copied()
            .filter(|&e| e != edge && around.pair(e).is_some_and(|pair| pair.contains(&face)));
        let (Some(side), None) = (found.next(), found.next()) else {
            return Ok(None);
        };
        let Some(past) = around.past(side, face) else {
            return Ok(None);
        };
        sides.push(side);
        beyond.push(past);
    }
    let (sides, rounds) = ([sides[0], sides[1]], [beyond[0], beyond[1]]);
    if rounds[0] == rounds[1] {
        return Ok(
            (at.len() == 3 && square_plane(topo, rounds[0], out)?).then_some(End {
                vertex,
                out,
                sides,
                ending: Ending::Square { plane: rounds[0] },
            }),
        );
    }
    let (Some(mitre), 4) = (around.between(vertex, rounds[0], rounds[1], edge), at.len()) else {
        return Ok(None);
    };
    if !picked.contains(&mitre) {
        return Ok(None);
    }
    let (FaceSurface::Cylinder(one), FaceSurface::Cylinder(two)) = (
        topo.face(rounds[0])?.surface(),
        topo.face(rounds[1])?.surface(),
    ) else {
        return Ok(None);
    };
    let r = one.radius();
    if (two.radius() - r).abs() > NEAR {
        return Ok(None);
    }
    let data = topo.edge(mitre)?;
    let top = if data.start() == vertex {
        data.end()
    } else {
        data.start()
    };
    let Some(at_top) = around.at.get(&top) else {
        return Ok(None);
    };
    let others: Vec<EdgeId> = at_top.iter().copied().filter(|&e| e != mitre).collect();
    let on = |round: FaceId| {
        others
            .iter()
            .copied()
            .find(|&e| around.pair(e).is_some_and(|pair| pair.contains(&round)))
    };
    let (&[_, _], Some(first), Some(second)) = (others.as_slice(), on(rounds[0]), on(rounds[1]))
    else {
        return Ok(None);
    };
    let Some(cap) = around.past(first, rounds[0]) else {
        return Ok(None);
    };
    if around.past(second, rounds[1]) != Some(cap) || !square_plane(topo, cap, out)? {
        return Ok(None);
    }
    Ok(Some(End {
        vertex,
        out,
        sides,
        ending: Ending::Rim {
            mitre,
            r,
            cap,
            rounds,
            on_cap: [first, second],
        },
    }))
}

/// Reads the corner of the straight edge `edge`, and checks that a round of
/// `radius` fits it.
fn read_corner(
    topo: &Topology,
    around: &Around,
    edge: EdgeId,
    radius: f64,
    picked: &HashSet<EdgeId>,
) -> Result<Option<Corner>, OperationsError> {
    let data = topo.edge(edge)?;
    let (start, end) = (data.start(), data.end());
    let (Some(faces), Some((_, length))) = (around.pair(edge), way_from(topo, edge, start)?) else {
        return Ok(None);
    };
    if !topo.face(faces[0])?.surface().is_planar() || !topo.face(faces[1])?.surface().is_planar() {
        return Ok(None);
    }
    let (Some(first), Some(second)) = (
        read_end(topo, around, edge, faces, start, picked)?,
        read_end(topo, around, edge, faces, end, picked)?,
    ) else {
        return Ok(None);
    };
    let ends = [first, second];
    let ways_at = |end: &End| -> Result<Option<[Vec3; 2]>, OperationsError> {
        let (Some((a, _)), Some((b, _))) = (
            way_from(topo, end.sides[0], end.vertex)?,
            way_from(topo, end.sides[1], end.vertex)?,
        ) else {
            return Ok(None);
        };
        Ok(Some([a, b]))
    };
    let (Some(ways), Some(other)) = (ways_at(&first)?, ways_at(&second)?) else {
        return Ok(None);
    };
    let agree = ways
        .iter()
        .zip(&other)
        .all(|(a, b)| (*a - *b).length() < ANGLE && a.dot(first.out).abs() < ANGLE);
    let half = 0.5 * ways[0].cross(ways[1]).length().atan2(ways[0].dot(ways[1]));
    if !agree || half < 1e-3 || PI / 2.0 - half < 1e-3 {
        return Ok(None);
    }
    let corner = Corner {
        edge,
        faces,
        ways,
        half,
        length,
        ends,
    };
    for end in &corner.ends {
        if !end_fits(topo, &corner, end, radius)? {
            return Ok(None);
        }
    }
    Ok(Some(corner))
}

/// The way from a corner's edge to the axis of a round in it.
fn inward(corner: &Corner) -> Result<Vec3, OperationsError> {
    Ok((corner.ways[0] + corner.ways[1]).normalize()?)
}

/// Whether the rim at `end` is rounded as its mitre says, tighter than
/// `radius`, on the same side of the material as the corner itself.
fn end_fits(
    topo: &Topology,
    corner: &Corner,
    end: &End,
    radius: f64,
) -> Result<bool, OperationsError> {
    let Ending::Rim {
        mitre, r, rounds, ..
    } = end.ending
    else {
        return Ok(true);
    };
    if radius <= r * (1.0 + 1e-6) {
        return Ok(false);
    }
    let foot = topo.vertex(end.vertex)?.point();
    let axis = foot + inward(corner)? * (r / corner.half.sin());
    let data = topo.edge(mitre)?;
    let top = if data.start() == end.vertex {
        data.end()
    } else {
        data.start()
    };
    if (topo.vertex(top)?.point() - (axis + end.out * r)).length() > NEAR {
        return Ok(false);
    }
    for (round, way) in rounds.into_iter().zip(corner.ways) {
        let FaceSurface::Cylinder(cylinder) = topo.face(round)?.surface() else {
            return Ok(false);
        };
        let off = axis - cylinder.origin();
        if cylinder.axis().cross(way).length() > ANGLE
            || off.cross(cylinder.axis()).length() > NEAR
            || topo.face(round)?.is_reversed() != topo.face(rounds[0])?.is_reversed()
        {
            return Ok(false);
        }
    }
    Ok(true)
}

/// What a corner's round holds between the sides and itself.
fn held(corner: &Corner, radius: f64) -> f64 {
    let k = 1.0 / corner.half.tan() - (PI / 2.0 - corner.half);
    let mut sum = radius * radius * corner.length;
    for end in &corner.ends {
        if let Ending::Rim { r, .. } = end.ending {
            let ring = radius - r;
            sum += ring.madd(ring * r, ring * r * r * PI / 2.0) + 2.0 * r * r * r / 3.0;
        }
    }
    k * sum
}

/// The volume between `about` and `faces`, exactly. Where the rest of a solid
/// stays as it is, the solid's volume changes by as much as this does.
fn under(
    topo: &Topology,
    faces: impl Iterator<Item = FaceId>,
    about: Point3,
) -> Result<f64, OperationsError> {
    let mut sum = 0.0;
    for face in faces {
        // The exact integral does not read a torus whose ring is smaller than
        // its tube, as a corner's is where `R` is under `2 r`.
        let exact = match brepkit_check::properties::exact_face_volume(topo, face, about)? {
            None if matches!(topo.face(face)?.surface(), FaceSurface::Torus(_)) => {
                crate::measure::analytic_torus_signed_volume(topo, face, about)?
            }
            read => read,
        };
        sum += exact.ok_or_else(|| OperationsError::InvalidInput {
            reason: "a face at a rim's corner cannot be measured".into(),
        })?;
    }
    Ok(sum)
}

/// The wire of `face` that uses `edge`.
fn wire_with(topo: &Topology, face: FaceId, edge: EdgeId) -> Result<WireId, OperationsError> {
    let data = topo.face(face)?;
    for wire in std::iter::once(data.outer_wire()).chain(data.inner_wires().iter().copied()) {
        if topo.wire(wire)?.edges().iter().any(|oe| oe.edge() == edge) {
            return Ok(wire);
        }
    }
    Err(OperationsError::InvalidInput {
        reason: "a face at a rim's corner lost an edge".into(),
    })
}

/// Moves the end of the straight `edge` at `from` to `to`. `false` where
/// that leaves nothing of it.
pub fn shorten(
    topo: &mut Topology,
    edge: EdgeId,
    from: VertexId,
    to: VertexId,
) -> Result<bool, OperationsError> {
    let Some((way, length)) = way_from(topo, edge, from)? else {
        return Ok(false);
    };
    let by = (topo.vertex(to)?.point() - topo.vertex(from)?.point()).dot(way);
    if by >= length - 10.0 * NEAR {
        return Ok(false);
    }
    let data = topo.edge_mut(edge)?;
    if data.start() == from {
        data.set_start(to);
    } else {
        data.set_end(to);
    }
    data.set_curve(EdgeCurve::Line);
    Ok(true)
}

/// A corner being built: the faces it adds and the wires it changes.
pub struct Builder<'t> {
    pub topo: &'t mut Topology,
    /// Whether the new faces look in to their axes, as the rim's rounds do.
    pub reversed: bool,
}

impl Builder<'_> {
    pub fn vertex(&mut self, at: Point3) -> VertexId {
        self.topo.add_vertex(Vertex::new(at, NEAR))
    }

    fn line(&mut self, from: VertexId, to: VertexId) -> EdgeId {
        self.topo.add_edge(Edge::new(from, to, EdgeCurve::Line))
    }

    /// The arc about `centre` from `from` to `to`, less than half a turn.
    pub fn arc(
        &mut self,
        centre: Point3,
        from: VertexId,
        to: VertexId,
    ) -> Result<EdgeId, OperationsError> {
        let a = self.topo.vertex(from)?.point() - centre;
        let b = self.topo.vertex(to)?.point() - centre;
        let normal = a.cross(b).normalize()?;
        let x = a.normalize()?;
        let circle = Circle3D::with_axes(centre, normal, a.length(), x, normal.cross(x))?;
        Ok(self
            .topo
            .add_edge(Edge::new(from, to, EdgeCurve::Circle(circle))))
    }

    /// Puts `new`, stored from the edge before it to the one after or the
    /// other way round, where `old` was in `face`, or where `old` is `None`
    /// between the two edges its ends lie on.
    fn put(
        &mut self,
        face: FaceId,
        beside: EdgeId,
        old: Option<EdgeId>,
        new: EdgeId,
    ) -> Result<(), OperationsError> {
        self.splice(face, beside, old.as_slice(), new)
    }

    /// [`Self::put`] for a run of edges `old`.
    pub fn splice(
        &mut self,
        face: FaceId,
        beside: EdgeId,
        old: &[EdgeId],
        new: EdgeId,
    ) -> Result<(), OperationsError> {
        let wire = wire_with(self.topo, face, beside)?;
        let closed = self.topo.wire(wire)?.is_closed();
        let mut edges = self.topo.wire(wire)?.edges().to_vec();
        edges.retain(|oe| !old.contains(&oe.edge()));
        let (start, end) = {
            let edge = self.topo.edge(new)?;
            (edge.start(), edge.end())
        };
        let n = edges.len();
        for k in 0..n {
            let (one, two) = (edges[k], edges[(k + 1) % n]);
            let from = one.oriented_end(self.topo.edge(one.edge())?);
            let to = two.oriented_start(self.topo.edge(two.edge())?);
            let forward = if (from, to) == (start, end) {
                true
            } else if (from, to) == (end, start) {
                false
            } else {
                continue;
            };
            edges.insert(k + 1, OrientedEdge::new(new, forward));
            *self.topo.wire_mut(wire)? = Wire::new(edges, closed)?;
            return Ok(());
        }
        Err(OperationsError::InvalidInput {
            reason: "a rim's corner does not close".into(),
        })
    }

    /// A face of `surface` round `edges`, each a run in order, that uses the
    /// first the other way from its neighbour `beside`.
    pub fn face(
        &mut self,
        surface: FaceSurface,
        mut edges: Vec<OrientedEdge>,
        beside: FaceId,
    ) -> Result<FaceId, OperationsError> {
        let first = edges[0];
        let wire = wire_with(self.topo, beside, first.edge())?;
        let there = self
            .topo
            .wire(wire)?
            .edges()
            .iter()
            .find(|oe| oe.edge() == first.edge())
            .is_some_and(OrientedEdge::is_forward);
        let runs = there != self.topo.face(beside)?.is_reversed();
        if (first.is_forward() != self.reversed) == runs {
            edges.reverse();
            for oe in &mut edges {
                *oe = OrientedEdge::new(oe.edge(), !oe.is_forward());
            }
        }
        let wire = self.topo.add_wire(Wire::new(edges, true)?);
        let mut face = Face::new(wire, Vec::new(), surface);
        face.set_reversed(self.reversed);
        Ok(self.topo.add_face(face))
    }
}

/// Builds the round of `corner`. Returns its new faces, or `None` where a
/// neighbouring edge is too short for it.
fn build(
    topo: &mut Topology,
    corner: &Corner,
    radius: f64,
) -> Result<Option<Vec<FaceId>>, OperationsError> {
    let inward = inward(corner)?;
    let [one, two] = corner.ways;
    let reversed = corner
        .ends
        .iter()
        .find_map(|end| match end.ending {
            Ending::Rim { rounds, .. } => Some(rounds[0]),
            Ending::Square { .. } => None,
        })
        .map(|round| topo.face(round).map(Face::is_reversed))
        .transpose()?
        .unwrap_or(false);
    let set_in = |size: f64| size / corner.half.tan();
    let mut b = Builder { topo, reversed };
    // The ends of the edge's round, and its section there.
    let mut lows = Vec::with_capacity(2);
    for end in &corner.ends {
        let foot = b.topo.vertex(end.vertex)?.point();
        let centre = foot + inward * (radius / corner.half.sin());
        let low = [one, two].map(|way| b.vertex(foot + way * set_in(radius)));
        let section = b.arc(centre, low[0], low[1])?;
        lows.push((centre, low, section));
    }
    let rulings = [0, 1].map(|k| b.line(lows[0].1[k], lows[1].1[k]));
    let mut faces = Vec::with_capacity(3);
    for (end, &(centre, low, section)) in corner.ends.iter().zip(&lows) {
        for (side, to) in end.sides.into_iter().zip(low) {
            if !shorten(b.topo, side, end.vertex, to)? {
                return Ok(None);
            }
        }
        let Ending::Rim {
            mitre,
            r,
            rounds,
            on_cap,
            cap,
        } = end.ending
        else {
            continue;
        };
        let data = b.topo.edge(mitre)?;
        let top = if data.start() == end.vertex {
            data.end()
        } else {
            data.start()
        };
        let at_top = b.topo.vertex(top)?.point();
        let high = [one, two].map(|way| b.vertex(at_top + way * set_in(radius - r)));
        for (edge, to) in on_cap.into_iter().zip(high) {
            if !shorten(b.topo, edge, top, to)? {
                return Ok(None);
            }
        }
        let on_cap_arc = b.arc(centre + end.out * r, high[0], high[1])?;
        let mut sections = [section; 2];
        for k in 0..2 {
            // The rim's own section, about its cylinder's axis.
            let about = b.topo.vertex(high[k])?.point() - end.out * r;
            sections[k] = b.arc(about, low[k], high[k])?;
            b.put(rounds[k], end.sides[k], Some(mitre), sections[k])?;
        }
        b.put(cap, on_cap[0], None, on_cap_arc)?;
        let torus = ToroidalSurface::with_axis(centre, radius - r, r, end.out)?;
        faces.push(b.face(
            FaceSurface::Torus(torus),
            vec![
                OrientedEdge::new(on_cap_arc, true),
                OrientedEdge::new(sections[1], false),
                OrientedEdge::new(section, false),
                OrientedEdge::new(sections[0], true),
            ],
            cap,
        )?);
    }
    for k in 0..2 {
        b.put(
            corner.faces[k],
            corner.ends[0].sides[k],
            Some(corner.edge),
            rulings[k],
        )?;
    }
    for (end, &(.., section)) in corner.ends.iter().zip(&lows) {
        if let Ending::Square { plane } = end.ending {
            b.put(plane, end.sides[0], None, section)?;
        }
    }
    let cylinder = CylindricalSurface::new(lows[0].0, corner.ends[1].out, radius)?;
    faces.push(b.face(
        FaceSurface::Cylinder(cylinder),
        vec![
            OrientedEdge::new(rulings[0], true),
            OrientedEdge::new(lows[1].2, true),
            OrientedEdge::new(rulings[1], false),
            OrientedEdge::new(lows[0].2, false),
        ],
        corner.faces[0],
    )?);
    Ok(Some(faces))
}

/// Rounds `edges` of `solid` at `radius` where they are corners of rims
/// rounded tighter before (see the module's notes): each straight edge with
/// the mitres it ends on. `None` where an edge is anything else.
///
/// # Errors
/// Returns an error if a lookup fails or the result is not the solid the
/// rounds leave.
pub fn fillet_under_mitres(
    topo: &mut Topology,
    solid: SolidId,
    edges: &[EdgeId],
    radius: f64,
) -> Result<Option<SolidId>, OperationsError> {
    if !topo.solid(solid)?.inner_shells().is_empty() {
        return Ok(None);
    }
    let picked: HashSet<EdgeId> = edges.iter().copied().collect();
    let around = Around::read(topo, solid)?;
    let mut left = picked.clone();
    let mut straight = Vec::new();
    for &edge in edges {
        if is_straight(topo, topo.edge(edge)?)? && left.remove(&edge) {
            let Some(corner) = read_corner(topo, &around, edge, radius, &picked)? else {
                return Ok(None);
            };
            for end in &corner.ends {
                if let Ending::Rim { mitre, .. } = end.ending {
                    left.remove(&mitre);
                }
            }
            straight.push(edge);
        }
    }
    // Every edge taken, and a rim among them.
    if !left.is_empty() || straight.is_empty() || straight.len() == picked.len() {
        return Ok(None);
    }
    let copy = crate::copy::copy_solid(topo, solid)?;
    let (_, edge_map) = crate::blend_ops::copy_maps(topo, solid, copy)?;
    let picked: HashSet<EdgeId> = picked
        .iter()
        .filter_map(|edge| edge_map.get(edge).copied())
        .collect();
    for edge in straight {
        let Some(&edge) = edge_map.get(&edge) else {
            return Ok(None);
        };
        // Read again: a corner before it may have shortened its neighbours.
        let around = Around::read(topo, copy)?;
        let Some(corner) = read_corner(topo, &around, edge, radius, &picked)? else {
            return Ok(None);
        };
        let touched: HashSet<FaceId> = corner
            .faces
            .into_iter()
            .chain(corner.ends.iter().flat_map(|end| match end.ending {
                Ending::Square { plane } => vec![plane],
                Ending::Rim { cap, rounds, .. } => vec![cap, rounds[0], rounds[1]],
            }))
            .collect();
        let about = topo.vertex(corner.ends[0].vertex)?.point();
        let before = under(topo, touched.iter().copied(), about)?;
        let Some(new) = build(topo, &corner, radius)? else {
            return Ok(None);
        };
        topo.pcurves_mut().remove_faces(&touched);
        let shell = topo.solid(copy)?.outer_shell();
        let mut faces = topo.shell(shell)?.faces().to_vec();
        let after = under(topo, touched.iter().chain(&new).copied(), about)?;
        let sign = if topo.face(new[0])?.is_reversed() {
            1.0
        } else {
            -1.0
        };
        let expected = sign * held(&corner, radius);
        if (after - before - expected).abs() > 1e-6 * radius.powi(2) * corner.length {
            return Err(OperationsError::InvalidInput {
                reason: format!(
                    "rounding a rim's corner changed the volume by {}, not {expected}",
                    after - before
                ),
            });
        }
        faces.extend(new);
        *topo.shell_mut(shell)? = Shell::new(faces)?;
    }
    let report = crate::validate::validate_solid(topo, copy)?;
    if !report.is_valid() {
        return Err(OperationsError::NonManifoldResult);
    }
    Ok(Some(copy))
}
