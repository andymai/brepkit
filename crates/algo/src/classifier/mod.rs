//! Face classification -- determines if a sub-face is inside/outside
//! the opposing solid.
//!
//! Two strategies:
//! - **Analytic**: O(1) point-in-solid for convex analytic solids.
//! - **Ray cast**: Multi-ray fallback for general solids.

mod analytic;
mod ray_cast;

pub use analytic::{AnalyticClassifier, classify_analytic, try_build_analytic_classifier};
pub(crate) use ray_cast::{
    LateralTrim, SpanTrim, SphereFaceTrim, TorusFaceTrim, largest_u_gap, partial_revolution_band,
    u_in_gap,
};
pub use ray_cast::{
    RayCastGeoms, classify_ray_cast, classify_ray_cast_cached, compute_solid_bbox,
    planar_face_polygons, point_in_face_3d, point_in_planar_region, ray_cast_inside_votes,
    ray_cast_inside_votes_cached, ray_parity_cached,
};

use brepkit_math::aabb::Aabb3;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

use crate::builder::FaceClass;
use crate::error::AlgoError;

/// Classify a point relative to a solid -- dispatch to the best available
/// strategy.
///
/// Tries the analytic classifier first (O(1) for convex analytic solids),
/// then falls back to ray casting.
///
/// # Errors
///
/// Returns [`AlgoError::ClassificationFailed`] if classification is
/// indeterminate.
pub fn classify_point(
    topo: &Topology,
    solid: SolidId,
    point: Point3,
) -> Result<FaceClass, AlgoError> {
    if let Some(class) = classify_analytic(topo, solid, point) {
        return Ok(class);
    }

    classify_ray_cast(topo, solid, point)
}

/// Like [`classify_point`], but reuses pre-collected ray-cast geometry for the
/// solid when available (`Some`).
///
/// The analytic fast path is tried first exactly as in [`classify_point`]; only
/// the ray-cast fallback consults the cache. Passing `None` reproduces
/// [`classify_point`] verbatim (geometry collected per call), so a caller that
/// failed to build the cache degrades to identical behaviour.
///
/// # Errors
///
/// Returns [`AlgoError::ClassificationFailed`] if classification is
/// indeterminate.
pub fn classify_point_cached(
    topo: &Topology,
    solid: SolidId,
    geoms: Option<&ray_cast::RayCastGeoms>,
    point: Point3,
) -> Result<FaceClass, AlgoError> {
    let analytic = match geoms {
        Some(g) => g
            .analytic()
            .and_then(|c| c.classify(point, brepkit_math::tolerance::Tolerance::new())),
        None => classify_analytic(topo, solid, point),
    };
    if let Some(class) = analytic {
        return Ok(class);
    }

    match geoms {
        Some(g) => ray_cast::classify_ray_cast_cached(g, point),
        None => classify_ray_cast(topo, solid, point),
    }
}

/// A face's loops sampled into its own 2D parameter space.
///
/// A plane's local frame, or the surface's `(u, v)` with `u` unwrapped along
/// each loop on a periodic surface. Built once per face and reused for
/// containment tests and for alternative interior samples.
pub struct FaceLoops2d {
    frame: Option<crate::builder::plane_frame::PlaneFrame>,
    surface: FaceSurface,
    periodic: bool,
    /// The middle of the outer loop's `u` span, which `u` is unwrapped
    /// about. A face that runs a whole turn, seam to seam, then holds every
    /// `u` once; about a mean of its samples, a point beside the seam wraps
    /// out of the face.
    u_mid: f64,
    /// A torus is periodic in `v` (round its tube) too, so a loop across its
    /// outer equator is unwrapped in `v` as well, about `v_mid`, the middle of
    /// the outer loop's `v` span (a mean of its samples drifts off it when
    /// the edges are split unevenly, and a wide patch then wraps its own
    /// points out of itself).
    v_periodic: bool,
    v_mid: f64,
    /// The outer loop, in traversal order.
    pub outer: Vec<brepkit_math::vec::Point2>,
    /// The inner loops (holes), each in traversal order.
    pub holes: Vec<Vec<brepkit_math::vec::Point2>>,
    /// Axis-aligned bounds of every sampled boundary point.
    pub aabb: [f64; 6],
}

/// How far from its point a foot found by Newton from the sample before
/// may land and still stand for the point.
pub(crate) const WARM_FOOT: f64 = 1e-10;

/// `surface`'s `(u, v)` for `point`, one of a run of points that follow one
/// another along a curve on it, with `last` the one before.
///
/// On a NURBS surface Newton starts from `last`, a step along the curve
/// away, and runs to rounding, so that it does not stop at `last` for a
/// point close to it. A foot that lands off the point is some other part of
/// the surface, or the point is off the surface: the whole surface is
/// searched for that point, as for the first.
pub(crate) fn project_following(
    surface: &FaceSurface,
    point: Point3,
    last: &mut Option<(f64, f64)>,
) -> Option<(f64, f64)> {
    let near = match (surface, *last) {
        (FaceSurface::Nurbs(n), Some(from)) => {
            brepkit_math::nurbs::projection::project_point_to_surface_from(n, point, from, 1e-12)
                .ok()
                .filter(|foot| foot.distance <= WARM_FOOT)
                .map(|foot| (foot.u, foot.v))
        }
        _ => None,
    };
    let found = near.or_else(|| surface.project_point(point));
    *last = found;
    found
}

impl FaceLoops2d {
    /// Sample `face_id`'s loops: two points per line, sixteen per curved
    /// edge, each edge walked in its traversal direction and excluding the
    /// traversal endpoint (the next edge supplies it).
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] on a topology lookup failure.
    pub fn new(
        topo: &Topology,
        face_id: brepkit_topology::face::FaceId,
    ) -> Result<Self, AlgoError> {
        Self::sampled(topo, face_id, false)
    }

    /// [`Self::new`], with a plane's conics sampled at least every 1/128 of
    /// a turn: the splitter reads a plane piece's outline every 1/64, and an
    /// interior point it takes near a rim must still read on this face
    /// (sixteen samples round a whole rim stand 2% of its radius inside it).
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] on a topology lookup failure.
    pub fn fine(
        topo: &Topology,
        face_id: brepkit_topology::face::FaceId,
    ) -> Result<Self, AlgoError> {
        Self::sampled(topo, face_id, true)
    }

    fn sampled(
        topo: &Topology,
        face_id: brepkit_topology::face::FaceId,
        fine: bool,
    ) -> Result<Self, AlgoError> {
        use brepkit_math::vec::Point2;
        use brepkit_topology::edge::EdgeCurve;
        use std::f64::consts::{PI, TAU};

        let face = topo.face(face_id)?;
        let surface = face.surface().clone();
        let periodic = matches!(
            &surface,
            FaceSurface::Cylinder(_)
                | FaceSurface::Cone(_)
                | FaceSurface::Sphere(_)
                | FaceSurface::Torus(_)
        );
        let frame = if let FaceSurface::Plane { normal, .. } = &surface {
            let mut pts = Vec::new();
            for oe in topo.wire(face.outer_wire())?.edges() {
                let e = topo.edge(oe.edge())?;
                pts.push(topo.vertex(e.start())?.point());
            }
            Some(crate::builder::plane_frame::PlaneFrame::from_plane_face(
                *normal, &pts,
            ))
        } else {
            None
        };
        let mut aabb = [f64::MAX, f64::MAX, f64::MAX, f64::MIN, f64::MIN, f64::MIN];
        let v_periodic = matches!(&surface, FaceSurface::Torus(_));
        let mut sample_loop = |wid: brepkit_topology::wire::WireId,
                               u_ref: Option<f64>,
                               v_ref: Option<f64>|
         -> Result<Vec<Point2>, AlgoError> {
            let wire = topo.wire(wid)?;
            let mut out: Vec<Point2> = Vec::new();
            let mut last = None;
            for oe in wire.edges() {
                let e = topo.edge(oe.edge())?;
                let sp = topo.vertex(e.start())?.point();
                let ep = topo.vertex(e.end())?.point();
                let (t0, t1) = e.curve().domain_with_endpoints(sp, ep);
                // A closed conic's domain starts at its own origin, wherever
                // its vertex is: walked from there, a rim leaves the loop's
                // corner and comes back to it at the wrong end of the seam.
                let (t0, t1) = if e.start() == e.end() {
                    match e.curve() {
                        EdgeCurve::Circle(c) => (c.project(sp), c.project(sp) + (t1 - t0)),
                        EdgeCurve::Ellipse(el) => (el.project(sp), el.project(sp) + (t1 - t0)),
                        EdgeCurve::Line | EdgeCurve::NurbsCurve(_) => (t0, t1),
                    }
                } else {
                    (t0, t1)
                };
                let n = match e.curve() {
                    EdgeCurve::Line => 2,
                    EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) if !fine => 16,
                    EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let by_turn = ((t1 - t0).abs() / (PI / 64.0)).ceil() as usize;
                        by_turn.clamp(16, 128)
                    }
                    EdgeCurve::NurbsCurve(_) => 16,
                };
                for k in 0..n {
                    #[allow(clippy::cast_precision_loss)]
                    let f = k as f64 / n as f64;
                    // Traversal order: a forward edge walks t0 -> t1 and
                    // excludes t1; a reversed edge walks t1 -> t0 and
                    // excludes t0. The shared junction vertex is supplied
                    // exactly once, by the edge that starts there.
                    let t = if oe.is_forward() {
                        t0 + (t1 - t0) * f
                    } else {
                        t1 - (t1 - t0) * f
                    };
                    let p3 = e.curve().evaluate_with_endpoints(t, sp, ep);
                    for (a, v) in [p3.x(), p3.y(), p3.z()].iter().enumerate() {
                        aabb[a] = aabb[a].min(*v);
                        aabb[a + 3] = aabb[a + 3].max(*v);
                    }
                    let Some(q) = (match frame.as_ref() {
                        Some(f) => Some(f.project(p3)),
                        None => project_following(&surface, p3, &mut last)
                            .map(|(u, v)| Point2::new(u, v)),
                    }) else {
                        continue;
                    };
                    let anchor = if periodic {
                        out.last().map_or(u_ref, |prev| Some(prev.x()))
                    } else {
                        None
                    };
                    let q = if let Some(a) = anchor {
                        Point2::new(a + (q.x() - a + PI).rem_euclid(TAU) - PI, q.y())
                    } else {
                        q
                    };
                    let v_anchor = if v_periodic {
                        out.last().map_or(v_ref, |prev| Some(prev.y()))
                    } else {
                        None
                    };
                    let q = if let Some(a) = v_anchor {
                        Point2::new(q.x(), a + (q.y() - a + PI).rem_euclid(TAU) - PI)
                    } else {
                        q
                    };
                    out.push(q);
                }
            }
            if matches!(&surface, FaceSurface::Sphere(_)) {
                close_loop_across_pole(&mut out);
            }
            Ok(out)
        };
        let outer = sample_loop(face.outer_wire(), None, None)?;
        let span_mid = |coord: fn(Point2) -> f64| {
            outer
                .iter()
                .map(|&q| coord(q))
                .fold(None, |span: Option<(f64, f64)>, c| {
                    Some(span.map_or((c, c), |(lo, hi)| (lo.min(c), hi.max(c))))
                })
                .map_or(0.0, |(lo, hi)| f64::midpoint(lo, hi))
        };
        let u_mid = span_mid(Point2::x);
        let v_mid = span_mid(Point2::y);
        let mut holes = Vec::new();
        for &wid in face.inner_wires() {
            holes.push(sample_loop(wid, Some(u_mid), Some(v_mid))?);
        }
        Ok(Self {
            frame,
            surface,
            periodic,
            u_mid,
            v_periodic,
            v_mid,
            outer,
            holes,
            aabb,
        })
    }

    /// `p` in this face's 2D space, `u` (and a torus's `v`) unwrapped next to
    /// the outer loop.
    #[must_use]
    pub fn to_uv(&self, p: Point3) -> Option<brepkit_math::vec::Point2> {
        use brepkit_math::vec::Point2;
        use std::f64::consts::{PI, TAU};
        let q = if let Some(f) = self.frame.as_ref() {
            f.project(p)
        } else {
            let (u, v) = self.surface.project_point(p)?;
            Point2::new(u, v)
        };
        let u = if self.periodic {
            self.u_mid + (q.x() - self.u_mid + PI).rem_euclid(TAU) - PI
        } else {
            q.x()
        };
        let v = if self.v_periodic {
            self.v_mid + (q.y() - self.v_mid + PI).rem_euclid(TAU) - PI
        } else {
            q.y()
        };
        Some(Point2::new(u, v))
    }

    /// The 3D point at `q`.
    #[must_use]
    pub fn to_3d(&self, q: brepkit_math::vec::Point2) -> Option<Point3> {
        match self.frame.as_ref() {
            Some(f) => Some(f.evaluate(q.x(), q.y())),
            None => self.surface.evaluate(q.x(), q.y()),
        }
    }

    /// True when `q` lies inside the outer loop and outside every hole.
    #[must_use]
    pub fn contains(&self, q: brepkit_math::vec::Point2) -> bool {
        use crate::builder::classify_2d::point_in_polygon_2d;
        self.outer.len() >= 3
            && point_in_polygon_2d(q, &self.outer)
            && !self
                .holes
                .iter()
                .any(|h| h.len() >= 3 && point_in_polygon_2d(q, h))
    }

    /// [`Self::contains`], reading a loop on a sphere that winds once round the
    /// axis as what it is: the boundary of a cap over a pole, not a polygon, which
    /// has the wrong side or no area at all. A face lies on the left of each of its
    /// loops in `(u, v)` unless `reversed`, so a winding loop keeps the cap on that
    /// side, for a hole as for the outer loop.
    #[must_use]
    pub fn contains_over_pole(&self, q: brepkit_math::vec::Point2, reversed: bool) -> bool {
        use crate::builder::classify_2d::point_in_polygon_2d;

        if !matches!(self.surface, FaceSurface::Sphere(_)) {
            return self.contains(q);
        }
        let in_outer = match winding_cap(&self.outer, reversed) {
            Some(cap) => cap.holds(q),
            None => self.outer.len() >= 3 && point_in_polygon_2d(q, &self.outer),
        };
        in_outer
            && self
                .holes
                .iter()
                .all(|hole| match winding_cap(hole, reversed) {
                    Some(cap) => cap.holds(q),
                    None => hole.len() < 3 || !point_in_polygon_2d(q, hole),
                })
    }

    /// Distance from `p` to the face's supporting surface.
    #[must_use]
    pub fn distance_to_surface(&self, p: Point3) -> Option<f64> {
        match &self.surface {
            FaceSurface::Plane { normal, d } => {
                Some((normal.dot(Vec3::new(p.x(), p.y(), p.z())) - d).abs())
            }
            surface => {
                let (u, v) = surface.project_point(p)?;
                surface.evaluate(u, v).map(|q| (q - p).length())
            }
        }
    }
}

/// A loop winding once round a sphere's axis, closed over the pole on its left.
struct WindingCap {
    polygon: Vec<brepkit_math::vec::Point2>,
    low_u: f64,
}

impl WindingCap {
    fn holds(&self, q: brepkit_math::vec::Point2) -> bool {
        use crate::builder::classify_2d::point_in_polygon_2d;
        let u = self.low_u + (q.x() - self.low_u).rem_euclid(std::f64::consts::TAU);
        point_in_polygon_2d(brepkit_math::vec::Point2::new(u, q.y()), &self.polygon)
    }
}

fn winding_cap(samples: &[brepkit_math::vec::Point2], reversed: bool) -> Option<WindingCap> {
    use brepkit_math::vec::Point2;
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    let step = |a: Point2, b: Point2| (b.x() - a.x() + PI).rem_euclid(TAU) - PI;
    let first = *samples.first()?;
    let mut u = first.x();
    let mut polygon = Vec::with_capacity(samples.len() + 3);
    polygon.push(first);
    for pair in samples.windows(2) {
        u += step(pair[0], pair[1]);
        polygon.push(Point2::new(u, pair[1].y()));
    }
    u += step(*samples.last()?, first);
    let turn = u - first.x();
    if (turn.abs() - TAU).abs() > 1e-6 {
        return None;
    }
    let pole = if (turn > 0.0) == reversed {
        -FRAC_PI_2
    } else {
        FRAC_PI_2
    };
    polygon.push(Point2::new(u, first.y()));
    polygon.push(Point2::new(u, pole));
    polygon.push(Point2::new(first.x(), pole));
    Some(WindingCap {
        polygon,
        low_u: first.x().min(u),
    })
}

/// A sphere's pole has no `u`, so a loop through it jumps half a turn there,
/// either way, and only its closing says which: a wrong guess leaves the walk a
/// turn off where it set out, and the polygon covers the far side of the seam.
fn close_loop_across_pole(samples: &mut [brepkit_math::vec::Point2]) {
    use brepkit_math::vec::Point2;
    use std::f64::consts::{FRAC_PI_2, PI, TAU};

    let at_pole = |q: Point2| FRAC_PI_2 - q.y().abs() < 1e-9;
    let Some(pole) = samples.iter().position(|&q| at_pole(q)) else {
        return;
    };
    for k in 0..samples.len() {
        if at_pole(samples[k]) {
            let beside = if k == 0 {
                samples.get(1)
            } else {
                samples.get(k - 1)
            };
            if let Some(&beside) = beside {
                samples[k] = Point2::new(beside.x(), samples[k].y());
            }
        }
    }
    let (Some(&first), Some(&last)) = (samples.first(), samples.last()) else {
        return;
    };
    let closes_at = last.x() + (first.x() - last.x() + PI).rem_euclid(TAU) - PI;
    let off = closes_at - first.x();
    if pole > 0 && off.abs() > PI {
        for q in &mut samples[pole + 1..] {
            *q = Point2::new(q.x() - off, q.y());
        }
    }
}

/// The trimmed boundary of a solid, sampled once, for on-boundary queries.
///
/// A classifier's verdict for a point on the boundary is a coin toss (a ray
/// cast grazes the face), so the builder re-samples instead of trusting it.
pub struct BoundaryProbe {
    /// Each face's loops, with a box that holds the whole face; `None` where
    /// nothing bounds it.
    faces: Vec<(Option<Aabb3>, FaceLoops2d)>,
}

impl BoundaryProbe {
    /// Sample every face of `solid`.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] on a topology lookup failure.
    pub fn new(topo: &Topology, solid: SolidId) -> Result<Self, AlgoError> {
        let mut faces = Vec::new();
        for fid in brepkit_topology::explorer::solid_faces(topo, solid)? {
            let loops = FaceLoops2d::fine(topo, fid)?;
            faces.push((whole_face_box(topo, fid, &loops), loops));
        }
        Ok(Self { faces })
    }

    /// True when `point` lies within `tol` of a face: on its supporting
    /// surface and inside the face's trimmed region.
    #[must_use]
    pub fn point_on_boundary(&self, point: Point3, tol: f64) -> bool {
        self.faces.iter().any(|(held, face)| {
            held.is_none_or(|b| b.expanded(tol).contains_point(point))
                && face.distance_to_surface(point).is_some_and(|d| d <= tol)
                && face.to_uv(point).is_some_and(|q| face.contains(q))
        })
    }
}

/// A box that holds the whole of a face, `None` where nothing bounds it. The
/// samples of a curved face's loops do not: a round wall's widest ruling can
/// stand between two samples of its rims, and a ball's cap rises past its rim.
fn whole_face_box(
    topo: &Topology,
    face: brepkit_topology::face::FaceId,
    loops: &FaceLoops2d,
) -> Option<Aabb3> {
    match &loops.surface {
        FaceSurface::Plane { .. } => {
            let [x0, y0, z0, x1, y1, z1] = loops.aabb;
            Some(Aabb3::from_points([
                Point3::new(x0, y0, z0),
                Point3::new(x1, y1, z1),
            ]))
        }
        FaceSurface::Cylinder(_)
        | FaceSurface::Cone(_)
        | FaceSurface::Sphere(_)
        | FaceSurface::Torus(_) => {
            crate::pave_filler::helpers::analytic_face_box(topo, face, Tolerance::new())
                .ok()
                .flatten()
        }
        FaceSurface::Nurbs(n) => crate::pave_filler::helpers::weights_bound(face, n)
            .is_ok()
            .then(|| n.aabb()),
    }
}

/// Classify a planar sub-face that is coincident-coplanar with a face of the
/// opposing solid by 2D containment, bypassing the unstable grazing ray-cast.
///
/// When a split sub-face's supporting plane is coincident (coplanar within
/// `tol`, ignoring normal sign) with a planar face of the opposing solid, the
/// sub-face's interior point necessarily lies *on* that opposing face's plane.
/// A cardinal ray-cast from such a point grazes the coincident cap and its wall
/// top-edges and can vote wrongly Inside (and a single interior sample is
/// itself unreliable on a thin corner wedge).
///
/// The override fires only for the *wholly-exterior wedge* signature: the
/// sub-face has at least one vertex strictly outside the opposing region and
/// **no** vertex strictly inside it (every vertex is outside or on the shared
/// boundary) — the clipped-away corner orphan whose only contact with the
/// opposing region is along the shared boundary.
///
/// To stay sound it additionally runs a *depth probe* at the wedge tip: a 2D
/// point outside the opposing face's region is outside the opposing *solid*
/// only when this coincident plane is the local outer boundary there. Stepping
/// off the plane to both sides of the tip and finding the solid absent on both
/// sides confirms the plane is a local boundary → the wedge is exterior
/// ([`FaceClass::Outside`]). If the solid persists on either side (a plane
/// shared with an interior feature, e.g. the honeycomb's stacked caps), the
/// genuinely-inside coincident face is left to the regular classifier.
///
/// Returns `None` when there is no coincident opposing face, the sub-face is
/// not a wholly-exterior wedge, or the depth probe finds the plane is internal.
///
/// # Errors
///
/// Returns [`AlgoError`] on a topology lookup failure.
#[allow(clippy::too_many_arguments)]
pub fn classify_coincident_coplanar(
    topo: &Topology,
    opposing_solid: SolidId,
    geoms: Option<&ray_cast::RayCastGeoms>,
    sub_face_id: brepkit_topology::face::FaceId,
    sub_normal: Vec3,
    sub_d: f64,
    interior: Point3,
    tol: brepkit_math::tolerance::Tolerance,
) -> Result<Option<FaceClass>, AlgoError> {
    let plane_tol = tol.linear.max(1e-7);
    let n_tol = 1e-6_f64;
    // The sub-face's own material region: probes must sample it, not just
    // avoid the opposing region. An annular sub-face's vertex centroid falls
    // in its own hole, and the hole can be genuinely open space (the spacer
    // foot plate's ring around the open foot cavity, #1570) — probing there
    // reads air-air and wrongly declares the buried band Outside.
    let own_region = planar_face_polygons(topo, sub_face_id)?;
    // Only a face in this plane (or its flip) can pass the coincidence test
    // below; the keyed faces come back in the solid's order.
    let faces = match geoms.and_then(|g| g.planar_faces_near_plane(sub_normal, sub_d, plane_tol)) {
        Some(near) => near,
        None => brepkit_topology::explorer::solid_faces(topo, opposing_solid)?,
    };
    for fid in faces {
        let face = topo.face(fid)?;
        let FaceSurface::Plane {
            normal: fn_raw,
            d: fd_raw,
        } = face.surface()
        else {
            continue;
        };
        // The stored (normal, d) define the plane regardless of face
        // orientation; coincidence is sign-agnostic.
        let fnv = *fn_raw;
        let coplanar_same =
            (fnv - sub_normal).length() < n_tol && (fd_raw - sub_d).abs() < plane_tol;
        let coplanar_flip =
            (fnv + sub_normal).length() < n_tol && (fd_raw + sub_d).abs() < plane_tol;
        if !(coplanar_same || coplanar_flip) {
            continue;
        }
        let Some((outer, holes, region_normal)) = planar_face_polygons(topo, fid)? else {
            continue;
        };
        let Some(sub_verts) = sub_face_outer_vertices(topo, sub_face_id)? else {
            return Ok(None);
        };

        // Classify each sub-face vertex against the opposing region with a
        // boundary band: a vertex on the shared boundary (within `plane_tol`)
        // is neither strictly inside nor strictly outside. Track the deepest
        // strictly-outside vertex (farthest from the opposing boundary) — that
        // is the wedge tip, the most reliable place to probe.
        let mut any_strictly_inside = false;
        let mut deepest_outside: Option<(f64, Point3)> = None;
        for &v in &sub_verts {
            let dist = dist_to_polygon_boundary(v, &outer, &region_normal);
            if dist <= plane_tol {
                continue;
            }
            if point_in_planar_region(v, &outer, &holes, &region_normal) {
                any_strictly_inside = true;
            } else if deepest_outside.is_none_or(|(d, _)| dist > d) {
                deepest_outside = Some((dist, v));
            }
        }

        // Wholly-exterior wedge: outside-or-on everywhere, with real exterior
        // extent. A straddler (any strictly-inside vertex) is deferred.
        let Some((depth, tip)) = deepest_outside else {
            return Ok(None);
        };
        if any_strictly_inside {
            return Ok(None);
        }

        // Depth probe: a 2D point outside the opposing face's region is outside
        // the opposing *solid* only if this coincident plane is the local outer
        // boundary there — i.e. stepping off the plane to *both* sides leaves
        // the solid. (A plane shared with an interior feature, e.g. the
        // honeycomb's stacked caps, has solid on one side → defer to ray-cast,
        // which correctly keeps the genuinely-inside coincident face.)
        //
        // The wedge tip sits at the sub-face's outermost corner, which lies on
        // the shared walls — ray-cast grazes there. Nudge the probe location
        // off the tip toward the wedge centroid so it clears the walls, while
        // keeping it strictly outside the opposing 2D region.
        let nlen = region_normal.length();
        if nlen < 1e-12 {
            return Ok(None);
        }
        let np = region_normal * (1.0 / nlen);
        let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
        for &v in &sub_verts {
            cx += v.x();
            cy += v.y();
            cz += v.z();
        }
        let inv = 1.0 / sub_verts.len() as f64;
        let centroid = Point3::new(cx * inv, cy * inv, cz * inv);
        let probe = (100.0 * plane_tol).max(1e-3);

        // Candidate probe locations along tip → centroid. The centroid fractions
        // cover the wedge from rim to interior (a partially-internal coincident
        // plane can persist at either end — the honeycomb's stacked cap persists
        // near the RIM); the small ABSOLUTE nudges scaled to the wedge's own
        // outside-extent `depth` stay near the tip inside the band and are the
        // ONLY valid probes on a thin annulus (a ~1.2mm lip on a ~125mm face),
        // where every centroid fraction jumps clear across the band into the hole
        // (the opposing 2D region) and is rejected — without them the band face
        // found no valid probe and was dropped.
        let mut candidates: Vec<Point3> = Vec::with_capacity(7);
        // The sub-face's sampled interior point is the one probe guaranteed
        // to lie on its own material — for an annulus it is the only one.
        candidates.push(interior);
        for frac in [0.25_f64, 0.4, 0.55] {
            candidates.push(tip + (centroid - tip) * frac);
        }
        let dir = centroid - tip;
        let dl = dir.length();
        if dl > 1e-12 {
            let dir_unit = dir * (1.0 / dl);
            for scale in [0.5_f64, 0.25, 0.1] {
                candidates.push(tip + dir_unit * (depth * scale).min(0.9 * dl));
            }
        }

        // Decide from ALL valid probes, order-independently: if ANY strictly-
        // outside probe finds the opposing solid persisting on a side, the plane
        // is internal there → defer (keep). Only when at least one probe is valid
        // and NONE show persistence is the plane a genuine local outer boundary →
        // Outside. (A first-valid-wins scan was order-fragile: it could accept a
        // both-sides-empty rim probe before reaching the honeycomb cap's interior
        // persistence, or vice-versa.)
        let mut any_valid = false;
        for probe_xy in candidates {
            // Must still be strictly outside the opposing region and clear of
            // its boundary, else the probe is meaningless.
            if point_in_planar_region(probe_xy, &outer, &holes, &region_normal)
                || dist_to_polygon_boundary(probe_xy, &outer, &region_normal) <= probe
            {
                continue;
            }
            // And it must sample the sub-face's OWN material: a probe in the
            // sub-face's hole says nothing about the face itself.
            if let Some((own_outer, own_holes, own_normal)) = &own_region
                && !point_in_planar_region(probe_xy, own_outer, own_holes, own_normal)
            {
                continue;
            }
            any_valid = true;
            let probe_a = probe_xy + np * probe;
            let probe_b = probe_xy - np * probe;
            let (av, bv) = match geoms {
                Some(g) => (
                    ray_cast::ray_cast_inside_votes_cached(g, probe_a)?,
                    ray_cast::ray_cast_inside_votes_cached(g, probe_b)?,
                ),
                None => (
                    ray_cast_inside_votes(topo, opposing_solid, probe_a)?,
                    ray_cast_inside_votes(topo, opposing_solid, probe_b)?,
                ),
            };
            if std::env::var("BK_COP").is_ok() {
                log::debug!(
                    "COP sub={sub_face_id:?} vs {fid:?}: tip=({:.3},{:.3},{:.3}) depth={depth:.3} probe=({:.3},{:.3},{:.3}) av={av} bv={bv}",
                    tip.x(),
                    tip.y(),
                    tip.z(),
                    probe_xy.x(),
                    probe_xy.y(),
                    probe_xy.z()
                );
            }
            if av >= 2 || bv >= 2 {
                // Solid persists on a side: internal plane → keep (defer).
                return Ok(None);
            }
        }
        if std::env::var("BK_COP").is_ok() {
            log::debug!(
                "COP sub={sub_face_id:?} vs {fid:?}: any_valid={any_valid} -> {:?}",
                any_valid.then_some(FaceClass::Outside)
            );
        }
        return Ok(any_valid.then_some(FaceClass::Outside));
    }
    Ok(None)
}

/// Minimum distance from `p` to the closed polyline `poly` (edges + wrap).
fn dist_to_polygon_boundary(p: Point3, poly: &[Point3], _normal: &Vec3) -> f64 {
    let n = poly.len();
    if n < 2 {
        return f64::INFINITY;
    }
    let mut best = f64::INFINITY;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ab = b - a;
        let len2 = ab.dot(ab);
        let t = if len2 > 1e-18 {
            ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = a + ab * t;
        best = best.min((p - proj).length());
    }
    best
}

/// Collect a planar sub-face's outer-wire vertices (3D), de-duplicated.
fn sub_face_outer_vertices(
    topo: &Topology,
    face_id: brepkit_topology::face::FaceId,
) -> Result<Option<Vec<Point3>>, AlgoError> {
    let face = topo.face(face_id)?;
    let wire = topo.wire(face.outer_wire())?;
    let mut verts = Vec::new();
    for oe in wire.edges() {
        let e = topo.edge(oe.edge())?;
        verts.push(topo.vertex(e.start())?.point());
        verts.push(topo.vertex(e.end())?.point());
    }
    if verts.len() < 3 {
        return Ok(None);
    }
    Ok(Some(verts))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use brepkit_math::curves::Circle3D;
    use brepkit_math::surfaces::{CylindricalSurface, SphericalSurface, ToroidalSurface};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::Face;
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// A round wall whose seam stands a little off the x axis, and a ball's
    /// cap about that axis: the wall's widest ruling and the cap's middle
    /// stand past every sample of their rims.
    #[test]
    fn a_curved_faces_farthest_points_are_on_the_boundary() {
        let mut topo = Topology::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let up = Vec3::new(0.0, 0.0, 1.0);
        let seam = Vec3::new(3.1_f64.cos(), 3.1_f64.sin(), 0.0);
        let rim = |topo: &mut Topology, z: f64| {
            let circle = Circle3D::new_with_ref(origin + up * z, up, 2.0, seam).unwrap();
            let v = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
            let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)));
            (v, edge)
        };
        let (low, low_rim) = rim(&mut topo, 0.0);
        let (high, high_rim) = rim(&mut topo, 5.0);
        let side = topo.add_edge(Edge::new(low, high, EdgeCurve::Line));
        let wall = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low_rim, true),
                    OrientedEdge::new(side, true),
                    OrientedEdge::new(high_rim, false),
                    OrientedEdge::new(side, false),
                ],
                true,
            )
            .unwrap(),
        );
        let side_on = Vec3::new(1.0, 0.0, 0.0);
        let circle = Circle3D::new(origin + side_on, side_on, 3.0_f64.sqrt()).unwrap();
        let v = topo.add_vertex(Vertex::new(circle.evaluate(0.0), 1e-7));
        let edge = topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle)));
        let cap = topo.add_wire(Wire::new(vec![OrientedEdge::new(edge, true)], true).unwrap());
        let cylinder = CylindricalSurface::new(origin, up, 2.0).unwrap();
        let ball = SphericalSurface::new(origin, 2.0).unwrap();
        for (wire, surface, on, off) in [
            (
                wall,
                FaceSurface::Cylinder(cylinder),
                Point3::new(-2.0, 0.0, 2.5),
                Point3::new(-2.0, 0.0, 5.5),
            ),
            (
                cap,
                FaceSurface::Sphere(ball),
                Point3::new(2.0, 0.0, 0.0),
                Point3::new(-2.0, 0.0, 0.0),
            ),
        ] {
            let face = topo.add_face(Face::new(wire, vec![], surface));
            let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
            let solid = topo.add_solid(Solid::new(shell, vec![]));
            let probe = BoundaryProbe::new(&topo, solid).unwrap();
            assert!(probe.point_on_boundary(on, 1e-7), "{on:?}");
            assert!(!probe.point_on_boundary(off, 1e-7), "{off:?}");
        }
    }

    /// A torus patch spanning u 0.2 to 0.8 and v 0.1 to 5.9, the long way
    /// round its tube, with its v = 0.1 rim split in two: its loop holds its
    /// own points near both ends of its v span and none past them.
    #[test]
    fn a_wide_torus_patch_holds_its_points_at_both_ends() {
        let mut topo = Topology::new();
        let torus = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0).unwrap();
        let at = |u: f64, v: f64| torus.evaluate(u, v);
        let mut vertex = |u: f64, v: f64| topo.add_vertex(Vertex::new(at(u, v), 1e-7));
        let (a, b, c) = (vertex(0.2, 0.1), vertex(0.5, 0.1), vertex(0.8, 0.1));
        let (d, e) = (vertex(0.8, 5.9), vertex(0.2, 5.9));
        let parallel = |v: f64| {
            let z = v.sin();
            Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, z),
                Vec3::new(0.0, 0.0, 1.0),
                3.0 + v.cos(),
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap()
        };
        let meridian = |u: f64| {
            Circle3D::new_with_ref(
                Point3::new(3.0 * u.cos(), 3.0 * u.sin(), 0.0),
                Vec3::new(u.sin(), -u.cos(), 0.0),
                1.0,
                Vec3::new(u.cos(), u.sin(), 0.0),
            )
            .unwrap()
        };
        // Each arc runs anticlockwise about its normal from start to end.
        for (circle, p, q) in [
            (parallel(0.1), at(0.2, 0.1), at(0.8, 0.1)),
            (parallel(5.9), at(0.2, 5.9), at(0.8, 5.9)),
            (meridian(0.8), at(0.8, 0.1), at(0.8, 5.9)),
            (meridian(0.2), at(0.2, 0.1), at(0.2, 5.9)),
        ] {
            let (t0, t1) = EdgeCurve::Circle(circle.clone()).domain_with_endpoints(p, q);
            assert!((circle.evaluate(t0) - p).length() < 1e-9);
            assert!((circle.evaluate(t1) - q).length() < 1e-9);
        }
        let ab = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(parallel(0.1))));
        let bc = topo.add_edge(Edge::new(b, c, EdgeCurve::Circle(parallel(0.1))));
        let cd = topo.add_edge(Edge::new(c, d, EdgeCurve::Circle(meridian(0.8))));
        let ed = topo.add_edge(Edge::new(e, d, EdgeCurve::Circle(parallel(5.9))));
        let ae = topo.add_edge(Edge::new(a, e, EdgeCurve::Circle(meridian(0.2))));
        let wire = Wire::new(
            vec![
                OrientedEdge::new(ab, true),
                OrientedEdge::new(bc, true),
                OrientedEdge::new(cd, true),
                OrientedEdge::new(ed, false),
                OrientedEdge::new(ae, false),
            ],
            true,
        )
        .unwrap();
        let wid = topo.add_wire(wire);
        let face = topo.add_face(Face::new(wid, vec![], FaceSurface::Torus(torus.clone())));
        let loops = FaceLoops2d::new(&topo, face).unwrap();
        let holds = |u: f64, v: f64| loops.to_uv(at(u, v)).is_some_and(|q| loops.contains(q));
        assert!(holds(0.5, 5.8));
        assert!(holds(0.5, 0.2));
        assert!(holds(0.5, 3.0));
        assert!(!holds(0.5, 6.1));
        assert!(!holds(0.9, 3.0));
    }

    /// A patch 5e-8 across in `v`: the far side lies nearer the near side
    /// than a linear tolerance, and Newton from the near side must still
    /// cross to it.
    #[test]
    fn a_point_closer_to_the_sample_before_than_tolerance_gets_its_own_parameters() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        let thin = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![Point3::new(0.0, 0.0, 0.0), Point3::new(0.0, 5e-8, 0.0)],
                vec![Point3::new(1.0, 0.0, 0.0), Point3::new(1.0, 5e-8, 0.0)],
            ],
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        )
        .unwrap();
        let surface = FaceSurface::Nurbs(thin);
        let mut last = None;
        let near = project_following(&surface, Point3::new(0.5, 0.0, 0.0), &mut last).unwrap();
        let far = project_following(&surface, Point3::new(0.5, 5e-8, 0.0), &mut last).unwrap();
        assert!(near.1.abs() < 1e-3, "near side at v = {}", near.1);
        assert!((far.1 - 1.0).abs() < 1e-3, "far side at v = {}", far.1);
    }
}
