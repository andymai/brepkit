//! Ray-cast point-in-solid classification (canonical implementation).
//!
//! Shoots rays from a sample point and counts boundary crossings
//! to determine inside/outside status.
//!
//! NOTE: `operations/boolean/classify.rs` contains a duplicate of this
//! logic. Bug fixes should be applied here first; the operations copy
//! will be deleted during the GFA step 5 switchover.

use brepkit_math::madd::Madd;
use brepkit_math::predicates::point_in_polygon;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;
use std::f64::consts::TAU;

use crate::builder::FaceClass;
use crate::error::AlgoError;

/// Per-face geometry used for ray crossing tests.
enum FaceGeom {
    /// A NURBS face that is a profile curve moved along a fixed vector. A
    /// hit on the surface lies on the face when the face is the whole patch
    /// (`trim` `None`), else when its wires hold it.
    Extrusion {
        profile: brepkit_math::nurbs::curve::NurbsCurve,
        along: Vec3,
        trim: Option<ExtrusionTrim>,
        samples: Box<ProfileSamples>,
    },
    /// Any other open NURBS face, crossed where the ray meets its surface,
    /// found through the surface's Bezier patches, and on the face when its
    /// wires hold the hit. A flat polygon through its boundary stands where
    /// a bulging face does not.
    Nurbs {
        surface: std::sync::Arc<brepkit_math::nurbs::intersection::RaySurface>,
        trim: NurbsTrim,
    },
    /// A NURBS face the variant above declines (a closed one too), read on
    /// its own surface: the ray's hits on the patch, found knot span by knot
    /// span, kept where the face's wires hold them. A flat polygon through
    /// the wires of a curved patch (a lofted wall bulging between its rims)
    /// stands where the patch does not.
    NurbsSpans(Box<SpanTrim>),
    /// A planar (or planar-approximated) face: boundary polygon, hole
    /// polygons, and the supporting plane.
    Planar {
        verts: Vec<Point3>,
        holes: Vec<Vec<Point3>>,
        /// Holes whose wire is circular, kept ANALYTIC (center, radius): a
        /// chord-sampled hole polygon under-covers the true circle by its
        /// sagitta, and a ray passing through that band counts a phantom
        /// crossing while reading clean (the circleinsert pocket-mouth
        /// sample: a hit 0.03 inside the r=10 pocket rim, sagitta ~0.09).
        circle_holes: Vec<(Point3, f64)>,
        /// The regions between the outer wire's curved edges and their chords
        /// (`verts` runs along the chords), and the same for each of
        /// `holes`: a chord-sampled edge misses a hit by its sagitta.
        arcs: Vec<Segment>,
        hole_arcs: Vec<Vec<Segment>>,
        normal: Vec3,
        d: f64,
    },
    /// A full-period cylindrical face (e.g. a bore lateral). Crossings are
    /// computed analytically — a flat polygon approximation counts one
    /// crossing where the real surface has two, flipping the parity.
    ///
    /// `hole_bands` are full-circumference v-ranges carved out of the lateral
    /// (a flush-cap interaction can leave such a holed lateral). A crossing
    /// whose axial parameter falls inside a hole band is excluded.
    Cylinder {
        surface: brepkit_math::surfaces::CylindricalSurface,
        v_min: f64,
        v_max: f64,
        hole_bands: Vec<(f64, f64)>,
        /// For a partial-arc patch (e.g. a rounded-rect corner quarter), the
        /// angular range NOT covered by the face — a crossing whose `u`
        /// (circumferential parameter) falls in this gap is off the patch and
        /// excluded. `None` for a full-period lateral.
        u_gap: Option<(f64, f64)>,
        /// The face's wires, for a face the range, bands and gap cannot
        /// describe; it replaces them when present.
        trim: Option<UvTrim>,
    },
    /// A conical face without inner wires, full-period or partial-arc.
    /// Crossings come from the ray/double-cone quadratic filtered to the
    /// face's slant range (`v` = distance from apex along the generator,
    /// which also rejects mirror-nappe hits) and angular patch. The flat
    /// polygon fallback mis-counts crossings against a strongly curved
    /// tapered corner patch, flipping the parity for nearby points.
    Cone {
        surface: brepkit_math::surfaces::ConicalSurface,
        v_min: f64,
        v_max: f64,
        u_gap: Option<(f64, f64)>,
        /// As for [`FaceGeom::Cylinder`].
        trim: Option<UvTrim>,
    },
    /// A toroidal face covering the full major (u) revolution: either the
    /// whole torus (degenerate fundamental-polygon boundary — previously
    /// dropped from parity counting entirely) or a tube-angle band bounded
    /// by full rim circles. Crossings come from the residual-verified
    /// ray/torus quartic in `brepkit_math`, filtered to the tube-angle band.
    /// The flat polygon fallback mis-counts against the doubly-curved
    /// surface (up to four real crossings per ray).
    Torus {
        surface: brepkit_math::surfaces::ToroidalSurface,
        /// Tube-angle band as `(v_start, span)` with `span` in `(0, TAU)`,
        /// membership tested periodically from `v_start`. `None` = the full
        /// tube (whole torus).
        v_band: Option<(f64, f64)>,
        /// Ring-angle band, likewise: a partial revolution's tube between
        /// its two end circles. `None` = the whole ring.
        u_band: Option<(f64, f64)>,
    },
    /// A toroidal face covering part of the major revolution (a fillet's
    /// corner), read against its own wires in `(u, v)` with `v` measured from
    /// `v_mid`, the middle of the face's tube angles, so it never wraps across
    /// the face. A flat polygon through its rim stands where the curved patch
    /// does not and counts crossings the patch never makes.
    TorusTrim {
        surface: brepkit_math::surfaces::ToroidalSurface,
        trim: UvTrim,
        v_mid: f64,
        /// The face is the whole ring less the regions its wires bound: its
        /// outer wire runs only the ring's seam placeholders, at one point.
        holes_only: bool,
    },
    /// A spherical face whose loops each bound a region of the sphere cut out
    /// by planes. Crossings come from the ray/sphere quadratic, kept when the
    /// hit lies on every loop's side. The flat polygon fallback stands the
    /// patch in by the polygon through its boundary, which misreads every
    /// point between the two (an octant's corner region).
    Sphere {
        surface: brepkit_math::surfaces::SphericalSurface,
        loops: Vec<SphereLoop>,
    },
    /// A spherical face that planes do not bound (a hemisphere less a
    /// quarter), read in `(u, v)` about an axis whose poles lie clear of its
    /// wires by a [`UvTrim`]. A primitive's equator chords stand for the
    /// great-circle arcs they project to.
    SphereTrim {
        surface: brepkit_math::surfaces::SphericalSurface,
        frame: SphereFrame,
        trim: UvTrim,
        /// The ray's direction along `v`, away from a pole the face holds.
        away: f64,
        /// The face holds both poles, so the ray also crosses it at the pole
        /// it runs toward.
        beyond: bool,
    },
}

/// The region between an arc of a circle in a plane face's plane and its
/// chord, or the whole disc of a closed circle. A wire's crossing parity is
/// its chord polygon's XOR each of these, whichever way the arcs bulge.
#[derive(Debug, Clone, Copy)]
struct ArcSegment {
    center: Point3,
    radius: f64,
    /// A point of the chord, and the direction across it toward the arc
    /// (zero for a whole disc).
    a: Point3,
    toward: Vec3,
}

impl ArcSegment {
    /// The segment between the arc from `a` to `b` through `mid` and its chord.
    fn new(center: Point3, radius: f64, a: Point3, b: Point3, mid: Point3) -> Self {
        let chord = b - a;
        let off = mid - a;
        let along = off.dot(chord) / chord.dot(chord).max(f64::MIN_POSITIVE);
        Self {
            center,
            radius,
            a,
            toward: off - chord * along,
        }
    }

    fn disc(center: Point3, radius: f64) -> Self {
        Self {
            center,
            radius,
            a: center,
            toward: Vec3::new(0.0, 0.0, 0.0),
        }
    }

    fn beyond_chord(&self, p: Point3) -> f64 {
        if self.toward.length_squared() == 0.0 {
            1.0
        } else {
            (p - self.a).dot(self.toward)
        }
    }

    fn contains(&self, p: Point3) -> bool {
        (p - self.center).length() < self.radius && self.beyond_chord(p) > 0.0
    }

    fn grazes(&self, p: Point3, near: f64) -> bool {
        ((p - self.center).length() - self.radius).abs() <= near && self.beyond_chord(p) >= 0.0
    }
}

/// A region a plane face's wire is read against beyond its chord polygon:
/// a circular segment, or the region between another curved edge and its
/// chord.
#[derive(Debug, Clone)]
enum Segment {
    Arc(ArcSegment),
    Curve(Box<CurvePiece>),
}

impl Segment {
    fn contains(&self, p: Point3) -> bool {
        match self {
            Self::Arc(a) => a.contains(p),
            Self::Curve(c) => c.contains(p),
        }
    }

    fn grazes(&self, p: Point3, near: f64) -> bool {
        match self {
            Self::Arc(a) => a.grazes(p, near),
            Self::Curve(c) => c.grazes(p, near),
        }
    }
}

/// The region between a plane face's curved edge that is not a circle (a
/// conic section, a marched curve) and its chord, or the region a closed one
/// bounds, read by the parity of an in-plane ray's crossings with the edge
/// and its chord; each crossing with the edge is solved on its curve.
#[derive(Debug, Clone)]
struct CurvePiece {
    curve: brepkit_topology::edge::EdgeCurve,
    start: Point3,
    end: Point3,
    frame: brepkit_math::frame::Frame3,
    /// `(t, x, y)` along the edge in the face's plane.
    samples: Vec<(f64, f64, f64)>,
    closed: bool,
}

impl CurvePiece {
    fn new(
        curve: &brepkit_topology::edge::EdgeCurve,
        start: Point3,
        end: Point3,
        normal: Vec3,
    ) -> Option<Self> {
        let frame = brepkit_math::frame::Frame3::from_normal(start, normal).ok()?;
        let closed = (start - end).length() < 1e-9;
        let (t0, t1) = curve.domain_with_endpoints(start, end);
        let pieces: u32 = if closed { 64 } else { 32 };
        let mut samples: Vec<(f64, f64, f64)> = (0..=pieces)
            .map(|k| {
                let t = (t1 - t0).madd(f64::from(k) / f64::from(pieces), t0);
                let q = rim_flat(&frame, curve.evaluate_with_endpoints(t, start, end));
                (t, q.x(), q.y())
            })
            .collect();
        let last = samples.len() - 1;
        if closed {
            (samples[last].1, samples[last].2) = (samples[0].1, samples[0].2);
        } else {
            // The ends sit on the vertices, where the chord meets them; the
            // curve's span may run from its end vertex back.
            let first = curve.evaluate_with_endpoints(t0, start, end);
            let (a, b) = if (first - start).length() <= (first - end).length() {
                (start, end)
            } else {
                (end, start)
            };
            let (qa, qb) = (rim_flat(&frame, a), rim_flat(&frame, b));
            (samples[0].1, samples[0].2) = (qa.x(), qa.y());
            (samples[last].1, samples[last].2) = (qb.x(), qb.y());
        }
        Some(Self {
            curve: curve.clone(),
            start,
            end,
            frame,
            samples,
            closed,
        })
    }

    fn contains(&self, p: Point3) -> bool {
        let q = rim_flat(&self.frame, p);
        let crosses = |a: (f64, f64, f64), b: (f64, f64, f64)| (a.2 > q.y()) != (b.2 > q.y());
        let mut odd = false;
        for w in self.samples.windows(2) {
            if crosses(w[0], w[1]) && self.x_at(w[0], w[1], q.y()) > q.x() {
                odd = !odd;
            }
        }
        if !self.closed
            && let (Some(&a), Some(&b)) = (self.samples.last(), self.samples.first())
            && crosses(a, b)
        {
            let x = (b.1 - a.1).madd((q.y() - a.2) / (b.2 - a.2), a.1);
            if x > q.x() {
                odd = !odd;
            }
        }
        odd
    }

    fn grazes(&self, p: Point3, near: f64) -> bool {
        let q = rim_flat(&self.frame, p);
        self.samples.windows(2).any(|w| {
            let (ax, ay, bx, by) = (w[0].1, w[0].2, w[1].1, w[1].2);
            let (sx, sy, px, py) = (bx - ax, by - ay, q.x() - ax, q.y() - ay);
            let len2 = sx.madd(sx, sy * sy);
            let s = if len2 > 0.0 {
                (px.madd(sx, py * sy) / len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            sx.madd(-s, px).hypot(sy.madd(-s, py)) <= near
        })
    }

    /// The `x` where the edge between samples `a` and `b`, on either side of
    /// `y`, reaches it, found on the curve by regula falsi with the Illinois
    /// step.
    fn x_at(&self, a: (f64, f64, f64), b: (f64, f64, f64), y: f64) -> f64 {
        let (mut t_lo, mut g_lo, mut x_lo) = (a.0, a.2 - y, a.1);
        let (mut t_hi, mut g_hi, mut x_hi) = (b.0, b.2 - y, b.1);
        if g_lo == 0.0 {
            return x_lo;
        }
        if g_hi == 0.0 {
            return x_hi;
        }
        let mut side = 0_i8;
        for _ in 0..64 {
            let t = (t_lo * g_hi - t_hi * g_lo) / (g_hi - g_lo);
            let q = rim_flat(
                &self.frame,
                self.curve.evaluate_with_endpoints(t, self.start, self.end),
            );
            let g = q.y() - y;
            if g.abs() <= 1e-14 * (1.0 + y.abs())
                || (t_hi - t_lo).abs() <= 1e-15 * t_lo.abs().max(1.0)
            {
                return q.x();
            }
            if (g < 0.0) == (g_lo < 0.0) {
                (t_lo, g_lo, x_lo) = (t, g, q.x());
                if side == -1 {
                    g_hi *= 0.5;
                }
                side = -1;
            } else {
                (t_hi, g_hi, x_hi) = (t, g, q.x());
                if side == 1 {
                    g_lo *= 0.5;
                }
                side = 1;
            }
        }
        (x_hi - x_lo).madd(g_lo / (g_lo - g_hi), x_lo)
    }
}

/// One loop of a spherical face as the region it leaves on its left about the
/// sphere's outward normal.
enum SphereLoop {
    /// The half-spaces the region lies in: the side each boundary plane
    /// leaves on the loop's left. A loop in one plane is one half-space; a
    /// loop of arcs in several planes bounds either their intersection (a
    /// convex patch) or, running the other way around it, its complement
    /// (`any`: a convex hole).
    HalfSpaces {
        /// `(point on the plane, normal toward the region)`.
        planes: Vec<(Point3, Vec3)>,
        any: bool,
    },
    /// A hole whose rim is neither in one plane nor made of circle arcs (a
    /// bore's rim off the ball's centre), lying within the open hemisphere
    /// about `frame.z` (the frame sits at the sphere's centre): a hemisphere
    /// is a graph over its base plane, so the hole is the part of it whose
    /// projection along `frame.z` falls within the rim's (`flat`).
    Rim {
        frame: brepkit_math::frame::Frame3,
        flat: Vec<Point2>,
    },
}

impl SphereLoop {
    fn admits(&self, p: Point3, slack: f64) -> bool {
        match self {
            Self::HalfSpaces { planes, any } => {
                let inside = |&(c, n): &(Point3, Vec3)| (p - c).dot(n) >= -slack;
                if *any {
                    planes.iter().any(inside)
                } else {
                    planes.iter().all(inside)
                }
            }
            // Within `slack` of the rim on its own side counts as outside the
            // hole, as a plane's half-space admits a point within `slack`.
            Self::Rim { frame, flat } => {
                (p - frame.origin).dot(frame.z) <= 0.0
                    || !point_in_polygon(rim_flat(frame, p), flat)
                    || (slack > 0.0 && self.borders(p, slack))
            }
        }
    }

    /// Whether `p` lies within `near` of the loop's own boundary: for arcs, on
    /// one of their planes and on the arc's side of each other plane; for a
    /// rim, on the rim's hemisphere. [`Self::grazes`] reads the whole of each
    /// plane, and a rim's projection from both hemispheres.
    fn borders(&self, p: Point3, near: f64) -> bool {
        match self {
            Self::HalfSpaces { planes, any } => planes.iter().enumerate().any(|(i, &(c, n))| {
                (p - c).dot(n).abs() <= near
                    && planes.iter().enumerate().all(|(j, &(cj, nj))| {
                        let side = (p - cj).dot(nj);
                        // A hole's arcs bound the part the planes keep out.
                        j == i || if *any { side <= near } else { side >= -near }
                    })
            }),
            Self::Rim { frame, .. } => {
                (p - frame.origin).dot(frame.z) >= -near && self.grazes(p, near)
            }
        }
    }

    /// Whether `p` lies within `near` of the loop's boundary.
    fn grazes(&self, p: Point3, near: f64) -> bool {
        match self {
            Self::HalfSpaces { planes, .. } => {
                planes.iter().any(|&(c, n)| (p - c).dot(n).abs() <= near)
            }
            Self::Rim { frame, flat } => {
                let q = rim_flat(frame, p);
                flat.iter().zip(flat.iter().cycle().skip(1)).any(|(a, b)| {
                    let (ab, aq) = (*b - *a, q - *a);
                    let t = (aq.dot(ab) / ab.dot(ab).max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
                    (aq - ab * t).length() <= near
                })
            }
        }
    }
}

/// `p` projected along a rim frame's axis onto its base plane.
fn rim_flat(frame: &brepkit_math::frame::Frame3, p: Point3) -> Point2 {
    let d = p - frame.origin;
    Point2::new(d.dot(frame.x), d.dot(frame.y))
}

/// Classify a point by ray casting against the solid's faces.
///
/// Shoots 3 cardinal rays and uses majority vote; when all three cardinal
/// rays graze degenerate structure the vote is re-cast with 3 fixed
/// generic-direction rays (see `votes_from_geoms`). A point is inside if 2+
/// rays of the deciding triple report an odd crossing count.
///
/// # Errors
///
/// Returns [`AlgoError::ClassificationFailed`] if classification is
/// indeterminate after multiple ray directions.
pub fn classify_ray_cast(
    topo: &Topology,
    solid: SolidId,
    point: Point3,
) -> Result<FaceClass, AlgoError> {
    let inside_votes = ray_cast_inside_votes(topo, solid, point)?;
    if inside_votes >= 2 {
        Ok(FaceClass::Inside)
    } else {
        Ok(FaceClass::Outside)
    }
}

/// Number of rays (of three) reporting an odd crossing count.
///
/// A point is classified inside when 2+ of the three rays agree; the raw count
/// distinguishes a confident 3-vote verdict from a grazing 2-vote tie.
///
/// # Errors
///
/// Returns [`AlgoError::ClassificationFailed`] if no face geometry is collected.
pub fn ray_cast_inside_votes(
    topo: &Topology,
    solid: SolidId,
    point: Point3,
) -> Result<u8, AlgoError> {
    let face_data = collect_face_geoms(topo, solid)?;
    votes_from_geoms(&face_data, None, point)
}

/// Pre-collected ray-cast geometry for a solid, built once and reused across
/// many point classifications.
///
/// Collecting the geometry samples every face's wire into a polygon (and chains
/// the polylines), which is the dominant cost of a single classification. When
/// classifying many points against the same solid — every sub-face of a boolean
/// against the opposing solid — rebuilding it per point is O(faces) × O(points).
/// Building it once turns that into a single O(faces) pass.
pub struct RayCastGeoms {
    faces: Vec<FaceGeom>,
    /// The solid's closed-form classifier, built once with the geometry
    /// (its convexity guard walks every vertex, too much per point).
    analytic: Option<super::analytic::AnalyticClassifier>,
    /// Which faces a ray can meet, for a solid with many faces.
    index: Option<GeomIndex>,
    /// A solid with many faces' planar faces by plane; `None` otherwise.
    planar_by_offset: Option<PlanarFaces>,
}

/// A solid's planar faces keyed by plane: `d` along the normal turned so its
/// first component past one half in size is positive, which a plane and its
/// flip share. Faces whose normal has a component too near one half for that
/// to be stable are kept apart and returned for every plane.
struct PlanarFaces {
    /// `(key, position in the solid's faces, face)`, sorted by key.
    keyed: Vec<(f64, usize, brepkit_topology::face::FaceId)>,
    unkeyed: Vec<(usize, brepkit_topology::face::FaceId)>,
}

/// The sign that turns `normal` to its canonical orientation, or `None` when
/// a component lies too near one half in size to read it stably.
fn plane_turn(normal: Vec3) -> Option<f64> {
    let c = [normal.x(), normal.y(), normal.z()];
    if c.iter()
        .any(|v| !v.is_finite() || (v.abs() - 0.5).abs() <= 1e-5)
    {
        return None;
    }
    c.iter().find(|v| v.abs() > 0.5).map(|v| v.signum())
}

impl RayCastGeoms {
    /// Collect the ray-cast geometry for `solid` once.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if a topology lookup fails.
    pub fn new(topo: &Topology, solid: SolidId) -> Result<Self, AlgoError> {
        let face_ids = brepkit_topology::explorer::solid_faces(topo, solid)?;
        let faces = collect_geoms_of(topo, &face_ids)?;
        let planar_by_offset = if face_ids.len() >= GEOM_INDEX_MIN {
            let mut planar = PlanarFaces {
                keyed: Vec::new(),
                unkeyed: Vec::new(),
            };
            for (pos, &fid) in face_ids.iter().enumerate() {
                if let brepkit_topology::face::FaceSurface::Plane { normal, d } =
                    topo.face(fid)?.surface()
                {
                    match plane_turn(*normal) {
                        Some(turn) => planar.keyed.push((d * turn, pos, fid)),
                        None => planar.unkeyed.push((pos, fid)),
                    }
                }
            }
            planar.keyed.sort_by(|a, b| a.0.total_cmp(&b.0));
            Some(planar)
        } else {
            None
        };
        Ok(Self {
            index: GeomIndex::new(&faces),
            faces,
            analytic: super::analytic::try_build_analytic_classifier(topo, solid),
            planar_by_offset,
        })
    }

    /// Collect the ray-cast geometry for a closed set of faces that need not
    /// make a solid (one piece of a solid's shell), with no closed-form
    /// classifier.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if a topology lookup fails.
    pub fn of_faces(
        topo: &Topology,
        faces: &[brepkit_topology::face::FaceId],
    ) -> Result<Self, AlgoError> {
        let faces = collect_geoms_of(topo, faces)?;
        Ok(Self {
            index: GeomIndex::new(&faces),
            faces,
            analytic: None,
            planar_by_offset: None,
        })
    }

    /// The solid's closed-form classifier, if it has one.
    #[must_use]
    pub const fn analytic(&self) -> Option<&super::analytic::AnalyticClassifier> {
        self.analytic.as_ref()
    }

    /// The solid's planar faces that may lie in the plane `normal · p = d`,
    /// its flip included: every face whose normal is within 1e-6 of
    /// `±normal` and whose offset is within `tol` of the matching `±d`, and
    /// possibly some others, in the solid's face order. `None` when the solid
    /// has too few faces to key them, or `normal` cannot be keyed.
    pub(crate) fn planar_faces_near_plane(
        &self,
        normal: Vec3,
        d: f64,
        tol: f64,
    ) -> Option<Vec<brepkit_topology::face::FaceId>> {
        let planar = self.planar_by_offset.as_ref()?;
        let at = d * plane_turn(normal)?;
        let slack = tol + 1e-9 * d.abs().max(1.0);
        let from = planar.keyed.partition_point(|e| e.0 < at - slack);
        let mut hits: Vec<(usize, brepkit_topology::face::FaceId)> = planar.keyed[from..]
            .iter()
            .take_while(|e| e.0 <= at + slack)
            .map(|e| (e.1, e.2))
            .chain(planar.unkeyed.iter().copied())
            .collect();
        hits.sort_unstable_by_key(|h| h.0);
        Some(hits.into_iter().map(|h| h.1).collect())
    }

    /// The same geometry read face by face on every ray, as a solid with
    /// few faces is: for tests that hold the index to the full scan.
    #[doc(hidden)]
    #[must_use]
    pub fn without_index(mut self) -> Self {
        self.index = None;
        self.planar_by_offset = None;
        self
    }

    /// Whether rays read an index rather than every face.
    #[doc(hidden)]
    #[must_use]
    pub const fn is_indexed(&self) -> bool {
        self.index.is_some()
    }
}

/// Below this many faces every ray reads every face.
const GEOM_INDEX_MIN: usize = 32;

/// Which faces a ray can meet. Outside its face's box a crossing test counts
/// nothing and reports no graze, with two exceptions kept apart: faces whose
/// test can report a graze anywhere along the ray are read on every ray, and
/// a ray running in a planar face's plane is found through `planes`.
struct GeomIndex {
    bvh: brepkit_math::bvh::Bvh,
    always: Vec<usize>,
    /// Planar faces' offsets, sorted, under each distinct normal.
    planes: Vec<(Vec3, Vec<f64>)>,
}

impl GeomIndex {
    fn new(faces: &[FaceGeom]) -> Option<Self> {
        if faces.len() < GEOM_INDEX_MIN {
            return None;
        }
        let tol = Tolerance::new();
        let mut boxed = Vec::with_capacity(faces.len());
        let mut always = Vec::new();
        let mut planes: Vec<(Vec3, Vec<f64>)> = Vec::new();
        let mut by_normal: std::collections::HashMap<[u64; 3], usize> =
            std::collections::HashMap::new();
        for (i, geom) in faces.iter().enumerate() {
            if let FaceGeom::Planar { normal, d, .. } = geom {
                let key = [
                    normal.x().to_bits(),
                    normal.y().to_bits(),
                    normal.z().to_bits(),
                ];
                let group = *by_normal.entry(key).or_insert_with(|| {
                    planes.push((*normal, Vec::new()));
                    planes.len() - 1
                });
                planes[group].1.push(*d);
            }
            match geom_box(geom, tol) {
                Some(b) => boxed.push((i, b)),
                None => always.push(i),
            }
        }
        for (_, ds) in &mut planes {
            ds.sort_by(f64::total_cmp);
        }
        Some(Self {
            bvh: brepkit_math::bvh::Bvh::build(&boxed),
            always,
            planes,
        })
    }

    /// The faces the line through `origin` along `dir` may meet, ascending.
    fn candidates(&self, origin: Point3, dir: Vec3, out: &mut Vec<usize>) {
        self.bvh.query_line_into(origin, dir, out);
        out.extend_from_slice(&self.always);
        out.sort_unstable();
    }

    /// Whether the ray runs in some planar face's plane, read exactly as
    /// [`ray_face_crossing`] reads it.
    fn runs_in_a_plane(&self, origin: Point3, dir: Vec3, tol: Tolerance) -> bool {
        let near = 10.0 * tol.linear;
        self.planes.iter().any(|(normal, ds)| {
            normal.dot(dir).abs() < tol.angular && {
                let x = dot_normal_point(*normal, origin);
                let slack = near + 1e-9 * x.abs().max(1.0);
                let from = ds.partition_point(|&d| d < x - slack);
                ds[from..]
                    .iter()
                    .take_while(|&&d| d <= x + slack)
                    .any(|&d| (d - x).abs() <= near)
            }
        })
    }
}

/// A box outside which `geom`'s crossing test counts nothing and reports no
/// graze (apart from a ray in a planar face's plane), or `None` when there
/// is none to give.
///
/// A cylinder or cone band lies in the hull of its end circles: a linear
/// function along each ruling peaks at the band's ends, or at the apex,
/// which the hull holds when the band spans it. A trimmed band's ends are
/// read from its wires' curves, which bound it on a ruled surface.
fn geom_box(geom: &FaceGeom, tol: Tolerance) -> Option<brepkit_math::aabb::Aabb3> {
    let near = 10.0 * tol.linear;
    let raw = match geom {
        FaceGeom::Planar {
            verts,
            holes,
            circle_holes,
            arcs,
            hole_arcs,
            normal,
            d,
        } => {
            // A hit counts where it falls in the polygon seen along the
            // normal's largest axis, so the box also holds the polygon carried
            // along that axis onto the plane: a curved face read as a polygon
            // does not lie in its fitted plane.
            let (ax, ay, az) = (normal.x().abs(), normal.y().abs(), normal.z().abs());
            let axis = if az >= ax && az >= ay {
                Vec3::new(0.0, 0.0, 1.0)
            } else if ay >= ax {
                Vec3::new(0.0, 1.0, 0.0)
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let along = normal.dot(axis);
            if along == 0.0 || !along.is_finite() {
                return None;
            }
            let onto = |v: Point3| v + axis * ((d - dot_normal_point(*normal, v)) / along);
            let mut b = finite_box(
                verts
                    .iter()
                    .chain(holes.iter().flatten())
                    .copied()
                    .chain(verts.iter().map(|&v| onto(v))),
            )?;
            for &(c, r) in circle_holes {
                b = b.union(ball_box(c, r)?);
            }
            for seg in arcs.iter().chain(hole_arcs.iter().flatten()) {
                b = b.union(match seg {
                    Segment::Arc(a) => ball_box(a.center, a.radius)?,
                    Segment::Curve(c) => curve_box(&c.curve, c.start, c.end)?,
                });
            }
            b
        }
        FaceGeom::Cylinder {
            surface,
            v_min,
            v_max,
            trim,
            ..
        } => {
            let (axis, origin) = (surface.axis(), surface.origin());
            let (lo, hi) = match trim {
                Some(t) => t.extent_along(axis, origin)?,
                None => (*v_min, *v_max),
            };
            let r = surface.radius();
            ball_box(origin + axis * lo, r)?.union(ball_box(origin + axis * hi, r)?)
        }
        FaceGeom::Cone {
            surface,
            v_min,
            v_max,
            trim,
            ..
        } => {
            // A trimmed face across both nappes reads every hit as a graze.
            if trim.is_some() && *v_min < -near && *v_max > near {
                return None;
            }
            let (sin_a, cos_a) = surface.half_angle().sin_cos();
            let (axis, apex) = (surface.axis(), surface.apex());
            let (lo, hi) = match trim {
                Some(t) => {
                    if sin_a.abs() < 1e-9 {
                        return None;
                    }
                    let (h_lo, h_hi) = t.extent_along(axis, apex)?;
                    let (a, b) = (h_lo / sin_a, h_hi / sin_a);
                    (a.min(b), a.max(b))
                }
                None => (*v_min, *v_max),
            };
            let ring = |v: f64| ball_box(apex + axis * (v * sin_a), v * cos_a);
            ring(lo)?.union(ring(hi)?)
        }
        FaceGeom::Torus { surface, .. } | FaceGeom::TorusTrim { surface, .. } => {
            let b = surface.aabb();
            finite_box([b.min, b.max])?
        }
        FaceGeom::Sphere { surface, .. } | FaceGeom::SphereTrim { surface, .. } => {
            let b = surface.aabb();
            finite_box([b.min, b.max])?
        }
        FaceGeom::Extrusion { .. } | FaceGeom::NurbsSpans(_) => return None,
        FaceGeom::Nurbs { surface, .. } => {
            let b = surface.surface().aabb();
            finite_box([b.min, b.max])?
        }
    };
    let coords = [
        raw.min.x(),
        raw.min.y(),
        raw.min.z(),
        raw.max.x(),
        raw.max.y(),
        raw.max.z(),
    ];
    if !coords.iter().all(|c| c.is_finite()) {
        return None;
    }
    let reach = coords.iter().fold(0.0_f64, |m, c| m.max(c.abs()));
    let size = (raw.max - raw.min).length();
    Some(raw.expanded(1e-4 + 1e-6 * size + 1e-9 * reach))
}

/// The box over `points`, or `None` when there are none or a coordinate is
/// not finite: a box's min and max skip a NaN, so a box built through one
/// would bound the points it has without it.
fn finite_box(points: impl IntoIterator<Item = Point3>) -> Option<brepkit_math::aabb::Aabb3> {
    let mut b: Option<brepkit_math::aabb::Aabb3> = None;
    for p in points {
        if !(p.x().is_finite() && p.y().is_finite() && p.z().is_finite()) {
            return None;
        }
        let at = brepkit_math::aabb::Aabb3 { min: p, max: p };
        b = Some(b.map_or(at, |b| b.union(at)));
    }
    b
}

/// The cube about `center` holding the ball of radius `r`, or `None` when
/// it is not finite.
fn ball_box(center: Point3, r: f64) -> Option<brepkit_math::aabb::Aabb3> {
    let r = r.abs();
    finite_box([
        Point3::new(center.x() - r, center.y() - r, center.z() - r),
        Point3::new(center.x() + r, center.y() + r, center.z() + r),
    ])
}

/// A box holding the whole curve an edge runs on (and its ends), or `None`
/// for a NURBS curve with a weight that is not positive, which can leave its
/// control points' hull.
fn curve_box(
    curve: &brepkit_topology::edge::EdgeCurve,
    start: Point3,
    end: Point3,
) -> Option<brepkit_math::aabb::Aabb3> {
    use brepkit_topology::edge::EdgeCurve;
    let ends = finite_box([start, end])?;
    Some(match curve {
        EdgeCurve::Line => ends,
        EdgeCurve::Circle(c) => ends.union(ball_box(c.center(), c.radius())?),
        EdgeCurve::Ellipse(e) => ends.union(ball_box(
            e.center(),
            e.semi_major().abs().max(e.semi_minor().abs()),
        )?),
        EdgeCurve::NurbsCurve(n) => {
            if !n.weights().iter().all(|&w| w > 0.0) {
                return None;
            }
            ends.union(finite_box(n.control_points().iter().copied())?)
        }
    })
}

/// Inside-vote count for `point` using pre-collected geometry.
///
/// Identical to [`ray_cast_inside_votes`] but skips the per-call geometry
/// collection.
///
/// # Errors
///
/// Returns [`AlgoError`] if no face geometry was collected.
pub fn ray_cast_inside_votes_cached(geoms: &RayCastGeoms, point: Point3) -> Result<u8, AlgoError> {
    votes_from_geoms(&geoms.faces, geoms.index.as_ref(), point)
}

/// Ray-cast classification for `point` using pre-collected geometry.
///
/// # Errors
///
/// Returns [`AlgoError`] if no face geometry was collected.
pub fn classify_ray_cast_cached(
    geoms: &RayCastGeoms,
    point: Point3,
) -> Result<FaceClass, AlgoError> {
    if votes_from_geoms(&geoms.faces, geoms.index.as_ref(), point)? >= 2 {
        Ok(FaceClass::Inside)
    } else {
        Ok(FaceClass::Outside)
    }
}
/// Whether a ray from `point` along `dir` crosses the faces an odd number of
/// times.
///
/// Also whether any of its hits grazed a face boundary or ran along a face,
/// so its parity reads unreliably and the vote discounts it.
#[must_use]
pub fn ray_parity_cached(geoms: &RayCastGeoms, point: Point3, dir: Vec3) -> (bool, bool) {
    let tol = Tolerance::new();
    let (mut crossings, mut suspicious) = (0_i32, false);
    let mut candidates = Vec::new();
    let faces: Box<dyn Iterator<Item = &FaceGeom>> = match &geoms.index {
        Some(index) => {
            index.candidates(point, dir, &mut candidates);
            suspicious = index.runs_in_a_plane(point, dir, tol);
            Box::new(candidates.iter().map(|&i| &geoms.faces[i]))
        }
        None => Box::new(geoms.faces.iter()),
    };
    for geom in faces {
        let (c, s) = ray_geom_crossings(point, dir, geom, tol);
        crossings += c;
        suspicious |= s;
    }
    (crossings % 2 != 0, suspicious)
}

/// `BK_RAY_POINT=x,y,z[,radius]` — the point (and match radius) for `RAYTRACE`.
///
/// Resolved once: the classifier runs this per sub-face, so an env lookup here
/// would land in a hot path.
fn ray_trace_target() -> Option<(Point3, f64)> {
    static TARGET: std::sync::OnceLock<Option<(Point3, f64)>> = std::sync::OnceLock::new();
    *TARGET.get_or_init(|| {
        let spec = std::env::var("BK_RAY_POINT").ok()?;
        let v: Vec<f64> = spec
            .split(',')
            .map(|t| t.trim().parse::<f64>())
            .collect::<Result<_, _>>()
            .ok()?;
        match v.len() {
            3 => Some((Point3::new(v[0], v[1], v[2]), 1e-6)),
            4 => Some((Point3::new(v[0], v[1], v[2]), v[3])),
            _ => None,
        }
    })
}

/// Count the inside votes (of three rays) for a point against pre-collected
/// face geometry: cardinal rays first, re-cast with fixed generic directions
/// only when every cardinal ray grazed degenerate structure.
fn votes_from_geoms(
    face_data: &[FaceGeom],
    index: Option<&GeomIndex>,
    point: Point3,
) -> Result<u8, AlgoError> {
    if face_data.is_empty() {
        return Err(AlgoError::ClassificationFailed(
            "no face polygons collected for ray-cast".into(),
        ));
    }

    let tol = Tolerance::new();
    let cardinal_dirs = [
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    ];
    // Escalation directions (normalized √-prime component vectors). CAD models
    // are dominated by axis-aligned feature planes, and a sample point lying ON
    // such a plane sends a cardinal ray along every edge, seam, and tangency in
    // that plane — the crossing parity of that ray is meaningless (a
    // dovetail-nub interior point on the x/y/z planes of a relief-bore tangency
    // lost 2 of 3 cardinal votes and classified Outside). Each ray reports
    // whether any of its hits grazed a face boundary, band limit, or in-plane
    // face (`suspicious`); only when ALL THREE cardinal rays are degenerate is
    // the cardinal instrument unusable, and the vote is re-cast with these
    // fixed generic directions that never run parallel to axis-aligned planes.
    // Any clean cardinal ray keeps the historical verdict, deterministically
    // (coincident-contact landscapes are calibrated against those results).
    let generic_dirs = [
        Vec3::new(
            0.447_213_595_499_957_9,
            0.547_722_557_505_166_1,
            std::f64::consts::FRAC_1_SQRT_2,
        ),
        Vec3::new(-0.5, 0.763_762_615_825_973_4, 0.408_248_290_463_863),
        Vec3::new(
            0.597_614_304_667_196_8,
            -0.377_964_473_009_227_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ),
    ];

    // `BK_RAY_POINT=x,y,z[,radius]`: dump this vote when the classified point is
    // near the given one. The verdict alone cannot say WHY a point classified
    // wrongly — the useful facts are the per-ray crossing parity and which rays
    // reported grazing degenerate structure, since the generic re-cast only
    // fires when ALL THREE cardinal rays are suspicious.
    let traced = ray_trace_target().is_some_and(|(t, r)| (point - t).length() <= r);

    let mut candidates = Vec::new();
    let mut vote = |dirs: &[Vec3; 3], label: &str| -> [(bool, bool); 3] {
        let mut rays = [(false, false); 3];
        for (i, ray_dir) in dirs.iter().enumerate() {
            let mut crossings = 0i32;
            let mut suspicious = index.is_some_and(|index| {
                index.candidates(point, *ray_dir, &mut candidates);
                index.runs_in_a_plane(point, *ray_dir, tol)
            });
            let faces: Box<dyn Iterator<Item = usize>> = if index.is_some() {
                Box::new(candidates.iter().copied())
            } else {
                Box::new(0..face_data.len())
            };
            for gi in faces {
                let geom = &face_data[gi];
                let (c, s) = ray_geom_crossings(point, *ray_dir, geom, tol);
                if traced && (c != 0 || s) {
                    let tag = match geom {
                        FaceGeom::Planar { verts, .. } => format!("planar[{}v]", verts.len()),
                        FaceGeom::Cylinder { .. } => "cylinder".to_string(),
                        FaceGeom::Cone { .. } => "cone".to_string(),
                        FaceGeom::Torus { .. } => "torus".to_string(),
                        FaceGeom::TorusTrim { .. } => "torus trim".to_string(),
                        FaceGeom::Sphere { loops, .. } => format!("sphere[{} loops]", loops.len()),
                        FaceGeom::SphereTrim { .. } => "sphere trim".to_string(),
                        FaceGeom::Extrusion { .. } => "extrusion".to_string(),
                        FaceGeom::Nurbs { .. } => "nurbs".to_string(),
                        FaceGeom::NurbsSpans(_) => "nurbs".to_string(),
                    };
                    log::debug!(
                        "RAYHIT {label} dir=({:.3},{:.3},{:.3}) geom#{gi} {tag} c={c} susp={s}",
                        ray_dir.x(),
                        ray_dir.y(),
                        ray_dir.z()
                    );
                }
                crossings += c;
                suspicious |= s;
            }
            rays[i] = (crossings % 2 != 0, suspicious);
            if traced {
                log::debug!(
                    "RAYTRACE {label} dir=({:.3},{:.3},{:.3}) crossings={crossings} parity={} suspicious={suspicious}",
                    ray_dir.x(),
                    ray_dir.y(),
                    ray_dir.z(),
                    crossings % 2
                );
            }
        }
        rays
    };
    let count_inside = |rays: &[(bool, bool); 3]| rays.iter().filter(|r| r.0).count() as u8;

    let rays = vote(&cardinal_dirs, "cardinal");
    let cardinal = count_inside(&rays);
    let suspicious = rays.iter().filter(|r| r.1).count() as u8;
    // Clean/suspicious conflict: a clean ray's parity is trustworthy while a
    // suspicious ray's is unreliable by its own report, so a suspicious pair
    // must not silently outvote a clean minority (the O-shape chamfer strip:
    // an interior sample lying in an opposing rim plane sends both horizontal
    // rays grazing that structure, each losing a crossing and voting Inside
    // against the clean vertical ray's Outside). On that signature, re-cast
    // with the generic directions — but adopt the re-cast ONLY when it is
    // unanimous. In exact arithmetic every ray from one point has the same
    // parity, so a split generic vote proves the neighborhood defeats the
    // crossing counter (suspicion detection has false negatives: a honeycomb
    // landscape produced three CLEAN generic rays voting 2/1) and the
    // calibrated historic verdict stands. Mixed suspicious votes or any
    // suspicious ray agreeing with the clean verdict keep the historic result
    // outright.
    let clean_verdicts: Vec<bool> = rays.iter().filter(|r| !r.1).map(|r| r.0).collect();
    let clean_vs_suspicious_conflict = suspicious > 0
        && !clean_verdicts.is_empty()
        && clean_verdicts.iter().all(|&v| v == clean_verdicts[0])
        && rays
            .iter()
            .filter(|r| r.1)
            .all(|r| r.0 != clean_verdicts[0]);
    if traced {
        log::debug!(
            "RAYTRACE point=({:.3},{:.3},{:.3}) faces={} cardinal_inside={cardinal} suspicious={suspicious} conflict={clean_vs_suspicious_conflict}",
            point.x(),
            point.y(),
            point.z(),
            face_data.len(),
        );
    }
    if clean_vs_suspicious_conflict {
        let generic = vote(&generic_dirs, "generic");
        let inside = count_inside(&generic);
        if std::env::var("BK_CONFLICT").is_ok() {
            log::debug!(
                "CONFLICT pt=({:.4},{:.4},{:.4}) cardinal={cardinal} generic={inside} generic_susp={} clean_verdict={}",
                point.x(),
                point.y(),
                point.z(),
                generic.iter().filter(|r| r.1).count(),
                clean_verdicts[0]
            );
        }
        if inside == 0 || inside == 3 {
            return Ok(inside);
        }
        return Ok(cardinal);
    }
    if suspicious < 3 {
        return Ok(cardinal);
    }
    // The generic rays' own suspicion count is deliberately not consulted:
    // when both instruments graze degenerate structure there is no cleaner
    // signal left, and the generic directions are still the less-aligned,
    // better-conditioned of the two.
    let generic = vote(&generic_dirs, "generic");
    Ok(count_inside(&generic))
}

/// Distance from a point to the closed polyline through `verts`.
fn dist_to_polygon_boundary(p: Point3, verts: &[Point3]) -> f64 {
    let mut best = f64::INFINITY;
    let n = verts.len();
    for i in 0..n {
        let a = verts[i];
        let b = verts[(i + 1) % n];
        let ab = b - a;
        let len2 = ab.dot(ab);
        let t = if len2 > 0.0 {
            ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let foot = Point3::new(
            ab.x().madd(t, a.x()),
            ab.y().madd(t, a.y()),
            ab.z().madd(t, a.z()),
        );
        best = best.min((p - foot).length());
    }
    best
}

/// Sample a wire into a polygon by geometrically chaining its edges.
///
/// Wires are not guaranteed to list edges in traversal order (primitive
/// builders store edge sets), so each edge is sampled into a polyline and
/// the polylines are chained by endpoint matching. Closed curved edges
/// (full circles) get dense sampling; open curved edges get interior
/// samples for better coverage.
fn wire_polygon(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
) -> Result<Vec<Point3>, AlgoError> {
    wire_polygon_arcs(topo, wire_id, None).map(|(verts, _)| verts)
}

/// Points along a wire, each curved edge at `ARC_SAMPLES` places inside it,
/// for reading the angle round an axis that a patch covers.
///
/// [`wire_polygon`] takes three points inside an open curve: along an arc
/// of 324 degrees they stand 81 degrees apart, wider than the patch's real
/// 36 degree gap, and the largest gap between them is then a stretch of the
/// patch itself.
fn wire_angle_samples(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
) -> Result<Vec<Point3>, AlgoError> {
    /// Places inside each curved edge: a whole turn's samples stand under
    /// 0.1 rad apart, under the smallest gap [`largest_u_gap`] reads.
    const ARC_SAMPLES: i32 = 64;
    let mut pts = Vec::new();
    for oe in topo.wire(wire_id)?.edges() {
        let edge = topo.edge(oe.edge())?;
        let (start, end) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        pts.push(start);
        if !matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            for k in 1..=ARC_SAMPLES {
                let t = (t1 - t0).madd(f64::from(k) / f64::from(ARC_SAMPLES + 1), t0);
                pts.push(edge.curve().evaluate_with_endpoints(t, start, end));
            }
        }
        pts.push(end);
    }
    Ok(pts)
}

/// [`wire_polygon`], with each curved edge of a face in `plane` (the face's
/// normal) kept as its chord, or no chord for a closed one, and returned as a
/// [`Segment`]: an [`ArcSegment`] for an arc of a circle in the plane, a
/// [`CurvePiece`] for any other.
fn wire_polygon_arcs(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    plane: Option<Vec3>,
) -> Result<(Vec<Point3>, Vec<Segment>), AlgoError> {
    let wire = topo.wire(wire_id)?;

    let mut polylines: Vec<Vec<Point3>> = Vec::with_capacity(wire.edges().len());
    let mut arcs = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge())?;
        let raw_start = topo.vertex(edge.start())?.point();
        let raw_end = topo.vertex(edge.end())?.point();
        let mut pts = vec![raw_start];
        if let (brepkit_topology::edge::EdgeCurve::Circle(c), Some(n)) = (edge.curve(), plane)
            && c.normal().cross(n).length() <= 1e-6
        {
            if (raw_start - raw_end).length() < 1e-9 {
                arcs.push(Segment::Arc(ArcSegment::disc(c.center(), c.radius())));
            } else {
                let (t0, t1) = edge.curve().domain_with_endpoints(raw_start, raw_end);
                let mid = edge
                    .curve()
                    .evaluate_with_endpoints(0.5 * (t0 + t1), raw_start, raw_end);
                arcs.push(Segment::Arc(ArcSegment::new(
                    c.center(),
                    c.radius(),
                    raw_start,
                    raw_end,
                    mid,
                )));
            }
        } else if let Some(n) = plane
            && !matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line)
            && let Some(piece) = CurvePiece::new(edge.curve(), raw_start, raw_end, n)
        {
            arcs.push(Segment::Curve(Box::new(piece)));
        } else if !matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line) {
            let (t0, t1) = edge.curve().domain_with_endpoints(raw_start, raw_end);
            let is_closed = (raw_start - raw_end).length() < 1e-9;
            let n_samples = if is_closed { 16_i32 } else { 3_i32 };
            for k in 1..=n_samples {
                let t = t0 + (t1 - t0) * f64::from(k) / f64::from(n_samples + 1);
                pts.push(edge.curve().evaluate_with_endpoints(t, raw_start, raw_end));
            }
        }
        pts.push(raw_end);
        if !oe.is_forward() {
            pts.reverse();
        }
        polylines.push(pts);
    }

    let join_tol = 1e-6;
    let mut used = vec![false; polylines.len()];
    let mut verts: Vec<Point3> = Vec::new();
    let Some(first) = polylines.first() else {
        return Ok((verts, arcs));
    };
    verts.extend_from_slice(first);
    used[0] = true;
    for _ in 1..polylines.len() {
        let tail = match verts.last() {
            Some(p) => *p,
            None => break,
        };
        let next = polylines.iter().enumerate().find_map(|(i, pl)| {
            if used[i] {
                return None;
            }
            let s = *pl.first()?;
            let e = *pl.last()?;
            if (s - tail).length() < join_tol {
                Some((i, false))
            } else if (e - tail).length() < join_tol {
                Some((i, true))
            } else {
                None
            }
        });
        let Some((idx, rev)) = next else { break };
        used[idx] = true;
        let mut pl = polylines[idx].clone();
        if rev {
            pl.reverse();
        }
        verts.extend_from_slice(&pl[1..]);
    }
    // Append any unchained polylines so no geometry is silently lost
    // (matches the previous behavior of emitting all edge samples).
    for (i, pl) in polylines.iter().enumerate() {
        if !used[i] {
            verts.extend_from_slice(pl);
        }
    }
    // Drop the duplicated closing point.
    if verts.len() >= 2 {
        let first_pt = verts[0];
        if let Some(last) = verts.last()
            && (*last - first_pt).length() < join_tol
        {
            verts.pop();
        }
    }
    Ok((verts, arcs))
}

/// Collect per-face ray-cast geometry from a solid.
fn collect_face_geoms(topo: &Topology, solid: SolidId) -> Result<Vec<FaceGeom>, AlgoError> {
    collect_geoms_of(topo, &brepkit_topology::explorer::solid_faces(topo, solid)?)
}

fn collect_geoms_of(
    topo: &Topology,
    faces: &[brepkit_topology::face::FaceId],
) -> Result<Vec<FaceGeom>, AlgoError> {
    crate::perf::bump_ray_geom_build();
    let mut result = Vec::with_capacity(faces.len());

    for &fid in faces {
        let face = topo.face(fid)?;

        // Full-period cylindrical faces: the outer wire contains a closed
        // circle edge, so the face wraps the entire circumference and the
        // analytic crossing test applies. Inner wires are accepted only when
        // each is a full-circumference v-band (the shape a flush-cap
        // interaction carves out). A face whose wires are not all rulings
        // and axis circles at its two heights, or that neither path below
        // takes, is read against its own wires.
        if let brepkit_topology::face::FaceSurface::Cylinder(cyl) = face.surface() {
            let project = |p: Point3| cyl.project_point(p);
            let rectangle = is_uv_rectangle(topo, face, &project)?;
            let wire = topo.wire(face.outer_wire())?;
            let mut has_closed_circle = false;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(_))
                    && edge.start() == edge.end()
                {
                    has_closed_circle = true;
                    break;
                }
            }
            if rectangle && has_closed_circle {
                let verts = wire_polygon(topo, face.outer_wire())?;
                let mut v_min = f64::INFINITY;
                let mut v_max = f64::NEG_INFINITY;
                for p in &verts {
                    let (_, v) = cyl.project_point(*p);
                    v_min = v_min.min(v);
                    v_max = v_max.max(v);
                }
                let hole_bands = cylinder_hole_bands(topo, face, cyl)?;
                let holes_banded = hole_bands.len() == face.inner_wires().len();
                if v_min.is_finite() && v_max > v_min && holes_banded {
                    result.push(FaceGeom::Cylinder {
                        surface: cyl.clone(),
                        v_min,
                        v_max,
                        hole_bands,
                        u_gap: None,
                        trim: None,
                    });
                    continue;
                }
            }

            // Partial-arc cylinder patch (e.g. a rounded-rect corner quarter):
            // no closed-circle edge, so the full-period path skipped it.
            // Collect it analytically with an angular trim rather than the
            // polygon fallback, whose non-planar boundary mis-counts crossings.
            if rectangle && face.inner_wires().is_empty() {
                let verts = wire_polygon(topo, face.outer_wire())?;
                if verts.len() >= 3 {
                    let mut pv_min = f64::INFINITY;
                    let mut pv_max = f64::NEG_INFINITY;
                    for p in &verts {
                        let (_, v) = cyl.project_point(*p);
                        pv_min = pv_min.min(v);
                        pv_max = pv_max.max(v);
                    }
                    let u_samples: Vec<f64> = wire_angle_samples(topo, face.outer_wire())?
                        .into_iter()
                        .map(|p| cyl.project_point(p).0)
                        .collect();
                    if pv_min.is_finite()
                        && pv_max > pv_min
                        && let Some(gap) = largest_u_gap(&u_samples)
                    {
                        result.push(FaceGeom::Cylinder {
                            surface: cyl.clone(),
                            v_min: pv_min,
                            v_max: pv_max,
                            hole_bands: Vec::new(),
                            u_gap: Some(gap),
                            trim: None,
                        });
                        continue;
                    }
                }
            }

            if let Some(trim) = UvTrim::new(topo, face, &project, &|_| cyl.radius())? {
                result.push(FaceGeom::Cylinder {
                    surface: cyl.clone(),
                    v_min: f64::NEG_INFINITY,
                    v_max: f64::INFINITY,
                    hole_bands: Vec::new(),
                    u_gap: None,
                    trim: Some(trim),
                });
                continue;
            }
        }

        // Conical faces without inner wires: collect analytically. `v` is the
        // slant distance from the apex, so projecting the boundary polygon
        // yields the patch's `[v_min, v_max]`; a closed circle edge marks a
        // full-period band (no angular trim), otherwise the largest angular
        // gap trims the patch like the partial-arc cylinder path above. Any
        // other cone face is read against its own wires.
        if let brepkit_topology::face::FaceSurface::Cone(cone) = face.surface()
            && face.inner_wires().is_empty()
            && is_uv_rectangle(topo, face, &|p| cone.project_point(p))?
        {
            let wire = topo.wire(face.outer_wire())?;
            let mut has_closed_circle = false;
            for oe in wire.edges() {
                let edge = topo.edge(oe.edge())?;
                if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(_))
                    && edge.start() == edge.end()
                {
                    has_closed_circle = true;
                    break;
                }
            }
            let verts = wire_polygon(topo, face.outer_wire())?;
            if verts.len() >= 3 {
                let uv: Vec<(f64, f64)> = verts.iter().map(|p| cone.project_point(*p)).collect();
                let (pv_min, pv_max) = uv
                    .iter()
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| {
                        (lo.min(s.1), hi.max(s.1))
                    });
                // The apex has no `u` of its own, so it takes no part in the
                // gap.
                let apex = 1e-9 * pv_min.abs().max(pv_max.abs()).max(1.0);
                let u_samples: Vec<f64> = wire_angle_samples(topo, face.outer_wire())?
                    .into_iter()
                    .map(|p| cone.project_point(p))
                    .filter(|s| s.1.abs() > apex)
                    .map(|s| s.0)
                    .collect();
                if pv_min.is_finite() && pv_max > pv_min {
                    let u_gap = if has_closed_circle {
                        Some(None)
                    } else {
                        largest_u_gap(&u_samples).map(Some)
                    };
                    if let Some(u_gap) = u_gap {
                        result.push(FaceGeom::Cone {
                            surface: cone.clone(),
                            v_min: pv_min,
                            v_max: pv_max,
                            u_gap,
                            trim: None,
                        });
                        continue;
                    }
                }
            }
        }

        if let brepkit_topology::face::FaceSurface::Cone(cone) = face.surface() {
            let project = |p: Point3| cone.project_point(p);
            if let Some(trim) = UvTrim::new(topo, face, &project, &|v| cone.radius_at(v))? {
                let (v_min, v_max) = trim.v_bounds();
                result.push(FaceGeom::Cone {
                    surface: cone.clone(),
                    v_min,
                    v_max,
                    u_gap: None,
                    trim: Some(trim),
                });
                continue;
            }
        }

        if let brepkit_topology::face::FaceSurface::Torus(t) = face.surface()
            && let Some(geom) = torus_face_geom(topo, fid, face, t)?
        {
            result.push(geom);
            continue;
        }

        if let brepkit_topology::face::FaceSurface::Nurbs(n) = face.surface() {
            if let Some(geom) = extrusion_geom(topo, face, n)? {
                result.push(geom);
                continue;
            }
            if let Some(geom) = nurbs_geom(topo, face, n)? {
                result.push(geom);
                continue;
            }
            if let Some(geom) = SpanTrim::new(topo, face, n)? {
                result.push(FaceGeom::NurbsSpans(Box::new(geom)));
                continue;
            }
        }

        if let brepkit_topology::face::FaceSurface::Sphere(sph) = face.surface() {
            if let Some(loops) = sphere_face_loops(topo, face, sph)? {
                result.push(FaceGeom::Sphere {
                    surface: sph.clone(),
                    loops,
                });
                continue;
            }
            if let Some(geom) = sphere_trim(topo, face, sph)? {
                result.push(geom);
                continue;
            }
        }

        // Analytic arcs and holes only on a genuine plane face: the fallback
        // path reaches here for non-planar surfaces via a Newell normal, where
        // a circle need not be coplanar with the polygon and the exact tests
        // below would be wrong.
        let plane_normal =
            if let brepkit_topology::face::FaceSurface::Plane { normal, .. } = face.surface() {
                Some(*normal)
            } else {
                None
            };
        let (verts, arcs) = wire_polygon_arcs(topo, face.outer_wire(), plane_normal)?;
        if verts.len() < 3 && arcs.is_empty() {
            continue;
        }

        let mut holes = Vec::with_capacity(face.inner_wires().len());
        let mut hole_arcs = Vec::with_capacity(face.inner_wires().len());
        let mut circle_holes: Vec<(Point3, f64)> = Vec::new();
        for &iw in face.inner_wires() {
            // A hole whose edges all lie on ONE circle IN THE FACE PLANE
            // stays analytic.
            let circular: Option<(Point3, f64)> = (|| {
                let pn = plane_normal?;
                let wire = topo.wire(iw).ok()?;
                let mut c: Option<(Point3, f64)> = None;
                for oe in wire.edges() {
                    let edge = topo.edge(oe.edge()).ok()?;
                    let brepkit_topology::edge::EdgeCurve::Circle(circ) = edge.curve() else {
                        return None;
                    };
                    if circ.normal().cross(pn).length() > 1e-6 {
                        return None;
                    }
                    match &c {
                        None => c = Some((circ.center(), circ.radius())),
                        Some((cc, cr)) => {
                            if (circ.center() - *cc).length() > 1e-6
                                || (circ.radius() - cr).abs() > 1e-6
                            {
                                return None;
                            }
                        }
                    }
                }
                c
            })();
            if let Some(ch) = circular {
                circle_holes.push(ch);
                continue;
            }
            let (hole, arcs) = wire_polygon_arcs(topo, iw, plane_normal)?;
            if hole.len() >= 3 || !arcs.is_empty() {
                holes.push(hole);
                hole_arcs.push(arcs);
            }
        }

        let raw_normal =
            if let brepkit_topology::face::FaceSurface::Plane { normal, .. } = face.surface() {
                *normal
            } else {
                newell_normal(&verts)
            };
        let normal = if face.is_reversed() {
            -raw_normal
        } else {
            raw_normal
        };

        let d = dot_normal_point(normal, verts[0]);
        result.push(FaceGeom::Planar {
            verts,
            holes,
            circle_holes,
            arcs,
            hole_arcs,
            normal,
            d,
        });
    }

    Ok(result)
}

/// A NURBS face's surface, its knot spans indexed for line hits and for
/// placing points on it, and its wires: sampled in 3D, for points that graze
/// them, and in the patch's `(u, v)` to read whether a point lies on the
/// face.
pub struct SpanTrim {
    surface: brepkit_math::nurbs::surface::NurbsSurface,
    index: std::sync::Arc<brepkit_math::nurbs::SpanIndex>,
    /// Each wire as a closed polyline (its first point not repeated).
    loops_3d: Vec<Vec<Point3>>,
    /// How far a polyline may stand from its wire: a hit within this of one
    /// is read as grazing the face's boundary.
    band: f64,
    /// The wires in `(u, v)`, outer first, each unwrapped across a closed
    /// patch's seam; `None` when the face is its whole patch.
    trim: Option<Vec<Vec<Point2>>>,
    /// Whether [`Self::trim`] holds each point as `(v, u)`: the patch closes
    /// in `v` alone, and is read as one closed in `u`.
    swapped: bool,
    /// A closed patch's period in each direction of [`Self::trim`].
    periods: (Option<f64>, Option<f64>),
    /// How near the patch a point placed from a neighbour's `(u, v)` must
    /// come to stand placed.
    on_patch: f64,
    /// The patch closes to a pole along its last `v` row, and the face
    /// reaches it while it does not reach one along its first: [`Self::holds`]
    /// then casts its ray toward falling `v`, since a wire running up its
    /// seam to the pole and back has no edge along the pole for a ray toward
    /// it to cross.
    ray_down: bool,
    /// A wire runs up a seam to the patch's pole at each end and back, so the
    /// face lies all round both poles: no ray avoids one, and
    /// [`Self::holds`] counts the pole its ray runs into as a crossing.
    round_both_poles: bool,
}

impl SpanTrim {
    /// The trim of a NURBS face. `None` for any other surface, or as for
    /// [`Self::new`].
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if a topology lookup fails.
    pub fn of_face(
        topo: &Topology,
        face_id: brepkit_topology::face::FaceId,
    ) -> Result<Option<Self>, AlgoError> {
        let face = topo.face(face_id)?;
        let brepkit_topology::face::FaceSurface::Nurbs(n) = face.surface() else {
            return Ok(None);
        };
        Self::new(topo, face, n)
    }

    /// Where `p` stands on the patch, placed from `hint` (the last point
    /// placed, as along a curve) when that reaches it, else by a search of
    /// the whole patch; `hint` then holds it.
    fn locate(&self, p: Point3, hint: &std::cell::Cell<Option<(f64, f64)>>) -> Option<(f64, f64)> {
        let near = hint
            .get()
            .map(|g| brepkit_math::nurbs::SpanIndex::closest_point_near(&self.surface, p, g))
            .filter(|&(_, _, d)| d <= self.on_patch);
        let (u, v, _) = near.or_else(|| self.index.closest_point(&self.surface, p))?;
        hint.set(Some((u, v)));
        Some((u, v))
    }

    /// How far `p` lies from the face's wires.
    fn wire_distance(&self, p: Point3) -> f64 {
        self.loops_3d
            .iter()
            .map(|pts| dist_to_polygon_boundary(p, pts))
            .fold(f64::INFINITY, f64::min)
    }

    /// Whether `p` lies on the face, or within `band` of its wires.
    #[must_use]
    pub fn contains(
        &self,
        p: Point3,
        hint: &std::cell::Cell<Option<(f64, f64)>>,
        band: f64,
    ) -> bool {
        self.locate(p, hint).is_none_or(|(u, v)| self.holds(u, v))
            || self.wire_distance(p) <= self.band + band
    }

    /// Whether `p` lies on the face farther than `depth` from its wires.
    #[must_use]
    pub fn contains_strict(
        &self,
        p: Point3,
        hint: &std::cell::Cell<Option<(f64, f64)>>,
        depth: f64,
    ) -> bool {
        self.locate(p, hint).is_some_and(|(u, v)| self.holds(u, v))
            && self.wire_distance(p) > self.band + depth
    }

    /// The geometry of a NURBS `face` on `surface`. `None` when its spans
    /// cannot be indexed (a weight that is not positive) or its wires do not
    /// project onto the patch.
    fn new(
        topo: &Topology,
        face: &brepkit_topology::face::Face,
        surface: &brepkit_math::nurbs::surface::NurbsSurface,
    ) -> Result<Option<Self>, AlgoError> {
        use brepkit_topology::edge::EdgeCurve;
        const PIECES: u32 = 64;
        let Some(index) = surface.span_index_shared() else {
            return Ok(None);
        };
        let mut loops_3d = Vec::new();
        let mut band = 0.0_f64;
        // A line is sampled at its ends alone, which a line across the patch
        // from border to border shares with the patch's own edges: its
        // middle tells the two apart.
        let mut line_middles: Vec<Point3> = Vec::new();
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let mut pts: Vec<Point3> = Vec::new();
            for oe in topo.wire(wid)?.edges() {
                let edge = topo.edge(oe.edge())?;
                let (sp, ep) = (
                    topo.vertex(edge.start())?.point(),
                    topo.vertex(edge.end())?.point(),
                );
                let curve = edge.curve();
                let pieces = if matches!(curve, EdgeCurve::Line) {
                    1
                } else {
                    PIECES
                };
                let (t0, t1) = curve.domain_with_endpoints(sp, ep);
                let at = |k: f64| {
                    curve.evaluate_with_endpoints((t1 - t0).madd(k / f64::from(pieces), t0), sp, ep)
                };
                let mut along: Vec<Point3> = (0..=pieces).map(|k| at(f64::from(k))).collect();
                if pieces == 1 {
                    line_middles.push(at(0.5));
                }
                for k in 0..pieces {
                    let (a, b) = (along[k as usize], along[k as usize + 1]);
                    let mid = at(f64::from(k) + 0.5);
                    band = band.max((mid - (a + (b - a) * 0.5)).length());
                }
                if !oe.is_forward() {
                    along.reverse();
                }
                along.pop();
                pts.extend(along);
            }
            if pts.len() >= 2 {
                loops_3d.push(pts);
            }
        }
        if loops_3d.is_empty() {
            return Ok(None);
        }
        let (u_dom, v_dom) = (surface.domain_u(), surface.domain_v());
        let periods = (
            surface.is_periodic_u().then_some(u_dom.1 - u_dom.0),
            surface.is_periodic_v().then_some(v_dom.1 - v_dom.0),
        );
        let mut loops_uv: Vec<Vec<Point2>> = Vec::with_capacity(loops_3d.len());
        let unwrap = |prev: f64, next: f64, period: Option<f64>| {
            period.map_or(next, |p| p.madd(-((next - prev) / p).round(), next))
        };
        // Each sample is placed from the one before it, as a curve on the
        // patch runs on; a search over the whole patch can settle on a far
        // span of a patch with hundreds of them, and only the first sample
        // of a loop, or one the step from its neighbour does not reach,
        // needs it.
        let scale = loops_3d
            .iter()
            .flatten()
            .fold(0.0_f64, |m, p| {
                m.max(p.x().abs()).max(p.y().abs()).max(p.z().abs())
            })
            .max(1.0);
        let on_patch = 1e-6 * scale;
        for pts in &loops_3d {
            let mut uv: Vec<Point2> = Vec::with_capacity(pts.len());
            let mut placed: Option<(f64, f64)> = None;
            for &p in pts {
                let near = placed
                    .map(|g| brepkit_math::nurbs::SpanIndex::closest_point_near(surface, p, g))
                    .filter(|&(_, _, d)| d <= on_patch);
                let Some((u, v, _)) = near.or_else(|| index.closest_point(surface, p)) else {
                    return Ok(None);
                };
                placed = Some((u, v));
                let next = match uv.last() {
                    Some(prev) => Point2::new(
                        unwrap(prev.x(), u, periods.0),
                        unwrap(prev.y(), v, periods.1),
                    ),
                    None => Point2::new(u, v),
                };
                uv.push(next);
            }
            loops_uv.push(uv);
        }
        // A face whose wires all run along the patch's own edges is the
        // whole patch: every hit is on it.
        let eps_u = 1e-7 * (u_dom.1 - u_dom.0);
        let eps_v = 1e-7 * (v_dom.1 - v_dom.0);
        let on_border = |q: &Point2| {
            let u = periods
                .0
                .map_or_else(|| q.x(), |p| (q.x() - u_dom.0).rem_euclid(p) + u_dom.0);
            let v = periods
                .1
                .map_or_else(|| q.y(), |p| (q.y() - v_dom.0).rem_euclid(p) + v_dom.0);
            (u - u_dom.0).abs() <= eps_u
                || (u_dom.1 - u).abs() <= eps_u
                || (v - v_dom.0).abs() <= eps_v
                || (v_dom.1 - v).abs() <= eps_v
        };
        let whole = face.inner_wires().is_empty()
            && loops_uv.iter().flatten().all(on_border)
            && line_middles.iter().all(|&p| {
                index
                    .closest_point(surface, p)
                    .is_some_and(|(u, v, _)| on_border(&Point2::new(u, v)))
            });
        // A wall closed in `v` alone is one closed in `u` with its parameters
        // swapped; a wire round it encloses nothing in either's `(u, v)`.
        let swapped = periods.0.is_none() && periods.1.is_some();
        let periods = if swapped {
            for q in loops_uv.iter_mut().flatten() {
                *q = Point2::new(q.y(), q.x());
            }
            (periods.1, periods.0)
        } else {
            periods
        };
        let poles = [false, true].map(|last| pole_point(surface, swapped, last));
        let ray_down = ray_down(poles, &loops_3d, band + on_patch);
        let round_both_poles = poles.into_iter().all(|pole| {
            pole.is_some_and(|pole| loops_3d.iter().any(|w| turns_back_at(w, pole, on_patch)))
        });
        Ok(Some(Self {
            surface: surface.clone(),
            index,
            loops_3d,
            band,
            trim: (!whole).then_some(loops_uv),
            swapped,
            periods,
            on_patch,
            ray_down,
            round_both_poles,
        }))
    }

    /// Whether the patch point `(u, v)` lies on the face: a ray from it
    /// toward growing `v` crosses its wires an odd number of times.
    ///
    /// On a patch closed in `u` a wire can wind round it (a wall's rims, or a
    /// rim that runs round a hole lying across the seam), and is a closed
    /// curve on the patch though not in its unwrapped `(u, v)`: each piece's
    /// step in `u` is taken a period nearest zero, and `u` is read at the
    /// piece's own copy, so the count holds however the loops wind.
    fn holds(&self, u: f64, v: f64) -> bool {
        let Some(loops) = &self.trim else {
            return true;
        };
        let (u, v) = if self.swapped { (v, u) } else { (u, v) };
        if self.periods.1.is_some() {
            return self.holds_in_polygons(loops, u, v);
        }
        let period = self.periods.0;
        let mut crossings = u32::from(self.round_both_poles);
        for wire in loops {
            for (k, &a) in wire.iter().enumerate() {
                let b = wire[(k + 1) % wire.len()];
                let mut du = b.x() - a.x();
                if let Some(p) = period {
                    du -= (du / p).round() * p;
                }
                if du == 0.0 {
                    continue;
                }
                let (lo, hi) = if du > 0.0 {
                    (a.x(), a.x() + du)
                } else {
                    (a.x() + du, a.x())
                };
                let at = period.map_or(u, |p| ((u - lo) / p).floor().madd(-p, u));
                if at < lo || at >= hi {
                    continue;
                }
                let t = (at - a.x()) / du;
                let cross = t.madd(b.y() - a.y(), a.y());
                if if self.ray_down { cross < v } else { cross > v } {
                    crossings += 1;
                }
            }
        }
        crossings % 2 == 1
    }

    /// [`Self::holds`] on a patch closed both ways: inside the outer wire
    /// and no hole, each read at the period copy nearest its middle.
    fn holds_in_polygons(&self, loops: &[Vec<Point2>], u: f64, v: f64) -> bool {
        let inside = |poly: &[Point2]| {
            let middle = |of: fn(Point2) -> f64| {
                let (lo, hi) = poly
                    .iter()
                    .map(|&q| of(q))
                    .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), x| {
                        (lo.min(x), hi.max(x))
                    });
                f64::midpoint(lo, hi)
            };
            let near = |m: f64, x: f64, period: Option<f64>| {
                period.map_or(x, |p| p.madd(-((x - m) / p).round(), x))
            };
            point_in_polygon(
                Point2::new(
                    near(middle(Point2::x), u, self.periods.0),
                    near(middle(Point2::y), v, self.periods.1),
                ),
                poly,
            )
        };
        loops.first().is_some_and(|outer| inside(outer)) && !loops[1..].iter().any(|h| inside(h))
    }

    /// Crossings of the ray from `origin` along `dir` with the face, and
    /// whether any hit grazed the patch, sat at the origin, or lay within
    /// the band of a wire.
    fn crossings(&self, origin: Point3, dir: Vec3, tol: Tolerance) -> (i32, bool) {
        let near = 10.0 * tol.linear;
        let band = self.band + near;
        let mut crossings = 0;
        let mut suspicious = false;
        for hit in self.index.line_hits(&self.surface, origin, dir) {
            let dist = hit.t * dir.length();
            if dist.abs() <= near {
                suspicious = true;
                continue;
            }
            if dist < 0.0 {
                continue;
            }
            suspicious |= hit.grazing
                || self
                    .loops_3d
                    .iter()
                    .any(|pts| dist_to_polygon_boundary(hit.point, pts) <= band);
            if self.holds(hit.uv.0, hit.uv.1) {
                crossings += 1;
            }
        }
        (crossings, suspicious)
    }
}

/// Whether [`SpanTrim::holds`] casts its ray toward falling `v`: the patch
/// closes to a pole along its last `v` row, and either not along its first,
/// or (closing at both ends, as a whole ball's patch does) the face's wires
/// reach the last pole within `near` and not the first. A ray toward a pole
/// the face reaches meets no edge there, and a point on the face reads off
/// it. `poles` are the patch's poles along its first and last rows.
fn ray_down(poles: [Option<Point3>; 2], loops: &[Vec<Point3>], near: f64) -> bool {
    let reached = |pole: Point3| loops.iter().flatten().any(|&p| (p - pole).length() <= near);
    match poles {
        [None, Some(_)] => true,
        [Some(first), Some(last)] => reached(last) && !reached(first),
        _ => false,
    }
}

/// Whether the closed polyline `wire` runs out to `pole` and back the way it
/// came, each within `near`.
fn turns_back_at(wire: &[Point3], pole: Point3, near: f64) -> bool {
    let n = wire.len();
    (0..n).any(|i| {
        (wire[i] - pole).length() <= near
            && (wire[(i + n - 1) % n] - wire[(i + 1) % n]).length() <= near
    })
}

/// The patch's pole along its last (`last`) or first `v` row, or `u` row on a
/// `swapped` patch: the point all of that row's control points share, if
/// they do.
fn pole_point(
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
    swapped: bool,
    last: bool,
) -> Option<Point3> {
    let end = |row: &Vec<Point3>| {
        if last {
            row.last().copied()
        } else {
            row.first().copied()
        }
    };
    let net = surface.control_points();
    let row: Vec<Point3> = if swapped {
        if last { net.last() } else { net.first() }?.clone()
    } else {
        net.iter().filter_map(end).collect()
    };
    let &first = row.first()?;
    let scale = net.iter().flatten().fold(1.0_f64, |m, p| {
        m.max(p.x().abs()).max(p.y().abs()).max(p.z().abs())
    });
    row.iter()
        .all(|&p| (p - first).length() <= 1e-9 * scale)
        .then_some(first)
}

/// A NURBS face whose two control rows (or columns) differ by one vector:
/// an extrusion, untrimmed when the face is bounded by exactly its patch's
/// four corners.
fn extrusion_geom(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
) -> Result<Option<FaceGeom>, AlgoError> {
    use brepkit_math::nurbs::curve::NurbsCurve;
    let cps = surface.control_points();
    let weights = surface.weights();
    let (profile_pts, profile_w, other_pts, other_w, degree, knots) =
        if surface.degree_u() == 1 && cps.len() == 2 {
            (
                cps[0].clone(),
                weights[0].clone(),
                cps[1].clone(),
                weights[1].clone(),
                surface.degree_v(),
                surface.knots_v().to_vec(),
            )
        } else if surface.degree_v() == 1 && cps.iter().all(|row| row.len() == 2) {
            (
                cps.iter().map(|row| row[0]).collect(),
                weights.iter().map(|row| row[0]).collect(),
                cps.iter().map(|row| row[1]).collect(),
                weights.iter().map(|row| row[1]).collect(),
                surface.degree_u(),
                surface.knots_u().to_vec(),
            )
        } else {
            return Ok(None);
        };
    let Some(&first) = profile_pts.first() else {
        return Ok(None);
    };
    let along = other_pts[0] - first;
    let scale = along.length().max(1.0);
    if along.length() <= 1e-9
        || profile_pts
            .iter()
            .zip(&other_pts)
            .any(|(a, b)| ((*b - *a) - along).length() > 1e-9 * scale)
        || profile_w
            .iter()
            .zip(&other_w)
            .any(|(a, b)| (a - b).abs() > 1e-12)
    {
        return Ok(None);
    }
    let Ok(profile) = NurbsCurve::new(degree, knots, profile_pts, profile_w) else {
        return Ok(None);
    };
    let (v0, v1) = profile.domain();
    let corners = [
        profile.evaluate(v0),
        profile.evaluate(v1),
        profile.evaluate(v0) + along,
        profile.evaluate(v1) + along,
    ];
    let wire = topo.wire(face.outer_wire())?;
    // Corners alone admit a wire that cuts across the patch between them:
    // the face is the whole patch only when each edge also runs along one
    // of the patch's own edges, a copy of the profile or an end ruling, at
    // seven points along it.
    let on_patch_edge = |q: Point3| {
        let near = 1e-6 * scale;
        let on_ruling = [corners[0], corners[1]].iter().any(|&c| {
            let w = q - c;
            let f = (w.dot(along) / along.dot(along)).clamp(0.0, 1.0);
            (w - along * f).length() <= near
        });
        on_ruling
            || [Vec3::new(0.0, 0.0, 0.0), along].iter().any(|&shift| {
                brepkit_math::nurbs::projection::project_point_to_curve(&profile, q - shift, 1e-12)
                    .is_ok_and(|c| c.distance <= near)
            })
    };
    let mut whole = face.inner_wires().is_empty() && wire.edges().len() == 4;
    for oe in wire.edges() {
        if !whole {
            break;
        }
        let edge = topo.edge(oe.edge())?;
        let (sp, ep) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        whole &= [sp, ep]
            .iter()
            .all(|p| corners.iter().any(|c| (*c - *p).length() <= 1e-7 * scale));
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        whole &= (1..8).all(|k| {
            on_patch_edge(edge.curve().evaluate_with_endpoints(
                (t1 - t0).madd(f64::from(k) / 8.0, t0),
                sp,
                ep,
            ))
        });
    }
    if whole {
        return Ok(Some(FaceGeom::Extrusion {
            samples: Box::new(ProfileSamples::new(&profile, along)),
            profile,
            along,
            trim: None,
        }));
    }
    Ok(
        ExtrusionTrim::new(topo, face, &profile, along)?.map(|trim| FaceGeom::Extrusion {
            samples: Box::new(ProfileSamples::new(&profile, along)),
            profile,
            along,
            trim: Some(trim),
        }),
    )
}

/// A NURBS face's wires in its surface's `(u, v)`, read by a [`UvTrim`]: `u`
/// scaled to `[0, 1]`, so its angular reading of `u` never wraps, at a
/// radius of the surface's length along `u`, and `v` scaled to its length
/// along `v`.
struct NurbsTrim {
    trim: UvTrim,
    u_domain: (f64, f64),
    v_domain: (f64, f64),
    u_len: f64,
    v_len: f64,
}

impl NurbsTrim {
    fn scaled(&self, u: f64, v: f64) -> (f64, f64) {
        let (u0, u1) = self.u_domain;
        let (v0, v1) = self.v_domain;
        ((u - u0) / (u1 - u0), (v - v0) / (v1 - v0) * self.v_len)
    }

    fn project(
        &self,
        surface: &brepkit_math::nurbs::surface::NurbsSurface,
        p: Point3,
    ) -> (f64, f64) {
        let (u, v) = brepkit_math::nurbs::projection::project_point_to_surface(surface, p, 1e-12)
            .map_or((self.u_domain.0, self.v_domain.0), |q| (q.u, q.v));
        self.scaled(u, v)
    }
}

/// A [`FaceGeom::Nurbs`] for a face on a NURBS surface whose weights are all
/// positive and whose sides keep apart past the face's reach
/// ([`crate::nurbs_sides::sides_are_apart`]), so that it neither closes on
/// itself nor shrinks to a point along a side: on such a surface each point
/// of the face has one `(u, v)`.
fn nurbs_geom(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    surface: &brepkit_math::nurbs::surface::NurbsSurface,
) -> Result<Option<FaceGeom>, AlgoError> {
    const SAMPLES: u32 = 8;
    let Some(ray_surface) = surface.ray_surface() else {
        return Ok(None);
    };
    let (u0, u1) = surface.domain_u();
    let (v0, v1) = surface.domain_v();
    if !(u1 > u0 && v1 > v0) {
        return Ok(None);
    }
    let lerp = |a: f64, b: f64, k: u32| (b - a).madd(f64::from(k) / f64::from(SAMPLES), a);
    let iso_u = |u: f64| -> Vec<Point3> {
        (0..=SAMPLES)
            .map(|k| surface.evaluate(u, lerp(v0, v1, k)))
            .collect()
    };
    let iso_v = |v: f64| -> Vec<Point3> {
        (0..=SAMPLES)
            .map(|k| surface.evaluate(lerp(u0, u1, k), v))
            .collect()
    };
    let length = |pts: &[Point3]| pts.windows(2).map(|w| (w[1] - w[0]).length()).sum::<f64>();
    let (lo_u, hi_u, lo_v, hi_v) = (iso_u(u0), iso_u(u1), iso_v(v0), iso_v(v1));
    let size = [&lo_u, &hi_u, &lo_v, &hi_v]
        .iter()
        .map(|side| length(side))
        .fold(0.0_f64, f64::max);
    let near = 1e-9 * size.max(1.0);
    let reach = crate::nurbs_sides::face_reach(topo, face, Tolerance::new())?;
    if size <= near || !crate::nurbs_sides::sides_are_apart(surface, reach) {
        return Ok(None);
    }
    let u_len = (0..=SAMPLES)
        .map(|k| length(&iso_v(lerp(v0, v1, k))))
        .fold(0.0_f64, f64::max);
    let v_len = (0..=SAMPLES)
        .map(|k| length(&iso_u(lerp(u0, u1, k))))
        .fold(0.0_f64, f64::max);
    if u_len <= near || v_len <= near {
        return Ok(None);
    }
    let mut trim = NurbsTrim {
        trim: UvTrim { edges: Vec::new() },
        u_domain: (u0, u1),
        v_domain: (v0, v1),
        u_len,
        v_len,
    };
    // The wires' samples follow one another along each edge, so Newton from
    // the sample before lands on the next. On this surface a point has one
    // `(u, v)`, so a foot at the sample is the one a search of the whole
    // surface finds; a foot off it sends that sample to the search. The
    // search proves its foot nearest, or fails where its proof does not
    // settle, and then the foot of Newton from the sample before is kept.
    let last = std::cell::Cell::new(None::<(f64, f64)>);
    let project = |p: Point3| {
        let tried = last.get().and_then(|from| {
            brepkit_math::nurbs::projection::project_point_to_surface_from(surface, p, from, 1e-12)
                .ok()
        });
        let warm = tried.filter(|q| q.distance <= 64.0 * f64::EPSILON * size.max(1.0));
        let found = warm.or_else(|| {
            // The search proves its foot nearest to a millionth of the
            // face's size, and Newton takes it the rest of the way: proved
            // to 1e-12, a boundary standing off its surface (a file's edges,
            // 3e-5 off a fitted skin) had every point's foot halved down to
            // that, most of a boolean's time.
            let near = 1e-6 * size.max(1.0);
            let searched =
                brepkit_math::nurbs::projection::project_point_to_surface(surface, p, near)
                    .ok()
                    .map(|s| {
                        brepkit_math::nurbs::projection::project_point_to_surface_from(
                            surface,
                            p,
                            (s.u, s.v),
                            1e-12,
                        )
                        .ok()
                        .filter(|r| r.distance <= s.distance)
                        .unwrap_or(s)
                    });
            match (searched, tried) {
                (Some(s), Some(t)) if t.distance < s.distance => Some(t),
                (s, t) => s.or(t),
            }
        });
        last.set(found.map(|q| (q.u, q.v)));
        found.map_or_else(|| trim.scaled(u0, v0), |q| trim.scaled(q.u, q.v))
    };
    let Some(uv) = UvTrim::new_bending(topo, face, &project, &|_| u_len)? else {
        return Ok(None);
    };
    trim.trim = uv;
    Ok(Some(FaceGeom::Nurbs {
        surface: ray_surface,
        trim,
    }))
}

/// A trimmed extrusion face's wires in `(u, s)`: `u` the profile's parameter
/// scaled to `[0, 1]`, so the [`UvTrim`]'s angular reading of it never wraps,
/// or to a full turn for a closed profile, whose `u` wraps at its seam as a
/// cylinder's does; and `s` the distance along the extrusion.
struct ExtrusionTrim {
    frame: ExtrusionFrame,
    /// The profile's length over its turn, the radius `u` is read at.
    length: f64,
    trim: UvTrim,
}

/// Where a point of an extrusion lies in its `(u, s)`.
struct ExtrusionFrame {
    /// The profile projected across the extrusion, through `base`.
    flat: brepkit_math::nurbs::curve::NurbsCurve,
    base: Point3,
    axis: Vec3,
    domain: (f64, f64),
    /// What `u` spans: `1` for an open profile, a full turn for a closed one.
    turn: f64,
}

impl ExtrusionFrame {
    fn project(&self, profile: &brepkit_math::nurbs::curve::NurbsCurve, p: Point3) -> (f64, f64) {
        let d = p - self.base;
        let q = self.base + (d - self.axis * self.axis.dot(d));
        let (d0, d1) = self.domain;
        let v = brepkit_math::nurbs::projection::project_point_to_curve(&self.flat, q, 1e-12)
            .map_or(d0, |c| c.parameter);
        (
            (v - d0) / (d1 - d0) * self.turn,
            (p - profile.evaluate(v)).dot(self.axis),
        )
    }
}

impl ExtrusionTrim {
    fn new(
        topo: &Topology,
        face: &brepkit_topology::face::Face,
        profile: &brepkit_math::nurbs::curve::NurbsCurve,
        along: Vec3,
    ) -> Result<Option<Self>, AlgoError> {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let Ok(axis) = along.normalize() else {
            return Ok(None);
        };
        let domain = profile.domain();
        let base = profile.evaluate(domain.0);
        let turn = if (profile.evaluate(domain.1) - base).length() <= Tolerance::new().linear {
            TAU
        } else {
            1.0
        };
        let Ok(flat) = NurbsCurve::new(
            profile.degree(),
            profile.knots().to_vec(),
            profile
                .control_points()
                .iter()
                .map(|&c| {
                    let d = c - base;
                    base + (d - axis * axis.dot(d))
                })
                .collect(),
            profile.weights().to_vec(),
        ) else {
            return Ok(None);
        };
        let at = |k: i32| flat.evaluate((domain.1 - domain.0).madd(f64::from(k) / 64.0, domain.0));
        let length = (1..=64).map(|k| (at(k) - at(k - 1)).length()).sum::<f64>() / turn;
        if length <= 1e-12 {
            return Ok(None);
        }
        let frame = ExtrusionFrame {
            flat,
            base,
            axis,
            domain,
            turn,
        };
        let trim = UvTrim::new(topo, face, &|p| frame.project(profile, p), &|_| length)?;
        Ok(trim.map(|trim| Self {
            frame,
            length,
            trim,
        }))
    }
}

/// `x` wrapped into `[-π, π)`.
fn wrap_pi(x: f64) -> f64 {
    (x + std::f64::consts::PI).rem_euclid(TAU) - std::f64::consts::PI
}

/// A cylinder, cone or sphere face's wires in its `(u, v)` parameters. A hit
/// at `(u, v)` is on the face when a ray from it along `v` crosses the wires
/// an odd number of times, and each crossing is solved on the edge's own
/// curve, so the hit is read exactly however an edge bows between its
/// samples. On a cone the ray runs away from the apex, where a wire through
/// it closes through a point that has no `u` of its own, and on a sphere
/// away from the pole the face holds.
struct UvTrim {
    edges: Vec<UvEdge>,
}

/// One edge of a [`UvTrim`]: its curve and end points, and samples
/// `(t, u, v)` in the curve's own order, none of them turning more than an
/// eighth of a turn from the next.
struct UvEdge {
    curve: brepkit_topology::edge::EdgeCurve,
    start: Point3,
    end: Point3,
    samples: Vec<(f64, f64, f64)>,
}

impl UvTrim {
    /// The trim of `face` on a surface projecting a point to `(u, v)` by
    /// `project`, with radius `radius(v)` about its axis. `None` for a face
    /// whose wires hold no edge of any length.
    fn new(
        topo: &Topology,
        face: &brepkit_topology::face::Face,
        project: &dyn Fn(Point3) -> (f64, f64),
        radius: &dyn Fn(f64) -> f64,
    ) -> Result<Option<Self>, AlgoError> {
        Self::new_on(topo, face, project, radius, false)
    }

    /// [`UvTrim::new`] on a surface whose `(u, v)` bends a straight edge
    /// (a NURBS surface): every edge, straight or not, is sampled along,
    /// and a piece whose middle strays from its chord in `(u, v)` is halved.
    fn new_bending(
        topo: &Topology,
        face: &brepkit_topology::face::Face,
        project: &dyn Fn(Point3) -> (f64, f64),
        radius: &dyn Fn(f64) -> f64,
    ) -> Result<Option<Self>, AlgoError> {
        Self::new_on(topo, face, project, radius, true)
    }

    fn new_on(
        topo: &Topology,
        face: &brepkit_topology::face::Face,
        project: &dyn Fn(Point3) -> (f64, f64),
        radius: &dyn Fn(f64) -> f64,
        bends: bool,
    ) -> Result<Option<Self>, AlgoError> {
        use brepkit_topology::edge::EdgeCurve;
        const PIECES: u32 = 16;
        const MAX_SAMPLES: usize = 4096;
        let max_turn = std::f64::consts::FRAC_PI_8;
        let mut edges = Vec::new();
        for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            for oe in topo.wire(wid)?.edges() {
                let edge = topo.edge(oe.edge())?;
                let start = topo.vertex(edge.start())?.point();
                let end = topo.vertex(edge.end())?.point();
                let curve = edge.curve().clone();
                let is_line = matches!(curve, EdgeCurve::Line);
                if is_line && (end - start).length() < 1e-12 {
                    continue;
                }
                let (t0, t1) = curve.domain_with_endpoints(start, end);
                let at = |t: f64| project(curve.evaluate_with_endpoints(t, start, end));
                let pieces = if is_line && !bends { 1 } else { PIECES };
                let mut samples: Vec<(f64, f64, f64)> = (0..=pieces)
                    .map(|i| {
                        let t = (t1 - t0).madd(f64::from(i) / f64::from(pieces), t0);
                        let (u, v) = at(t);
                        (t, u, v)
                    })
                    .collect();
                // An open edge's ends sit on its vertices, so neighbouring
                // edges meet exactly (a NURBS edge's span may run from its end
                // back); a closed edge starts at its curve's own origin, which
                // need not be its vertex, and closes on itself.
                let last = samples.len() - 1;
                if edge.start() == edge.end() {
                    (samples[last].1, samples[last].2) = (samples[0].1, samples[0].2);
                } else {
                    let first = curve.evaluate_with_endpoints(t0, start, end);
                    let (a, b) = if (first - start).length() <= (first - end).length() {
                        (start, end)
                    } else {
                        (end, start)
                    };
                    (samples[0].1, samples[0].2) = project(a);
                    (samples[last].1, samples[last].2) = project(b);
                }
                // A sample on the axis (a cone's apex) has no `u` of its own:
                // it takes its neighbour's, so the piece runs along `v`.
                let scale = samples
                    .iter()
                    .fold(0.0_f64, |m, s| m.max(radius(s.2).abs()));
                for k in 0..samples.len() {
                    if radius(samples[k].2).abs() <= 1e-9 * scale.max(1.0) {
                        let near = if k + 1 < samples.len() {
                            k + 1
                        } else {
                            k.saturating_sub(1)
                        };
                        samples[k].1 = samples[near].1;
                    }
                }
                let mut i = 0;
                while i + 1 < samples.len() {
                    let (ta, ua, va) = samples[i];
                    let (tb, ub, vb) = samples[i + 1];
                    let room =
                        (tb - ta).abs() > 1e-9 * (t1 - t0).abs() && samples.len() < MAX_SAMPLES;
                    let tm = f64::midpoint(ta, tb);
                    let mut middle = None;
                    let mut split = room && wrap_pi(ub - ua).abs() > max_turn;
                    if room && !split && bends {
                        let (um, vm) = at(tm);
                        let r = radius(vm);
                        let (cu, cv) = (wrap_pi(ub - ua) * r, vb - va);
                        let (du, dv) = (wrap_pi(um - ua) * r - 0.5 * cu, vm - 0.5 * (va + vb));
                        split = du.hypot(dv) > 0.05 * cu.hypot(cv) + 1e-12 * r.abs().max(1.0);
                        middle = Some((um, vm));
                    }
                    if split {
                        let (um, vm) = middle.unwrap_or_else(|| at(tm));
                        samples.insert(i + 1, (tm, um, vm));
                    } else {
                        i += 1;
                    }
                }
                if bends {
                    insert_u_turns(&mut samples, &at);
                }
                edges.push(UvEdge {
                    curve,
                    start,
                    end,
                    samples,
                });
            }
        }
        Ok(if edges.is_empty() {
            None
        } else {
            Some(Self { edges })
        })
    }

    /// The lowest and highest `axis · (p - base)` over the wires' whole
    /// curves, or `None` when a curve cannot be bounded.
    fn extent_along(&self, axis: Vec3, base: Point3) -> Option<(f64, f64)> {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for e in &self.edges {
            let b = curve_box(&e.curve, e.start, e.end)?;
            for x in [b.min.x(), b.max.x()] {
                for y in [b.min.y(), b.max.y()] {
                    for z in [b.min.z(), b.max.z()] {
                        let h = axis.dot(Point3::new(x, y, z) - base);
                        lo = lo.min(h);
                        hi = hi.max(h);
                    }
                }
            }
        }
        (lo <= hi).then_some((lo, hi))
    }

    /// The lowest and highest `v` the wires' samples reach.
    fn v_bounds(&self) -> (f64, f64) {
        self.edges
            .iter()
            .flat_map(|e| e.samples.iter())
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), s| {
                (lo.min(s.2), hi.max(s.2))
            })
    }

    /// Whether `(u, v)` is on the face by a ray toward growing `v` times
    /// `away` (`1.0` or `-1.0`), and whether it lies within `near` of a wire
    /// (`radius` the surface's radius there).
    fn contains(
        &self,
        u: f64,
        v: f64,
        away: f64,
        radius: f64,
        near: f64,
        project: &dyn Fn(Point3) -> (f64, f64),
    ) -> (bool, bool) {
        // Each sample is placed once by the sign of its offset from `u`, so
        // two pieces sharing a sample agree on which of them holds a
        // crossing there. A piece with an offset beyond a quarter turn lies
        // on the far side of the surface, where the offset wraps.
        let near_u = near / radius.max(near);
        let mut crossings = 0_u32;
        let mut suspicious = false;
        for e in &self.edges {
            let mut ga = wrap_pi(e.samples[0].1 - u);
            for w in e.samples.windows(2) {
                let (a, b) = (w[0], w[1]);
                let gb = wrap_pi(b.1 - u);
                let g = (ga, gb);
                ga = gb;
                if g.0.abs() > std::f64::consts::FRAC_PI_2
                    || g.1.abs() > std::f64::consts::FRAC_PI_2
                {
                    continue;
                }
                if (g.0 >= 0.0) != (g.1 >= 0.0) {
                    let vc = e.v_at(a, b, g, u, project);
                    suspicious |= (vc - v).abs() <= near;
                    if (vc - v) * away > 0.0 {
                        crossings += 1;
                    }
                }
                if g.0.min(g.1) > near_u || g.0.max(g.1) < -near_u {
                    continue;
                }
                // Beside the piece: its chord's distance in `(u·r, v)`.
                let (px, py) = (-g.0 * radius, v - a.2);
                let (sx, sy) = ((g.1 - g.0) * radius, b.2 - a.2);
                let len2 = sx.madd(sx, sy * sy);
                let s = if len2 > 0.0 {
                    (px.madd(sx, py * sy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                suspicious |= sx.madd(-s, px).hypot(sy.madd(-s, py)) <= near;
            }
        }
        (crossings % 2 == 1, suspicious)
    }
}

/// Adds to an edge's `samples` (in its curve's order, `at` mapping its
/// parameter to `(u, v)`) each point where its `u` turns back between them,
/// so `u` runs one way along every piece and a line of constant `u` meets a
/// piece at most once. A turn shows as two pieces, or a piece and the
/// curve's direction at an end, running opposite ways in `u`, and is found
/// by a golden-section search over the pieces between.
fn insert_u_turns(samples: &mut Vec<(f64, f64, f64)>, at: &dyn Fn(f64) -> (f64, f64)) {
    const FLAT: f64 = 1e-9;
    let n = samples.len();
    if n < 2 {
        return;
    }
    let (t0, t1) = (samples[0].0, samples[n - 1].0);
    let span = (t1 - t0).abs();
    if span <= 0.0 {
        return;
    }
    // Each run `(t_from, t_to, rise)`: the ends' own directions, from a
    // step a ten-thousandth of their piece long, and every piece between.
    let step = |a: (f64, f64, f64), b: (f64, f64, f64)| {
        let h = 1e-4 * (b.0 - a.0);
        (a.0, a.0 + h, wrap_pi(at(a.0 + h).0 - a.1))
    };
    let first = step(samples[0], samples[1]);
    let last = {
        let (a, b) = (samples[n - 1], samples[n - 2]);
        let (_, t, d) = step(a, b);
        (t, a.0, -d)
    };
    let runs = std::iter::once(first)
        .chain(
            samples
                .windows(2)
                .map(|w| (w[0].0, w[1].0, wrap_pi(w[1].1 - w[0].1))),
        )
        .chain(std::iter::once(last));
    let mut turns = Vec::new();
    let mut prev: Option<(f64, f64)> = None;
    for (ta, tb, du) in runs {
        if du.abs() <= FLAT {
            continue;
        }
        if let Some((from, rise)) = prev
            && (rise > 0.0) != (du > 0.0)
        {
            turns.push(u_turn(at, from, tb, rise > 0.0));
        }
        prev = Some((ta, du));
    }
    let toward = t1 - t0;
    for turn in turns {
        let k = samples.partition_point(|s| (s.0 - turn.0) * toward < 0.0);
        let apart = |j: usize| (samples[j].0 - turn.0).abs() > 1e-9 * span;
        if k > 0 && k < samples.len() && apart(k - 1) && apart(k) {
            samples.insert(k, turn);
        }
    }
}

/// The `(t, u, v)` where `u`, read by `at`, peaks (`peak`) or dips for `t`
/// between `ta` and `tb`, by golden-section search.
fn u_turn(at: &dyn Fn(f64) -> (f64, f64), ta: f64, tb: f64, peak: bool) -> (f64, f64, f64) {
    let u_ref = at(ta).0;
    let key = |t: f64| {
        let d = wrap_pi(at(t).0 - u_ref);
        if peak { -d } else { d }
    };
    let g = 0.5 * (5.0_f64.sqrt() - 1.0);
    let (mut a, mut b) = (ta, tb);
    let (mut c, mut d) = (g.madd(a - b, b), g.madd(b - a, a));
    let (mut kc, mut kd) = (key(c), key(d));
    for _ in 0..60 {
        if kc < kd {
            (b, d, kd) = (d, c, kc);
            c = g.madd(a - b, b);
            kc = key(c);
        } else {
            (a, c, kc) = (c, d, kd);
            d = g.madd(b - a, a);
            kd = key(d);
        }
    }
    let t = f64::midpoint(a, b);
    let (u, v) = at(t);
    (t, u, v)
}

/// A cylinder or cone face's wires in its `(u, v)`, to read whether a point
/// of its surface lies on the face itself, however its rims bow (an oblique
/// ellipse rim peaks between any `v` range's samples).
pub struct LateralTrim {
    surface: brepkit_topology::face::FaceSurface,
    trim: UvTrim,
}

impl LateralTrim {
    /// The trim of a cylinder or cone face. `None` for any other surface, or
    /// a face whose wires hold no edge of any length.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if a topology lookup fails.
    pub fn new(
        topo: &Topology,
        face_id: brepkit_topology::face::FaceId,
    ) -> Result<Option<Self>, AlgoError> {
        use brepkit_topology::face::FaceSurface;
        let face = topo.face(face_id)?;
        let surface = face.surface().clone();
        let trim = match &surface {
            FaceSurface::Cylinder(cyl) => {
                UvTrim::new(topo, face, &|p| cyl.project_point(p), &|_| cyl.radius())?
            }
            FaceSurface::Cone(cone) => UvTrim::new(topo, face, &|p| cone.project_point(p), &|v| {
                cone.radius_at(v)
            })?,
            FaceSurface::Plane { .. }
            | FaceSurface::Nurbs(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_) => None,
        };
        Ok(trim.map(|trim| Self { surface, trim }))
    }

    /// Whether `point`, on the face's surface, lies on the face: within
    /// `near` of a wire counts as on it. On a cone, a point on the nappe the
    /// face's wires avoid does not.
    pub fn holds(&self, point: Point3, near: f64) -> bool {
        let (on, close) = self.reads(point, near);
        on || close
    }

    /// Whether `point`, on the face's surface, lies inside the face farther
    /// than `near` from every wire.
    pub fn holds_clear(&self, point: Point3, near: f64) -> bool {
        let (on, close) = self.reads(point, near);
        on && !close
    }

    /// Whether `point` lies on the face, and whether it lies within `near`
    /// of a wire.
    pub fn reads(&self, point: Point3, near: f64) -> (bool, bool) {
        use brepkit_topology::face::FaceSurface;
        match &self.surface {
            FaceSurface::Cylinder(cyl) => {
                let project = |p: Point3| cyl.project_point(p);
                let (u, v) = project(point);
                self.trim.contains(u, v, 1.0, cyl.radius(), near, &project)
            }
            FaceSurface::Cone(cone) => {
                let project = |p: Point3| cone.project_point(p);
                let (v_min, v_max) = self.trim.v_bounds();
                let away = if v_max >= -v_min { 1.0 } else { -1.0 };
                let (u, v) = project(point);
                if v * away < -near {
                    return (false, false);
                }
                self.trim
                    .contains(u, v, away, cone.radius_at(v).abs(), near, &project)
            }
            FaceSurface::Plane { .. }
            | FaceSurface::Nurbs(_)
            | FaceSurface::Sphere(_)
            | FaceSurface::Torus(_) => (true, false),
        }
    }
}

/// A spherical face's wires, to read whether a point of its sphere lies on
/// the face itself: the planes its loops lie in, or its wires in `(u, v)`
/// about an axis clear of them, as the ray cast reads the face.
pub struct SphereFaceTrim {
    geom: FaceGeom,
}

impl SphereFaceTrim {
    /// The trim of a spherical face. `None` for any other surface, or a face
    /// whose wires neither planes nor a trim can read.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if a topology lookup fails.
    pub fn new(
        topo: &Topology,
        face_id: brepkit_topology::face::FaceId,
    ) -> Result<Option<Self>, AlgoError> {
        let face = topo.face(face_id)?;
        let brepkit_topology::face::FaceSurface::Sphere(surface) = face.surface() else {
            return Ok(None);
        };
        if let Some(loops) = sphere_face_loops(topo, face, surface)? {
            return Ok(Some(Self {
                geom: FaceGeom::Sphere {
                    surface: surface.clone(),
                    loops,
                },
            }));
        }
        Ok(sphere_trim(topo, face, surface)?.map(|geom| Self { geom }))
    }

    /// Whether `point`, on the face's sphere, lies on the face: within
    /// `near` of a wire counts as on it.
    pub fn holds(&self, point: Point3, near: f64) -> bool {
        let (on, close) = self.reads(point, near);
        on || close
    }

    /// Whether `point`, on the face's sphere, lies inside the face farther
    /// than `near` from every wire.
    pub fn holds_clear(&self, point: Point3, near: f64) -> bool {
        let (on, close) = self.reads(point, near);
        on && !close
    }

    /// Whether `point`, on the face's surface, lies on the face, and whether
    /// it lies within `near` of a wire.
    pub fn reads(&self, point: Point3, near: f64) -> (bool, bool) {
        match &self.geom {
            // A loop grazes along the whole of its planes; a point is near
            // the face's boundary only where the other loops admit it too.
            FaceGeom::Sphere { loops, .. } => (
                loops.iter().all(|l| l.admits(point, 0.0)),
                loops.iter().all(|l| l.admits(point, near))
                    && loops.iter().any(|l| l.borders(point, near)),
            ),
            FaceGeom::SphereTrim {
                frame,
                trim,
                away,
                beyond,
                ..
            } => {
                let project = |p: Point3| frame.project(p);
                let (u, v) = frame.project(point);
                let (on, close) = trim.contains(u, v, *away, frame.radius_at(v), near, &project);
                (on != *beyond, close)
            }
            _ => (true, false),
        }
    }
}

/// A torus face's wires, to read whether a point of its torus lies on the
/// face itself, as the ray cast reads the face: the whole torus, a band of
/// whole turns, or a patch in `(u, v)`.
pub struct TorusFaceTrim {
    geom: FaceGeom,
}

impl TorusFaceTrim {
    /// The trim of a torus face. `None` for any other surface, or a face
    /// whose wires the ray cast cannot read.
    ///
    /// # Errors
    ///
    /// Returns [`AlgoError`] if a topology lookup fails.
    pub fn new(
        topo: &Topology,
        face_id: brepkit_topology::face::FaceId,
    ) -> Result<Option<Self>, AlgoError> {
        let face = topo.face(face_id)?;
        let brepkit_topology::face::FaceSurface::Torus(surface) = face.surface() else {
            return Ok(None);
        };
        Ok(torus_face_geom(topo, face_id, face, surface)?.map(|geom| Self { geom }))
    }

    /// Whether `point`, on the face's torus, lies on the face: within
    /// `near` of a wire counts as on it.
    pub fn holds(&self, point: Point3, near: f64) -> bool {
        let (on, close) = self.reads(point, near);
        on || close
    }

    /// Whether `point`, on the face's torus, lies inside the face farther
    /// than `near` from every wire.
    pub fn holds_clear(&self, point: Point3, near: f64) -> bool {
        let (on, close) = self.reads(point, near);
        on && !close
    }

    /// Whether `point`, on the face's surface, lies on the face, and whether
    /// it lies within `near` of a wire.
    pub fn reads(&self, point: Point3, near: f64) -> (bool, bool) {
        match &self.geom {
            FaceGeom::Torus {
                surface,
                v_band,
                u_band,
            } => {
                let (u, v) = surface.project_point(point);
                // Each border read round the circle, in the angle `near`
                // spans there.
                let read = |along: f64, (start, span): (f64, f64), near: f64| {
                    let from = (along - start).rem_euclid(TAU);
                    let to_end = (from - span).abs();
                    (
                        from <= span,
                        from.min(TAU - from) <= near || to_end.min(TAU - to_end) <= near,
                    )
                };
                let mut on = true;
                let mut close = false;
                if let Some(band) = v_band {
                    let (inside, by) = read(v, *band, near / surface.minor_radius().max(near));
                    on &= inside;
                    close |= by;
                }
                if let Some(band) = u_band {
                    let ring = torus_radius_at(surface, v).max(near);
                    let (inside, by) = read(u, *band, near / ring);
                    on &= inside;
                    close |= by;
                }
                (on, close)
            }
            FaceGeom::TorusTrim {
                surface,
                trim,
                v_mid,
                holes_only,
            } => {
                let (inside, close) = torus_trim_reads(surface, trim, *v_mid, point, near);
                (inside != *holes_only, close)
            }
            _ => (true, false),
        }
    }
}

impl UvEdge {
    /// The `v` where the edge between samples `a` and `b` (offset `ga` and
    /// `gb` from `u`) reaches `u`, found on the curve by regula falsi with
    /// the Illinois step.
    fn v_at(
        &self,
        a: (f64, f64, f64),
        b: (f64, f64, f64),
        (ga, gb): (f64, f64),
        u: f64,
        project: &dyn Fn(Point3) -> (f64, f64),
    ) -> f64 {
        let (mut t_lo, mut g_lo, mut v_lo) = (a.0, ga, a.2);
        let (mut t_hi, mut g_hi, mut v_hi) = (b.0, gb, b.2);
        if g_lo == 0.0 {
            return v_lo;
        }
        if g_hi == 0.0 {
            return v_hi;
        }
        // `ga` and `gb` have opposite signs (a crossing) and neither is zero,
        // and each step keeps the bracket, so `g_hi - g_lo` never vanishes.
        let mut side = 0_i8;
        for _ in 0..64 {
            let t = (t_lo * g_hi - t_hi * g_lo) / (g_hi - g_lo);
            let (tu, tv) = project(self.curve.evaluate_with_endpoints(t, self.start, self.end));
            let g = wrap_pi(tu - u);
            if g.abs() <= 1e-14 || (t_hi - t_lo).abs() <= 1e-15 * t_lo.abs().max(1.0) {
                return tv;
            }
            if (g < 0.0) == (g_lo < 0.0) {
                (t_lo, g_lo, v_lo) = (t, g, tv);
                if side == -1 {
                    g_hi *= 0.5;
                }
                side = -1;
            } else {
                (t_hi, g_hi, v_hi) = (t, g, tv);
                if side == 1 {
                    g_lo *= 0.5;
                }
                side = 1;
            }
        }
        (v_hi - v_lo).madd(g_lo / (g_lo - g_hi), v_lo)
    }
}

/// Whether a cylinder or cone face is a band or a patch between two rulings,
/// which a constant `v` range and one `u` gap read exactly: every edge of
/// each wire a line (a ruling, on these surfaces) running between the wire's
/// lowest and highest `v`, or an arc keeping one of those two.
fn is_uv_rectangle(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    project: &dyn Fn(Point3) -> (f64, f64),
) -> Result<bool, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;
    let eps = 1e-9;
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let wire = topo.wire(wid)?;
        let mut ends = Vec::with_capacity(wire.edges().len());
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let (s, e) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (vs, ve) = (project(s).1, project(e).1);
            lo = lo.min(vs).min(ve);
            hi = hi.max(vs).max(ve);
            ends.push((edge.curve(), s, e, vs, ve));
        }
        let scale = eps * lo.abs().max(hi.abs()).max(1.0);
        let at_end = |v: f64| (v - lo).abs() <= scale || (v - hi).abs() <= scale;
        for (curve, s, e, vs, ve) in ends {
            let fits = match curve {
                EdgeCurve::Line => {
                    (s - e).length() <= scale
                        || ((vs - lo).abs() <= scale && (ve - hi).abs() <= scale)
                        || ((vs - hi).abs() <= scale && (ve - lo).abs() <= scale)
                }
                EdgeCurve::Circle(_) => {
                    let (t0, t1) = curve.domain_with_endpoints(s, e);
                    let mid = project(curve.evaluate_with_endpoints(f64::midpoint(t0, t1), s, e)).1;
                    at_end(vs) && (vs - ve).abs() <= scale && (vs - mid).abs() <= scale
                }
                EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => false,
            };
            if !fits {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

/// Collect full-circumference v-band holes carved out of a cylindrical face.
///
/// Each inner wire is sampled and projected into `(u, v)`. A wire is treated
/// as a band only when its u-samples wrap the full circumference; the band's
/// `[v_lo, v_hi]` is the projected axial span. Returns one entry per qualifying
/// inner wire — a count short of `face.inner_wires().len()` signals a
/// non-banded hole, which the caller uses to force the polygon fallback.
fn cylinder_hole_bands(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    cyl: &brepkit_math::surfaces::CylindricalSurface,
) -> Result<Vec<(f64, f64)>, AlgoError> {
    let mut bands = Vec::with_capacity(face.inner_wires().len());
    for &iw in face.inner_wires() {
        let pts = wire_polygon(topo, iw)?;
        if pts.len() < 3 {
            continue;
        }
        let mut v_lo = f64::INFINITY;
        let mut v_hi = f64::NEG_INFINITY;
        let mut u_min = f64::INFINITY;
        let mut u_max = f64::NEG_INFINITY;
        for p in &pts {
            let (u, v) = cyl.project_point(*p);
            v_lo = v_lo.min(v);
            v_hi = v_hi.max(v);
            u_min = u_min.min(u);
            u_max = u_max.max(u);
        }
        // Only full-circumference bands qualify: a partial-arc hole would be
        // over-excluded by a v-band test.
        let wraps_full = (u_max - u_min) >= TAU - 1e-3;
        if wraps_full && v_hi > v_lo {
            bands.push((v_lo, v_hi));
        }
    }
    Ok(bands)
}

/// Count ray crossings against a face geometry.
///
/// The second component reports a degenerate encounter: a hit (accepted or
/// barely rejected) grazing the face's boundary, patch limit, or an in-plane
/// face — the parity contribution of such a ray is unreliable.
#[inline]
fn ray_geom_crossings(
    origin: Point3,
    ray_dir: Vec3,
    geom: &FaceGeom,
    tol: Tolerance,
) -> (i32, bool) {
    match geom {
        FaceGeom::Planar {
            verts,
            holes,
            circle_holes,
            arcs,
            hole_arcs,
            normal,
            d,
        } => ray_face_crossing(
            origin,
            ray_dir,
            (verts, arcs),
            (holes, hole_arcs),
            circle_holes,
            *normal,
            *d,
            tol,
        ),
        FaceGeom::Cylinder {
            surface,
            v_min,
            v_max,
            hole_bands,
            u_gap,
            trim,
        } => ray_cylinder_crossings(
            origin,
            ray_dir,
            surface,
            (*v_min, *v_max),
            hole_bands,
            *u_gap,
            trim.as_ref(),
            tol,
        ),
        FaceGeom::Cone {
            surface,
            v_min,
            v_max,
            u_gap,
            trim,
        } => ray_cone_crossings(
            origin,
            ray_dir,
            surface,
            (*v_min, *v_max),
            *u_gap,
            trim.as_ref(),
            tol,
        ),
        FaceGeom::Torus {
            surface,
            v_band,
            u_band,
        } => ray_torus_crossings(origin, ray_dir, surface, *v_band, *u_band, tol),
        FaceGeom::TorusTrim {
            surface,
            trim,
            v_mid,
            holes_only,
        } => ray_torus_trim_crossings(origin, ray_dir, surface, (trim, *v_mid, *holes_only), tol),
        FaceGeom::Sphere { surface, loops } => {
            ray_sphere_crossings(origin, ray_dir, surface, loops, tol)
        }
        FaceGeom::SphereTrim {
            surface,
            frame,
            trim,
            away,
            beyond,
        } => ray_sphere_trim_crossings(origin, ray_dir, surface, frame, trim, *away, *beyond, tol),
        FaceGeom::Extrusion {
            profile,
            along,
            trim,
            samples,
        } => ray_extrusion_crossings(
            origin,
            ray_dir,
            profile,
            samples,
            *along,
            trim.as_ref(),
            tol,
        ),
        FaceGeom::Nurbs { surface, trim } => {
            ray_nurbs_crossings(origin, ray_dir, surface, trim, tol)
        }
        FaceGeom::NurbsSpans(geom) => geom.crossings(origin, ray_dir, tol),
    }
}

/// Count ray crossings with a NURBS face: each place the ray meets its
/// surface ahead of `origin` that its wires hold.
fn ray_nurbs_crossings(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::nurbs::intersection::RaySurface,
    trim: &NurbsTrim,
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let found = surface.hits(origin, ray_dir, near);
    let mut crossings = 0;
    let mut suspicious = found.grazed;
    for hit in found.hits {
        let (u, v) = trim.scaled(hit.u, hit.v);
        let (on_face, by_wire) = trim.trim.contains(u, v, 1.0, trim.u_len, near, &|p| {
            trim.project(surface.surface(), p)
        });
        suspicious |= hit.t.abs() <= near || by_wire;
        if hit.t > near && on_face {
            crossings += 1;
        }
    }
    (crossings, suspicious)
}

/// Samples of an extrusion's profile every ray reads the same: the first
/// intervals' bounds (even steps and the interior knots), the profile's
/// points there and at each interval's middle, at the even steps alone (a
/// ray along the extrusion is tested against those), and its two ends.
struct ProfileSamples {
    breaks: Vec<f64>,
    at_breaks: Vec<Point3>,
    at_middles: Vec<Point3>,
    at_steps: Vec<Point3>,
    ends: [Point3; 2],
    hull: Option<FlatBox>,
}

/// A box about an extrusion's profile in the plane square to the
/// extrusion, in two axes `e` there: the profile's control points' extent
/// along each, which holds the profile (its weights all positive). A ray
/// whose line, seen along the extrusion, passes the box by more than the
/// tolerance meets the profile nowhere near, so its crossing test reads
/// nothing.
struct FlatBox {
    e: [Vec3; 2],
    lo: [f64; 2],
    hi: [f64; 2],
    /// The largest coordinate of a control point, which bounds the rounding.
    scale: f64,
}

impl FlatBox {
    fn new(profile: &brepkit_math::nurbs::curve::NurbsCurve, along: Vec3) -> Option<Self> {
        let axis = along.normalize().ok()?;
        if !profile.weights().iter().all(|&w| w > 0.0) {
            return None;
        }
        let seed = if axis.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let e0 = (seed - axis * axis.dot(seed)).normalize().ok()?;
        let e = [e0, axis.cross(e0)];
        let (mut lo, mut hi, mut scale) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2], 1.0_f64);
        for p in profile.control_points() {
            let x = Vec3::new(p.x(), p.y(), p.z());
            for k in 0..2 {
                let c = e[k].dot(x);
                lo[k] = lo[k].min(c);
                hi[k] = hi[k].max(c);
            }
            scale = scale.max(p.x().abs()).max(p.y().abs()).max(p.z().abs());
        }
        lo.iter()
            .chain(&hi)
            .all(|c| c.is_finite())
            .then_some(Self { e, lo, hi, scale })
    }

    /// Whether the line through `origin` along `ray_dir` passes the box, seen
    /// along the extrusion, by more than `near` and the rounding of the
    /// crossing test's own reading (or, for a ray the test reads as running
    /// along the extrusion, `along_ray`, whether `origin` lies that far from
    /// the box). A ray all but along the extrusion that the test still reads
    /// across it is never passed over: seen along the extrusion its direction
    /// is mostly rounding.
    fn misses(&self, origin: Point3, ray_dir: Vec3, along_ray: bool, near: f64) -> bool {
        let o = Vec3::new(origin.x(), origin.y(), origin.z());
        let scale = self
            .scale
            .max(origin.x().abs())
            .max(origin.y().abs())
            .max(origin.z().abs());
        let margin = near + 1e-9 * scale;
        let oc = [self.e[0].dot(o), self.e[1].dot(o)];
        if along_ray {
            return (0..2).any(|k| self.lo[k] - oc[k] > margin || oc[k] - self.hi[k] > margin);
        }
        let r = [self.e[0].dot(ray_dir), self.e[1].dot(ray_dir)];
        let r_len = r[0].hypot(r[1]);
        if r_len <= 1e-6 * ray_dir.length() {
            return false;
        }
        let side = |c0: f64, c1: f64| ((c0 - oc[0]) * r[1] - (c1 - oc[1]) * r[0]) / r_len;
        let sides = [
            side(self.lo[0], self.lo[1]),
            side(self.lo[0], self.hi[1]),
            side(self.hi[0], self.lo[1]),
            side(self.hi[0], self.hi[1]),
        ];
        sides.iter().all(|&f| f > margin) || sides.iter().all(|&f| f < -margin)
    }
}

impl ProfileSamples {
    const SAMPLES: usize = 64;

    fn new(profile: &brepkit_math::nurbs::curve::NurbsCurve, along: Vec3) -> Self {
        const SAMPLES: usize = ProfileSamples::SAMPLES;
        let (v0, v1) = profile.domain();
        let at = |k: usize| v0 + (v1 - v0) * (k as f64 / SAMPLES as f64);
        // The samples and the profile's interior knots bound the first
        // intervals, so a narrow knot span is never read through one coarse
        // interval's chords.
        let mut breaks: Vec<f64> = (0..=SAMPLES).map(at).collect();
        breaks.extend(
            profile
                .knots()
                .iter()
                .copied()
                .filter(|&k| k > v0 && k < v1),
        );
        breaks.sort_by(f64::total_cmp);
        breaks.dedup_by(|a, b| (*a - *b).abs() <= 1e-12 * (v1 - v0).abs());
        Self {
            at_breaks: breaks.iter().map(|&v| profile.evaluate(v)).collect(),
            at_middles: breaks
                .windows(2)
                .map(|w| profile.evaluate(f64::midpoint(w[0], w[1])))
                .collect(),
            at_steps: (0..=SAMPLES).map(|k| profile.evaluate(at(k))).collect(),
            ends: [profile.evaluate(v0), profile.evaluate(v1)],
            hull: FlatBox::new(profile, along),
            breaks,
        }
    }
}

/// Count ray crossings with an extrusion `profile(v) + s along`, `s` in
/// `[0, 1]`: across `along` the ray is a line in the profile's projection,
/// and each place the profile crosses that line is a hit, on the face when
/// the face is the whole patch or its `trim` holds it.
fn ray_extrusion_crossings(
    origin: Point3,
    ray_dir: Vec3,
    profile: &brepkit_math::nurbs::curve::NurbsCurve,
    samples: &ProfileSamples,
    along: Vec3,
    trim: Option<&ExtrusionTrim>,
    tol: Tolerance,
) -> (i32, bool) {
    const MAX_DEPTH: u32 = 8;
    let near = 10.0 * tol.linear;
    let Ok(axis) = along.normalize() else {
        return (0, true);
    };
    let flat = |x: Vec3| x - axis * axis.dot(x);
    let rp = flat(ray_dir);
    let rp_len = rp.length();
    let along_ray = rp_len <= 1e-12 * ray_dir.length();
    if samples
        .hull
        .as_ref()
        .is_some_and(|hull| hull.misses(origin, ray_dir, along_ray, near))
    {
        return (0, false);
    }
    if along_ray {
        // Along the extrusion: the ray runs in the surface or misses it.
        let grazes = samples
            .at_steps
            .iter()
            .any(|&p| flat(p - origin).length() <= near);
        return (0, grazes);
    }
    let side_of = |p: Point3| flat(p - origin).cross(rp).dot(axis) / rp_len;
    let side = |v: f64| side_of(profile.evaluate(v));
    let ends = samples.ends;
    let along_len2 = along.dot(along);
    // Two crossings inside one sample interval leave its ends on one side of
    // the ray. The distance to the ray's line changes no faster than the
    // profile's arc length, so an interval with an end farther from the line
    // than its length holds no crossing; any other is halved down to a leaf
    // (or until both ends lie on the line), and each leaf is read by its sign
    // change.
    // The first intervals are the samples' (see `ProfileSamples`); each
    // interval carries the profile's points at its ends, and the first ones
    // their middles too.
    let breaks = &samples.breaks;
    let mut leaves: Vec<(f64, f64, f64, f64)> = Vec::new();
    #[allow(clippy::type_complexity)]
    let mut stack: Vec<(f64, f64, f64, f64, u32, Point3, Point3, Option<Point3>)> =
        (0..breaks.len().saturating_sub(1))
            .rev()
            .map(|i| {
                let (pa, pb) = (samples.at_breaks[i], samples.at_breaks[i + 1]);
                let mid = Some(samples.at_middles[i]);
                (
                    breaks[i],
                    breaks[i + 1],
                    side_of(pa),
                    side_of(pb),
                    0,
                    pa,
                    pb,
                    mid,
                )
            })
            .collect();
    while let Some((a, b, fa, fb, depth, pa, pb, mid)) = stack.pop() {
        let m = f64::midpoint(a, b);
        let pm = mid.unwrap_or_else(|| profile.evaluate(m));
        let (flat_a, flat_m, flat_b) = (flat(pa - origin), flat(pm - origin), flat(pb - origin));
        let length = 1.5 * ((flat_m - flat_a).length() + (flat_b - flat_m).length());
        if fa.abs().max(fb.abs()) > length + near {
            continue;
        }
        if depth >= MAX_DEPTH || fa.abs().max(fb.abs()) <= near {
            leaves.push((a, b, fa, fb));
            continue;
        }
        let fm = side_of(pm);
        stack.push((m, b, fm, fb, depth + 1, pm, pb, None));
        stack.push((a, m, fa, fm, depth + 1, pa, pm, None));
    }
    let reach = near / along_len2.sqrt();
    let count = |v: f64, crossings: &mut i32, suspicious: &mut bool| {
        let q = profile.evaluate(v);
        let w = flat(q - origin);
        let t = w.dot(rp) / (rp_len * rp_len);
        let hit = origin + ray_dir * t;
        let s = (hit - q).dot(along) / along_len2;
        let (on_face, by_wire) = if let Some(trim) = trim {
            let (d0, d1) = trim.frame.domain;
            trim.trim.contains(
                (v - d0) / (d1 - d0) * trim.frame.turn,
                s * along_len2.sqrt(),
                1.0,
                trim.length,
                near,
                &|p| trim.frame.project(profile, p),
            )
        } else {
            (
                (0.0..=1.0).contains(&s),
                s.abs() <= reach || (s - 1.0).abs() <= reach,
            )
        };
        *suspicious |= (t * ray_dir.length()).abs() <= near
            || by_wire
            || ends.iter().any(|e| (*e - q).length() <= near);
        if t * ray_dir.length() > near && on_face {
            *crossings += 1;
        }
    };
    // Leaves come in order of `v`, and the pruned gaps between them keep one
    // sign. A value within `near` of the line has none: the profile crosses
    // there once when the signs before and after it differ (counted once,
    // whichever leaves share the point), and touches when they agree.
    let sign = |f: f64| {
        if f.abs() <= near {
            0
        } else if f > 0.0 {
            1
        } else {
            -1
        }
    };
    let mut crossings = 0;
    let mut suspicious = false;
    let mut last_sign = 0_i32;
    let mut on_line: Option<f64> = None;
    let settle = |s: i32,
                  on_line: &mut Option<f64>,
                  last_sign: &mut i32,
                  crossings: &mut i32,
                  suspicious: &mut bool| {
        if let Some(v) = on_line.take() {
            if *last_sign != 0 && *last_sign != s {
                count(v, crossings, suspicious);
            } else {
                *suspicious = true;
            }
        }
        *last_sign = s;
    };
    for (lo_v, hi_v, fa, fb) in leaves {
        let (sa, sb) = (sign(fa), sign(fb));
        if sa != 0 {
            settle(
                sa,
                &mut on_line,
                &mut last_sign,
                &mut crossings,
                &mut suspicious,
            );
        } else if on_line.is_none() {
            on_line = Some(lo_v);
        }
        if sa != 0 && sb != 0 && sa != sb {
            let (mut lo, mut hi, mut f_lo) = (lo_v, hi_v, fa);
            for _ in 0..60 {
                let mid = f64::midpoint(lo, hi);
                let f_mid = side(mid);
                if (f_mid > 0.0) == (f_lo > 0.0) {
                    lo = mid;
                    f_lo = f_mid;
                } else {
                    hi = mid;
                }
            }
            count(f64::midpoint(lo, hi), &mut crossings, &mut suspicious);
        }
        if sb == 0 {
            if on_line.is_none() {
                on_line = Some(hi_v);
            }
        } else if sa == 0 {
            settle(
                sb,
                &mut on_line,
                &mut last_sign,
                &mut crossings,
                &mut suspicious,
            );
        } else {
            last_sign = sb;
        }
    }
    suspicious |= on_line.is_some();
    (crossings, suspicious)
}

/// Count ray crossings with a spherical face: the ray/sphere roots whose hit
/// lies in every loop's region. A tangent ray counts none; a hit within
/// tolerance of a loop's plane marks the ray suspicious.
fn ray_sphere_crossings(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::surfaces::SphericalSurface,
    loops: &[SphereLoop],
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let mut crossings = 0;
    let mut suspicious = false;
    for hit in sphere_hits(origin, ray_dir, surface, tol)
        .into_iter()
        .flatten()
    {
        suspicious |= loops.iter().any(|l| l.grazes(hit, near));
        if loops.iter().all(|l| l.admits(hit, tol.linear)) {
            crossings += 1;
        }
    }
    (crossings, suspicious)
}

/// The ray's hits on the sphere past its origin; none for a ray that misses
/// it or only touches it.
fn sphere_hits(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::surfaces::SphericalSurface,
    tol: Tolerance,
) -> [Option<Point3>; 2] {
    let r = surface.radius();
    let m = origin - surface.center();
    let a = ray_dir.dot(ray_dir);
    let b = 2.0 * m.dot(ray_dir);
    let c = r.madd(-r, m.dot(m));
    let disc = b.madd(b, -4.0 * a * c);
    if disc < 1e-12 * a * r * r {
        return [None, None];
    }
    let sqrt_disc = disc.sqrt();
    [(-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)]
        .map(|t| (t > tol.linear).then(|| origin + ray_dir * t))
}

/// Count ray crossings with a spherical face read by its [`UvTrim`]: each
/// hit is on the face when a ray from it along `v` crosses the wires an odd
/// number of times, one more when the face holds the pole it runs toward.
#[allow(clippy::too_many_arguments)]
fn ray_sphere_trim_crossings(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::surfaces::SphericalSurface,
    frame: &SphereFrame,
    trim: &UvTrim,
    away: f64,
    beyond: bool,
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let project = |p: Point3| frame.project(p);
    let mut crossings = 0;
    let mut suspicious = false;
    for hit in sphere_hits(origin, ray_dir, surface, tol)
        .into_iter()
        .flatten()
    {
        let (u, v) = frame.project(hit);
        let (on, close) = trim.contains(u, v, away, frame.radius_at(v), near, &project);
        suspicious |= close;
        crossings += i32::from(on != beyond);
    }
    (crossings, suspicious)
}

/// Longitude `u` and, as `v`, the length along the meridian from the equator
/// (a length, as on a cone or cylinder), on a sphere about an axis of its
/// own.
struct SphereFrame {
    center: Point3,
    radius: f64,
    axis: Vec3,
    x: Vec3,
    y: Vec3,
}

impl SphereFrame {
    fn new(center: Point3, radius: f64, axis: Vec3) -> Option<Self> {
        let helper = if axis.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let x = axis.cross(helper).normalize().ok()?;
        let y = axis.cross(x);
        Some(Self {
            center,
            radius,
            axis,
            x,
            y,
        })
    }

    /// A point's `(u, v)`, by its direction from the centre (so a chord
    /// reads as the great-circle arc it projects to).
    fn project(&self, p: Point3) -> (f64, f64) {
        let w = p - self.center;
        let len = w.length();
        if len < 1e-15 {
            return (0.0, 0.0);
        }
        (
            w.dot(self.y).atan2(w.dot(self.x)).rem_euclid(TAU),
            self.radius * (w.dot(self.axis) / len).clamp(-1.0, 1.0).asin(),
        )
    }

    /// The radius of the latitude circle at `v`.
    fn radius_at(&self, v: f64) -> f64 {
        self.radius * (v / self.radius).cos()
    }
}

/// Which way a sphere face's ray runs along `v` (`true` toward the north
/// pole) and whether it also crosses the face at the pole it runs toward,
/// from each wire's turns about the axis and its twice-signed area in
/// `(u, v)`, the face on the wire's left. A total of one turn holds the
/// north pole, minus one the south; with none, a wire that winds makes a
/// band and a counter-clockwise wire a patch, holding neither pole, and a
/// face whose every wire is a clockwise hole holds both. A wire of no more
/// than `area_tol` (a seam run there and back) says nothing. `None` for more
/// than a turn.
fn sphere_pole_side(wires: &[(i64, f64)], area_tol: f64) -> Option<(bool, bool)> {
    let total: i64 = wires.iter().map(|w| w.0).sum();
    let winds = wires.iter().any(|w| w.0 != 0);
    let patch = wires.iter().any(|w| w.0 == 0 && w.1 > area_tol);
    match total {
        1 => Some((false, false)),
        -1 => Some((true, false)),
        0 if winds || patch => Some((true, false)),
        0 => Some((false, true)),
        _ => None,
    }
}

/// Each wire's whole turns about `frame`'s axis and its twice-signed area in
/// `(u, v)`. `None` when two samples lie more than an eighth of a turn apart
/// in `u` (the wire runs too near a pole to read) or a turn is not whole.
fn sphere_wire_turns(wires: &[Vec<Point3>], frame: &SphereFrame) -> Option<Vec<(i64, f64)>> {
    wires
        .iter()
        .map(|pts| {
            let uv: Vec<(f64, f64)> = pts.iter().map(|p| frame.project(*p)).collect();
            let (mut turn, mut twice_area, mut u) = (0.0, 0.0, uv[0].0);
            for i in 0..uv.len() {
                let (a, b) = (uv[i], uv[(i + 1) % uv.len()]);
                let du = wrap_pi(b.0 - a.0);
                if du.abs() > std::f64::consts::FRAC_PI_4 {
                    return None;
                }
                twice_area += u.madd(b.1, -(u + du) * a.1);
                u += du;
                turn += du;
            }
            let turns = (turn / TAU).round();
            if (turn - turns * TAU).abs() > 1e-6 {
                return None;
            }
            #[allow(clippy::cast_possible_truncation)]
            Some((turns as i64, twice_area))
        })
        .collect()
}

/// A spherical face as a [`FaceGeom::SphereTrim`]: its wires in `(u, v)`
/// about a candidate axis whose poles lie clear of them (the clearest that
/// reads), the ray run away from the pole the face holds
/// ([`sphere_pole_side`]). `None` when no candidate keeps the poles a few
/// degrees from the wires and reads them.
fn sphere_trim(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    surface: &brepkit_math::surfaces::SphericalSurface,
) -> Result<Option<FaceGeom>, AlgoError> {
    const SAMPLES: u32 = 32;
    let center = surface.center();
    let r = surface.radius();
    // Each wire's samples in traversal order.
    let mut wires: Vec<Vec<Point3>> = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let mut pts = Vec::new();
        for oe in topo.wire(wid)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let start = topo.vertex(edge.start())?.point();
            let end = topo.vertex(edge.end())?.point();
            let curve = edge.curve();
            if matches!(curve, brepkit_topology::edge::EdgeCurve::Line)
                && (end - start).length() < 1e-12
            {
                continue;
            }
            let (t0, t1) = curve.domain_with_endpoints(start, end);
            let mut run: Vec<Point3> = (0..=SAMPLES)
                .map(|k| {
                    let t = (t1 - t0).madd(f64::from(k) / f64::from(SAMPLES), t0);
                    curve.evaluate_with_endpoints(t, start, end)
                })
                .collect();
            if edge.start() != edge.end() && (run[0] - start).length() > (run[0] - end).length() {
                run.reverse();
            }
            if !oe.is_forward() {
                run.reverse();
            }
            run.pop();
            pts.extend(run);
        }
        if pts.len() < 3 {
            return Ok(None);
        }
        wires.push(pts);
    }
    let reach = |axis: Vec3| {
        wires.iter().flatten().fold(0.0_f64, |m, p| {
            let w = *p - center;
            m.max((w.dot(axis) / w.length().max(1e-300)).abs())
        })
    };
    let mut candidates: Vec<(f64, Vec3)> = [
        surface.z_axis(),
        surface.x_axis(),
        surface.y_axis(),
        Vec3::new(
            0.447_213_595_499_957_9,
            0.547_722_557_505_166_1,
            std::f64::consts::FRAC_1_SQRT_2,
        ),
        Vec3::new(-0.5, 0.763_762_615_825_973_4, 0.408_248_290_463_863),
        Vec3::new(
            0.597_614_304_667_196_8,
            -0.377_964_473_009_227_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ),
    ]
    .into_iter()
    .map(|axis| (reach(axis), axis))
    .filter(|(m, _)| *m <= 3.0_f64.to_radians().cos())
    .collect();
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (_, axis) in candidates {
        let Some(frame) = SphereFrame::new(center, r, axis) else {
            continue;
        };
        let Some((north, beyond)) =
            sphere_wire_turns(&wires, &frame).and_then(|w| sphere_pole_side(&w, 1e-9 * r))
        else {
            continue;
        };
        let project = |p: Point3| frame.project(p);
        let Some(trim) = UvTrim::new(topo, face, &project, &|v| frame.radius_at(v))? else {
            return Ok(None);
        };
        return Ok(Some(FaceGeom::SphereTrim {
            surface: surface.clone(),
            frame,
            trim,
            away: if north { 1.0 } else { -1.0 },
            beyond,
        }));
    }
    Ok(None)
}

/// A spherical face's loops as [`SphereLoop`]s, each wire walked in its
/// traversal direction (a region on the left about the sphere's outward
/// normal, reversed faces included). `None` when a loop is neither planar nor
/// made of circle arcs that bound a convex patch or a convex hole.
fn sphere_face_loops(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    surface: &brepkit_math::surfaces::SphericalSurface,
) -> Result<Option<Vec<SphereLoop>>, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;
    const SAMPLES: usize = 8;
    let r = surface.radius();
    let slack = 1e-9 * r.max(1.0);
    let mut loops = Vec::new();
    let mut arc_loops = Vec::new();
    for wire_id in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        let wire = topo.wire(wire_id)?;
        // Each edge's samples in traversal order, and its circle if it is one.
        let mut edges: Vec<(Vec<Point3>, Option<brepkit_math::curves::Circle3D>)> = Vec::new();
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let (sp, ep) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            let mut pts: Vec<Point3> = (0..=SAMPLES)
                .map(|k| {
                    #[allow(clippy::cast_precision_loss)]
                    let f = k as f64 / SAMPLES as f64;
                    edge.curve()
                        .evaluate_with_endpoints(t0 + (t1 - t0) * f, sp, ep)
                })
                .collect();
            if !oe.is_forward() {
                pts.reverse();
            }
            let circle = match edge.curve() {
                EdgeCurve::Circle(c) => Some(c.clone()),
                EdgeCurve::Line | EdgeCurve::Ellipse(_) | EdgeCurve::NurbsCurve(_) => None,
            };
            edges.push((pts, circle));
        }
        let all: Vec<Point3> = edges.iter().flat_map(|(p, _)| p.iter().copied()).collect();
        if all.len() < 3 {
            return Ok(None);
        }
        // Twice the loop's vector area: a loop that only runs along a seam and
        // back encloses none, and its direction is rounding noise.
        let area = all.iter().zip(all.iter().cycle().skip(1)).fold(
            Vec3::new(0.0, 0.0, 0.0),
            |acc, (a, b)| {
                acc + Vec3::new(
                    (a.y() - b.y()) * (a.z() + b.z()),
                    (a.z() - b.z()) * (a.x() + b.x()),
                    (a.x() - b.x()) * (a.y() + b.y()),
                )
            },
        );
        if area.length() <= 1e-9 * r * r {
            return Ok(None);
        }
        let normal = area * (1.0 / area.length());
        let centroid = all.iter().fold(Vec3::new(0.0, 0.0, 0.0), |acc, p| {
            acc + Vec3::new(p.x(), p.y(), p.z())
        }) * (1.0 / f64::from(u32::try_from(all.len()).unwrap_or(u32::MAX)));
        let centroid = Point3::new(centroid.x(), centroid.y(), centroid.z());
        if all
            .iter()
            .all(|p| (*p - centroid).dot(normal).abs() <= slack)
        {
            loops.push(SphereLoop::HalfSpaces {
                planes: vec![(centroid, normal)],
                any: false,
            });
            continue;
        }
        if wire_id != face.outer_wire() && edges.iter().any(|(_, circle)| circle.is_none()) {
            match sphere_rim(topo, wire, surface)? {
                Some(rim) => {
                    loops.push(rim);
                    continue;
                }
                None => return Ok(None),
            }
        }
        // Arcs in several planes: each arc's side is the one its left points
        // into at its middle sample.
        let mut planes = Vec::with_capacity(edges.len());
        for (pts, circle) in &edges {
            let Some(circle) = circle else {
                return Ok(None);
            };
            let mid = pts[SAMPLES / 2];
            let tangent = pts[SAMPLES / 2 + 1] - pts[SAMPLES / 2 - 1];
            let Ok(outward) = (mid - surface.center()).normalize() else {
                return Ok(None);
            };
            let side = outward.cross(tangent).dot(circle.normal());
            if side.abs() <= slack {
                return Ok(None);
            }
            planes.push((circle.center(), circle.normal() * side.signum()));
        }
        let holds = |j: usize, want: bool| {
            edges.iter().enumerate().all(|(i, (pts, _))| {
                i == j
                    || pts.iter().all(|p| {
                        let d = (*p - planes[j].0).dot(planes[j].1);
                        if want { d >= -slack } else { d <= slack }
                    })
            })
        };
        let any = if (0..planes.len()).all(|j| holds(j, true)) {
            false
        } else if (0..planes.len()).all(|j| holds(j, false)) {
            true
        } else {
            return Ok(None);
        };
        arc_loops.push((loops.len(), edges, planes.clone(), any));
        loops.push(SphereLoop::HalfSpaces { planes, any });
    }
    // The half-spaces bound the face's region only when each loop's arcs on
    // each circle cover exactly the part of that circle lying on the loop's
    // side of its other planes and within the face's other loops: a column
    // narrower than the ball meets the sphere twice, and its far end would
    // read as part of a dome bounded by its top arcs, while a hole's far run
    // that the outer loop already excludes bounds nothing. Each side meets a
    // circle in one arc, so that part is exact, however short its runs.
    for (at, edges, planes, any) in &arc_loops {
        let s = if *any { -1.0 } else { 1.0 };
        for (j, (_, circle)) in edges.iter().enumerate() {
            let Some(circle) = circle else {
                return Ok(None);
            };
            let rho = circle.radius();
            let mut admitted: AngleSet = vec![(0.0, TAU)];
            for (i, &(c, n)) in planes.iter().enumerate() {
                if i != j {
                    admitted = angle_intersection(&admitted, &side_arc(circle, c, n * s, slack));
                }
            }
            for (k, other) in loops.iter().enumerate() {
                let SphereLoop::HalfSpaces {
                    planes: other_planes,
                    any: other_any,
                } = other
                else {
                    continue;
                };
                if k == *at {
                    continue;
                }
                let sides = other_planes
                    .iter()
                    .map(|&(c, n)| side_arc(circle, c, n, slack));
                let within = if *other_any {
                    angle_union(sides.flatten().collect())
                } else {
                    sides.fold(vec![(0.0, TAU)], |acc, side| {
                        angle_intersection(&acc, &side)
                    })
                };
                admitted = angle_intersection(&admitted, &within);
            }
            let mut covered: AngleSet = Vec::new();
            let mut arcs_on_circle = 0_usize;
            for (pts, other) in edges {
                let same = other.as_ref().is_some_and(|o| {
                    (o.center() - circle.center()).length() <= slack
                        && (o.radius() - rho).abs() <= slack
                        && o.normal().cross(circle.normal()).length() <= 1e-9
                });
                if !same {
                    continue;
                }
                arcs_on_circle += 1;
                let angle = |p: Point3| circle.project(p);
                let (a0, a1) = (angle(pts[0]), angle(pts[pts.len() - 1]));
                let am = angle(pts[pts.len() / 2]);
                let to_end = (a1 - a0).rem_euclid(TAU);
                covered.extend(if (pts[0] - pts[pts.len() - 1]).length() <= slack {
                    angle_arc(0.0, TAU)
                } else if (am - a0).rem_euclid(TAU) <= to_end {
                    angle_arc(a0, to_end)
                } else {
                    angle_arc(a1, TAU - to_end)
                });
            }
            let covered = angle_union(covered);
            let both = angle_intersection(&admitted, &covered);
            let either = angle_union(admitted.iter().chain(&covered).copied().collect());
            #[allow(clippy::cast_precision_loss)]
            let allowance =
                1e-6 * r.max(1.0) / rho * (2 * (admitted.len() + arcs_on_circle)) as f64;
            if admitted.is_empty() || angle_measure(&either) - angle_measure(&both) > allowance {
                return Ok(None);
            }
        }
    }
    Ok(Some(loops))
}

/// The closed arc of `circle` on the side of the plane through `c` that `n`
/// points into (within `slack`).
fn side_arc(circle: &brepkit_math::curves::Circle3D, c: Point3, n: Vec3, slack: f64) -> AngleSet {
    let rho = circle.radius();
    let k = (circle.center() - c).dot(n);
    let (a, b) = (rho * n.dot(circle.u_axis()), rho * n.dot(circle.v_axis()));
    let amp = a.hypot(b);
    if amp <= slack {
        return if k >= -slack {
            vec![(0.0, TAU)]
        } else {
            Vec::new()
        };
    }
    let t = (-slack - k) / amp;
    if t <= -1.0 {
        vec![(0.0, TAU)]
    } else if t > 1.0 {
        Vec::new()
    } else {
        let half = t.acos();
        angle_arc(b.atan2(a) - half, 2.0 * half)
    }
}

/// A set of angles on a circle, as disjoint sorted intervals of `[0, 2π]`.
type AngleSet = Vec<(f64, f64)>;

/// The arc from `start` running `span` counter-clockwise (a whole turn at
/// most).
fn angle_arc(start: f64, span: f64) -> AngleSet {
    if span >= TAU {
        return vec![(0.0, TAU)];
    }
    let a = start.rem_euclid(TAU);
    let b = a + span;
    if b <= TAU {
        vec![(a, b)]
    } else {
        vec![(0.0, b - TAU), (a, TAU)]
    }
}

fn angle_union(mut set: AngleSet) -> AngleSet {
    set.sort_by(|x, y| x.0.total_cmp(&y.0));
    let mut out: AngleSet = Vec::with_capacity(set.len());
    for (a, b) in set {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

fn angle_intersection(x: &AngleSet, y: &AngleSet) -> AngleSet {
    let mut out = Vec::new();
    for &(a0, a1) in x {
        for &(b0, b1) in y {
            let (lo, hi) = (a0.max(b0), a1.min(b1));
            if lo <= hi {
                out.push((lo, hi));
            }
        }
    }
    angle_union(out)
}

fn angle_measure(set: &AngleSet) -> f64 {
    set.iter().map(|(a, b)| b - a).sum()
}

/// A hole's rim as a [`SphereLoop::Rim`], about the direction from the
/// sphere's centre to the rim's centroid. `None` when the rim leaves that
/// open hemisphere, or runs about its projection with the region inside on
/// its left, where the face would be.
fn sphere_rim(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
    surface: &brepkit_math::surfaces::SphericalSurface,
) -> Result<Option<SphereLoop>, AlgoError> {
    const SAMPLES: usize = 64;
    let mut rim: Vec<Point3> = Vec::new();
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge())?;
        let (sp, ep) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        let mut pts: Vec<Point3> = (0..SAMPLES)
            .map(|k| {
                #[allow(clippy::cast_precision_loss)]
                let f = k as f64 / SAMPLES as f64;
                edge.curve()
                    .evaluate_with_endpoints(t0 + (t1 - t0) * f, sp, ep)
            })
            .collect();
        if !oe.is_forward() {
            pts.reverse();
            pts.rotate_right(1);
            if let Some(first) = pts.first_mut() {
                *first = edge.curve().evaluate_with_endpoints(t1, sp, ep);
            }
        }
        rim.extend(pts);
    }
    let center = surface.center();
    let sum = rim
        .iter()
        .fold(Vec3::new(0.0, 0.0, 0.0), |acc, p| acc + (*p - center));
    let Ok(axis) = sum.normalize() else {
        return Ok(None);
    };
    let margin = 1e-6 * surface.radius();
    if rim.iter().any(|p| (*p - center).dot(axis) <= margin) {
        return Ok(None);
    }
    let Ok(frame) = brepkit_math::frame::Frame3::from_normal(center, axis) else {
        return Ok(None);
    };
    let flat: Vec<Point2> = rim.iter().map(|&p| rim_flat(&frame, p)).collect();
    let twice_area: f64 = flat
        .iter()
        .zip(flat.iter().cycle().skip(1))
        .map(|(a, b)| a.x() * b.y() - b.x() * a.y())
        .sum();
    // Seen from outside the sphere down `axis`, a hole's rim runs clockwise
    // about the face on its left.
    if twice_area >= 0.0 {
        return Ok(None);
    }
    Ok(Some(SphereLoop::Rim { frame, flat }))
}

/// Test a single face polygon against a ray for crossing parity.
///
/// Returns +1 for a crossing, 0 for no intersection. Hits inside a hole
/// polygon do not count.
#[inline]
#[allow(clippy::too_many_arguments)]
fn ray_face_crossing(
    origin: Point3,
    ray_dir: Vec3,
    (verts, arcs): (&[Point3], &[Segment]),
    (holes, hole_arcs): (&[Vec<Point3>], &[Vec<Segment>]),
    circle_holes: &[(Point3, f64)],
    normal: Vec3,
    d: f64,
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let denom = normal.dot(ray_dir);
    if denom.abs() < tol.angular {
        // Ray parallel to the plane. If the origin also LIES in the plane the
        // ray travels inside the face's plane — edges and seams there make its
        // parity unreliable.
        let numer = d - dot_normal_point(normal, origin);
        return (0, numer.abs() <= near);
    }
    let numer = d - dot_normal_point(normal, origin);
    let t = numer / denom;
    if t <= tol.linear {
        return (0, false);
    }
    let hit = Point3::new(
        origin.x() + ray_dir.x() * t,
        origin.y() + ray_dir.y() * t,
        origin.z() + ray_dir.z() * t,
    );
    let boundary_graze = dist_to_polygon_boundary(hit, verts) <= near
        || holes
            .iter()
            .any(|h| dist_to_polygon_boundary(hit, h) <= near)
        || circle_holes
            .iter()
            .any(|(c, r)| ((hit - *c).length() - r).abs() <= near)
        || arcs
            .iter()
            .chain(hole_arcs.iter().flatten())
            .any(|a| a.grazes(hit, near));
    // With arcs, the chord polygon is read by crossing parity: a boundary can
    // cross an arc's chord, where the polygon winds twice.
    let within = |poly: &[Point3], segments: &[Segment]| {
        if segments.is_empty() {
            return point_in_face_3d(hit, poly, &normal);
        }
        let in_segments = segments.iter().filter(|a| a.contains(hit)).count() % 2 == 1;
        (winding_in_plane(hit, poly, &normal) % 2 != 0) != in_segments
    };
    if !within(verts, arcs) {
        return (0, boundary_graze);
    }
    if holes.iter().zip(hole_arcs).any(|(h, a)| within(h, a)) {
        return (0, boundary_graze);
    }
    if circle_holes.iter().any(|(c, r)| (hit - *c).length() < *r) {
        return (0, boundary_graze);
    }
    (1, boundary_graze)
}

/// Count ray crossings with a bounded full-period cylindrical face.
///
/// Solves the ray/infinite-cylinder quadratic and counts roots whose axial
/// parameter falls within the face's v-range but outside any `hole_bands`
/// (full-circumference v-ranges carved out of the lateral). Tangent grazes
/// (discriminant ≈ 0) count as zero crossings, which preserves parity.
#[allow(clippy::too_many_arguments)]
fn ray_cylinder_crossings(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::surfaces::CylindricalSurface,
    v_range: (f64, f64),
    hole_bands: &[(f64, f64)],
    u_gap: Option<(f64, f64)>,
    trim: Option<&UvTrim>,
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let (v_min, v_max) = v_range;
    let axis = surface.axis();
    let m = origin - surface.origin();
    let d_perp = ray_dir - axis * ray_dir.dot(axis);
    let m_perp = m - axis * m.dot(axis);

    let a = d_perp.dot(d_perp);
    if a < 1e-14 {
        return (0, false);
    }
    let b = 2.0 * m_perp.dot(d_perp);
    let c = surface.radius().madd(-surface.radius(), m_perp.dot(m_perp));
    let disc = b.madd(b, -4.0 * a * c);
    // Treat near-tangent rays as misses: counting one graze flips parity.
    if disc < 1e-12 * a * surface.radius() * surface.radius() {
        return (0, false);
    }
    let sqrt_disc = disc.sqrt();
    let mut crossings = 0;
    let mut suspicious = false;
    let near_angle = near / surface.radius().max(near);
    for t in [(-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)] {
        if t <= tol.linear {
            continue;
        }
        let hit = Point3::new(
            origin.x() + ray_dir.x() * t,
            origin.y() + ray_dir.y() * t,
            origin.z() + ray_dir.z() * t,
        );
        if let Some(trim) = trim {
            let (u, v) = surface.project_point(hit);
            let project = |p: Point3| surface.project_point(p);
            let (on, close) = trim.contains(u, v, 1.0, surface.radius(), near, &project);
            suspicious |= close;
            crossings += i32::from(on);
            continue;
        }
        let v = axis.dot(hit - surface.origin());
        suspicious |= (v - v_min).abs() <= near || (v - v_max).abs() <= near;
        if v < v_min - tol.linear || v > v_max + tol.linear {
            continue;
        }
        suspicious |= hole_bands
            .iter()
            .any(|&(lo, hi)| (v - lo).abs() <= near || (v - hi).abs() <= near);
        if hole_bands
            .iter()
            .any(|&(lo, hi)| v > lo + tol.linear && v < hi - tol.linear)
        {
            continue;
        }
        // Angular trim for a partial-arc patch: skip a hit on the off-patch
        // portion of the full cylinder (the rounded-rect corner quarter only
        // covers a 90° arc; the other 3/4 is not a real face).
        if let Some(gap) = u_gap {
            let (u, _) = surface.project_point(hit);
            suspicious |= near_gap_border(u, gap, near_angle);
            if u_in_gap(u, gap) {
                continue;
            }
        }
        crossings += 1;
    }
    (crossings, suspicious)
}

/// Whether `u` lies within `eps` of either border of the excluded gap.
fn near_gap_border(u: f64, gap: (f64, f64), eps: f64) -> bool {
    let u = u.rem_euclid(TAU);
    for border in [gap.0.rem_euclid(TAU), gap.1.rem_euclid(TAU)] {
        let d = (u - border).abs();
        if d.min(TAU - d) <= eps {
            return true;
        }
    }
    false
}

/// Count ray crossings with a full-major-revolution toroidal face.
///
/// Roots come from the residual-verified ray/torus quartic in
/// `brepkit_math`; each accepted root's tube angle must fall inside the
/// face's periodic `v_band` (`None` accepts the whole tube). Near-tangent
/// root pairs and hits near the band borders flag the ray as unreliable,
/// mirroring the cylinder/cone grazing conventions.
fn ray_torus_crossings(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::surfaces::ToroidalSurface,
    v_band: Option<(f64, f64)>,
    u_band: Option<(f64, f64)>,
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let Ok(dir) = ray_dir.normalize() else {
        return (0, false);
    };
    let roots = brepkit_math::analytic_intersection::intersect_line_torus(surface, origin, dir);
    let near_angle = near / surface.minor_radius().max(near);
    let mut crossings = 0;
    let mut suspicious = false;
    for (i, &t) in roots.iter().enumerate() {
        if t <= tol.linear {
            continue;
        }
        // A close root pair is a graze: its two crossings cancel in parity
        // only if BOTH land in the band, so flag the ray instead of trusting
        // the count.
        for &t2 in &roots[i + 1..] {
            if (t2 - t).abs() <= near {
                suspicious = true;
            }
        }
        let hit = Point3::new(
            origin.x() + dir.x() * t,
            origin.y() + dir.y() * t,
            origin.z() + dir.z() * t,
        );
        let (u, v) = surface.project_point(hit);
        // Each border read round the circle: a hit just short of the start
        // wraps to nearly a whole turn.
        let near_border = |along: f64, span: f64, near: f64| {
            let to_end = (along - span).abs();
            along.min(TAU - along) <= near || to_end.min(TAU - to_end) <= near
        };
        if let Some((v_start, span)) = v_band {
            let vv = (v - v_start).rem_euclid(TAU);
            suspicious |= near_border(vv, span, near_angle);
            if vv > span {
                continue;
            }
        }
        if let Some((u_start, span)) = u_band {
            let uu = (u - u_start).rem_euclid(TAU);
            // The ring angle a hit's distance spans grows toward the axis.
            let near_ring = near / torus_radius_at(surface, v).max(near);
            suspicious |= near_border(uu, span, near_ring);
            if uu > span {
                continue;
            }
        }
        crossings += 1;
    }
    (crossings, suspicious)
}

/// Whether every open edge of a wire appears in it exactly twice, once each
/// way: the wire runs a chain out and back, as a band's seam between its two
/// closed rims does, and holds no cutout of its own.
fn open_edges_run_there_and_back(
    topo: &Topology,
    edges: &[brepkit_topology::wire::OrientedEdge],
) -> Result<bool, AlgoError> {
    let mut uses: std::collections::HashMap<usize, (u32, u32)> = std::collections::HashMap::new();
    for oe in edges {
        let edge = topo.edge(oe.edge())?;
        if edge.start() == edge.end() {
            continue;
        }
        let entry = uses.entry(oe.edge().index()).or_insert((0, 0));
        if oe.is_forward() {
            entry.0 += 1;
        } else {
            entry.1 += 1;
        }
    }
    Ok(!uses.is_empty() && uses.values().all(|&n| n == (1, 1)))
}

/// The ring-angle band `(u_start, span)` of a torus face that is a partial
/// revolution's whole tube: its outer wire two closed tube circles, each at
/// one ring angle (eight points along it share one), and open arcs running
/// between them along the ring and back ([`open_edges_run_there_and_back`]).
/// The band runs from one circle to the other the way the arcs go. `None`
/// for any other face.
pub fn partial_revolution_band(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    surface: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<(f64, f64)>, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;
    let wire = topo.wire(face.outer_wire())?;
    if !open_edges_run_there_and_back(topo, wire.edges())? {
        return Ok(None);
    }
    let mut ends: Vec<f64> = Vec::new();
    let mut inside: Option<f64> = None;
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge())?;
        let (sp, ep) = (
            topo.vertex(edge.start())?.point(),
            topo.vertex(edge.end())?.point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        let u_at = |f: f64| {
            surface
                .project_point(
                    edge.curve()
                        .evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep),
                )
                .0
        };
        let m = u_at(0.5);
        let holds_u = (0..8).all(|k| wrap_pi(u_at((f64::from(k) + 0.5) / 8.0) - m).abs() <= 1e-9);
        if edge.start() == edge.end() {
            if !matches!(edge.curve(), EdgeCurve::Circle(_)) || !holds_u {
                return Ok(None);
            }
            ends.push(m);
        } else if !matches!(edge.curve(), EdgeCurve::Line) && inside.is_none() {
            inside = Some(m);
        }
    }
    let (&[u0, u1], Some(mid)) = (ends.as_slice(), inside) else {
        return Ok(None);
    };
    let span = (u1 - u0).rem_euclid(TAU);
    if span <= 1e-9 || TAU - span <= 1e-9 {
        return Ok(None);
    }
    Ok(Some(if (mid - u0).rem_euclid(TAU) < span {
        (u0, span)
    } else {
        (u1, TAU - span)
    }))
}

/// A torus patch's point as `(u, v)`, its tube angle `v` taken within half a
/// turn of `v_mid`.
fn torus_patch_uv(
    surface: &brepkit_math::surfaces::ToroidalSurface,
    v_mid: f64,
    p: Point3,
) -> (f64, f64) {
    let (u, v) = surface.project_point(p);
    (u, v_mid + wrap_pi(v - v_mid))
}

/// Whether `point`, on a torus patch's surface, lies on the patch by its
/// `trim` read about `v_mid`, and whether it lies within `near` of one of
/// its wires. The trim's `v` is the tube angle, so the ring's radius and
/// `near` go to it in units of the tube's radius, in which a step along the
/// tube is its angle. A wire at ring angle `g` from the point lies at least
/// `ρ |sin g|` from it, for `ρ` the point's own distance from the axis,
/// whatever the wire's distance is, so the trim reads `g` at `ρ`.
fn torus_trim_reads(
    surface: &brepkit_math::surfaces::ToroidalSurface,
    trim: &UvTrim,
    v_mid: f64,
    point: Point3,
    near: f64,
) -> (bool, bool) {
    let project = |p: Point3| torus_patch_uv(surface, v_mid, p);
    let (u, v) = project(point);
    let tube = surface.minor_radius();
    let ring = torus_radius_at(surface, v);
    trim.contains(u, v, 1.0, ring / tube, near / tube, &project)
}

/// The distance from the torus axis at tube angle `v`.
fn torus_radius_at(surface: &brepkit_math::surfaces::ToroidalSurface, v: f64) -> f64 {
    surface.minor_radius().madd(v.cos(), surface.major_radius())
}

/// The [`FaceGeom`] of a torus face read on its own wires: the whole torus,
/// a band of whole turns, or a patch [`torus_trim_geom`] reads. `None` for
/// a face none of them reads, which keeps the polygon fallback.
fn torus_face_geom(
    topo: &Topology,
    fid: brepkit_topology::face::FaceId,
    face: &brepkit_topology::face::Face,
    surface: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<FaceGeom>, AlgoError> {
    // Toroidal faces without inner wires: the whole torus (degenerate
    // fundamental-polygon boundary yields < 3 distinct polygon points and
    // previously fell out of parity counting entirely) or a full-major-
    // revolution tube band bounded by rim circles. Partial-u patches keep
    // the polygon fallback.
    if face.inner_wires().is_empty() {
        let verts = wire_polygon(topo, face.outer_wire())?;
        // A whole torus's wire runs zero-length placeholders at one point,
        // which the polygon keeps, however many of them there are.
        if verts.len() < 3 || crate::builder::whole_ring(topo, fid).is_some() {
            // Degenerate boundary: the untrimmed whole torus.
            return Ok(Some(FaceGeom::Torus {
                surface: surface.clone(),
                v_band: None,
                u_band: None,
            }));
        }
        if let Some(u_band) = partial_revolution_band(topo, face, surface)? {
            return Ok(Some(FaceGeom::Torus {
                surface: surface.clone(),
                v_band: None,
                u_band: Some(u_band),
            }));
        }
        let wire = topo.wire(face.outer_wire())?;
        let mut has_closed_circle = false;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            if matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(_))
                && edge.start() == edge.end()
            {
                has_closed_circle = true;
                break;
            }
        }
        if has_closed_circle {
            // Band gated on full u coverage: the boundary must sweep the
            // whole major revolution, else the patch keeps the fallback.
            let mut us: Vec<f64> = Vec::with_capacity(verts.len());
            let mut vs: Vec<f64> = Vec::with_capacity(verts.len());
            for p in &verts {
                let (u, v) = surface.project_point(*p);
                us.push(u.rem_euclid(TAU));
                vs.push(v.rem_euclid(TAU));
            }
            // Full major revolution iff the sampled boundary leaves no
            // large angular gap (a genuine partial patch leaves at least
            // its own missing arc; sampled rim circles leave only the
            // inter-sample spacing).
            us.sort_unstable_by(f64::total_cmp);
            let mut u_gap = -1.0_f64;
            for i in 0..us.len() {
                let next = us[(i + 1) % us.len()];
                u_gap = u_gap.max((next - us[i]).rem_euclid(TAU));
            }
            if u_gap <= 1.0 {
                // Tube coverage from the periodic v samples. Boundary
                // samples fully covering the tube (a seam-only boundary)
                // OR collapsing to a single v (a full tube cut along one
                // rim circle) both mean the face spans the whole tube. A
                // two-rim band is SIDE-AMBIGUOUS from boundary vertices
                // alone (the rims bound either half), so it keeps the
                // polygon fallback rather than guessing.
                vs.sort_unstable_by(f64::total_cmp);
                let mut gap = -1.0_f64;
                for i in 0..vs.len() {
                    let next = vs[(i + 1) % vs.len()];
                    let d = (next - vs[i]).rem_euclid(TAU);
                    gap = gap.max(d);
                }
                let span = TAU - gap;
                if gap <= 1e-3 || span <= 1e-3 {
                    return Ok(Some(FaceGeom::Torus {
                        surface: surface.clone(),
                        v_band: None,
                        u_band: None,
                    }));
                }
            }
        }
    }
    torus_trim_geom(topo, face, surface)
}

/// A [`FaceGeom::TorusTrim`] for a torus face whose tube angles stay well
/// within half a turn of their middle; `None` for a face reaching around the
/// tube, which keeps the fallbacks.
fn torus_trim_geom(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    surface: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<FaceGeom>, AlgoError> {
    // The middle of the arc of tube angles the wires cover, across from the
    // widest gap their samples leave. A mean of the vertices' tube angles
    // leans toward the rim where a seam's pieces start, and a band past half
    // the tube then reaches the far side from it.
    const PIECES: u32 = 16;
    let mut tube_angles = Vec::new();
    for wid in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
        for oe in topo.wire(wid)?.edges() {
            let edge = topo.edge(oe.edge())?;
            let start = topo.vertex(edge.start())?.point();
            let end = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            for i in 0..=PIECES {
                let t = (t1 - t0).madd(f64::from(i) / f64::from(PIECES), t0);
                let p = edge.curve().evaluate_with_endpoints(t, start, end);
                tube_angles.push(surface.project_point(p).1);
            }
        }
    }
    let Some((gap_start, gap_end)) = largest_u_gap(&tube_angles) else {
        return Ok(None);
    };
    let v_mid = wrap_pi((gap_start - gap_end).rem_euclid(TAU).madd(0.5, gap_end));
    let project = |p: Point3| torus_patch_uv(surface, v_mid, p);
    let radius = |v: f64| torus_radius_at(surface, v);
    let Some(trim) = UvTrim::new(topo, face, &project, &radius)? else {
        return Ok(None);
    };
    // Wires reaching the far side of the tube from `v_mid` would wrap there.
    let reach = std::f64::consts::PI - std::f64::consts::FRAC_PI_8;
    let (lo, hi) = trim.v_bounds();
    if hi - v_mid >= reach || v_mid - lo >= reach {
        return Ok(None);
    }
    let outer = topo.wire(face.outer_wire())?;
    let mut holes_only = !outer.edges().is_empty();
    for oe in outer.edges() {
        let edge = topo.edge(oe.edge())?;
        holes_only &= matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Line)
            && (topo.vertex(edge.start())?.point() - topo.vertex(edge.end())?.point()).length()
                < 1e-9;
    }
    Ok(Some(FaceGeom::TorusTrim {
        surface: surface.clone(),
        trim,
        v_mid,
        holes_only,
    }))
}

/// Count ray crossings with a torus patch: the ray/torus roots whose hit lies
/// on the face by its wires. A close root pair (a graze) or a hit beside a
/// wire marks the ray suspicious.
fn ray_torus_trim_crossings(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::surfaces::ToroidalSurface,
    (trim, v_mid, holes_only): (&UvTrim, f64, bool),
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let Ok(dir) = ray_dir.normalize() else {
        return (0, false);
    };
    let project = |p: Point3| torus_patch_uv(surface, v_mid, p);
    let roots = brepkit_math::analytic_intersection::intersect_line_torus(surface, origin, dir);
    let mut crossings = 0;
    let mut suspicious = false;
    for (i, &t) in roots.iter().enumerate() {
        if t <= tol.linear {
            continue;
        }
        suspicious |= roots[i + 1..].iter().any(|&t2| (t2 - t).abs() <= near);
        let hit = origin + dir * t;
        let (u, v) = project(hit);
        // A spindle's tube also crosses the axis, and a hit on that inner
        // part projects into the patch's angles without being on it.
        if (surface.evaluate(u, v) - hit).length() > near.max(1e-9 * surface.major_radius()) {
            continue;
        }
        let (inside, close) = torus_trim_reads(surface, trim, v_mid, hit, near);
        suspicious |= close;
        crossings += i32::from(inside != holes_only);
    }
    (crossings, suspicious)
}

/// Count ray crossings with a bounded conical face.
///
/// Solves the ray/double-cone quadratic (zero set of `cos²a·h² − sin²a·ρ²`
/// around the apex, `h` axial and `ρ` radial) and counts roots whose slant
/// parameter `v` falls within the face's range — mirror-nappe hits project to
/// `v < 0` and are rejected by the same filter. Near-tangent grazes count as
/// zero crossings, preserving parity. A ray along a generator degenerates the
/// quadratic to a linear equation with a single crossing.
fn ray_cone_crossings(
    origin: Point3,
    ray_dir: Vec3,
    surface: &brepkit_math::surfaces::ConicalSurface,
    v_range: (f64, f64),
    u_gap: Option<(f64, f64)>,
    trim: Option<&UvTrim>,
    tol: Tolerance,
) -> (i32, bool) {
    let near = 10.0 * tol.linear;
    let (v_min, v_max) = v_range;
    let axis = surface.axis();
    let m = origin - surface.apex();
    let sin_a = surface.half_angle().sin();
    let sin2 = sin_a * sin_a;

    // Cone condition `cos²a·h² = sin²a·ρ²` (h axial, ρ radial) reduces to
    // `h² − sin²a·|w|² = 0` for w around the apex.
    let d_a = ray_dir.dot(axis);
    let m_a = m.dot(axis);
    let a = sin2.madd(-ray_dir.dot(ray_dir), d_a * d_a);
    let half_b = sin2.madd(-ray_dir.dot(m), d_a * m_a);
    let c = sin2.madd(-m.dot(m), m_a * m_a);

    let r_max = surface.radius_at(v_min.abs().max(v_max.abs()));
    let mut roots = [None, None];
    if a.abs() < 1e-14 {
        if half_b.abs() < 1e-14 {
            return (0, false);
        }
        roots[0] = Some(-c / (2.0 * half_b));
    } else {
        let disc = half_b.madd(half_b, -(a * c));
        if disc < 1e-12 * a.abs() * r_max * r_max {
            // A ray through the apex meets the cone in a double root there:
            // it passes the solid's boundary at a point, which no crossing
            // count reads reliably.
            let t = -half_b / a;
            let at = origin + ray_dir * t;
            let through_apex = t > tol.linear
                && v_min <= near
                && v_max >= -near
                && (at - surface.apex()).length() <= near.max(1e-9 * r_max);
            return (0, through_apex);
        }
        let sqrt_disc = disc.sqrt();
        roots[0] = Some((-half_b - sqrt_disc) / a);
        roots[1] = Some((-half_b + sqrt_disc) / a);
    }

    let mut crossings = 0;
    let mut suspicious = false;
    for t in roots.into_iter().flatten() {
        if t <= tol.linear {
            continue;
        }
        let hit = Point3::new(
            origin.x() + ray_dir.x() * t,
            origin.y() + ray_dir.y() * t,
            origin.z() + ray_dir.z() * t,
        );
        let (u, v) = surface.project_point(hit);
        if let Some(trim) = trim {
            // The face's wires lie on one nappe: a hit on the other is not on
            // the face, and the ray runs away from the apex. A face spanning
            // both nappes, or a hit at an apex the face reaches, reads
            // unreliably.
            if v_min < -near && v_max > near {
                suspicious = true;
            }
            let away = if v_max >= -v_min { 1.0 } else { -1.0 };
            if v * away < -tol.linear {
                continue;
            }
            suspicious |= v.abs() <= near && v_min <= near && v_max >= -near;
            let project = |p: Point3| surface.project_point(p);
            let (on, close) = trim.contains(u, v, away, surface.radius_at(v).abs(), near, &project);
            suspicious |= close;
            crossings += i32::from(on);
            continue;
        }
        suspicious |= (v - v_min).abs() <= near || (v - v_max).abs() <= near;
        if v < v_min - tol.linear || v > v_max + tol.linear {
            continue;
        }
        if let Some(gap) = u_gap {
            let near_angle = near / surface.radius_at(v).max(near);
            suspicious |= near_gap_border(u, gap, near_angle);
            if u_in_gap(u, gap) {
                continue;
            }
        }
        crossings += 1;
    }
    (crossings, suspicious)
}

/// Whether circumferential parameter `u` lies in the excluded angular gap
/// `(lo, hi)` (CCW from `lo` to `hi`, possibly wrapping past 2π).
pub fn u_in_gap(u: f64, gap: (f64, f64)) -> bool {
    let eps = 1e-6;
    let u = u.rem_euclid(TAU);
    let (lo, hi) = (gap.0.rem_euclid(TAU), gap.1.rem_euclid(TAU));
    if lo <= hi {
        u > lo + eps && u < hi - eps
    } else {
        u > lo + eps || u < hi - eps
    }
}

/// Largest angular gap between sorted circumferential samples — the arc the
/// partial-cylinder face does NOT cover. `None` for too-few samples or a gap
/// too small to be a genuine partial arc.
pub fn largest_u_gap(u_samples: &[f64]) -> Option<(f64, f64)> {
    let mut us: Vec<f64> = u_samples.iter().map(|&u| u.rem_euclid(TAU)).collect();
    us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    us.dedup_by(|a, b| (*a - *b).abs() < 1e-9);
    if us.len() < 2 {
        return None;
    }
    let mut best = 0.0_f64;
    let mut gap = (0.0, 0.0);
    for i in 0..us.len() {
        let lo = us[i];
        let hi = if i + 1 < us.len() {
            us[i + 1]
        } else {
            us[0] + TAU
        };
        if hi - lo > best {
            best = hi - lo;
            gap = (lo, hi.rem_euclid(TAU));
        }
    }
    if best > 0.2 { Some(gap) } else { None }
}

/// The winding number of a closed polygon about a point in its plane, read
/// in the coordinate plane the normal leans toward most.
fn winding_in_plane(point: Point3, polygon: &[Point3], normal: &Vec3) -> i32 {
    let (ax, ay, az) = (normal.x().abs(), normal.y().abs(), normal.z().abs());
    let flat = |p: &Point3| {
        if az >= ax && az >= ay {
            Point2::new(p.x(), p.y())
        } else if ay >= ax {
            Point2::new(p.x(), p.z())
        } else {
            Point2::new(p.y(), p.z())
        }
    };
    let poly: Vec<Point2> = polygon.iter().map(flat).collect();
    brepkit_math::predicates::winding_number(flat(&point), &poly)
}

/// Test if a 3D point lies inside a planar face polygon by projecting to 2D.
#[must_use]
pub fn point_in_face_3d(point: Point3, polygon: &[Point3], normal: &Vec3) -> bool {
    if polygon.len() < 3 {
        return false;
    }

    let ax = normal.x().abs();
    let ay = normal.y().abs();
    let az = normal.z().abs();

    let (project_point, project_polygon): (Point2, Vec<Point2>) = if az >= ax && az >= ay {
        (
            Point2::new(point.x(), point.y()),
            polygon.iter().map(|p| Point2::new(p.x(), p.y())).collect(),
        )
    } else if ay >= ax {
        (
            Point2::new(point.x(), point.z()),
            polygon.iter().map(|p| Point2::new(p.x(), p.z())).collect(),
        )
    } else {
        (
            Point2::new(point.y(), point.z()),
            polygon.iter().map(|p| Point2::new(p.y(), p.z())).collect(),
        )
    };

    point_in_polygon(project_point, &project_polygon)
}

/// Compute `n . p` treating a `Point3` as a direction vector.
fn dot_normal_point(n: Vec3, p: Point3) -> f64 {
    n.dot(Vec3::new(p.x(), p.y(), p.z()))
}

/// A planar face's sampled boundary: `(outer_polygon, hole_polygons, normal)`.
pub type FacePolygons = (Vec<Point3>, Vec<Vec<Point3>>, Vec3);

/// Build a planar face's boundary as `(outer_polygon, hole_polygons, normal)`.
///
/// The outer wire and inner wires are sampled into polylines (arcs densified
/// via `wire_polygon`) so a rounded-corner cap's true region is captured.
/// Returns `None` if the outer polygon is degenerate (< 3 points).
///
/// # Errors
///
/// Returns [`AlgoError`] on a topology lookup failure.
pub fn planar_face_polygons(
    topo: &Topology,
    face_id: brepkit_topology::face::FaceId,
) -> Result<Option<FacePolygons>, AlgoError> {
    let face = topo.face(face_id)?;
    let verts = wire_polygon(topo, face.outer_wire())?;
    if verts.len() < 3 {
        return Ok(None);
    }
    let raw_normal =
        if let brepkit_topology::face::FaceSurface::Plane { normal, .. } = face.surface() {
            *normal
        } else {
            newell_normal(&verts)
        };
    let normal = if face.is_reversed() {
        -raw_normal
    } else {
        raw_normal
    };
    let mut holes = Vec::with_capacity(face.inner_wires().len());
    for &iw in face.inner_wires() {
        let hole = wire_polygon(topo, iw)?;
        if hole.len() >= 3 {
            holes.push(hole);
        }
    }
    Ok(Some((verts, holes, normal)))
}

/// Test whether `point` lies inside the planar face's region (inside the outer
/// polygon and outside every hole), projecting along the face normal.
#[must_use]
pub fn point_in_planar_region(
    point: Point3,
    outer: &[Point3],
    holes: &[Vec<Point3>],
    normal: &Vec3,
) -> bool {
    if !point_in_face_3d(point, outer, normal) {
        return false;
    }
    !holes.iter().any(|h| point_in_face_3d(point, h, normal))
}

/// A box around a solid: its boundary edges, each by its whole extent, and
/// the faces that bulge past their edges (a sphere, a torus, a NURBS
/// patch) by their surfaces' boxes.
///
/// # Errors
///
/// Returns [`AlgoError::ClassificationFailed`] if the solid has no boundary.
pub fn compute_solid_bbox(
    topo: &Topology,
    solid: SolidId,
) -> Result<brepkit_math::aabb::Aabb3, AlgoError> {
    use brepkit_topology::edge::EdgeCurve;
    use brepkit_topology::face::FaceSurface;
    let mut points = Vec::new();
    let faces = brepkit_topology::explorer::solid_faces(topo, solid)?;
    for fid in faces {
        let face = topo.face(fid)?;
        let surface = match face.surface() {
            FaceSurface::Sphere(s) => Some(s.aabb()),
            FaceSurface::Torus(t) => Some(t.aabb()),
            FaceSurface::Nurbs(n) => Some(n.aabb()),
            FaceSurface::Plane { .. } | FaceSurface::Cylinder(_) | FaceSurface::Cone(_) => None,
        };
        if let Some(b) = surface {
            points.extend([b.min, b.max]);
        }
        let wire = topo.wire(face.outer_wire())?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let (sp, ep) = (
                topo.vertex(edge.start())?.point(),
                topo.vertex(edge.end())?.point(),
            );
            points.extend([sp, ep]);
            let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
            let bulge = match edge.curve() {
                EdgeCurve::Line => None,
                EdgeCurve::Circle(c) => Some(c.arc_aabb(t0, t1)),
                EdgeCurve::Ellipse(e) => Some(e.arc_aabb(t0, t1)),
                EdgeCurve::NurbsCurve(n) => Some(n.aabb()),
            };
            if let Some(b) = bulge {
                points.extend([b.min, b.max]);
            }
        }
    }
    brepkit_math::aabb::Aabb3::try_from_points(points)
        .ok_or_else(|| AlgoError::ClassificationFailed("solid has no boundary".into()))
}

/// Compute polygon normal via Newell's method.
fn newell_normal(verts: &[Point3]) -> Vec3 {
    let n = verts.len();
    let mut nx = 0.0;
    let mut ny = 0.0;
    let mut nz = 0.0;
    for i in 0..n {
        let curr = verts[i];
        let next = verts[(i + 1) % n];
        nx += (curr.y() - next.y()) * (curr.z() + next.z());
        ny += (curr.z() - next.z()) * (curr.x() + next.x());
        nz += (curr.x() - next.x()) * (curr.y() + next.y());
    }
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len > 1e-15 {
        Vec3::new(nx / len, ny / len, nz / len)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use super::*;
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::face::{Face, FaceSurface};
    use brepkit_topology::shell::Shell;
    use brepkit_topology::solid::Solid;
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    /// The surface `(u + v (1 - v), v, v (u + v (1 - v)))` over the unit
    /// square, trimmed to `0.3 <= x <= 0.7` by straight edges. Its left edge,
    /// `x = 0.3`, bows in `(u, v)` to `u = 0.05` at its middle, so the point
    /// `(0.4, 0.5, 0.2)`, at `u = 0.15`, lies on the face: a ray down
    /// through it crosses once, and one down through `x = 0.8`, past the
    /// trim, not at all.
    #[test]
    fn a_nurbs_trim_follows_a_straight_edge_bowing_in_uv() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        let mut topo = Topology::new();
        let third = 1.0 / 3.0;
        let p = Point3::new;
        let rows = vec![
            vec![
                p(0.0, 0.0, 0.0),
                p(third, third, 0.0),
                p(third, 2.0 * third, third),
                p(0.0, 1.0, 0.0),
            ],
            vec![
                p(1.0, 0.0, 0.0),
                p(4.0 * third, third, third),
                p(4.0 * third, 2.0 * third, 1.0),
                p(1.0, 1.0, 1.0),
            ],
        ];
        let surface = NurbsSurface::new(
            1,
            3,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 4]; 2],
        )
        .unwrap();
        assert!((surface.evaluate(0.15, 0.5) - p(0.4, 0.5, 0.2)).length() < 1e-12);
        let corners = [
            (0.3, 0.0, 0.0),
            (0.7, 0.0, 0.0),
            (0.7, 1.0, 0.7),
            (0.3, 1.0, 0.3),
        ]
        .map(|(x, y, z)| topo.add_vertex(Vertex::new(p(x, y, z), 1e-7)));
        let edges: Vec<_> = (0..4)
            .map(|i| {
                let edge = Edge::new(corners[i], corners[(i + 1) % 4], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face_id = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface.clone())));
        let face = topo.face(face_id).unwrap();
        let geom = nurbs_geom(&topo, face, &surface).unwrap().unwrap();
        let down = Vec3::new(0.0, 0.0, -1.0);
        let tol = Tolerance::new();
        assert_eq!(
            ray_geom_crossings(p(0.4, 0.5, 5.0), down, &geom, tol),
            (1, false)
        );
        assert_eq!(ray_geom_crossings(p(0.8, 0.5, 5.0), down, &geom, tol).0, 0);
    }

    /// The surface `(u + v (17/16 - v), v, v (u + v (17/16 - v)))` trimmed
    /// to `0.3 <= x <= 0.7`. Its left edge bows in `(u, v)` to its least `u`
    /// at `v = 17/32`, halfway between two of the edge's samples, and a ray
    /// down through `x = 0.3002` there, a hair inside the trim, crosses the
    /// face once. Split at `v = 0.52`, the edge above holds the turn in its
    /// last piece, a ray through `x = 0.30006` there crosses once.
    #[test]
    fn a_nurbs_trim_holds_a_turn_between_its_samples() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        let mut topo = Topology::new();
        let p = Point3::new;
        let e = |k: f64| k / 48.0;
        let rows = vec![
            vec![
                p(0.0, 0.0, 0.0),
                p(e(17.0), e(16.0), 0.0),
                p(e(18.0), e(32.0), e(17.0)),
                p(e(3.0), 1.0, e(3.0)),
            ],
            vec![
                p(1.0, 0.0, 0.0),
                p(e(65.0), e(16.0), e(16.0)),
                p(e(66.0), e(32.0), e(49.0)),
                p(e(51.0), 1.0, e(51.0)),
            ],
        ];
        let surface = NurbsSurface::new(
            1,
            3,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 4]; 2],
        )
        .unwrap();
        let x = |u: f64, v: f64| v.madd(17.0 / 16.0 - v, u);
        for (u, v) in [(0.2, 0.3), (0.9, 0.7)] {
            let s = surface.evaluate(u, v);
            assert!((s - p(x(u, v), v, v * x(u, v))).length() < 1e-12);
        }
        // The left edge whole, and split at `v = 0.52`: there the turn lies
        // in the last piece of the edge above, which runs one way overall.
        let mut face_of = |corners: &[(f64, f64, f64)]| {
            let n = corners.len();
            let vs: Vec<_> = corners
                .iter()
                .map(|&(x, y, z)| topo.add_vertex(Vertex::new(p(x, y, z), 1e-7)))
                .collect();
            let edges: Vec<_> = (0..n)
                .map(|i| {
                    let edge = Edge::new(vs[i], vs[(i + 1) % n], EdgeCurve::Line);
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface.clone())))
        };
        let quad = [
            (0.3, 0.0, 0.0),
            (0.7, 0.0, 0.0),
            (0.7, 1.0, 0.7),
            (0.3, 1.0, 0.3),
        ];
        let whole = face_of(&quad);
        let split = face_of(&[quad[0], quad[1], quad[2], quad[3], (0.3, 0.52, 0.156)]);
        let down = Vec3::new(0.0, 0.0, -1.0);
        let tol = Tolerance::new();
        let v = 17.0 / 32.0;
        for (face_id, inside) in [(whole, 0.3002), (split, 0.30006)] {
            let face = topo.face(face_id).unwrap();
            let geom = nurbs_geom(&topo, face, &surface).unwrap().unwrap();
            assert_eq!(
                ray_geom_crossings(p(inside, v, 5.0), down, &geom, tol),
                (1, false)
            );
            assert_eq!(
                ray_geom_crossings(p(0.2998, v, 5.0), down, &geom, tol),
                (0, false)
            );
        }
    }

    /// A strip 10 long ruled along `u` over the plane cubic with poles
    /// (0, 0), (12.65, 0), (-6.65, 2) and (6, 2) in `(x, z)`, trimmed to the
    /// triangle (0.2, 0), (0.8, 0), (0.8, 0.3) in `(u, v)`. Its long side
    /// stands 1e-7 off the strip, as an edge read from a file can, so Newton
    /// from the sample before lands past the cutoff for a point on the
    /// surface; for that side's points about `v = 0.05` and `v = 0.17`, Newton
    /// from the coarse grid settles on a foot 0.5 to 1.4 off, and the search
    /// of the whole strip finds the point itself. The trim's samples lie on
    /// its edges' `(u, v)`, and rays just inside and just outside the trim
    /// read as such.
    #[test]
    fn a_nurbs_trim_keeps_the_nearer_foot_of_an_edge_off_its_surface() {
        let (strip, geom) = strip_triangle();
        let found = brepkit_math::nurbs::projection::project_point_to_surface(
            &strip,
            strip.evaluate(0.3, 0.05),
            1e-12,
        )
        .unwrap();
        assert!(found.distance < 1e-9, "the search finds {found:?}");
        let trim = match &geom {
            FaceGeom::Nurbs { trim, .. } => Some(trim),
            _ => None,
        }
        .expect("a NURBS face");
        // Each edge's `(u, v)` at its parameter `t`.
        let on_edge = [
            |t: f64| (0.6_f64.madd(t, 0.2), 0.0),
            |t: f64| (0.8, 0.3 * t),
            |t: f64| ((-0.6_f64).madd(t, 0.8), (-0.3_f64).madd(t, 0.3)),
        ];
        assert_eq!(trim.trim.edges.len(), 3);
        for (k, edge) in trim.trim.edges.iter().enumerate() {
            for &(t, u, v) in &edge.samples {
                let (eu, ev) = on_edge[k](t);
                assert!(
                    (u - eu).abs() <= 1e-6 && (v / trim.v_len - ev).abs() <= 1e-6,
                    "edge {k} at t = {t}: ({u}, {}) against ({eu}, {ev})",
                    v / trim.v_len
                );
            }
        }
        for u in [0.25, 0.4, 0.45, 0.6, 0.7] {
            for dv in [-1e-3, 1e-3] {
                let v = 0.5f64.madd(u - 0.2, dv);
                let (read, want) = strip_ray(&strip, &geom, u, v);
                assert_eq!(read, (want, false), "u = {u}, v = {v}");
            }
        }
    }

    /// Rays in along the normal from 1e-3 above the strip of
    /// [`strip_triangle`], from 0.01 inside the triangle's long side to 0.1
    /// past it, where the side runs through the strip's points that a search
    /// from the coarse grid projects 0.5 to 1.4 off: each of the 829 whose
    /// point lies above the side `v = 0` counts its hits inside the triangle
    /// and reads no graze.
    #[test]
    fn every_ray_beside_a_nurbs_trims_long_side_counts_its_hits_inside() {
        let (strip, geom) = strip_triangle();
        let (mut read_rays, mut wrong) = (0, Vec::new());
        for k in 0..119_u32 {
            let u = 0.005_f64.madd(f64::from(k), 0.205);
            for dv in [-0.01, -1e-3, 1e-3, 0.01, 0.02, 0.05, 0.1] {
                let v = 0.5f64.madd(u - 0.2, dv);
                if v <= 1e-9 {
                    continue;
                }
                read_rays += 1;
                let (read, want) = strip_ray(&strip, &geom, u, v);
                if read != (want, false) {
                    wrong.push((u, dv, read, want));
                }
            }
        }
        assert_eq!(read_rays, 829);
        assert!(wrong.is_empty(), "{} rays: {wrong:?}", wrong.len());
    }

    /// The crossings the ray in along the strip's normal from 1e-3 above
    /// `(u, v)` reads on `geom`, and the count of its hits ahead inside the
    /// triangle (0.2, 0), (0.8, 0), (0.8, 0.3).
    fn strip_ray(
        strip: &brepkit_math::nurbs::surface::NurbsSurface,
        geom: &FaceGeom,
        u: f64,
        v: f64,
    ) -> ((i32, bool), i32) {
        let inside = |u: f64, v: f64| u > 0.2 && u < 0.8 && v > 0.0 && v < 0.5 * (u - 0.2);
        let normal = strip.normal(u, v).unwrap();
        let origin = strip.evaluate(u, v) + normal * 1e-3;
        let want = strip
            .ray_surface()
            .unwrap()
            .hits(origin, -normal, 1e-6)
            .hits
            .iter()
            .filter(|hit| hit.t > 1e-6 && inside(hit.u, hit.v))
            .count();
        (
            ray_geom_crossings(origin, -normal, geom, Tolerance::new()),
            i32::try_from(want).unwrap(),
        )
    }

    /// The strip and the triangle trimmed from it of
    /// [`a_nurbs_trim_keeps_the_nearer_foot_of_an_edge_off_its_surface`].
    fn strip_triangle() -> (brepkit_math::nurbs::surface::NurbsSurface, FaceGeom) {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        let p = Point3::new;
        let length = 10.0;
        let (xs, zs) = ([0.0, 12.65, -6.65, 6.0], [0.0, 0.0, 2.0, 2.0]);
        let net: Vec<Vec<Point3>> = [0.0, length]
            .iter()
            .map(|&y| (0..4).map(|k| p(xs[k], y, zs[k])).collect())
            .collect();
        let strip = NurbsSurface::new(
            1,
            3,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            net,
            vec![vec![1.0; 4]; 2],
        )
        .unwrap();
        // The cubic's piece from `v0` to `v1` in Bezier form, by blossoms,
        // carried from `u0` to `u1` along the strip and lifted by `lift`.
        let blossom = |ts: [f64; 3]| {
            let mut poles: Vec<(f64, f64)> = xs.iter().copied().zip(zs).collect();
            for t in ts {
                poles = poles
                    .windows(2)
                    .map(|w| {
                        (
                            (w[1].0 - w[0].0).madd(t, w[0].0),
                            (w[1].1 - w[0].1).madd(t, w[0].1),
                        )
                    })
                    .collect();
            }
            poles[0]
        };
        let piece = |(u0, v0): (f64, f64), (u1, v1): (f64, f64), lift: f64| {
            let poles: Vec<Point3> = [[v0, v0, v0], [v0, v0, v1], [v0, v1, v1], [v1, v1, v1]]
                .into_iter()
                .zip([0.0, 1.0, 2.0, 3.0])
                .map(|(ts, k)| {
                    let (x, z) = blossom(ts);
                    p(x, length * (u1 - u0).madd(k / 3.0, u0), z + lift)
                })
                .collect();
            let knots = vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
            EdgeCurve::NurbsCurve(NurbsCurve::new(3, knots, poles, vec![1.0; 4]).unwrap())
        };
        let mut topo = Topology::new();
        let corners_uv = [(0.2, 0.0), (0.8, 0.0), (0.8, 0.3)];
        let corners: Vec<_> = corners_uv
            .iter()
            .map(|&(u, v)| topo.add_vertex(Vertex::new(strip.evaluate(u, v), 1e-7)))
            .collect();
        let edges = [
            Edge::new(corners[0], corners[1], EdgeCurve::Line),
            Edge::new(
                corners[1],
                corners[2],
                piece(corners_uv[1], corners_uv[2], 0.0),
            ),
            Edge::new(
                corners[2],
                corners[0],
                piece(corners_uv[2], corners_uv[0], 1e-7),
            ),
        ]
        .map(|edge| OrientedEdge::new(topo.add_edge(edge), true));
        let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
        let face_id = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(strip.clone())));
        let geom = nurbs_geom(&topo, topo.face(face_id).unwrap(), &strip)
            .unwrap()
            .unwrap();
        (strip, geom)
    }

    /// The unit cube with its top the lid `z = 1 + 100 u (1 - u)^4 v (1 - v)`
    /// over the unit square, flat along its rim: the solid rises to 3.048 at
    /// `(0.2, 0.5)`, between the lid's boundary edges, all at `z = 1`.
    #[test]
    fn a_point_under_a_nurbs_lids_bulge_is_inside() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        let mut topo = Topology::new();
        let cube = brepkit_topology::test_utils::make_unit_cube_manifold(&mut topo);
        let shell = topo.solid(cube).unwrap().outer_shell();
        let top = topo
            .shell(shell)
            .unwrap()
            .faces()
            .iter()
            .copied()
            .find(|&f| {
                matches!(topo.face(f).unwrap().surface(), FaceSurface::Plane { normal, d }
                    if normal.z() > 0.5 && (d - 1.0).abs() < 1e-9)
            })
            .unwrap();
        let rows = (0..6)
            .map(|i| {
                (0..3)
                    .map(|j| {
                        let z = if (i, j) == (1, 1) { 11.0 } else { 1.0 };
                        Point3::new(f64::from(i) / 5.0, f64::from(j) / 2.0, z)
                    })
                    .collect()
            })
            .collect();
        let lid = NurbsSurface::new(
            5,
            2,
            [vec![0.0; 6], vec![1.0; 6]].concat(),
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            rows,
            vec![vec![1.0; 3]; 6],
        )
        .unwrap();
        topo.face_mut(top)
            .unwrap()
            .set_surface(FaceSurface::Nurbs(lid));
        for (p, class) in [
            (Point3::new(0.2, 0.5, 2.9), FaceClass::Inside),
            (Point3::new(0.5, 0.5, 1.5), FaceClass::Inside),
            (Point3::new(0.2, 0.5, 3.1), FaceClass::Outside),
            (Point3::new(0.9, 0.9, 1.02), FaceClass::Outside),
            (Point3::new(0.5, 0.5, 0.5), FaceClass::Inside),
        ] {
            assert_eq!(classify_ray_cast(&topo, cube, p).unwrap(), class, "{p:?}");
        }
    }

    /// The extrusion `(x, v, v^2)` of a parabola along x over `[0, 1]`,
    /// bounded by its two end rulings, its far profile, and `near` from
    /// `(0, 0, 0)` to `(0, 1, 1)`.
    fn parabola_extrusion_face(
        topo: &mut Topology,
        near: brepkit_math::nurbs::curve::NurbsCurve,
    ) -> brepkit_topology::face::FaceId {
        use brepkit_math::nurbs::curve::NurbsCurve;
        use brepkit_math::nurbs::surface::NurbsSurface;
        let profile = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(0.0, 0.5, 0.0),
            Point3::new(0.0, 1.0, 1.0),
        ];
        let shifted: Vec<Point3> = profile
            .iter()
            .map(|p| *p + Vec3::new(1.0, 0.0, 0.0))
            .collect();
        let surface = NurbsSurface::new(
            1,
            2,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![profile.to_vec(), shifted.clone()],
            vec![vec![1.0; 3], vec![1.0; 3]],
        )
        .unwrap();
        let far =
            NurbsCurve::new(2, vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0], shifted, vec![1.0; 3]).unwrap();
        let mut v =
            |x: f64, y: f64, z: f64| topo.add_vertex(Vertex::new(Point3::new(x, y, z), 1e-7));
        let (a, b, c, d) = (
            v(0.0, 0.0, 0.0),
            v(0.0, 1.0, 1.0),
            v(1.0, 1.0, 1.0),
            v(1.0, 0.0, 0.0),
        );
        let edges = [
            topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(near))),
            topo.add_edge(Edge::new(b, c, EdgeCurve::Line)),
            topo.add_edge(Edge::new(d, c, EdgeCurve::NurbsCurve(far))),
            topo.add_edge(Edge::new(d, a, EdgeCurve::Line)),
        ];
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(edges[0], true),
                    OrientedEdge::new(edges[1], true),
                    OrientedEdge::new(edges[2], false),
                    OrientedEdge::new(edges[3], true),
                ],
                true,
            )
            .unwrap(),
        );
        topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)))
    }

    /// The profile `z = (y - 0.004)(y - 0.010)` crosses the ray's line twice
    /// inside one sample interval, once behind the ray's origin and once in
    /// front: a scan by sample signs alone sees neither.
    #[test]
    fn two_crossings_inside_one_sample_interval_are_both_found() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let profile = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, 0.0, 0.000_04),
                Point3::new(0.0, 0.5, -0.006_96),
                Point3::new(0.0, 1.0, 0.986_04),
            ],
            vec![1.0; 3],
        )
        .unwrap();
        let (crossings, _) = ray_extrusion_crossings(
            Point3::new(0.5, 0.007, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            &profile,
            &ProfileSamples::new(&profile, Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(1.0, 0.0, 0.0),
            None,
            Tolerance::new(),
        );
        assert_eq!(crossings, 1);
    }

    /// The parabola `z = y^2` with its vertex at the middle sample of its
    /// parameter: a ray across it there crosses once, a ray along its tangent
    /// there touches it.
    #[test]
    fn a_profile_meeting_the_ray_at_a_sample_counts_once() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let profile = NurbsCurve::new(
            2,
            vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            vec![
                Point3::new(0.0, -1.0, 1.0),
                Point3::new(0.0, 0.0, -1.0),
                Point3::new(0.0, 1.0, 1.0),
            ],
            vec![1.0; 3],
        )
        .unwrap();
        let along = Vec3::new(1.0, 0.0, 0.0);
        let across = ray_extrusion_crossings(
            Point3::new(0.5, 0.0, -5.0),
            Vec3::new(0.0, 0.0, 1.0),
            &profile,
            &ProfileSamples::new(&profile, along),
            along,
            None,
            Tolerance::new(),
        );
        assert_eq!(across.0, 1, "{across:?}");
        let (touches, suspicious) = ray_extrusion_crossings(
            Point3::new(0.5, -5.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            &profile,
            &ProfileSamples::new(&profile, along),
            along,
            None,
            Tolerance::new(),
        );
        assert_eq!(touches % 2, 0);
        assert!(suspicious);
    }

    /// A polyline profile dipping below `z = 0` in a V two ten-thousandths of
    /// its parameter wide, inside one sample interval: a ray along `z = 0`
    /// starting between the V's two crossings meets one of them ahead.
    #[test]
    fn a_crossing_in_a_narrow_knot_span_is_found() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let profile = NurbsCurve::new(
            1,
            vec![0.0, 0.0, 0.5, 0.5001, 0.5002, 1.0, 1.0],
            vec![
                Point3::new(0.0, -1.0, 1.0),
                Point3::new(0.0, 0.0, 1.0),
                Point3::new(0.0, 0.001, -1.0),
                Point3::new(0.0, 0.002, 1.0),
                Point3::new(0.0, 1.0, 1.0),
            ],
            vec![1.0; 5],
        )
        .unwrap();
        let (crossings, _) = ray_extrusion_crossings(
            Point3::new(0.5, 0.001, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            &profile,
            &ProfileSamples::new(&profile, Vec3::new(1.0, 0.0, 0.0)),
            Vec3::new(1.0, 0.0, 0.0),
            None,
            Tolerance::new(),
        );
        assert_eq!(crossings, 1);
    }

    /// A stream of numbers in `[0, 1)` that runs the same each time.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let x = (self.0 >> 11) as f64 / (1_u64 << 53) as f64;
            x
        }

        fn range(&mut self, lo: f64, hi: f64) -> f64 {
            (hi - lo).madd(self.next(), lo)
        }

        fn unit(&mut self) -> Vec3 {
            loop {
                let v = Vec3::new(
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                    self.range(-1.0, 1.0),
                );
                if let Ok(unit) = v.normalize()
                    && v.length() <= 1.0
                {
                    return unit;
                }
            }
        }
    }

    /// The box about an extrusion's profile only passes over rays its
    /// crossing test reads nothing on: with the box and without it, the test
    /// gives the same count and graze flag. The profiles are rational, their
    /// weights positive, turned and moved anywhere up to 1,000 from the
    /// origin, and the rays pass the box by about the tolerance on every
    /// side and corner, run along the extrusion or all but along it, or
    /// cross the profile.
    #[test]
    fn the_box_about_an_extrusion_profile_changes_no_reading() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let tol = Tolerance::new();
        let near = 10.0 * tol.linear;
        let mut random = Stream(0x2496);
        let (mut passed_over, mut crossed, mut grazed, mut along_read) = (0, 0, 0, 0);
        for case in 0..24 {
            let degree = 2 + case % 2;
            let count = degree + 1 + case % 4;
            let mut knots = vec![0.0; degree + 1];
            #[allow(clippy::cast_precision_loss)]
            knots.extend((1..count - degree).map(|k| k as f64 / (count - degree) as f64));
            knots.extend(vec![1.0; degree + 1]);
            let turn_axis = random.unit();
            let angle = random.range(0.0, TAU);
            // Rodrigues: a fixed turn of every point and direction.
            let turn = |x: Vec3| {
                let (sin, cos) = angle.sin_cos();
                x * cos + turn_axis.cross(x) * sin + turn_axis * (turn_axis.dot(x) * (1.0 - cos))
            };
            let reach = if case % 3 == 0 { 1000.0 } else { 3.0 };
            let shift = random.unit() * random.range(0.0, reach);
            let size = random.range(0.01, 4.0);
            let control: Vec<Point3> = (0..count)
                .map(|_| {
                    let local = Vec3::new(
                        random.range(-size, size),
                        random.range(-size, size),
                        random.range(-0.3 * size, 0.3 * size),
                    );
                    let x = turn(local) + shift;
                    Point3::new(x.x(), x.y(), x.z())
                })
                .collect();
            let weights: Vec<f64> = (0..count).map(|_| random.range(0.2, 4.0)).collect();
            let profile = NurbsCurve::new(degree, knots, control, weights).unwrap();
            let height = random.range(0.5, 5.0) * if case % 2 == 0 { 1.0 } else { -1.0 };
            let along = turn(Vec3::new(0.0, 0.0, height));
            let with = ProfileSamples::new(&profile, along);
            let without = ProfileSamples {
                hull: None,
                ..ProfileSamples::new(&profile, along)
            };
            let hull = with.hull.as_ref().expect("a box about a positive profile");
            let axis = along.normalize().unwrap();
            let lift = |x: f64, y: f64| hull.e[0] * x + hull.e[1] * y;
            let at = |x: Vec3| Point3::new(x.x(), x.y(), x.z());
            let corners = [
                (hull.lo[0], hull.lo[1]),
                (hull.lo[0], hull.hi[1]),
                (hull.hi[0], hull.lo[1]),
                (hull.hi[0], hull.hi[1]),
            ];
            let scale = hull.scale.max(shift.length() + 2.0 * size);
            let margin = near + 1e-9 * scale;
            let mut rays: Vec<(Point3, Vec3)> = Vec::new();
            for _ in 0..12 {
                // A line seen along the extrusion, `d` past the box's
                // support line square to `n`, running any way across it.
                let theta = random.range(0.0, TAU);
                let (n0, n1) = (theta.cos(), theta.sin());
                let support = corners
                    .iter()
                    .map(|&(x, y)| n0.madd(x, n1 * y))
                    .fold(f64::NEG_INFINITY, f64::max);
                for d in [
                    0.0,
                    0.5 * near,
                    near,
                    margin * (1.0 - 1e-6),
                    margin * (1.0 + 1e-6),
                    2.0 * margin,
                    1e-3 * size,
                ] {
                    let s = random.range(-3.0 * size, 3.0 * size);
                    let foot = lift(n0, n1) * (support + d) + lift(-n1, n0) * s;
                    let origin = at(foot + axis * random.range(-2.0, 2.0));
                    let across = lift(-n1, n0);
                    for climb in [0.0, 0.7, -4.0, 1e3] {
                        rays.push((origin, across + axis * climb));
                    }
                    for tilt in [0.0, 1e-14, 1e-12, 1e-11, 1e-9, 1e-7, 1e-6, 2e-6, 1e-4] {
                        rays.push((origin, axis + across * tilt));
                        rays.push((origin, -axis + across * tilt));
                    }
                }
            }
            // Along the extrusion beside the profile's samples, where a ray
            // runs in the surface or misses it.
            for &p in &with.at_steps {
                let off = random.unit();
                let off = (off - axis * axis.dot(off)).normalize().unwrap();
                for d in [0.0, 0.5 * near, 2.0 * near, margin * (1.0 + 1e-6)] {
                    rays.push((p + off * d, along));
                }
            }
            // Across the profile, and anywhere about its box.
            for _ in 0..64 {
                let (v0, v1) = profile.domain();
                let p = profile.evaluate(random.range(v0, v1));
                rays.push((
                    p + random.unit() * random.range(0.0, 2.0 * near),
                    random.unit(),
                ));
                let x = random.range(hull.lo[0] - size, hull.hi[0] + size);
                let y = random.range(hull.lo[1] - size, hull.hi[1] + size);
                let origin = at(lift(x, y) + axis * random.range(-3.0, 3.0));
                rays.push((origin, random.unit()));
            }
            for (k, &(origin, dir)) in rays.iter().enumerate() {
                let read = |samples: &ProfileSamples| {
                    ray_extrusion_crossings(origin, dir, &profile, samples, along, None, tol)
                };
                let (boxed, unboxed) = (read(&with), read(&without));
                assert_eq!(
                    boxed, unboxed,
                    "case {case}, ray {k}: from {origin:?} along {dir:?}"
                );
                let flat = dir - axis * axis.dot(dir);
                let along_ray = flat.length() <= 1e-12 * dir.length();
                passed_over += usize::from(hull.misses(origin, dir, along_ray, near));
                crossed += usize::from(unboxed.0 > 0);
                grazed += usize::from(unboxed.1);
                along_read += usize::from(along_ray);
            }
        }
        // The rays reach every branch: passed over, crossing, grazing, and
        // along the extrusion.
        assert!(
            passed_over > 1000 && crossed > 100 && grazed > 100 && along_read > 1000,
            "passed over {passed_over}, crossed {crossed}, grazed {grazed}, along {along_read}"
        );
    }

    /// A wire through the patch's four corners whose near edge bows into the
    /// patch (`x = 0.4 v (1 - v)`) trims part of it off: only the wire along
    /// the patch's own edges takes the whole-patch extrusion path.
    #[test]
    fn a_wire_through_the_corners_that_cuts_across_is_not_the_whole_patch() {
        use brepkit_math::nurbs::curve::NurbsCurve;
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        for (bow, whole) in [(0.0, true), (0.2, false)] {
            let near = NurbsCurve::new(
                2,
                knots.clone(),
                vec![
                    Point3::new(0.0, 0.0, 0.0),
                    Point3::new(bow, 0.5, 0.0),
                    Point3::new(0.0, 1.0, 1.0),
                ],
                vec![1.0; 3],
            )
            .unwrap();
            let mut topo = Topology::new();
            let fid = parabola_extrusion_face(&mut topo, near);
            let face = topo.face(fid).unwrap();
            let FaceSurface::Nurbs(surface) = face.surface() else {
                unreachable!()
            };
            let geom = extrusion_geom(&topo, face, surface).unwrap();
            assert_eq!(
                matches!(geom, Some(FaceGeom::Extrusion { trim: None, .. })),
                whole,
                "bow {bow}"
            );
        }
    }

    /// Build a degenerate solid where all faces have < 3 vertices
    /// (single-edge faces). This tests the empty polygon fallback.
    fn make_degenerate_solid(topo: &mut Topology) -> brepkit_topology::solid::SolidId {
        // Create a "solid" with a single face that has only 2 vertices
        // (a degenerate line edge). This will produce < 3 polygon vertices.
        let v0 = topo.add_vertex(Vertex::new(Point3::new(0.0, 0.0, 0.0), 1e-7));
        let v1 = topo.add_vertex(Vertex::new(Point3::new(1.0, 0.0, 0.0), 1e-7));
        let e01 = topo.add_edge(Edge::new(v0, v1, EdgeCurve::Line));
        let e10 = topo.add_edge(Edge::new(v1, v0, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![OrientedEdge::new(e01, true), OrientedEdge::new(e10, true)],
                true,
            )
            .unwrap(),
        );
        let face = topo.add_face(Face::new(
            wire,
            vec![],
            FaceSurface::Plane {
                normal: Vec3::new(0.0, 0.0, 1.0),
                d: 0.0,
            },
        ));
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        topo.add_solid(Solid::new(shell, vec![]))
    }

    /// A sphere face through `corners`, each boundary arc from one corner to
    /// the next on the circle its plane (`centres[i]`, through the corner
    /// pair) cuts from the sphere, the short way round.
    fn sphere_patch(
        topo: &mut Topology,
        radius: f64,
        corners: &[Point3],
        centres: &[Point3],
    ) -> brepkit_topology::face::FaceId {
        let verts: Vec<_> = corners
            .iter()
            .map(|&p| topo.add_vertex(Vertex::new(p, 1e-7)))
            .collect();
        let mut edges = Vec::new();
        for i in 0..corners.len() {
            let (a, b, c) = (corners[i], corners[(i + 1) % corners.len()], centres[i]);
            let normal = (a - c).cross(b - c).normalize().unwrap();
            let circle = brepkit_math::curves::Circle3D::new(c, normal, (a - c).length()).unwrap();
            let e = topo.add_edge(Edge::new(
                verts[i],
                verts[(i + 1) % corners.len()],
                EdgeCurve::Circle(circle),
            ));
            edges.push(OrientedEdge::new(e, true));
        }
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let sphere =
            brepkit_math::surfaces::SphericalSurface::new(Point3::new(0.0, 0.0, 0.0), radius)
                .unwrap();
        topo.add_face(Face::new(wire, vec![], FaceSurface::Sphere(sphere)))
    }

    /// Arcs in several planes stand for their half-spaces only when each arc
    /// is the whole of its circle on the region's side of the others: an
    /// octant's three arcs are, a dome's four arcs in a column narrower than
    /// the ball are not (the column's far end meets the sphere too).
    #[test]
    fn sphere_arc_loops_bound_only_their_own_region() {
        let mut topo = Topology::default();
        // A thin column's far dome is tiny.
        for w in [3.0, 0.1] {
            let h = 2.0f64.madd(-w * w, 25.0).sqrt();
            let dome = sphere_patch(
                &mut topo,
                5.0,
                &[
                    Point3::new(w, w, h),
                    Point3::new(-w, w, h),
                    Point3::new(-w, -w, h),
                    Point3::new(w, -w, h),
                ],
                &[
                    Point3::new(0.0, w, 0.0),
                    Point3::new(-w, 0.0, 0.0),
                    Point3::new(0.0, -w, 0.0),
                    Point3::new(w, 0.0, 0.0),
                ],
            );
            let face = topo.face(dome).unwrap();
            let FaceSurface::Sphere(s) = face.surface() else {
                unreachable!()
            };
            assert!(
                sphere_face_loops(&topo, face, s).unwrap().is_none(),
                "the dome's arcs in the column {w} wide declined"
            );
        }

        let origin = Point3::new(0.0, 0.0, 0.0);
        let octant = sphere_patch(
            &mut topo,
            3.0,
            &[
                Point3::new(3.0, 0.0, 0.0),
                Point3::new(0.0, 3.0, 0.0),
                Point3::new(0.0, 0.0, 3.0),
            ],
            &[origin, origin, origin],
        );
        let face = topo.face(octant).unwrap();
        let FaceSurface::Sphere(s) = face.surface() else {
            unreachable!()
        };
        let loops = sphere_face_loops(&topo, face, s)
            .unwrap()
            .expect("the octant's arcs accepted");
        let r = 3.0_f64.sqrt();
        let admits = |p: Point3| loops.iter().all(|l| l.admits(p, 1e-9));
        assert!(admits(Point3::new(r, r, r)), "its own corner");
        assert!(!admits(Point3::new(-r, r, r)), "a neighbouring octant");
        assert!(!admits(Point3::new(0.0, 0.0, -3.0)), "the far pole");

        // A whole sphere written as a meridian seam walked out and back
        // encloses no area: declined rather than read as the seam's planes.
        let (n, e, s) = (
            Point3::new(0.0, 0.0, 3.0),
            Point3::new(3.0, 0.0, 0.0),
            Point3::new(0.0, 0.0, -3.0),
        );
        let seam = sphere_patch(&mut topo, 3.0, &[n, e, s, e], &[origin; 4]);
        let face = topo.face(seam).unwrap();
        let FaceSurface::Sphere(sph) = face.surface() else {
            unreachable!()
        };
        assert!(
            sphere_face_loops(&topo, face, sph).unwrap().is_none(),
            "the seam loop declined"
        );
    }

    /// A partial revolution's band of the torus R 3, r 1 between ring angles
    /// `a` and `b`, the way the ring runs: two tube circles at `a` and `b`
    /// joined along the outer equator.
    fn torus_band(topo: &mut Topology, a: f64, b: f64) -> brepkit_topology::face::FaceId {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::ToroidalSurface;
        let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0).unwrap();
        let mut tube = |u: f64| {
            let (near, far) = (t.evaluate(u, 0.0), t.evaluate(u, std::f64::consts::PI));
            let centre = near + (far - near) * 0.5;
            let along = (t.evaluate(u + 1e-6, 0.0) - t.evaluate(u - 1e-6, 0.0))
                .normalize()
                .unwrap();
            let v = topo.add_vertex(Vertex::new(near, 1e-7));
            let circle = Circle3D::new(centre, along, 1.0).unwrap();
            (v, topo.add_edge(Edge::new(v, v, EdgeCurve::Circle(circle))))
        };
        let ((va, ca), (vb, cb)) = (tube(a), tube(b));
        let equator =
            Circle3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), 4.0).unwrap();
        let arc = topo.add_edge(Edge::new(va, vb, EdgeCurve::Circle(equator)));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(ca, true),
                    OrientedEdge::new(arc, true),
                    OrientedEdge::new(cb, false),
                    OrientedEdge::new(arc, false),
                ],
                true,
            )
            .unwrap(),
        );
        topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(t)))
    }

    /// A band from 0 to a quarter turn, and one across the ring's angle
    /// origin, read by their ring angles: a ray up out of the tube's centre
    /// crosses the band only where its angle lies between the end circles.
    /// A ball's octant holds the points on it and near its arcs, and no
    /// point beside the plane of one arc that another arc's plane keeps out.
    #[test]
    fn a_ball_face_trim_holds_only_its_own_patch() {
        let mut topo = Topology::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let octant = sphere_patch(
            &mut topo,
            3.0,
            &[
                Point3::new(3.0, 0.0, 0.0),
                Point3::new(0.0, 3.0, 0.0),
                Point3::new(0.0, 0.0, 3.0),
            ],
            &[origin, origin, origin],
        );
        let trim = SphereFaceTrim::new(&topo, octant).unwrap().unwrap();
        let r = 3.0_f64.sqrt();
        let near = 1e-6;
        assert!(trim.holds_clear(Point3::new(r, r, r), near));
        assert!(trim.holds(Point3::new(0.0, 1.8, 2.4), near), "on an arc");
        assert!(
            !trim.holds_clear(Point3::new(0.0, 1.8, 2.4), near),
            "on an arc"
        );
        assert!(
            !trim.holds(Point3::new(0.0, -1.8, 2.4), near),
            "beside an arc's plane"
        );
        assert!(
            !trim.holds(Point3::new(-r, r, r), near),
            "a neighbouring octant"
        );

        // The ball less that octant, its arcs run the other way round.
        let rest = sphere_patch(
            &mut topo,
            3.0,
            &[
                Point3::new(0.0, 0.0, 3.0),
                Point3::new(0.0, 3.0, 0.0),
                Point3::new(3.0, 0.0, 0.0),
            ],
            &[origin, origin, origin],
        );
        let trim = SphereFaceTrim::new(&topo, rest).unwrap().unwrap();
        assert!(
            trim.holds_clear(Point3::new(0.0, -1.8, 2.4), near),
            "on an arc's plane, away from the arc"
        );
        assert!(trim.holds(Point3::new(0.0, 1.8, 2.4), near), "on an arc");
        assert!(
            !trim.holds_clear(Point3::new(0.0, 1.8, 2.4), near),
            "on an arc"
        );
        assert!(
            !trim.holds(Point3::new(r, r, r), near),
            "the octant left out"
        );
    }

    /// A ball less a cap and a bore's rim off its centre: a point of the face
    /// on the far hemisphere, under the rim along the rim's axis, is clear of
    /// the rim.
    #[test]
    fn a_ball_face_trim_reads_a_rim_on_its_own_hemisphere() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::surfaces::SphericalSurface;

        let mut topo = Topology::new();
        let origin = Point3::new(0.0, 0.0, 0.0);
        let cap_at = Point3::new(-2.5, 0.0, 0.0);
        let cap_radius = (9.0_f64 - 6.25).sqrt();
        let start = topo.add_vertex(Vertex::new(Point3::new(-2.5, cap_radius, 0.0), 1e-7));
        let circle = Circle3D::new(cap_at, Vec3::new(1.0, 0.0, 0.0), cap_radius).unwrap();
        let cap = topo.add_edge(Edge::new(start, start, EdgeCurve::Circle(circle)));
        let outer = topo.add_wire(Wire::new(vec![OrientedEdge::new(cap, true)], true).unwrap());
        let rim_at = |k: usize| {
            #[allow(clippy::cast_precision_loss)]
            let a = -std::f64::consts::TAU * k as f64 / 24.0;
            let (x, y) = (0.5f64.madd(a.cos(), 1.0), 0.5 * a.sin());
            Point3::new(x, y, (9.0 - x * x - y * y).sqrt())
        };
        let verts: Vec<_> = (0..24)
            .map(|k| topo.add_vertex(Vertex::new(rim_at(k), 1e-7)))
            .collect();
        let edges: Vec<_> = (0..24)
            .map(|k| {
                let e = topo.add_edge(Edge::new(verts[k], verts[(k + 1) % 24], EdgeCurve::Line));
                OrientedEdge::new(e, true)
            })
            .collect();
        let inner = topo.add_wire(Wire::new(edges, true).unwrap());
        let sphere = SphericalSurface::new(origin, 3.0).unwrap();
        let face = topo.add_face(Face::new(outer, vec![inner], FaceSurface::Sphere(sphere)));
        let trim = SphereFaceTrim::new(&topo, face).unwrap().unwrap();
        let near = 1e-6;

        let top = Point3::new(1.0, 0.0, 8.0_f64.sqrt());
        assert!(!trim.holds(top, near), "the bore");
        assert!(trim.holds_clear(Point3::new(0.0, 3.0, 0.0), near));
        assert!(!trim.holds_clear(rim_at(0), near), "on the rim");
        let rim_sum = (0..24).fold(Vec3::new(0.0, 0.0, 0.0), |acc, k| {
            acc + (rim_at(k) - origin)
        });
        let axis = rim_sum.normalize().unwrap();
        let q = rim_at(6) - origin;
        let below = origin + (q - axis * (2.0 * q.dot(axis)));
        assert!(
            trim.holds_clear(below, near),
            "under the rim, on the far side"
        );

        // Just inside the bore, closer to its rim than `near`.
        let r = rim_at(0);
        let toward = (Point3::new(1.0, 0.0, r.z()) - r).normalize().unwrap();
        let inside = r + toward * (0.5 * near);
        assert!(trim.holds(inside, near), "by the rim, inside the bore");
        assert!(!trim.holds(r + toward * 1e-3, near), "inside the bore");
    }

    #[test]
    fn a_partial_revolution_band_counts_crossings_between_its_ends() {
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};
        for (a, b, inside, outside) in [
            (0.0, FRAC_PI_2, [FRAC_PI_4, 0.1], [PI, -0.1]),
            (TAU - FRAC_PI_4, FRAC_PI_4, [0.0, 0.7], [PI, 1.0]),
        ] {
            let mut topo = Topology::default();
            let face_id = torus_band(&mut topo, a, b);
            let face = topo.face(face_id).unwrap();
            let FaceSurface::Torus(t) = face.surface() else {
                unreachable!()
            };
            let (start, span) = partial_revolution_band(&topo, face, t).unwrap().unwrap();
            let (ua, ub) = (
                t.project_point(t.evaluate(a, 0.0)).0,
                t.project_point(t.evaluate(b, 0.0)).0,
            );
            assert!(
                wrap_pi(start - ua).abs() < 1e-9 && ((ub - ua).rem_euclid(TAU) - span).abs() < 1e-9,
                "band ({start}, {span}) between {a} and {b}"
            );
            let crossings = |u: f64| {
                let near = t.evaluate(u, 0.0);
                let far = t.evaluate(u, PI);
                let centre = near + (far - near) * 0.5;
                ray_torus_crossings(
                    centre,
                    Vec3::new(0.0, 0.0, 1.0),
                    t,
                    None,
                    Some((start, span)),
                    Tolerance::new(),
                )
                .0
            };
            for u in inside {
                assert_eq!(crossings(u), 1, "band {a}..{b}, ring angle {u}");
            }
            for u in outside {
                assert_eq!(crossings(u), 0, "band {a}..{b}, ring angle {u}");
            }
        }
    }

    /// A hit within the grazing band of either end circle is suspicious,
    /// one just short of the start too, whose ring angle wraps to nearly a
    /// whole turn past it.
    #[test]
    fn a_hit_beside_either_end_circle_is_suspicious() {
        use brepkit_math::surfaces::ToroidalSurface;
        use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};
        let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0).unwrap();
        let band = Some((FRAC_PI_4, FRAC_PI_2));
        let up = |u: f64| {
            let (near, far) = (t.evaluate(u, 0.0), t.evaluate(u, PI));
            let centre = near + (far - near) * 0.5;
            ray_torus_crossings(
                centre,
                Vec3::new(0.0, 0.0, 1.0),
                &t,
                None,
                band,
                Tolerance::new(),
            )
        };
        for u in [FRAC_PI_4 - 1e-9, FRAC_PI_4 + 1e-9, 3.0 * FRAC_PI_4 + 1e-9] {
            assert!(up(u).1, "ring angle {u}");
        }
        assert_eq!(up(FRAC_PI_2), (1, false));
    }

    /// A band whose outer wire comes back from its far end circle by a
    /// detour off the seam carries a cutout, so it is no partial
    /// revolution's whole tube.
    #[test]
    fn a_band_with_a_detour_is_no_whole_tube() {
        use std::f64::consts::FRAC_PI_2;
        let mut topo = Topology::default();
        let face_id = torus_band(&mut topo, 0.0, FRAC_PI_2);
        let face = topo.face(face_id).unwrap().clone();
        let FaceSurface::Torus(t) = face.surface() else {
            unreachable!()
        };
        let edges = topo.wire(face.outer_wire()).unwrap().edges().to_vec();
        let (start_circle, arc, end_circle) = (edges[0], edges[1], edges[2]);
        let (va, vb) = {
            let e = topo.edge(arc.edge()).unwrap();
            (e.start(), e.end())
        };
        let off = topo.add_vertex(Vertex::new(t.evaluate(FRAC_PI_2 / 2.0, 0.6), 1e-7));
        let back = topo.add_edge(Edge::new(vb, off, EdgeCurve::Line));
        let home = topo.add_edge(Edge::new(off, va, EdgeCurve::Line));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    start_circle,
                    arc,
                    end_circle,
                    OrientedEdge::new(back, true),
                    OrientedEdge::new(home, true),
                ],
                true,
            )
            .unwrap(),
        );
        let detour = topo.add_face(Face::new(wire, vec![], face.surface().clone()));
        let detour = topo.face(detour).unwrap();
        assert!(partial_revolution_band(&topo, detour, t).unwrap().is_none());
        assert!(partial_revolution_band(&topo, &face, t).unwrap().is_some());
    }

    #[test]
    fn whole_torus_classifies_inside_and_outside() {
        use brepkit_math::surfaces::ToroidalSurface;
        // Whole torus R=3 r=1 about Z at the origin: a single face with a
        // degenerate point-seam boundary (the untrimmed fundamental polygon).
        let mut topo = Topology::default();
        let t = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 3.0, 1.0).unwrap();
        let seam_p = t.evaluate(0.0, 0.0);
        let v0 = topo.add_vertex(Vertex::new(seam_p, 1e-7));
        let circle = brepkit_math::curves::Circle3D::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            4.0,
        )
        .unwrap();
        let e = topo.add_edge(Edge::new(v0, v0, EdgeCurve::Circle(circle)));
        let wire = topo.add_wire(Wire::new(vec![OrientedEdge::new(e, true)], true).unwrap());
        let face = topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(t)));
        let shell = topo.add_shell(Shell::new(vec![face]).unwrap());
        let solid = topo.add_solid(Solid::new(shell, vec![]));

        // In the tube: on the spine circle.
        let inside = classify_ray_cast(&topo, solid, Point3::new(3.0, 0.0, 0.0)).unwrap();
        assert_eq!(inside, crate::builder::face_class::FaceClass::Inside);
        // The donut hole is OUTSIDE the solid.
        let hole = classify_ray_cast(&topo, solid, Point3::new(0.0, 0.0, 0.0)).unwrap();
        assert_eq!(hole, crate::builder::face_class::FaceClass::Outside);
        // Beyond the outer equator.
        let out = classify_ray_cast(&topo, solid, Point3::new(6.0, 0.0, 0.0)).unwrap();
        assert_eq!(out, crate::builder::face_class::FaceClass::Outside);
        // Above the tube.
        let above = classify_ray_cast(&topo, solid, Point3::new(3.0, 0.0, 2.0)).unwrap();
        assert_eq!(above, crate::builder::face_class::FaceClass::Outside);
    }

    /// A sphere face's ray runs away from the pole it holds, and on through
    /// the far pole for a face that holds both; a wire of no area (a seam
    /// there and back) says nothing.
    #[test]
    fn a_sphere_face_runs_its_ray_away_from_the_pole_it_holds() {
        let tol = 1e-9;
        let north_cap = [(1, 0.0)];
        let north_cap_with_hole = [(1, 0.0), (0, -0.5)];
        let south_cap = [(-1, 0.0)];
        let band = [(1, 0.0), (-1, 0.0)];
        let patch_with_hole = [(0, 0.8), (0, -0.2)];
        let holes = [(0, -0.2), (0, -0.3)];
        let seam_and_hole = [(0, 1e-17), (0, -0.3)];
        assert_eq!(sphere_pole_side(&north_cap, tol), Some((false, false)));
        assert_eq!(
            sphere_pole_side(&north_cap_with_hole, tol),
            Some((false, false))
        );
        assert_eq!(sphere_pole_side(&south_cap, tol), Some((true, false)));
        assert_eq!(sphere_pole_side(&band, tol), Some((true, false)));
        assert_eq!(sphere_pole_side(&patch_with_hole, tol), Some((true, false)));
        assert_eq!(sphere_pole_side(&holes, tol), Some((false, true)));
        assert_eq!(sphere_pole_side(&seam_and_hole, tol), Some((false, true)));
        assert_eq!(sphere_pole_side(&[(1, 0.0), (1, 0.0)], tol), None);
    }

    #[test]
    fn empty_face_polygons_returns_error() {
        let mut topo = Topology::default();
        let solid = make_degenerate_solid(&mut topo);

        let result = classify_ray_cast(&topo, solid, Point3::new(0.5, 0.5, 0.5));
        assert!(
            result.is_err(),
            "ray-cast with no valid face polygons should return Err, got {result:?}"
        );
    }

    /// Build a unit box for classification tests.
    fn make_box(
        topo: &mut Topology,
        min: [f64; 3],
        max: [f64; 3],
    ) -> brepkit_topology::solid::SolidId {
        let [x0, y0, z0] = min;
        let [x1, y1, z1] = max;
        let v = [
            topo.add_vertex(Vertex::new(Point3::new(x0, y0, z0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(x1, y0, z0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(x1, y1, z0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(x0, y1, z0), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(x0, y0, z1), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(x1, y0, z1), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(x1, y1, z1), 1e-7)),
            topo.add_vertex(Vertex::new(Point3::new(x0, y1, z1), 1e-7)),
        ];
        let mut edge = |a: usize, b: usize| -> brepkit_topology::edge::EdgeId {
            topo.add_edge(Edge::new(v[a], v[b], EdgeCurve::Line))
        };
        let e01 = edge(0, 1);
        let e12 = edge(1, 2);
        let e23 = edge(2, 3);
        let e30 = edge(3, 0);
        let e45 = edge(4, 5);
        let e56 = edge(5, 6);
        let e67 = edge(6, 7);
        let e74 = edge(7, 4);
        let e04 = edge(0, 4);
        let e15 = edge(1, 5);
        let e26 = edge(2, 6);
        let e37 = edge(3, 7);

        let fwd = |eid| OrientedEdge::new(eid, true);
        let rev = |eid| OrientedEdge::new(eid, false);
        let w_bot =
            topo.add_wire(Wire::new(vec![rev(e01), rev(e30), rev(e23), rev(e12)], true).unwrap());
        let w_top =
            topo.add_wire(Wire::new(vec![fwd(e45), fwd(e56), fwd(e67), fwd(e74)], true).unwrap());
        let w_front =
            topo.add_wire(Wire::new(vec![fwd(e01), fwd(e15), rev(e45), rev(e04)], true).unwrap());
        let w_back =
            topo.add_wire(Wire::new(vec![fwd(e23), fwd(e37), rev(e67), rev(e26)], true).unwrap());
        let w_left =
            topo.add_wire(Wire::new(vec![fwd(e30), fwd(e04), rev(e74), rev(e37)], true).unwrap());
        let w_right =
            topo.add_wire(Wire::new(vec![fwd(e12), fwd(e26), rev(e56), rev(e15)], true).unwrap());

        let mk_face =
            |w, n: Vec3, d: f64| Face::new(w, vec![], FaceSurface::Plane { normal: n, d });
        let faces = vec![
            topo.add_face(mk_face(w_bot, Vec3::new(0.0, 0.0, -1.0), -z0)),
            topo.add_face(mk_face(w_top, Vec3::new(0.0, 0.0, 1.0), z1)),
            topo.add_face(mk_face(w_front, Vec3::new(0.0, -1.0, 0.0), -y0)),
            topo.add_face(mk_face(w_back, Vec3::new(0.0, 1.0, 0.0), y1)),
            topo.add_face(mk_face(w_left, Vec3::new(-1.0, 0.0, 0.0), -x0)),
            topo.add_face(mk_face(w_right, Vec3::new(1.0, 0.0, 0.0), x1)),
        ];
        let shell = topo.add_shell(Shell::new(faces).unwrap());
        topo.add_solid(Solid::new(shell, vec![]))
    }

    #[test]
    fn ray_cast_classifies_inside_point() {
        let mut topo = Topology::default();
        let solid = make_box(&mut topo, [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]);

        let result = classify_ray_cast(&topo, solid, Point3::new(1.0, 1.0, 1.0)).unwrap();
        assert_eq!(result, FaceClass::Inside, "center of box should be Inside");
    }

    #[test]
    fn ray_cast_classifies_outside_point() {
        let mut topo = Topology::default();
        let solid = make_box(&mut topo, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]);

        let result = classify_ray_cast(&topo, solid, Point3::new(5.0, 5.0, 5.0)).unwrap();
        assert_eq!(
            result,
            FaceClass::Outside,
            "point far from box should be Outside"
        );
    }

    /// The coplanar candidates for a plane must hold every face the
    /// coincidence test in `classify_coincident_coplanar` passes, in the
    /// solid's face order: flips, offsets at the tolerance, and normals whose
    /// components sit at one half included.
    #[test]
    fn planar_candidates_hold_every_coincident_face_in_order() {
        let mut topo = Topology::new();
        let mut faces = Vec::new();
        for k in 0..48_u32 {
            let theta = f64::from(k) * 7.5_f64.to_radians();
            let n = Vec3::new(theta.cos(), theta.sin(), 0.0);
            let u = Vec3::new(-theta.sin(), theta.cos(), 0.0);
            let w = Vec3::new(0.0, 0.0, 1.0);
            for (j, d) in [1.0, 1.0 + 5e-8, -2.0].into_iter().enumerate() {
                let c = Point3::new(0.0, 0.0, 0.0) + n * d;
                let mut square = vec![c - u - w, c + u - w, c + u + w, c - u + w];
                if (k as usize + j) % 2 == 1 {
                    square.reverse();
                }
                faces.push(
                    brepkit_topology::builder::make_planar_face(&mut topo, &square, 1e-7).unwrap(),
                );
            }
        }
        let shell = topo.add_shell(Shell::new(faces).unwrap());
        let solid = topo.add_solid(Solid::new(shell, vec![]));
        let geoms = RayCastGeoms::new(&topo, solid).unwrap();
        let order = brepkit_topology::explorer::solid_faces(&topo, solid).unwrap();
        let planes: Vec<(Vec3, f64)> = order
            .iter()
            .map(|&f| match topo.face(f).unwrap().surface() {
                FaceSurface::Plane { normal, d } => (*normal, *d),
                _ => unreachable!(),
            })
            .collect();

        let (plane_tol, n_tol) = (1e-7, 1e-6);
        let mut keyed = 0;
        for &(n, d) in &planes {
            for (dn, dd) in [(0.0, 0.0), (5e-7, 0.0), (0.0, 9e-8), (-5e-7, -9e-8)] {
                let (n, d) = (Vec3::new(n.x() + dn, n.y() - dn, n.z()), d + dd);
                let Some(got) = geoms.planar_faces_near_plane(n, d, plane_tol) else {
                    continue;
                };
                keyed += 1;
                let mut at = got.iter();
                for (i, &(fnv, fd)) in planes.iter().enumerate() {
                    let same = (fnv - n).length() < n_tol && (fd - d).abs() < plane_tol;
                    let flip = (fnv + n).length() < n_tol && (fd + d).abs() < plane_tol;
                    if same || flip {
                        assert!(
                            at.any(|&g| g == order[i]),
                            "face {i} missing for plane {n:?} {d}"
                        );
                    }
                }
            }
        }
        assert!(keyed > 300, "too few keyed queries: {keyed}");
    }

    /// A face with a coordinate that is not a number has no box: the box's
    /// min and max would skip it and bound the face without it.
    #[test]
    fn a_face_with_a_coordinate_that_is_not_a_number_has_no_box() {
        let tol = Tolerance::new();
        let square = |z: f64| {
            vec![
                Point3::new(0.0, 0.0, z),
                Point3::new(1.0, 0.0, z),
                Point3::new(1.0, 1.0, z),
                Point3::new(0.0, 1.0, z),
            ]
        };
        let planar = |verts: Vec<Point3>, circle_holes: Vec<(Point3, f64)>| FaceGeom::Planar {
            verts,
            holes: Vec::new(),
            circle_holes,
            arcs: Vec::new(),
            hole_arcs: Vec::new(),
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: 0.0,
        };
        assert!(geom_box(&planar(square(0.0), Vec::new()), tol).is_some());
        let mut verts = square(0.0);
        verts.insert(2, Point3::new(f64::NAN, f64::NAN, 0.0));
        assert!(geom_box(&planar(verts, Vec::new()), tol).is_none());
        let hole = (Point3::new(0.5, 0.5, 0.0), f64::NAN);
        assert!(geom_box(&planar(square(0.0), vec![hole]), tol).is_none());
        let cyl = brepkit_math::surfaces::CylindricalSurface::new(
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            1.0,
        )
        .unwrap();
        let band = |v_min: f64, v_max: f64| FaceGeom::Cylinder {
            surface: cyl.clone(),
            v_min,
            v_max,
            hole_bands: Vec::new(),
            u_gap: None,
            trim: None,
        };
        assert!(geom_box(&band(0.0, 2.0), tol).is_some());
        assert!(geom_box(&band(0.0, f64::NAN), tol).is_none());
    }

    /// The flat patch `(u, v, 0)` over the unit square, its face the left
    /// half: a line from the bottom border to the top one closes it, so
    /// every wire end lies on the patch's border, but the face is not the
    /// whole patch, and a point on the right half is off it.
    #[test]
    fn a_nurbs_face_cut_across_its_patch_by_a_line_is_not_the_whole_patch() {
        use brepkit_math::nurbs::surface::NurbsSurface;
        let mut topo = Topology::new();
        let p = Point3::new;
        let surface = NurbsSurface::new(
            1,
            1,
            vec![0.0, 0.0, 1.0, 1.0],
            vec![0.0, 0.0, 1.0, 1.0],
            vec![
                vec![p(0.0, 0.0, 0.0), p(0.0, 1.0, 0.0)],
                vec![p(1.0, 0.0, 0.0), p(1.0, 1.0, 0.0)],
            ],
            vec![vec![1.0; 2]; 2],
        )
        .unwrap();
        let corners = [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]
            .map(|(x, y)| topo.add_vertex(Vertex::new(p(x, y, 0.0), 1e-7)));
        let edges: Vec<_> = (0..4)
            .map(|i| {
                let edge = Edge::new(corners[i], corners[(i + 1) % 4], EdgeCurve::Line);
                OrientedEdge::new(topo.add_edge(edge), true)
            })
            .collect();
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let face_id = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
        let trim = SpanTrim::of_face(&topo, face_id).unwrap().unwrap();
        let on = |q: Point3| trim.contains_strict(q, &std::cell::Cell::new(None), 1e-3);
        assert!(on(p(0.25, 0.5, 0.0)));
        assert!(!on(p(0.75, 0.5, 0.0)));
    }

    /// A pointed hood, closed round its axis and run together to its point,
    /// its face stopping at a rim above the patch's edge: the face holds the
    /// same points whichever parameter runs round the axis.
    #[test]
    fn a_hood_closed_in_either_parameter_holds_the_same_points() {
        use brepkit_math::curves::Circle3D;
        use brepkit_math::nurbs::surface::NurbsSurface;
        let p = Point3::new;
        let corner = std::f64::consts::FRAC_1_SQRT_2;
        let round = [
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
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 4.0];
        let straight = vec![0.0, 0.0, 1.0, 1.0];
        let weight = |k: usize| if k.is_multiple_of(2) { 1.0 } else { corner };
        let foot = |k: usize| p(1.5 * round[k].0, 1.5 * round[k].1, -0.5);
        let tip = p(0.0, 0.0, 1.0);
        for swapped in [false, true] {
            let surface = if swapped {
                let net = vec![(0..9).map(foot).collect(), vec![tip; 9]];
                let weights = vec![(0..9).map(weight).collect::<Vec<_>>(); 2];
                NurbsSurface::new(1, 2, straight.clone(), knots.clone(), net, weights)
            } else {
                let net = (0..9).map(|k| vec![foot(k), tip]).collect();
                let weights = (0..9).map(|k| vec![weight(k); 2]).collect();
                NurbsSurface::new(2, 1, knots.clone(), straight.clone(), net, weights)
            }
            .unwrap();
            let mut topo = Topology::new();
            let low = topo.add_vertex(Vertex::new(p(1.0, 0.0, 0.0), 1e-7));
            let high = topo.add_vertex(Vertex::new(tip, 1e-7));
            // The rim starts on the seam.
            let [x, y, z] = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
                .map(|(x, y, z)| Vec3::new(x, y, z));
            let rim = Circle3D::with_axes(p(0.0, 0.0, 0.0), z, 1.0, x, y).unwrap();
            let rim = topo.add_edge(Edge::new(low, low, EdgeCurve::Circle(rim)));
            let seam = topo.add_edge(Edge::new(low, high, EdgeCurve::Line));
            let edges = [(rim, true), (seam, true), (seam, false)]
                .map(|(edge, forward)| OrientedEdge::new(edge, forward));
            let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
            let face_id = topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface)));
            let trim = SpanTrim::of_face(&topo, face_id).unwrap().unwrap();
            for turn in [0.4_f64, 2.0, 3.5, 5.9] {
                for (z, want) in [(0.9, true), (0.3, true), (-0.2, false)] {
                    let q = p((1.0 - z) * turn.cos(), (1.0 - z) * turn.sin(), z);
                    let held = trim.contains_strict(q, &std::cell::Cell::new(None), 1e-3);
                    assert_eq!(held, want, "swapped {swapped}, turn {turn}, height {z}");
                }
            }
        }
    }

    /// The ray cast reads a face on a NURBS surface by its wires in the
    /// surface's parameters only where its sides keep apart: a sheet folded
    /// across a corner, a tube that closes to a hundred millionth of its
    /// size, one run past its start and a ball with its poles for sides go
    /// to the reading of the surface span by span; the sheet unfolded keeps
    /// its reading by wires.
    #[test]
    fn a_nurbs_face_is_read_by_its_wires_only_where_its_sides_keep_apart() {
        use crate::nurbs_sides::tests::{ball, corner_sheet, tube};
        let zero = Vec3::new(0.0, 0.0, 0.0);
        let cases = [
            ("fold", corner_sheet(true), false),
            ("unfolded", corner_sheet(false), true),
            ("tube closed to 1e-8", tube(2e-8, zero), false),
            ("tube run past its start", tube(-2e-3, zero), false),
            ("ball", ball(Point3::new(0.0, 0.0, 0.0)), false),
        ];
        for (name, surface, want) in cases {
            let mut topo = Topology::new();
            let at = [(0.1, 0.1), (0.3, 0.1), (0.3, 0.3), (0.1, 0.3)]
                .map(|(u, v)| topo.add_vertex(Vertex::new(surface.evaluate(u, v), 1e-7)));
            let edges: Vec<_> = (0..4)
                .map(|i| {
                    let edge = Edge::new(at[i], at[(i + 1) % 4], EdgeCurve::Line);
                    OrientedEdge::new(topo.add_edge(edge), true)
                })
                .collect();
            let wire = topo.add_wire(Wire::new(edges, true).unwrap());
            let face_id =
                topo.add_face(Face::new(wire, vec![], FaceSurface::Nurbs(surface.clone())));
            let face = topo.face(face_id).unwrap();
            let read = nurbs_geom(&topo, face, &surface).unwrap().is_some();
            assert_eq!(read, want, "{name}");
        }
    }

    /// The patch of a ring about `z` from ring angle `u.0` to `u.1` and
    /// tube angle `v.0` to `v.1`, bounded by two arcs about the axis and two
    /// round the tube.
    fn ring_patch(
        topo: &mut Topology,
        ring: &brepkit_math::surfaces::ToroidalSurface,
        (u0, u1): (f64, f64),
        (v0, v1): (f64, f64),
    ) -> brepkit_topology::face::FaceId {
        use brepkit_math::curves::Circle3D;
        let (big, small) = (ring.major_radius(), ring.minor_radius());
        let along = |v: f64| {
            let (sin, cos) = v.sin_cos();
            Circle3D::new_with_ref(
                Point3::new(0.0, 0.0, small * sin),
                Vec3::new(0.0, 0.0, 1.0),
                small.madd(cos, big),
                Vec3::new(1.0, 0.0, 0.0),
            )
            .unwrap()
        };
        let round = |u: f64| {
            let (sin, cos) = u.sin_cos();
            Circle3D::new_with_ref(
                Point3::new(big * cos, big * sin, 0.0),
                Vec3::new(sin, -cos, 0.0),
                small,
                Vec3::new(cos, sin, 0.0),
            )
            .unwrap()
        };
        let corner = |topo: &mut Topology, u: f64, v: f64| {
            topo.add_vertex(Vertex::new(ring.evaluate(u, v), 1e-7))
        };
        let (a, b, c, d) = (
            corner(topo, u0, v0),
            corner(topo, u1, v0),
            corner(topo, u1, v1),
            corner(topo, u0, v1),
        );
        let low = topo.add_edge(Edge::new(a, b, EdgeCurve::Circle(along(v0))));
        let right = topo.add_edge(Edge::new(b, c, EdgeCurve::Circle(round(u1))));
        let high = topo.add_edge(Edge::new(d, c, EdgeCurve::Circle(along(v1))));
        let left = topo.add_edge(Edge::new(a, d, EdgeCurve::Circle(round(u0))));
        let wire = topo.add_wire(
            Wire::new(
                vec![
                    OrientedEdge::new(low, true),
                    OrientedEdge::new(right, true),
                    OrientedEdge::new(high, false),
                    OrientedEdge::new(left, false),
                ],
                true,
            )
            .unwrap(),
        );
        topo.add_face(Face::new(wire, vec![], FaceSurface::Torus(ring.clone())))
    }

    /// A patch from ring angle 0.3 to 0.6 and tube angle 1.2 to 1.9, on a
    /// ring of radii 2000 and 500 and on one of radii 2e-3 and 5e-4, reads
    /// a point of it as near a wire where it lies within `near` of it along
    /// the surface, in tube angle and in ring angle alike. On the large
    /// ring, a ray along the normal through a point 2.5e-4 inside the arc
    /// at tube angle 1.9 crosses the patch with no doubt.
    #[test]
    fn a_ring_patch_reads_a_point_near_its_wires_by_length() {
        use brepkit_math::surfaces::ToroidalSurface;
        let near = 1e-6;
        let mut misread = Vec::new();
        for (big, small) in [(2000.0, 500.0), (2e-3, 5e-4)] {
            let ring = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), big, small).unwrap();
            let mut topo = Topology::new();
            let face = ring_patch(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9));
            let trim = TorusFaceTrim::new(&topo, face).unwrap().unwrap();
            let ring_at = small.madd(1.55_f64.cos(), big);
            for off in [0.1, 0.5, 2.0, 10.0] {
                let gap = off * near;
                let inside_v = ring.evaluate(0.45, 1.9 - gap / small);
                let inside_u = ring.evaluate(0.6 - gap / ring_at, 1.55);
                for (what, p) in [("tube", inside_v), ("ring", inside_u)] {
                    let clear = trim.holds_clear(p, near);
                    if clear != (gap > near) || !trim.holds(p, near) {
                        misread.push(format!("{big}: {what} {gap:e} inside reads clear {clear}"));
                    }
                }
            }
        }
        assert!(misread.is_empty(), "{misread:#?}");
        let ring = ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), 2000.0, 500.0).unwrap();
        let mut topo = Topology::new();
        let face = ring_patch(&mut topo, &ring, (0.3, 0.6), (1.2, 1.9));
        let geom = torus_trim_geom(&topo, topo.face(face).unwrap(), &ring)
            .unwrap()
            .unwrap();
        assert!(matches!(geom, FaceGeom::TorusTrim { .. }));
        if let FaceGeom::TorusTrim {
            trim,
            v_mid,
            holes_only,
            ..
        } = &geom
        {
            let v = 1.9 - 2.5e-4 / 500.0;
            let (hit, normal) = (ring.evaluate(0.45, v), ring.normal(0.45, v));
            let (count, suspicious) = ray_torus_trim_crossings(
                hit + normal * 100.0,
                -normal,
                &ring,
                (trim, *v_mid, *holes_only),
                Tolerance::new(),
            );
            assert_eq!((count, suspicious), (1, false));
        }
    }
}
