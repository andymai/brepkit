//! Two rounds of straight edges that lean toward each other over a plane
//! face, the face narrower than both their setbacks all along.
//!
//! The round picked first is kept whole, and the second's ball rests on its
//! own side and on the first's contact, as for parallel edges. Here that
//! contact, a line, leans against the side, so the ball sinks or rises as it
//! rolls: its centre keeps a radius from a line and from a plane, and the
//! band is no cylinder. Each section stands square to the centre's path,
//! which both contacts do too, so the sections are read straight off the line.

use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::vertex::VertexId;

use super::{band_side, build_pcurve_from_contact, outward_plane, surface_ref_or_adapter};
use crate::BlendError;
use crate::section::CircSection;
use crate::stripe::Stripe;
use crate::walker::interpolate_blend_surface;

/// The ball turns at most this far about the line from one section to the
/// next, in radians: a cubic through them then stays within 1e-8 radii.
const STEP: f64 = 0.04;

/// How far the band is carried on past the edge's ends, in radii, and by how
/// much at a time.
const BEYOND: [f64; 2] = [4.0, 0.25];

/// The ball resting on a plane and on a line leaning against it.
struct Pivot {
    /// A point of the line, and its direction.
    from: Point3,
    along: Vec3,
    /// The plane's normal out of the part, and how far out it lies.
    out: Vec3,
    at: f64,
    /// Square to the line: toward the plane, and into the part.
    toward: Vec3,
    into: Vec3,
    /// How much of `out` lies square to the line.
    square: f64,
    radius: f64,
}

impl Pivot {
    /// The cosine of the ball's angle about the line: 1 where the line runs
    /// out through the plane, 0 where the ball touches the face as well.
    fn cosine(&self, s: f64) -> f64 {
        let inside = self.at - self.out.dot(self.foot(s) - Point3::new(0.0, 0.0, 0.0));
        (self.radius - inside) / (self.radius * self.square)
    }

    fn foot(&self, s: f64) -> Point3 {
        self.from + self.along * s
    }

    /// The ball's centre against the line's point at `s`, and its contact on
    /// the plane.
    fn ball(&self, s: f64) -> Option<(Point3, Point3)> {
        let cosine = self.cosine(s);
        if cosine.abs() >= 1.0 {
            return None;
        }
        let sine = (1.0 - cosine * cosine).sqrt();
        let centre = self.foot(s) + (self.into * sine - self.toward * cosine) * self.radius;
        Some((centre, centre + self.out * self.radius))
    }
}

/// `second` resting on its side and on `first`'s contact with the plane face
/// they share. `None` where they are no such rounds, their edges share an end
/// or do not run side by side, or the face is as wide
/// as their setbacks somewhere, or the first's contact runs out through the
/// second's side.
///
/// # Errors
///
/// Returns an error on a failed topology lookup or a failed curve fit.
pub fn pivot_leaning_round(
    topo: &Topology,
    first: &Stripe,
    second: &Stripe,
) -> Result<Option<Stripe>, BlendError> {
    let (FaceSurface::Cylinder(a), FaceSurface::Cylinder(b)) = (&first.surface, &second.surface)
    else {
        return Ok(None);
    };
    let radius = a.radius();
    if (radius - b.radius()).abs() > 1e-9 * radius
        || first.sections.len() != 2
        || second.sections.len() != 2
    {
        return Ok(None);
    }
    // Edges that meet at an end are a corner or a crease, not two sides of a
    // strip.
    let ends_of = |stripe: &Stripe| -> Result<Vec<VertexId>, BlendError> {
        let mut ends = Vec::new();
        for &edge in stripe.spine.edges() {
            let edge = topo.edge(edge)?;
            ends.extend([edge.start(), edge.end()]);
        }
        Ok(ends)
    };
    let others = ends_of(second)?;
    if ends_of(first)?.iter().any(|end| others.contains(end)) {
        return Ok(None);
    }
    let side = |stripe: &Stripe, face: FaceId| {
        [stripe.face1, stripe.face2].iter().position(|&f| f == face)
    };
    let Some((face, on_first, on_second)) = [first.face1, first.face2]
        .into_iter()
        .find_map(|face| Some((face, side(first, face)?, side(second, face)?)))
    else {
        return Ok(None);
    };
    let wall = if on_second == 0 {
        second.face2
    } else {
        second.face1
    };
    let (Some((up, _)), Some((out, at))) = (outward_plane(topo, face)?, outward_plane(topo, wall)?)
    else {
        return Ok(None);
    };
    let contact = |section: &CircSection, side: usize| {
        if side == 0 { section.p1 } else { section.p2 }
    };
    // Both balls inside the part.
    for (stripe, side) in [(first, on_first), (second, on_second)] {
        let section = &stripe.sections[0];
        if up.dot(section.center - contact(section, side)) >= 0.0 {
            return Ok(None);
        }
    }
    let from = contact(&first.sections[0], on_first);
    let length = second.spine.length();
    let ends = [
        second.spine.evaluate(topo, 0.0)?,
        second.spine.evaluate(topo, length)?,
    ];
    let mut along = a.axis();
    if along.dot(ends[1] - ends[0]) < 0.0 {
        along = -along;
    }
    let across = out - along * along.dot(out);
    let square = across.length();
    if square < 0.5 {
        return Ok(None);
    }
    let toward = across * (1.0 / square);
    let mut into = along.cross(toward);
    if into.dot(up) > 0.0 {
        into = -into;
    }
    let pivot = Pivot {
        from,
        along,
        out,
        at,
        toward,
        into,
        square,
        radius,
    };
    let [s0, s1] = ends.map(|p| along.dot(p - from));
    // Leaning by more than 60 degrees, the ball rests well past the ends of
    // the second edge.
    if s1 - s0 < 0.5 * length {
        return Ok(None);
    }
    // Side by side along at least some of their length.
    let stretch = [0, 1].map(|k| along.dot(contact(&first.sections[k], on_first) - from));
    if s1 <= stretch[0].min(stretch[1]) || s0 >= stretch[0].max(stretch[1]) {
        return Ok(None);
    }
    let [c0, c1] = [s0, s1].map(|s| pivot.cosine(s));
    let clear = 1e-6;
    if [c0, c1].iter().any(|&c| c <= clear || c >= 1.0 - clear) {
        return Ok(None);
    }

    let (wall_surface, face_surface) = (
        topo.face(wall)?.surface().clone(),
        topo.face(face)?.surface().clone(),
    );
    let (mut wall_adapter, mut face_adapter) = (None, None);
    let wall_uv = surface_ref_or_adapter(&wall_surface, &mut wall_adapter);
    let face_uv = surface_ref_or_adapter(&face_surface, &mut face_adapter);
    let section = |s: f64| -> Option<CircSection> {
        let (center, touch) = pivot.ball(s)?;
        let foot = pivot.foot(s);
        let (on_face, on_wall) = (
            (foot, face_uv.project_point(foot)),
            (touch, wall_uv.project_point(touch)),
        );
        let (one, two) = if on_second == 0 {
            (on_face, on_wall)
        } else {
            (on_wall, on_face)
        };
        Some(CircSection {
            p1: one.0,
            p2: two.0,
            center,
            radius,
            uv1: one.1,
            uv2: two.1,
            t: ((s - s0) / (s1 - s0)).clamp(0.0, 1.0),
        })
    };
    // Even steps of the ball's turn where it turns, of the line where the
    // two edges run all but parallel.
    let (t0, t1) = (c0.acos(), c1.acos());
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (((t1 - t0).abs() / STEP).ceil() as u32).max(8);
    let turns = (t1 - t0).abs() > STEP;
    let mut sections = Vec::new();
    for k in 0..=steps {
        let share = f64::from(k) / f64::from(steps);
        let s = if k == 0 {
            s0
        } else if k == steps {
            s1
        } else if turns {
            let cosine = (t0 + (t1 - t0) * share).cos();
            s0 + (s1 - s0) * ((cosine - c0) / (c1 - c0))
        } else {
            s0 + (s1 - s0) * share
        };
        let Some(next) = section(s) else {
            return Ok(None);
        };
        sections.push(next);
    }
    let run_on = |from: f64, way: f64| {
        let [reach, step] = BEYOND;
        let mut out = Vec::new();
        let mut gone = step;
        for _ in 0..64 {
            let Some(next) = section(from + way * gone * radius) else {
                break;
            };
            out.push(next);
            gone += step;
            if gone > reach {
                break;
            }
        }
        out
    };
    let beyond = [run_on(s0, -1.0), run_on(s1, 1.0)];

    let surface = interpolate_blend_surface(&sections)?;
    let contact1 = band_side(&surface, 0)?;
    let contact2 = band_side(&surface, surface.control_points().len() - 1)?;
    let (surface1, surface2) = if on_second == 0 {
        (face_uv, wall_uv)
    } else {
        (wall_uv, face_uv)
    };
    let pcurve1 = build_pcurve_from_contact(surface1, &contact1, None)?;
    let pcurve2 = build_pcurve_from_contact(surface2, &contact2, None)?;
    let mut pivoted = second.clone();
    pivoted.surface = FaceSurface::Nurbs(surface);
    pivoted.contact1 = contact1;
    pivoted.contact2 = contact2;
    pivoted.pcurve1 = pcurve1;
    pivoted.pcurve2 = pcurve2;
    pivoted.sections = sections;
    pivoted.beyond = beyond;
    Ok(Some(pivoted))
}
