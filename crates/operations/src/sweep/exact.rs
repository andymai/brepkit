//! Sweep sides that keep the profile's own curves.
//!
//! Each section along the path is the profile carried by an affine map: the
//! frame's rotation, the scale law's factor, a translation and, next to a
//! mitre, a slide along the path. An affine map takes a rational curve to the
//! rational curve on its control points' images with the same weights, so a
//! side surface whose u rows are a profile edge's control points, each
//! running along its own interpolated trajectory, has the moved profile edge
//! as its section wherever those trajectories hold their points. Between,
//! each surface point is a convex combination of trajectory points under the
//! edge's nonnegative rational basis, so the surface stays within the
//! trajectories' fit error of the true sweep.

use std::f64::consts::{PI, TAU};

use brepkit_math::madd::Madd;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::tolerance::Tolerance;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;

use super::chain::{Chain, Profile, diagonal, linear_image, section_area};
use super::{
    Frame, KINK_ANGLE_RAD, PATH_JOIN, ProfilePlacement, SweepContactMode, SweepOptions,
    corners_over, detect_kinks, frame_params, frames_at, orthogonalize, pick_reference_axis,
    profile_basis, region_centroid, resolve_placement,
};
use crate::OperationsError;

/// A trajectory's allowed fit error, as a fraction of the sweep's extent.
const FIT_REL_TOL: f64 = 1e-7;

/// The most path segments a trajectory is fitted over.
const MAX_SEGMENTS: usize = 1024;

/// The segments each piece of a path of many adds to that, so that its first
/// samples do not use up what a piece that turns needs.
const PIECE_SEGMENTS: usize = 32;

/// The narrowest knot span of the path or guide, on its `[0, 1]`
/// parameter, the fit samples on its own.
const MIN_SPAN: f64 = 1e-9;

/// Walls along a path that comes round to its start. Three is the fewest that
/// leaves no two edges of a closed one on one pair of vertices, which a
/// boolean's edge merge would weld.
const ROUND_WALLS: usize = 4;

/// The part of a path's reach within which its end comes round to its start.
/// The mesher takes the ends of one wall this near each other for one another.
const NEAR_START_REL: f64 = 1e-2;

/// The least cosine between a mitre's plane normal and the path: past it the
/// path all but doubles back and its walls meet a hundred widths away.
const MITRE_MIN_COS: f64 = 0.01;

/// The least length a mitre fades over, against the farthest it moves a point
/// of the profile: a third of the path's pace is the most it takes back.
const MITRE_RUN: f64 = 3.0;

/// The most a bridged leg, or a leg beside it, leans off the normal of the
/// bridge's planes: that stretches the bridge's section by 7%.
const BRIDGE_LEAN: f64 = 0.36;

/// Two directions this close are one straight run.
const STRAIGHT_RAD: f64 = 1e-9;

/// How a sweep takes the sharp corners of its path.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Corners {
    /// Straight walls between sections a few steps apart, cutting each corner.
    Faceted,
    /// One smooth wall through the same sections.
    Smoothed,
    /// Walls that meet in the plane halving each corner.
    Mitred,
}

/// What a sweep does with its profile beside moving it along the path.
pub struct Manner<'a> {
    pub options: &'a SweepOptions,
    pub placement: ProfilePlacement,
    pub corners: Corners,
    /// Whether the scale law also scales how far along the path from its
    /// frame the profile stands.
    pub scales_along: bool,
    /// Parameters on `[0, 1]` where the scale law may bend.
    pub law_breaks: Vec<f64>,
    /// Whether a wall that lies in a plane is built as one.
    pub plane_walls: bool,
    /// Whether a corner that cannot be mitred is an error, where a mitred
    /// sweep otherwise cuts every corner.
    pub must_mitre: bool,
}

impl<'a> Manner<'a> {
    pub const fn new(options: &'a SweepOptions, placement: ProfilePlacement) -> Self {
        Self {
            options,
            placement,
            corners: Corners::Faceted,
            scales_along: true,
            law_breaks: Vec::new(),
            plane_walls: true,
            must_mitre: false,
        }
    }
}

/// Sweep `face`'s boundary along `path`, every profile edge sweeping side
/// faces on its own curve.
///
/// # Errors
///
/// Returns an error if the path has no length, a curve or surface cannot be
/// built, the scale law leaves a section without size, the profile is
/// degenerate, a scale law or guide does not come back to its start along a
/// closed path, or a corner that must be mitred cannot be.
pub fn sweep_sections(
    topo: &mut Topology,
    face: FaceId,
    path: &NurbsCurve,
    manner: &Manner<'_>,
) -> Result<SolidId, OperationsError> {
    // On [0, 1] a corner is a knot of the path as it stands: read back from
    // another domain it can miss the knot by a rounding.
    let path = &on_unit_domain(path)?;
    let gap = closing_gap(path)?;
    let mut profile = Profile::read(topo, face, path.tangent(0.0)?)?;
    if gap.is_some() {
        require_closed(manner)?;
    }
    let whole = Track::whole(topo, face, path, manner, &profile, gap)?;

    let corners = corners_over(path, whole.slight);
    let mut breaks = interior_knots(path);
    if let Some(aux) = manner.options.aux_spine.as_ref() {
        breaks.extend(interior_knots(aux));
    }
    breaks.extend(manner.law_breaks.iter().filter(|&&t| t > 0.0 && t < 1.0));
    sort_distinct(&mut breaks);
    if whole.keeps_orientation() {
        whole.require_advance(&breaks, profile.normal)?;
    }
    // Slight corners are mitred whatever the manner: cut, they leave the path
    // for no reason, and a wall fitted through one folds.
    let sharp = !detect_kinks(path).is_empty()
        || (gap.is_some() && turn_at_its_ends(path)? > KINK_ANGLE_RAD);

    // A knot span too narrow for the fit's samples to resolve can hold a bend
    // between them; the faceted sweep reads such a span inside.
    let chain = if too_narrow(&breaks) {
        None
    } else if corners.is_empty() && !whole.turns_home {
        Some(whole.fitted(&profile, breaks.clone())?)
    } else if manner.corners == Corners::Mitred || !sharp {
        let spread = whole.mitred(&corners)?;
        let mut chain = spread.mitre_walls(&breaks, &profile)?;
        if chain.is_none()
            && let Some(bridged) = spread.bridged(&breaks, &profile)?
        {
            chain = bridged.mitre_walls(&breaks, &profile)?;
        }
        if chain.is_none() && sharp && manner.must_mitre {
            return Err(OperationsError::InvalidInput {
                reason: "the sweep path turns back at a corner, or is too short between two \
                         corners for the profile's walls to meet at both"
                    .into(),
            });
        }
        chain
    } else {
        None
    };
    let chain = match chain {
        Some(chain) => chain,
        None => whole.faceted(&profile, path)?,
    };
    if !whole.moves_onward(&breaks, &profile)? {
        profile.turn_about();
    }
    chain.build(topo, &profile)
}

/// The same curve with its parameter moved to `[0, 1]`.
fn on_unit_domain(curve: &NurbsCurve) -> Result<NurbsCurve, OperationsError> {
    let (d0, d1) = curve.domain();
    super::curve_between(curve, d0, d1)
}

/// The angle a closed path turns by where it closes.
fn turn_at_its_ends(path: &NurbsCurve) -> Result<f64, OperationsError> {
    let (d0, d1) = path.domain();
    Ok(angle_between(path.tangent(d1)?, path.tangent(d0)?))
}

/// From a closed path's start to its end, which may miss by as much as two
/// edges of a chain that join. `None` for an open path.
fn closing_gap(path: &NurbsCurve) -> Result<Option<Vec3>, OperationsError> {
    let linear = Tolerance::new().linear;
    if reach(path) <= linear {
        return Err(OperationsError::InvalidInput {
            reason: "sweep path has zero length".into(),
        });
    }
    let miss = end_from_start(path);
    let band = PATH_JOIN.min(NEAR_START_REL * reach(path)).max(linear);
    Ok((miss.length() <= band).then_some(miss))
}

/// How far the path's control points lie from its start.
fn reach(path: &NurbsCurve) -> f64 {
    let start = path.evaluate(path.domain().0);
    let from_start = path.control_points().iter().map(|&p| (p - start).length());
    from_start.fold(0.0, f64::max)
}

fn end_from_start(curve: &NurbsCurve) -> Vec3 {
    let (d0, d1) = curve.domain();
    curve.evaluate(d1) - curve.evaluate(d0)
}

/// Make sure the scale law and the guide of a closed path end as they start.
fn require_closed(manner: &Manner<'_>) -> Result<(), OperationsError> {
    let options = manner.options;
    let refuse = |what: &str| {
        Err(OperationsError::InvalidInput {
            reason: format!("the {what} of a closed sweep path does not end as it starts"),
        })
    };
    if let Some(law) = options.scale_law.as_ref()
        && (law(1.0) - law(0.0)).abs() > FIT_REL_TOL * law(0.0).abs()
    {
        return refuse("scale law");
    }
    // A guide can stand still, at the centre the path turns about.
    if let Some(aux) = options.aux_spine.as_ref()
        && end_from_start(aux).length() > PATH_JOIN
    {
        return refuse("guide");
    }
    Ok(())
}

/// A stretch of the path between two corners, over `[from, to]` of the whole
/// path's `[0, 1]`, which is its curve's own domain.
#[derive(Clone)]
struct Leg {
    curve: NurbsCurve,
    from: f64,
    to: f64,
}

impl Leg {
    fn at(&self, t: f64) -> f64 {
        t.clamp(self.from, self.to)
    }
}

/// A frame of the path at `t`, and the path's length up to it: 0 along an open
/// path with no mitres, where nothing reads it.
struct Stand {
    t: f64,
    frame: Frame,
    along: f64,
}

/// A run of short legs between two others, or an end of the path in place of
/// one. Its corners' planes are parallel, so that they never cross, and the
/// section where the leg before it ends moves along it to where the next
/// starts.
struct Bridge {
    legs: Vec<usize>,
    before: Option<usize>,
    after: Option<usize>,
}

/// Where the sections of a sweep stand along its path.
#[derive(Clone)]
struct Track<'a> {
    legs: Vec<Leg>,
    manner: &'a Manner<'a>,
    /// The first frame's up-vector, before it is squared to the path.
    up: Vec3,
    /// The profile's own normal.
    normal: Vec3,
    /// The path's direction at its start.
    tangent: Vec3,
    /// A closed path's start to its end.
    gap: Option<Vec3>,
    /// Whether the walls meet in the plane halving the corner between each
    /// leg and the next.
    mitred: bool,
    /// The lengths each leg's first and last mitres fade over: the whole leg
    /// where empty.
    fades: Vec<(f64, f64)>,
    /// The legs too short for the mitres at their two ends.
    short: Vec<bool>,
    /// The widest corner that parts the walls beside it by no more than the
    /// fit takes.
    slight: f64,
    /// Whether a closed path turns a corner where it closes.
    turns_home: bool,
    /// Whether the path ends where it starts or near it.
    comes_round: bool,
    /// The point and axes the profile is read in.
    reference: Point3,
    basis: [Vec3; 3],
}

impl<'a> Track<'a> {
    fn whole(
        topo: &Topology,
        face: FaceId,
        path: &NurbsCurve,
        manner: &'a Manner<'a>,
        profile: &Profile,
        gap: Option<Vec3>,
    ) -> Result<Self, OperationsError> {
        let tangent = path.tangent(path.domain().0)?;
        let mut track = Self {
            legs: vec![Leg {
                curve: path.clone(),
                from: 0.0,
                to: 1.0,
            }],
            manner,
            up: orthogonalize(profile.normal, tangent),
            normal: profile.normal,
            tangent,
            gap,
            mitred: false,
            fades: Vec::new(),
            short: Vec::new(),
            slight: 0.0,
            turns_home: false,
            comes_round: gap.is_some()
                || end_from_start(path).length() <= NEAR_START_REL * reach(path),
            reference: profile.anchor,
            basis: [tangent; 3],
        };
        (track.reference, track.basis) =
            match resolve_placement(manner.placement, profile.facing(tangent), tangent) {
                ProfilePlacement::AsPositioned => {
                    let first = &track.frames(&track.legs[0], &[0.0], track.up)?[0];
                    (first.origin, [first.right, first.up, first.tangent])
                }
                ProfilePlacement::CentroidOnPath => {
                    let (r, u, t) = profile_basis(profile.normal);
                    let centre = region_centroid(topo, face, profile.anchor, (r, u))?
                        .unwrap_or(profile.mean);
                    (centre, [r, u, t])
                }
            };
        let reach = profile
            .control_points()
            .iter()
            .map(|&p| (p - track.reference).length())
            .fold(profile.extent, f64::max);
        track.slight = (one_section(profile.extent) / (2.0 * reach)).max(STRAIGHT_RAD);
        track.turns_home = gap.is_some() && turn_at_its_ends(path)? > track.slight;
        Ok(track)
    }

    /// Whether every section is a translation of the first: a guide overrides
    /// the contact mode.
    const fn keeps_orientation(&self) -> bool {
        matches!(self.manner.options.contact_mode, SweepContactMode::Fixed)
            && self.manner.options.aux_spine.is_none()
    }

    /// Make sure a profile that keeps its orientation moves out of its plane,
    /// whose normal is `normal`, all along the path. Where the path runs along
    /// that plane the profile sweeps no thickness, and past it the walls run
    /// back through themselves.
    fn require_advance(&self, breaks: &[f64], normal: Vec3) -> Result<(), OperationsError> {
        /// The least sine between the path and the profile's plane.
        const LEAST_RISE: f64 = 1e-6;
        let ts = between(breaks);
        let origins: Vec<Point3> = self
            .stands(&ts)?
            .iter()
            .flatten()
            .map(|stand| stand.frame.origin)
            .collect();
        let normal = linear_image(&self.sections(&[0.0])?[0], normal).normalize()?;
        let rises = origins.windows(2).all(|w| {
            let step = w[1] - w[0];
            step.dot(normal) >= LEAST_RISE * step.length()
        });
        if rises {
            let mut back = 0.0;
            for leg in &self.legs {
                back += travel_against(&leg.curve, normal)?;
            }
            if back <= Tolerance::new().linear {
                return Ok(());
            }
        }
        Err(OperationsError::InvalidInput {
            reason: "a profile that keeps its orientation sweeps no solid along a path that runs \
                     along the profile's plane or turns back across it"
                .into(),
        })
    }

    /// Whether the profile moves the way its normal points, by the volume it
    /// sweeps over the whole path. One on the far side of the centre the path
    /// bends about moves against it.
    fn moves_onward(&self, breaks: &[f64], profile: &Profile) -> Result<bool, OperationsError> {
        let maps = self.sections(&between(breaks))?;
        let swept: f64 = maps
            .windows(2)
            .map(|w| {
                let step = w[1].mul_point(profile.mean) - w[0].mul_point(profile.mean);
                step.dot(section_area(&w[0], profile.normal) + section_area(&w[1], profile.normal))
            })
            .sum();
        Ok(swept >= 0.0)
    }

    /// The same track cut into legs at `corners`, its walls meeting in the
    /// plane halving each corner.
    fn mitred(&self, corners: &[f64]) -> Result<Self, OperationsError> {
        let mut legs = Vec::with_capacity(corners.len() + 1);
        let mut rest = self.legs[0].clone();
        for &corner in corners {
            let (curve, after) = brepkit_math::nurbs::knot_ops::curve_split(&rest.curve, corner)?;
            legs.push(Leg {
                curve,
                from: rest.from,
                to: corner,
            });
            rest = Leg {
                curve: after,
                from: corner,
                to: rest.to,
            };
        }
        legs.push(rest);
        Ok(Self {
            legs,
            mitred: true,
            ..self.clone()
        })
    }

    /// The frames at `ts` on one leg, ascending from its start, where a
    /// rotation-minimizing frame's up-vector is `up`.
    fn frames(&self, leg: &Leg, ts: &[f64], up: Vec3) -> Result<Vec<Frame>, OperationsError> {
        let path = &leg.curve;
        if let Some(aux) = self.manner.options.aux_spine.as_ref() {
            let (a0, a1) = aux.domain();
            let mut out = Vec::with_capacity(ts.len());
            let mut prev_up: Option<Vec3> = None;
            for &t in ts {
                let origin = path.evaluate(leg.at(t));
                let tangent = path.tangent(leg.at(t)).unwrap_or(self.tangent);
                let guide_dir = aux.evaluate((a1 - a0).madd(t, a0)) - origin;
                // Where the guide meets the spine its direction is undefined;
                // the previous frame's up carries on.
                let up = if guide_dir.length() < 1e-9 {
                    let seed = prev_up.unwrap_or_else(|| pick_reference_axis(tangent));
                    orthogonalize(seed, tangent)
                } else {
                    orthogonalize(guide_dir, tangent)
                };
                prev_up = Some(up);
                out.push(Frame {
                    origin,
                    tangent,
                    up,
                    right: tangent.cross(up),
                });
            }
            return Ok(out);
        }
        Ok(match self.manner.options.contact_mode {
            SweepContactMode::RotationMinimizing => {
                let params: Vec<f64> = ts.iter().map(|&t| leg.at(t)).collect();
                frames_at(path, &params, up)?
            }
            // The profile keeps its orientation: the whole frame stays as it
            // starts, and the sections are translations of it.
            SweepContactMode::Fixed => ts
                .iter()
                .map(|&t| Frame {
                    origin: path.evaluate(leg.at(t)),
                    tangent: self.tangent,
                    up: self.up,
                    right: self.tangent.cross(self.up),
                })
                .collect(),
            SweepContactMode::ConstantNormal(normal_dir) => ts
                .iter()
                .map(|&t| {
                    let tangent = path.tangent(leg.at(t)).unwrap_or(Vec3::new(0.0, 0.0, 1.0));
                    let up = orthogonalize(normal_dir, tangent);
                    Frame {
                        origin: path.evaluate(leg.at(t)),
                        tangent,
                        up,
                        right: tangent.cross(up),
                    }
                })
                .collect(),
        })
    }

    /// Each leg's frames at those of `ts` on it, its two ends among them, the
    /// two at a mitred corner turned about the path to meet halfway.
    fn stands(&self, ts: &[f64]) -> Result<Vec<Vec<Stand>>, OperationsError> {
        let mut legs = self.unrolled_stands(ts)?;
        let rolls = self.rolls(&legs);
        for (i, (stands, (enter, leave))) in legs.iter_mut().zip(rolls).enumerate() {
            if enter.abs().max(leave.abs()) <= Tolerance::new().angular {
                continue;
            }
            let fades = self.fades_over(i, stands);
            // Level at both ends, so that the walls have no crease where it ends.
            let eased = |f: f64| f * f * (-2.0f64).madd(f, 3.0);
            for (stand, (entering, leaving)) in stands.iter_mut().zip(fades) {
                let roll = enter * eased(entering) + leave * eased(leaving);
                let frame = &mut stand.frame;
                frame.up = crate::revolve::rotate_vec(frame.up, frame.tangent, roll);
                frame.right = frame.tangent.cross(frame.up);
            }
        }
        Ok(legs)
    }

    /// How much of the mitres where leg `i` starts and ends is left at each of
    /// its stands, from 1 at the corner down to 0.
    fn fades_over(&self, i: usize, stands: &[Stand]) -> Vec<(f64, f64)> {
        let (Some(first), Some(last)) = (stands.first(), stands.last()) else {
            return Vec::new();
        };
        let (from, to) = (first.along, last.along);
        let (fade_in, fade_out) = self.fades.get(i).copied().unwrap_or((to - from, to - from));
        stands
            .iter()
            .map(|stand| {
                (
                    (1.0 - (stand.along - from) / fade_in).max(0.0),
                    (1.0 - (to - stand.along) / fade_out).max(0.0),
                )
            })
            .collect()
    }

    /// The legs either side of each corner that `n` legs meet at.
    fn corners(&self, n: usize) -> impl Iterator<Item = (usize, usize)> + use<> {
        let home = self.turns_home;
        (0..n)
            .map(move |i| (i, (i + 1) % n))
            .filter(move |&(_, next)| next != 0 || home)
    }

    /// How far each leg's first and last frames turn about the path to meet
    /// the frame across the corner halfway. Frames that answer to a direction
    /// or to a guide differ there by a roll. Those that answer to a direction
    /// meet across a bridge the same way, or turn all of the way to the end of
    /// the path that the bridge reaches.
    fn rolls(&self, legs: &[Vec<Stand>]) -> Vec<(f64, f64)> {
        let mut rolls = vec![(0.0, 0.0); legs.len()];
        if !self.mitred {
            return rolls;
        }
        let between = |before: Option<&Stand>, after: Option<&Stand>| {
            let roll = roll_between(&before?.frame, &after?.frame);
            (roll.abs() > STRAIGHT_RAD).then_some(roll)
        };
        for (i, next) in self.corners(legs.len()) {
            if self.is_short(i) || self.is_short(next) {
                continue;
            }
            if let Some(roll) = between(legs[i].last(), legs[next].first()) {
                rolls[i].1 = roll / 2.0;
                rolls[next].0 = -roll / 2.0;
            }
        }
        if !matches!(
            self.manner.options.contact_mode,
            SweepContactMode::ConstantNormal(_)
        ) {
            return rolls;
        }
        for bridge in self.bridges() {
            let ends = bridge.legs.first().zip(bridge.legs.last());
            let Some((&first, &last)) = ends else {
                continue;
            };
            let from = bridge
                .before
                .map_or_else(|| legs[first].first(), |k| legs[k].last());
            let to = bridge
                .after
                .map_or_else(|| legs[last].last(), |m| legs[m].first());
            let Some(roll) = between(from, to) else {
                continue;
            };
            let share = if bridge.before.is_some() && bridge.after.is_some() {
                0.5
            } else {
                1.0
            };
            if let Some(k) = bridge.before {
                rolls[k].1 = roll * share;
            }
            if let Some(m) = bridge.after {
                rolls[m].0 = -roll * share;
            }
        }
        rolls
    }

    fn is_short(&self, leg: usize) -> bool {
        self.short.get(leg).copied().unwrap_or(false)
    }

    /// Each leg's frames at those of `ts` on it, its two ends among them. A
    /// closed path's last frame comes back to its first: what its ends miss
    /// each other by, and what a rotation-minimizing frame has turned about
    /// the path, is spread over the path's length.
    fn unrolled_stands(&self, ts: &[f64]) -> Result<Vec<Vec<Stand>>, OperationsError> {
        let measured = self.comes_round || self.mitred;
        let mut up = self.up;
        let mut along = 0.0;
        let mut legs: Vec<Vec<Stand>> = Vec::with_capacity(self.legs.len());
        for leg in &self.legs {
            let on =
                &ts[ts.partition_point(|&t| t < leg.from)..ts.partition_point(|&t| t <= leg.to)];
            if let Some(before) = legs.last().and_then(|l| l.last()) {
                let tangent = leg.curve.tangent(leg.curve.domain().0)?;
                up = turned(before.frame.up, before.frame.tangent, tangent);
            }
            let mut stands = Vec::with_capacity(on.len());
            let mut prev = leg.from;
            for (&t, frame) in on.iter().zip(self.frames(leg, on, up)?) {
                if measured {
                    along += length_between(&leg.curve, leg.at(prev), leg.at(t));
                }
                prev = t;
                stands.push(Stand { t, frame, along });
            }
            legs.push(stands);
        }
        if let Some(gap) = self.gap
            && let (Some(home), Some(end)) = (
                legs.first().and_then(|l| l.first()),
                legs.last().and_then(|l| l.last()),
            )
            && end.along > 0.0
        {
            let total = end.along;
            let options = self.manner.options;
            let (from, to) = (end.frame.tangent, home.frame.tangent);
            let tilt = from
                .cross(to)
                .normalize()
                .ok()
                .filter(|_| !self.turns_home)
                .map(|axis| (axis, angle_between(from, to)));
            // A frame that answers to the path's direction alone, or to a
            // guide, is home once its direction is.
            let free = options.aux_spine.is_none()
                && matches!(options.contact_mode, SweepContactMode::RotationMinimizing);
            let back = turned(end.frame.up, from, to);
            let twist = back
                .cross(home.frame.up)
                .dot(to)
                .atan2(back.dot(home.frame.up));
            let twist = (free || twist.abs() <= KINK_ANGLE_RAD).then_some(twist);
            for stand in legs.iter_mut().flatten() {
                let f = stand.along / total;
                let frame = &mut stand.frame;
                frame.origin = frame.origin + gap * -f;
                if let Some((axis, angle)) = tilt {
                    frame.tangent = crate::revolve::rotate_vec(frame.tangent, axis, angle * f);
                    frame.up = crate::revolve::rotate_vec(frame.up, axis, angle * f);
                }
                if let Some(twist) = twist {
                    frame.up = crate::revolve::rotate_vec(frame.up, frame.tangent, twist * f);
                }
                frame.right = frame.tangent.cross(frame.up);
            }
        }
        Ok(legs)
    }

    /// The map from the profile to its section at each stand, square to its
    /// frame.
    fn square_maps(&self, legs: &[Vec<Stand>]) -> Result<Vec<Vec<Mat4>>, OperationsError> {
        let mut maps: Vec<Vec<Mat4>> = Vec::with_capacity(legs.len());
        for stands in legs {
            let mut on = Vec::with_capacity(stands.len());
            for stand in stands {
                let t = stand.t;
                let scale = self
                    .manner
                    .options
                    .scale_law
                    .as_ref()
                    .map_or(1.0, |law| law(t));
                if !(scale.is_finite() && scale > 0.0) {
                    return Err(OperationsError::InvalidInput {
                        reason: format!("sweep scale law gives {scale} at {t}, not a size"),
                    });
                }
                let along = if self.manner.scales_along { scale } else { 1.0 };
                on.push(section_map(
                    &stand.frame,
                    self.reference,
                    self.basis,
                    (scale, along),
                ));
            }
            maps.push(on);
        }
        Ok(maps)
    }

    fn bridges(&self) -> Vec<Bridge> {
        let n = self.short.len();
        let Some(first_long) = self.short.iter().position(|&short| !short) else {
            return Vec::new();
        };
        let from = if self.turns_home { first_long } else { 0 };
        let mut bridges: Vec<Bridge> = Vec::new();
        let mut before = None;
        let mut run = Vec::new();
        for i in (from..from + n).map(|i| i % n) {
            if self.short[i] {
                run.push(i);
                continue;
            }
            if !run.is_empty() {
                bridges.push(Bridge {
                    legs: std::mem::take(&mut run),
                    before,
                    after: Some(i),
                });
            }
            before = Some(i);
        }
        if !run.is_empty() {
            bridges.push(Bridge {
                legs: run,
                before,
                after: self.turns_home.then_some(first_long),
            });
        }
        bridges
    }

    /// The normal of a bridge's planes, halfway between the directions of the
    /// legs beside it, or that of the end section where the bridge ends the
    /// path. `None` where a leg leans off it by more than [`BRIDGE_LEAN`].
    fn bridge_normal(
        &self,
        bridge: &Bridge,
        legs: &[Vec<Stand>],
        square: &[Vec<Mat4>],
    ) -> Option<Vec3> {
        let (first, last) = (*bridge.legs.first()?, *bridge.legs.last()?);
        let facing = |map: &Mat4, stand: &Stand| {
            let normal = section_area(map, self.normal).normalize().ok()?;
            Some(normal * normal.dot(stand.frame.tangent).signum())
        };
        let start = facing(square[first].first()?, legs[first].first()?)?;
        let end = facing(square[last].last()?, legs[last].last()?)?;
        let normal = match (bridge.before, bridge.after) {
            (Some(k), Some(m)) => {
                let around = legs[k].last()?.frame.tangent + legs[m].first()?.frame.tangent;
                around.normalize().ok()?
            }
            (None, Some(_)) => start,
            (Some(_), None) => end,
            (None, None) => return None,
        };
        let beside = [
            bridge.before.and_then(|k| legs[k].last()),
            bridge.after.and_then(|m| legs[m].first()),
        ];
        let on = bridge.legs.iter().flat_map(|&i| &legs[i]);
        on.chain(beside.into_iter().flatten())
            .all(|stand| angle_between(stand.frame.tangent, normal) <= BRIDGE_LEAN)
            .then_some(normal)
    }

    /// How far each frame along a bridge, and then the one it ends at, has
    /// rolled from the one it starts at: a path that winds rolls a
    /// rotation-minimizing frame, more than once round if it winds enough.
    /// Frames that answer to a direction meet across the bridge
    /// ([`rolls`](Self::rolls)).
    fn bridge_rolls(
        &self,
        bridge: &Bridge,
        legs: &[Vec<Stand>],
        from: &Stand,
        to: &Stand,
    ) -> Vec<f64> {
        let level = matches!(
            self.manner.options.contact_mode,
            SweepContactMode::ConstantNormal(_)
        );
        let mut roll = 0.0;
        let on = bridge.legs.iter().flat_map(|&i| &legs[i]);
        on.chain(std::iter::once(to))
            .map(|stand| {
                let further = roll_between(&from.frame, &stand.frame) - roll;
                if !level && further.abs() > STRAIGHT_RAD {
                    roll += (further + PI).rem_euclid(TAU) - PI;
                }
                roll
            })
            .collect()
    }

    /// Moves the section where the leg before each bridge ends along the
    /// bridge, to the one where the leg after it starts, rolled as the frames
    /// are and at the size the scale law gives on the way.
    fn cross_bridges(&self, legs: &[Vec<Stand>], maps: &mut [Vec<Mat4>]) {
        for bridge in self.bridges() {
            let (Some(&first), Some(&last)) = (bridge.legs.first(), bridge.legs.last()) else {
                continue;
            };
            let from = bridge.before.map_or_else(
                || maps[first].first().zip(legs[first].first()),
                |k| maps[k].last().zip(legs[k].last()),
            );
            let to = bridge.after.map_or_else(
                || maps[last].last().zip(legs[last].last()),
                |m| maps[m].first().zip(legs[m].first()),
            );
            let (Some((&from, from_at)), Some((&to, to_at))) = (from, to) else {
                continue;
            };
            let law = |s: &Stand| {
                self.manner
                    .options
                    .scale_law
                    .as_ref()
                    .map_or(1.0, |l| l(s.t))
            };
            let rolls = self.bridge_rolls(&bridge, legs, from_at, to_at);
            let whole_roll = rolls.last().copied().unwrap_or(0.0);
            let from = from * self.resized(1.0 / law(from_at), 0.0);
            let to = to * self.resized(1.0 / law(to_at), 0.0);
            let [from_at, to_at] = [from_at, to_at].map(|s| components(position(s.frame.origin)));
            let length = |i: usize| {
                let ends = legs[i].first().zip(legs[i].last());
                ends.map_or(0.0, |(first, last)| last.along - first.along)
            };
            let whole: f64 = bridge.legs.iter().map(|&i| length(i)).sum();
            let mut run = 0.0;
            let mut rolls = rolls.as_slice();
            for &i in &bridge.legs {
                let start = legs[i].first().map_or(0.0, |s| s.along);
                let (on, onward) = rolls.split_at(legs[i].len());
                // The next leg's frame has rolled this much further. One
                // corner of a bridge rolls it too little to narrow a section
                // blended across it, and a blend leaves a straight leg's
                // walls ruled.
                let corner = onward[0] - on[on.len() - 1];
                for ((stand, map), roll) in legs[i].iter().zip(&mut maps[i]).zip(on) {
                    let f = ((run + stand.along - start) / whole).clamp(0.0, 1.0);
                    let g = ((stand.along - start) / length(i)).clamp(0.0, 1.0);
                    let size = law(stand);
                    let rolled = |m: &Mat4, roll: f64| {
                        let next = *m * self.resized(size, roll + corner);
                        blend(&(*m * self.resized(size, roll)), &next, g)
                    };
                    *map = blend(&rolled(&from, *roll), &rolled(&to, roll - whole_roll), f);
                    let at = components(position(stand.frame.origin));
                    for r in 0..3 {
                        map.0[r][3] += at[r] - (1.0 - f).madd(from_at[r], f * to_at[r]);
                    }
                }
                run += length(i);
                rolls = onward;
            }
        }
    }

    /// The map that resizes the profile about its reference point, as the
    /// scale law does, and rolls it there in its own plane.
    fn resized(&self, size: f64, roll: f64) -> Mat4 {
        let [right, up, tangent] = self.basis;
        let (sin, cos) = roll.sin_cos();
        let frame = Frame {
            origin: self.reference,
            tangent,
            up: up * cos + right * sin,
            right: right * cos - up * sin,
        };
        let along = if self.manner.scales_along { size } else { 1.0 };
        section_map(&frame, self.reference, self.basis, (size, along))
    }

    /// How far along the path each leg's first and last sections slide to land
    /// in the corners' planes. `None` where the path turns too sharply to
    /// mitre.
    fn slides(&self, legs: &[Vec<Stand>], square: &[Vec<Mat4>]) -> Option<Vec<(Slide, Slide)>> {
        let n = legs.len();
        let mut slides = vec![([0.0; 4], [0.0; 4]); n];
        // A profile that keeps its orientation needs no mitre: the sections
        // either side of a corner are one.
        if !self.mitred || self.keeps_orientation() {
            return Some(slides);
        }
        for bridge in self.bridges() {
            let normal = self.bridge_normal(&bridge, legs, square)?;
            let slide = |map: &Mat4, stand: &Stand| {
                let cos = normal.dot(stand.frame.tangent);
                slide_onto(map, stand.frame.origin, normal, cos)
            };
            if let Some(k) = bridge.before {
                slides[k].1 = slide(square[k].last()?, legs[k].last()?);
            }
            if let Some(m) = bridge.after {
                slides[m].0 = slide(square[m].first()?, legs[m].first()?);
            }
        }
        for (i, next) in self.corners(n) {
            if self.is_short(i) || self.is_short(next) {
                continue;
            }
            let (Some(before), Some(after)) = (legs[i].last(), legs[next].first()) else {
                continue;
            };
            let halving = (before.frame.tangent + after.frame.tangent)
                .normalize()
                .ok()?;
            let cos = halving.dot(before.frame.tangent);
            if cos < MITRE_MIN_COS {
                return None;
            }
            let slide = |map: &Mat4| slide_onto(map, before.frame.origin, halving, cos);
            slides[i].1 = slide(&square[i][legs[i].len() - 1]);
            slides[next].0 = slide(&square[next][0]);
        }
        Some(slides)
    }

    /// The map from the profile to its section at each stand, the sections
    /// next to a mitre slid along the path so that each leg's walls end in
    /// the corner's plane. `None` where the path turns too sharply to mitre.
    ///
    /// Where a slide has faded to nothing its rate still jumps, but along the
    /// path, the way each point already runs: the wall has no crease there.
    fn leg_maps(&self, legs: &[Vec<Stand>]) -> Result<Option<Vec<Vec<Mat4>>>, OperationsError> {
        let mut maps = self.square_maps(legs)?;
        let Some(slides) = self.slides(legs, &maps) else {
            return Ok(None);
        };
        for (i, ((stands, maps), (enter, leave))) in
            legs.iter().zip(&mut maps).zip(&slides).enumerate()
        {
            let fades = self.fades_over(i, stands);
            for ((stand, map), (entering, leaving)) in stands.iter().zip(maps).zip(fades) {
                let tangent = components(stand.frame.tangent);
                for (row, along) in map.0.iter_mut().zip(tangent) {
                    for (cell, (a, b)) in row.iter_mut().zip(enter.iter().zip(leave)) {
                        *cell += along * (entering * a + leaving * b);
                    }
                }
            }
        }
        self.cross_bridges(legs, &mut maps);
        Ok(Some(maps))
    }

    /// The same track with each mitre faded out by the end of the straight run
    /// beside its corner, or over [`MITRE_RUN`] where that run is shorter, so
    /// that the path's curved parts carry square sections. `breaks` comes back
    /// with the parameters the mitres end at. `None` where the path turns too
    /// sharply to mitre.
    fn kept_near(
        &self,
        breaks: &[f64],
        profile: &Profile,
    ) -> Result<Option<(Self, Vec<f64>)>, OperationsError> {
        let ts = between(breaks);
        let rolls = self.rolls(&self.unrolled_stands(&ts)?);
        let legs = self.stands(&ts)?;
        let square = self.square_maps(&legs)?;
        let Some(slides) = self.slides(&legs, &square) else {
            return Ok(None);
        };
        let points = profile.control_points();
        let mut breaks = breaks.to_vec();
        let mut ends = Vec::with_capacity(legs.len());
        for (((stands, maps), (enter, leave)), (roll_in, roll_out)) in
            legs.iter().zip(&square).zip(&slides).zip(rolls)
        {
            let (Some(first), Some(last)) = (stands.first(), stands.last()) else {
                ends.push((None, None));
                continue;
            };
            let length = last.along - first.along;
            let need = |slide: &Slide, roll: f64, map: &Mat4, stand: &Stand| {
                let moved = |p: &Point3| {
                    let [x, y, z, w] = *slide;
                    let slid = (x * p.x() + y * p.y() + z * p.z() + w).abs();
                    (map.mul_point(*p) - stand.frame.origin)
                        .length()
                        .madd(roll.abs(), slid)
                };
                MITRE_RUN * points.iter().map(moved).fold(0.0, f64::max)
            };
            let enter = need(enter, roll_in, &maps[0], first);
            let leave = need(leave, roll_out, &maps[maps.len() - 1], last);
            let straight = |a: &&Stand, b: &Stand| {
                angle_between(a.frame.tangent, b.frame.tangent) <= STRAIGHT_RAD
            };
            let run_in = stands
                .iter()
                .take_while(|s| straight(s, first))
                .last()
                .map_or(0.0, |s| s.along - first.along);
            let run_out = stands
                .iter()
                .rev()
                .take_while(|s| straight(s, last))
                .last()
                .map_or(0.0, |s| last.along - s.along);
            if run_in >= length || enter + leave >= length {
                ends.push((None, None));
                continue;
            }
            let over_in = run_in.min(length - leave).max(enter);
            let over_out = run_out.min(length - over_in).max(leave);
            let ends_at = |needed: f64, along: f64| {
                (needed > 0.0)
                    .then(|| parameter_at(stands, along, &breaks))
                    .flatten()
            };
            ends.push((
                ends_at(enter, first.along + over_in),
                ends_at(leave, last.along - over_out),
            ));
        }
        breaks.extend(ends.iter().flat_map(|&(a, b)| [a, b]).flatten());
        sort_distinct(&mut breaks);

        // The lengths up to the parameters found, which lie a little off the
        // lengths asked for.
        let legs = self.stands(&between(&breaks))?;
        let mut fades = Vec::with_capacity(legs.len());
        for (stands, (fade_in, fade_out)) in legs.iter().zip(ends) {
            let (Some(first), Some(last)) = (stands.first(), stands.last()) else {
                return Ok(None);
            };
            let length = last.along - first.along;
            let over = |end: Option<f64>, from: f64| {
                end.and_then(|t| stands.iter().find(|s| s.t.to_bits() == t.to_bits()))
                    .map(|s| (s.along - from).abs())
                    .filter(|&over| over > 0.0)
                    .unwrap_or(length)
            };
            fades.push((over(fade_in, first.along), over(fade_out, last.along)));
        }
        let near = Self {
            fades,
            ..self.clone()
        };
        Ok(Some((near, breaks)))
    }

    /// The map from the profile to its section at each of `ts`, the legs'
    /// ends among them.
    fn sections(&self, ts: &[f64]) -> Result<Vec<Mat4>, OperationsError> {
        let Some(legs) = self.leg_maps(&self.stands(ts)?)? else {
            return Err(OperationsError::InvalidInput {
                reason: "sweep path doubles back at a corner".into(),
            });
        };
        let mut maps: Vec<Mat4> = Vec::with_capacity(ts.len());
        for (i, leg) in legs.into_iter().enumerate() {
            maps.extend(leg.into_iter().skip(usize::from(i > 0)));
        }
        let home = maps.first().copied();
        if self.gap.is_some()
            && let (Some(home), Some(end)) = (home, maps.last_mut())
        {
            *end = home;
        }
        Ok(maps)
    }

    /// The sweep with its corners mitred, each mitre kept near its corner
    /// where it can be. `None` where some corner cannot be mitred.
    fn mitre_walls(
        &self,
        breaks: &[f64],
        profile: &Profile,
    ) -> Result<Option<Chain>, OperationsError> {
        if let Some((near, breaks)) = self.kept_near(breaks, profile)?
            && near.mitres_fit(&breaks, profile)?
        {
            return near.fitted(profile, breaks).map(Some);
        }
        if self.mitres_fit(breaks, profile)? {
            return self.fitted(profile, breaks.to_vec()).map(Some);
        }
        Ok(None)
    }

    /// The same track with each leg too short for its mitres bridged. `None`
    /// where a bridge would lean too far, and along a guide.
    fn bridged(&self, breaks: &[f64], profile: &Profile) -> Result<Option<Self>, OperationsError> {
        // A bridge blends the sections at its ends, so it would lose how a
        // guide turns between them.
        if self.manner.options.aux_spine.is_some() {
            return Ok(None);
        }
        let mut track = self.clone();
        track.short = vec![false; track.legs.len()];
        let stands = self.stands(&between(breaks))?;
        let square = self.square_maps(&stands)?;
        loop {
            let crossed = track.crossed_legs(breaks, profile)?;
            if !crossed.contains(&true) {
                return Ok(track.short.contains(&true).then_some(track));
            }
            // A bridge's planes lean more than the mitres they replace, so a
            // leg beside it can turn out short too.
            let mut grew = false;
            for (short, crossed) in track.short.iter_mut().zip(crossed) {
                grew |= crossed && !*short;
                *short |= crossed;
            }
            let level = |b: &Bridge| track.bridge_normal(b, &stands, &square).is_some();
            if !grew || track.short.iter().all(|&s| s) || !track.bridges().iter().all(level) {
                return Ok(None);
            }
        }
    }

    /// Whether every corner can be mitred: both legs at it give one section,
    /// and no leg is so short that its two mitres cross.
    fn mitres_fit(&self, breaks: &[f64], profile: &Profile) -> Result<bool, OperationsError> {
        let stands = self.stands(&between(breaks))?;
        let Some(maps) = self.leg_maps(&stands)? else {
            return Ok(false);
        };
        let points = profile.control_points();
        let reach = one_section(profile.extent);
        for i in usize::from(!self.turns_home)..maps.len() {
            let before = (i + maps.len() - 1) % maps.len();
            let (Some(before), Some(after)) = (maps[before].last(), maps[i].first()) else {
                return Ok(false);
            };
            if apart(before, after, &points) > reach {
                return Ok(false);
            }
        }
        Ok(!self.crossed_legs(breaks, profile)?.contains(&true))
    }

    /// Whether the two mitres of each leg cross. Empty where the path turns too
    /// sharply to mitre.
    fn crossed_legs(
        &self,
        breaks: &[f64],
        profile: &Profile,
    ) -> Result<Vec<bool>, OperationsError> {
        let stands = self.stands(&between(breaks))?;
        let Some(maps) = self.leg_maps(&stands)? else {
            return Ok(Vec::new());
        };
        let square = self.square_maps(&stands)?;
        let least = 10.0 * Tolerance::new().linear;
        // One leg round a closed path ends on the section it starts from.
        let round = maps.len() == 1 && self.turns_home;
        let crossed = |i: usize, points: &[Point3]| {
            let (stands, maps, square) = (&stands[i], &maps[i], &square[i]);
            let ahead = |maps: &[Mat4], k: usize, p: Point3| {
                (maps[k + 1].mul_point(p) - maps[k].mul_point(p)).dot(stands[k].frame.tangent)
            };
            let last = maps.len() - 1;
            !points.iter().all(|&p| {
                (round || (maps[last].mul_point(p) - maps[0].mul_point(p)).length() > least)
                    && (0..last).all(|k| ahead(maps, k, p) > 0.0 || ahead(square, k, p) <= 0.0)
            })
        };
        let points = profile.control_points();
        let mut legs: Vec<bool> = (0..maps.len()).map(|i| crossed(i, &points)).collect();
        if legs.contains(&true) {
            let points = profile.points_about()?;
            for (i, leg) in legs.iter_mut().enumerate() {
                *leg = *leg && crossed(i, &points);
            }
        }
        Ok(legs)
    }

    /// The sweep with its walls fitted along each leg.
    fn fitted(&self, profile: &Profile, mut breaks: Vec<f64>) -> Result<Chain, OperationsError> {
        let mut cuts: Vec<f64> = self.legs[1..].iter().map(|leg| leg.from).collect();
        if self.comes_round && self.legs.len() < ROUND_WALLS - 1 {
            let each = ROUND_WALLS.div_ceil(self.legs.len());
            cuts.extend(self.even_cuts(&breaks, each)?);
        }
        sort_distinct(&mut cuts);
        breaks.extend(&cuts);
        sort_distinct(&mut breaks);
        let options = self.manner.options;
        let min_segments = if options.segments > 0 {
            options.segments.min(MAX_SEGMENTS)
        } else {
            let points: usize = self
                .legs
                .iter()
                .map(|leg| leg.curve.control_points().len())
                .sum();
            (points * 2).max(4)
        };
        let (mut sections, walls) = fit_trajectories(
            &profile.control_points(),
            &cuts,
            &breaks,
            min_segments,
            profile.extent,
            Tolerance::new(),
            &|ts| self.sections(ts),
        )?;
        if self.gap.is_some() {
            sections.pop();
        }
        Ok(self.chain(sections, walls))
    }

    /// The sweep through sections a few steps apart, corners cut.
    fn faceted(&self, profile: &Profile, path: &NurbsCurve) -> Result<Chain, OperationsError> {
        let steps = if self.manner.options.segments > 0 && self.gap.is_none() {
            self.manner.options.segments
        } else {
            (path.control_points().len() * 2).max(4)
        };
        let mut sections = self.sections(&frame_params(path, steps))?;
        let points = profile.control_points();
        if self.manner.corners == Corners::Smoothed && self.gap.is_none() {
            let tracks: Vec<Vec<Point3>> = points
                .iter()
                .map(|&p| sections.iter().map(|m| m.mul_point(p)).collect())
                .collect();
            let params = crate::loft::mean_chord_params(&tracks);
            let degree = (sections.len() - 1).min(3);
            let rails = tracks
                .iter()
                .map(|track| crate::loft::interpolate_at(track, degree, &params))
                .collect::<Result<Vec<_>, _>>()?;
            let ends = vec![sections[0], sections[sections.len() - 1]];
            return Ok(self.chain(ends, vec![rails]));
        }
        let walls = sections
            .windows(2)
            .map(|w| {
                points
                    .iter()
                    .map(|&p| line(w[0].mul_point(p), w[1].mul_point(p)))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect::<Result<Vec<_>, _>>()?;
        if self.gap.is_some() {
            sections.pop();
        }
        Ok(Chain {
            plane_walls: true,
            ..self.chain(sections, walls)
        })
    }

    const fn chain(&self, sections: Vec<Mat4>, walls: Vec<Vec<NurbsCurve>>) -> Chain {
        Chain {
            sections,
            walls,
            closed: self.gap.is_some(),
            plane_walls: self.manner.plane_walls,
        }
    }

    /// Parameters cutting each leg into `each` parts of one length.
    fn even_cuts(&self, breaks: &[f64], each: usize) -> Result<Vec<f64>, OperationsError> {
        let mut cuts = Vec::new();
        for stands in self.stands(&between(breaks))? {
            let (Some(first), Some(last)) = (stands.first(), stands.last()) else {
                continue;
            };
            for k in 1..each {
                #[allow(clippy::cast_precision_loss)]
                let target = (last.along - first.along).madd(k as f64 / each as f64, first.along);
                cuts.extend(parameter_at(&stands, target, breaks));
            }
        }
        Ok(cuts)
    }
}

/// The parameter a leg's path has run the length `along` by, its stands a few
/// steps apart. One next to a knot falls on it, leaving no sliver to fit.
fn parameter_at(stands: &[Stand], along: f64, knots: &[f64]) -> Option<f64> {
    const SNAP: f64 = 1e-6;
    let w = stands.windows(2).find(|w| w[1].along >= along)?;
    let step = w[1].along - w[0].along;
    let f = if step > 0.0 {
        (along - w[0].along) / step
    } else {
        0.0
    };
    let t = (w[1].t - w[0].t).madd(f, w[0].t);
    Some(
        knots
            .iter()
            .copied()
            .find(|k| (k - t).abs() < SNAP)
            .unwrap_or(t),
    )
}

/// A curve's interior knots, on `[0, 1]`: it may bend in its parameter there.
fn interior_knots(curve: &NurbsCurve) -> Vec<f64> {
    let (d0, d1) = curve.domain();
    curve
        .knots()
        .iter()
        .map(|&k| (k - d0) / (d1 - d0))
        .filter(|&t| t > 0.0 && t < 1.0)
        .collect()
}

fn sort_distinct(ts: &mut Vec<f64>) {
    ts.sort_by(f64::total_cmp);
    ts.dedup_by(|a, b| a.to_bits() == b.to_bits());
}

/// `[0, 1]` cut at `breaks`.
fn spans(breaks: &[f64]) -> Vec<(f64, f64)> {
    let mut ends = vec![0.0];
    ends.extend_from_slice(breaks);
    ends.push(1.0);
    sort_distinct(&mut ends);
    ends.windows(2).map(|w| (w[0], w[1])).collect()
}

fn too_narrow(breaks: &[f64]) -> bool {
    spans(breaks).iter().any(|(a, b)| b - a < MIN_SPAN)
}

/// Parameters across `[0, 1]`, sixteen steps to each span of `breaks`.
fn between(breaks: &[f64]) -> Vec<f64> {
    let mut ts = vec![0.0];
    for (a, b) in spans(breaks) {
        ts.extend((1..16).map(|j| (b - a).madd(f64::from(j) / 16.0, a)));
        ts.push(b);
    }
    ts
}

/// A bound on how far `curve` runs against `way` in all, within a rounding of
/// the true distance where that is none.
///
/// A plane meets a Bezier piece with positive weights no more often than its
/// control polygon, so the piece runs back no farther than the polygon does, and
/// no less far than its ends. Each piece that has these apart is halved, which
/// brings the polygon to the curve.
pub fn travel_against(curve: &NurbsCurve, way: Vec3) -> Result<f64, OperationsError> {
    const HALVINGS: usize = 24;
    let linear = Tolerance::new().linear;
    let back = |piece: &NurbsCurve| -> f64 {
        let steps = piece.control_points().windows(2);
        steps.map(|w| (w[0] - w[1]).dot(way).max(0.0)).sum()
    };
    let least = |piece: &NurbsCurve| -> f64 {
        let points = piece.control_points();
        (points[0] - points[points.len() - 1]).dot(way).max(0.0)
    };
    let mut open = brepkit_math::nurbs::decompose::curve_to_bezier_segments(curve)?;
    let mut settled = 0.0;
    let mut most = 0.0;
    for _ in 0..HALVINGS {
        open.retain(|piece| {
            let (most, least) = (back(piece), least(piece));
            let apart = most > (1.0 + 1e-9) * least;
            settled += if apart { 0.0 } else { most };
            apart
        });
        most = settled + open.iter().map(back).sum::<f64>();
        if most <= linear || settled + open.iter().map(least).sum::<f64>() > linear {
            break;
        }
        let mut halves = Vec::with_capacity(2 * open.len());
        for piece in &open {
            let (d0, d1) = piece.domain();
            let (a, b) = brepkit_math::nurbs::knot_ops::curve_split(piece, f64::midpoint(d0, d1))?;
            halves.extend([a, b]);
        }
        open = halves;
    }
    Ok(most)
}

/// The length of `curve` from `a` to `b`, between which it has no knot.
fn length_between(curve: &NurbsCurve, a: f64, b: f64) -> f64 {
    let half = (b - a) / 2.0;
    if half <= 0.0 {
        return 0.0;
    }
    let mid = f64::midpoint(a, b);
    brepkit_math::quadrature::gauss_legendre_points(8)
        .iter()
        .map(|g| g.w * curve.derivatives(half.madd(g.x, mid), 1)[1].length())
        .sum::<f64>()
        * half
}

fn angle_between(a: Vec3, b: Vec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b))
}

/// `v` turned by the rotation that takes the direction `from` onto `to` by
/// the shortest way.
fn turned(v: Vec3, from: Vec3, to: Vec3) -> Vec3 {
    from.cross(to).normalize().map_or(v, |axis| {
        crate::revolve::rotate_vec(v, axis, angle_between(from, to))
    })
}

/// How far `to` is turned about its tangent from `from` brought onto that
/// tangent by the shortest way.
fn roll_between(from: &Frame, to: &Frame) -> f64 {
    let up = turned(from.up, from.tangent, to.tangent);
    up.cross(to.up).dot(to.tangent).atan2(up.dot(to.up))
}

/// The affine map a part `f` of the way from `a` to `b`, entry by entry.
fn blend(a: &Mat4, b: &Mat4, f: f64) -> Mat4 {
    let mut m = *a;
    for (row, to) in m.0.iter_mut().zip(&b.0) {
        for (cell, to) in row.iter_mut().zip(to) {
            *cell = (1.0 - f).madd(*cell, f * to);
        }
    }
    m
}

/// A length along the path as an affine function of the profile's point.
type Slide = [f64; 4];

/// How far each point that `map` places moves along the path to land on the
/// plane through `on` with normal `halving`. `cos` is between the plane's
/// normal and the path.
fn slide_onto(map: &Mat4, on: Point3, halving: Vec3, cos: f64) -> Slide {
    let n = components(halving);
    let mut slide = [0.0; 4];
    for (j, cell) in slide.iter_mut().enumerate() {
        *cell = -(0..3).map(|i| n[i] * map.0[i][j]).sum::<f64>() / cos;
    }
    slide[3] += halving.dot(on - Point3::new(0.0, 0.0, 0.0)) / cos;
    slide
}

/// Two sections of a profile this far apart are one: within the trajectories'
/// own fit error, so that a fit through both still settles.
fn one_section(extent: f64) -> f64 {
    (FIT_REL_TOL * extent).max(Tolerance::new().linear)
}

/// The furthest apart two maps put any of `points`.
fn apart(a: &Mat4, b: &Mat4, points: &[Point3]) -> f64 {
    points
        .iter()
        .map(|&p| (a.mul_point(p) - b.mul_point(p)).length())
        .fold(0.0, f64::max)
}

fn position(p: Point3) -> Vec3 {
    p - Point3::new(0.0, 0.0, 0.0)
}

const fn components(v: Vec3) -> [f64; 3] {
    [v.x(), v.y(), v.z()]
}

/// The map taking the profile, read in `basis` about `reference`, to its
/// section in `frame`, scaled about the frame's origin by `scale`: across the
/// path, then along it.
fn section_map(frame: &Frame, reference: Point3, basis: [Vec3; 3], scale: (f64, f64)) -> Mat4 {
    let image = [
        frame.right * scale.0,
        frame.up * scale.0,
        frame.tangent * scale.1,
    ]
    .map(components);
    let basis = basis.map(components);
    let mut m = [[0.0; 4]; 4];
    for (i, row) in m.iter_mut().take(3).enumerate() {
        for (j, cell) in row.iter_mut().take(3).enumerate() {
            *cell = (0..3).map(|k| image[k][i] * basis[k][j]).sum();
        }
    }
    let r = [reference.x(), reference.y(), reference.z()];
    let o = [frame.origin.x(), frame.origin.y(), frame.origin.z()];
    for i in 0..3 {
        m[i][3] = o[i] - (0..3).map(|j| m[i][j] * r[j]).sum::<f64>();
    }
    m[3][3] = 1.0;
    Mat4(m)
}

/// Where `points` run as a rigid body carried along the open, kink-free `path`
/// on rotation-minimizing frames, from where they lie: one fitted trajectory
/// per point, all on one knot vector, and the map to the path's end.
///
/// # Errors
///
/// Returns an error if the path has a knot span too narrow for the fit to
/// sample, or a trajectory cannot be fitted.
pub fn path_trajectories(
    path: &NurbsCurve,
    points: &[Point3],
) -> Result<(Vec<NurbsCurve>, Mat4), OperationsError> {
    let (d0, d1) = path.domain();
    let tangent = path.tangent(d0)?;
    let up_hint = orthogonalize(pick_reference_axis(tangent), tangent);
    let at = |t: f64| (d1 - d0).madd(t, d0);
    let firsts = frames_at(path, &[d0], up_hint)?;
    let first = &firsts[0];
    let (reference, basis) = (first.origin, [first.right, first.up, first.tangent]);
    let maps_for = |ts: &[f64]| -> Result<Vec<Mat4>, OperationsError> {
        let params: Vec<f64> = ts.iter().map(|&t| at(t)).collect();
        Ok(frames_at(path, &params, up_hint)?
            .iter()
            .map(|frame| section_map(frame, reference, basis, (1.0, 1.0)))
            .collect())
    };
    let mut breaks = interior_knots(path);
    sort_distinct(&mut breaks);
    if too_narrow(&breaks) {
        return Err(OperationsError::InvalidInput {
            reason: "the sweep path has a knot span too narrow to fit a sweep along".into(),
        });
    }
    let (sections, mut walls) = fit_trajectories(
        points,
        &[],
        &breaks,
        (path.control_points().len() * 2).max(4),
        diagonal(points),
        Tolerance::new(),
        &maps_for,
    )?;
    Ok((walls.remove(0), sections[1]))
}

/// The section at each wall's start and the last one's end, and each wall's
/// trajectories.
type Fitted = (Vec<Mat4>, Vec<Vec<NurbsCurve>>);

/// The section maps at a list of path parameters.
type SectionMaps<'a> = dyn Fn(&[f64]) -> Result<Vec<Mat4>, OperationsError> + 'a;

/// Each point's trajectory along the path, fitted through its images at a
/// set of path parameters and checked halfway between them. The path is cut
/// into walls at `cuts`, and into pieces at `breaks`, the cuts among them,
/// where the path or guide may bend in its parameter. Each piece is fitted on
/// its own and joined to the next of its wall at their shared point. A piece's
/// samples double until every trajectory holds within the fit tolerance along
/// it, the piece reaches [`MAX_SEGMENTS`], or the path reaches that and
/// [`PIECE_SEGMENTS`] for each of its pieces. A wall whose trajectories all run
/// straight at one pace comes back as lines. Each wall's trajectories run over
/// `[0, 1]`.
fn fit_trajectories(
    points: &[Point3],
    cuts: &[f64],
    breaks: &[f64],
    min_segments: usize,
    profile_extent: f64,
    tol: Tolerance,
    maps_for: &SectionMaps<'_>,
) -> Result<Fitted, OperationsError> {
    let spans = spans(breaks);
    // A cubic per piece needs four samples.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let mut counts: Vec<usize> = spans
        .iter()
        .map(|&(a, b)| (((b - a) * min_segments as f64).ceil() as usize).max(3))
        .collect();
    let mut fit_tol: Option<f64> = None;
    loop {
        // Each piece's parameters, its first shared with the previous piece's
        // last, and every midpoint between neighbours. A piece's slot is
        // where its parameters sit in `all`; its midpoint to the next follows
        // each.
        let mut all: Vec<f64> = vec![0.0];
        let mut pieces: Vec<Piece> = Vec::with_capacity(spans.len());
        for (&(a, b), &k) in spans.iter().zip(&counts) {
            #[allow(clippy::cast_precision_loss)]
            let mut params: Vec<f64> = (0..=k)
                .map(|j| (b - a).madd(j as f64 / k as f64, a))
                .collect();
            params[0] = a;
            params[k] = b;
            let mut slots = vec![all.len() - 1];
            for w in params.windows(2) {
                all.push(f64::midpoint(w[0], w[1]));
                all.push(w[1]);
                slots.push(all.len() - 1);
            }
            pieces.push(Piece { params, slots });
        }
        let maps = maps_for(&all)?;

        let fit = *fit_tol.get_or_insert_with(|| {
            let moved: Vec<Point3> = maps
                .iter()
                .flat_map(|m| points.iter().map(|&p| m.mul_point(p)))
                .collect();
            (FIT_REL_TOL * diagonal(&moved).max(profile_extent)).max(tol.linear)
        });

        let mut sections = vec![maps[0]];
        let mut walls = Vec::with_capacity(cuts.len() + 1);
        let mut worst = vec![0.0_f64; pieces.len()];
        let mut rest = pieces.as_slice();
        while !rest.is_empty() {
            let first = pieces.len() - rest.len();
            let held = rest
                .iter()
                .position(|piece| cuts.contains(&piece.end()))
                .map_or(rest.len(), |i| i + 1);
            let (wall, after) = rest.split_at(held);
            rest = after;
            let (from, to) = (wall[0].slots[0], wall[held - 1].last_slot());
            sections.push(maps[to]);
            if let Some(lines) = straight_wall(points, &maps[from..=to], fit)? {
                walls.push(lines);
                continue;
            }
            let mut rails = Vec::with_capacity(points.len());
            for &p in points {
                let mut fitted = Vec::with_capacity(wall.len());
                for (piece, worst) in wall.iter().zip(&mut worst[first..]) {
                    let track: Vec<Point3> =
                        piece.slots.iter().map(|&i| maps[i].mul_point(p)).collect();
                    let rail = crate::loft::interpolate_at(&track, 3, &piece.params)?;
                    for &i in &piece.slots[..piece.slots.len() - 1] {
                        let q = maps[i + 1].mul_point(p);
                        *worst = worst.max((rail.evaluate(all[i + 1]) - q).length());
                    }
                    fitted.push(rail);
                }
                rails.push(join(&fitted)?);
            }
            walls.push(rails);
        }
        let segments: usize = counts.iter().sum();
        let finer = |count: usize, worst: f64| worst > fit && count < MAX_SEGMENTS;
        if segments >= MAX_SEGMENTS.max(PIECE_SEGMENTS * counts.len())
            || !counts.iter().zip(&worst).any(|(&c, &w)| finer(c, w))
        {
            log::debug!(
                "sweep: {} trajectories over {segments} segments in {} walls, worst {:.3e} (fit {fit:.3e})",
                points.len(),
                walls.len(),
                worst.iter().copied().fold(0.0, f64::max)
            );
            return Ok((sections, walls));
        }
        for (count, &worst) in counts.iter_mut().zip(&worst) {
            if finer(*count, worst) {
                *count *= 2;
            }
        }
    }
}

/// A stretch of the path between two breaks: the parameters a trajectory is
/// sampled at, and where each sits among all the path's.
struct Piece {
    params: Vec<f64>,
    slots: Vec<usize>,
}

impl Piece {
    fn end(&self) -> f64 {
        self.params[self.params.len() - 1]
    }

    fn last_slot(&self) -> usize {
        self.slots[self.slots.len() - 1]
    }
}

/// The trajectories of `points` through `maps` as lines, where every point
/// runs straight and all of them cover the same part of their way at once, so
/// that the lines sweep the same wall. `None` elsewhere.
fn straight_wall(
    points: &[Point3],
    maps: &[Mat4],
    fit: f64,
) -> Result<Option<Vec<NurbsCurve>>, OperationsError> {
    let (first, last) = (&maps[0], &maps[maps.len() - 1]);
    let ends: Vec<(Point3, Point3)> = points
        .iter()
        .map(|&p| (first.mul_point(p), last.mul_point(p)))
        .collect();
    let longest = ends
        .iter()
        .zip(points)
        .max_by(|((a, b), _), ((c, d), _)| (*b - *a).length().total_cmp(&(*d - *c).length()));
    let Some((&(a, b), &p)) = longest else {
        return Ok(None);
    };
    let way = (b - a).length_squared();
    if way <= fit * fit {
        return Ok(None);
    }
    let paces: Vec<f64> = maps
        .iter()
        .map(|m| (m.mul_point(p) - a).dot(b - a) / way)
        .collect();
    let forward = paces.windows(2).all(|w| w[1] > w[0]);
    let straight = forward
        && maps.iter().zip(&paces).all(|(m, &f)| {
            points
                .iter()
                .zip(&ends)
                .all(|(&p, &(a, b))| (a + (b - a) * f - m.mul_point(p)).length() <= fit)
        });
    if !straight {
        return Ok(None);
    }
    Ok(Some(
        ends.into_iter()
            .map(|(a, b)| line(a, b))
            .collect::<Result<_, _>>()?,
    ))
}

fn line(from: Point3, to: Point3) -> Result<NurbsCurve, OperationsError> {
    Ok(NurbsCurve::new(
        1,
        vec![0.0, 0.0, 1.0, 1.0],
        vec![from, to],
        vec![1.0; 2],
    )?)
}

/// Clamped cubics on consecutive parameter ranges, each starting where the
/// one before ends, as one curve over `[0, 1]` meeting itself at each join.
fn join(pieces: &[NurbsCurve]) -> Result<NurbsCurve, OperationsError> {
    let p = pieces[0].degree();
    let (lo, hi) = (pieces[0].domain().0, pieces[pieces.len() - 1].domain().1);
    let mut knots: Vec<f64> = Vec::new();
    let mut points: Vec<Point3> = Vec::new();
    for (i, piece) in pieces.iter().enumerate() {
        let k = piece.knots();
        let interior = &k[p + 1..k.len() - p - 1];
        if i == 0 {
            knots.extend(std::iter::repeat_n(k[0], p + 1));
            points.extend_from_slice(piece.control_points());
        } else {
            knots.extend(std::iter::repeat_n(k[0], p));
            points.extend_from_slice(&piece.control_points()[1..]);
        }
        knots.extend_from_slice(interior);
    }
    knots.extend(std::iter::repeat_n(hi, p + 1));
    for knot in &mut knots {
        *knot = (*knot - lo) / (hi - lo);
    }
    let weights = vec![1.0; points.len()];
    Ok(NurbsCurve::new(p, knots, points, weights)?)
}
