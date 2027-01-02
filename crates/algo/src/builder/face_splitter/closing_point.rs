//! The parameters of points where a B-spline wall closes on itself.
//!
//! A wall whose first and last rows of control points are one holds each
//! point of that row at both ends of its parameter, and a projection gives
//! one of them. A face on the last stretch of such a wall then has corners at
//! the first parameter: its outline runs back across the whole chart, over
//! parameters the face has nothing of, and sections on the face lie outside
//! it. The ends there are read on the part of the wall the face lies on,
//! which holds them once.

use brepkit_math::madd::Madd;
use brepkit_math::nurbs::knot_ops::surface_knot_insert_u;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point2, Point3};
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::face::FaceSurface;

use super::super::pcurve_compute::{compute_pcurve_on_surface, sample_edge_to_uv};
use super::super::split_types::{OrientedPCurveEdge, SectionEdge};
use super::transposed;

/// How near an end of the parameter a point reads as lying where the wall
/// closes, as a share of the parameter's span.
const AT_END: f64 = 1e-6;

/// The least stretch of the parameter that a face must leave bare beside the
/// far end, as a share of the span, for the wall to be cut there.
const BARE: f64 = 1e-3;

/// The part of a closed wall a face lies on.
pub(super) struct Stretch {
    surface: FaceSurface,
    /// Whether the wall closes round `u` (else round `v`).
    round_u: bool,
    /// The wall's parameter where it closes, first and last.
    ends: (f64, f64),
    /// The parameters the part covers.
    part: (f64, f64),
}

impl Stretch {
    /// The stretch of `surface` that the face with this outline lies on,
    /// where the wall closes round one parameter, the outline touches the
    /// closing point from one side alone, and some of its points there read
    /// at the other end. `None` for an outline that touches it from both
    /// sides or runs across it, or that has an edge closed on itself.
    pub(super) fn beside_closing(
        surface: &FaceSurface,
        outline: &[OrientedPCurveEdge],
    ) -> Option<Self> {
        let FaceSurface::Nurbs(wall) = surface else {
            return None;
        };
        let round_u = match (wall.is_periodic_u(), wall.is_periodic_v()) {
            (true, false) => true,
            (false, true) => false,
            _ => return None,
        };
        if outline
            .iter()
            .any(|e| (e.start_3d - e.end_3d).length() < 1e-10)
        {
            return None;
        }
        let (lo, hi) = if round_u {
            wall.domain_u()
        } else {
            wall.domain_v()
        };
        let span = hi - lo;
        let read: Vec<f64> = outline
            .iter()
            .flat_map(|e| sample_edge_to_uv(&walked(e), e.start_3d, e.end_3d, surface))
            .map(|p| if round_u { p.x() } else { p.y() })
            .collect();
        let at_lo = |t: f64| t - lo <= AT_END * span;
        let at_hi = |t: f64| hi - t <= AT_END * span;
        // The points off the closing point, in order round the outline, each
        // with whether the outline touches the closing point on the way to
        // the next.
        let mut off: Vec<(f64, bool)> = Vec::new();
        let first = read.iter().position(|&t| !at_lo(t) && !at_hi(t))?;
        for &t in read.iter().cycle().skip(first).take(read.len()) {
            if !at_lo(t) && !at_hi(t) {
                off.push((t, false));
            } else if let Some(last) = off.last_mut() {
                last.1 = true;
            }
        }
        let near_hi = |t: f64| hi - t < t - lo;
        let mut side = None;
        for (i, &(t, touches)) in off.iter().enumerate() {
            let next = off[(i + 1) % off.len()].0;
            if (next - t).abs() > 0.5 * span {
                return None;
            }
            if touches {
                for s in [near_hi(t), near_hi(next)] {
                    if side.is_some_and(|known| known != s) {
                        return None;
                    }
                    side = Some(s);
                }
            }
        }
        let side = side?;
        let misread = |&t: &f64| if side { at_lo(t) } else { at_hi(t) };
        if !read.iter().any(misread) {
            return None;
        }
        let least = off.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let most = off.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max);
        let bare = if side { least - lo } else { hi - most };
        if bare < BARE * span {
            return None;
        }
        let part = if side {
            (0.5f64.madd(-bare, least), hi)
        } else {
            (lo, 0.5f64.madd(bare, most))
        };
        let cut = if round_u {
            part_along_u(wall, part)?
        } else {
            transposed(&part_along_u(&transposed(wall)?, part)?)?
        };
        Some(Self {
            surface: FaceSurface::Nurbs(cut),
            round_u,
            ends: (lo, hi),
            part,
        })
    }

    /// Whether an edge with these parameters has a point where the wall
    /// closes, and no point off the stretch.
    fn holds(&self, read: &[Point2]) -> bool {
        let (lo, hi) = self.ends;
        let near = AT_END * (hi - lo);
        let mut touches = false;
        read.iter().all(|p| {
            let t = if self.round_u { p.x() } else { p.y() };
            let at_end = t - lo <= near || hi - t <= near;
            touches |= at_end;
            at_end || (self.part.0 <= t && t <= self.part.1)
        }) && touches
    }

    /// The parameters of `p` on the stretch.
    fn read(&self, p: Point3) -> Option<Point2> {
        let (u, v) = self.surface.project_point(p)?;
        Some(Point2::new(u, v))
    }

    /// Reads the outline's edges that touch the closing point again, on the
    /// stretch.
    pub(super) fn lay_outline(&self, wall: &FaceSurface, outline: &mut [OrientedPCurveEdge]) {
        for e in outline {
            let curve = walked(e);
            let read = sample_edge_to_uv(&curve, e.start_3d, e.end_3d, wall);
            if !self.holds(&read) {
                continue;
            }
            let (Some(start), Some(end)) = (self.read(e.start_3d), self.read(e.end_3d)) else {
                continue;
            };
            e.pcurve =
                compute_pcurve_on_surface(&curve, e.start_3d, e.end_3d, &self.surface, &[], None);
            e.start_uv = start;
            e.end_uv = end;
        }
    }

    /// The sections, those that touch the closing point and lie on the
    /// stretch read again there.
    pub(super) fn lay_sections(
        &self,
        wall: &FaceSurface,
        sections: &[SectionEdge],
    ) -> Vec<SectionEdge> {
        sections
            .iter()
            .map(|s| {
                let read = sample_edge_to_uv(&s.curve_3d, s.start, s.end, wall);
                if (s.start - s.end).length() < 1e-10 || !self.holds(&read) {
                    return s.clone();
                }
                let (start, end) = (self.read(s.start), self.read(s.end));
                let pcurve = compute_pcurve_on_surface(
                    &s.curve_3d,
                    s.start,
                    s.end,
                    &self.surface,
                    &[],
                    None,
                );
                SectionEdge {
                    pcurve_a: pcurve.clone(),
                    pcurve_b: pcurve,
                    start_uv_a: start,
                    end_uv_a: end,
                    start_uv_b: start,
                    end_uv_b: end,
                    ..s.clone()
                }
            })
            .collect()
    }
}

/// The curve of `e`, run the way the outline walks it: read from the closing
/// point against its own way, a curve closed there gives its other part.
fn walked(e: &OrientedPCurveEdge) -> EdgeCurve {
    if e.forward {
        return e.curve_3d.clone();
    }
    e.curve_3d.reversed().unwrap_or_else(|_| e.curve_3d.clone())
}

/// The part of `wall` over `part` of its `u`, its parameters kept.
fn part_along_u(wall: &NurbsSurface, part: (f64, f64)) -> Option<NurbsSurface> {
    let p = wall.degree_u();
    let mut cut = wall.clone();
    for t in [part.0, part.1] {
        // Knots so near `t` that they are one with it.
        let near = 1e-12 * (wall.domain_u().1 - wall.domain_u().0);
        let held = cut
            .knots_u()
            .iter()
            .filter(|&&k| (k - t).abs() <= near)
            .count();
        if held < p {
            cut = surface_knot_insert_u(&cut, t, p - held).ok()?;
        }
    }
    let near = 1e-12 * (wall.domain_u().1 - wall.domain_u().0);
    let knots = cut.knots_u();
    let first = knots.iter().rposition(|&k| k <= part.0 + near)?;
    let last = knots.iter().position(|&k| k >= part.1 - near)?;
    // The span after `first` is ruled by rows `first - p ..= first`, and the
    // one before `last` by rows `last - 1 - p ..= last - 1`.
    let rows = first.checked_sub(p)?..last;
    let mut kept = vec![part.0; p + 1];
    kept.extend_from_slice(knots.get(first + 1..last)?);
    kept.extend(std::iter::repeat_n(part.1, p + 1));
    NurbsSurface::new(
        p,
        wall.degree_v(),
        kept,
        wall.knots_v().to_vec(),
        cut.control_points().get(rows.clone())?.to_vec(),
        cut.weights().get(rows)?.to_vec(),
    )
    .ok()
}
