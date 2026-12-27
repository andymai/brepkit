//! Shared helpers for measurement operations.

use brepkit_math::madd::Madd;
use std::collections::HashSet;

use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_topology::Topology;
use brepkit_topology::face::FaceId;
use brepkit_topology::solid::SolidId;

/// Collect deduplicated vertex positions from a solid.
pub(super) fn collect_solid_vertex_points(
    topo: &Topology,
    solid: SolidId,
) -> Result<Vec<Point3>, crate::OperationsError> {
    let mut vertex_ids = HashSet::new();
    let solid_data = topo.solid(solid)?;

    for shell_id in
        std::iter::once(solid_data.outer_shell()).chain(solid_data.inner_shells().iter().copied())
    {
        let shell = topo.shell(shell_id)?;
        for &fid in shell.faces() {
            let face = topo.face(fid)?;
            for wire_id in
                std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied())
            {
                let wire = topo.wire(wire_id)?;
                for oe in wire.edges() {
                    let edge = topo.edge(oe.edge())?;
                    vertex_ids.insert(edge.start());
                    vertex_ids.insert(edge.end());
                }
            }
        }
    }

    let mut points = Vec::with_capacity(vertex_ids.len());
    for vid in vertex_ids {
        points.push(topo.vertex(vid)?.point());
    }
    Ok(points)
}

/// Collect all face IDs from a solid's shells.
pub(super) fn collect_solid_face_ids(
    topo: &Topology,
    solid: SolidId,
) -> Result<Vec<FaceId>, crate::OperationsError> {
    let mut face_ids = Vec::new();
    let solid_data = topo.solid(solid)?;

    for shell_id in
        std::iter::once(solid_data.outer_shell()).chain(solid_data.inner_shells().iter().copied())
    {
        let shell = topo.shell(shell_id)?;
        face_ids.extend_from_slice(shell.faces());
    }
    Ok(face_ids)
}

/// Collect ordered vertex positions from a wire.
pub(super) fn collect_wire_positions(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
) -> Result<Vec<Point3>, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;

    let mut positions = Vec::new();
    let n_samples = 256_usize;
    let tol = 1e-10;

    for oe in wire.edges() {
        let edge = topo.edge(oe.edge())?;
        match edge.curve() {
            EdgeCurve::Line => {
                let vid = if oe.is_forward() {
                    edge.start()
                } else {
                    edge.end()
                };
                let pt = topo.vertex(vid)?.point();
                if positions
                    .last()
                    .is_none_or(|p: &Point3| (*p - pt).length() > tol)
                {
                    positions.push(pt);
                }
            }
            EdgeCurve::Circle(c) => {
                let (t0, t1) = if edge.is_closed() {
                    (0.0, std::f64::consts::TAU)
                } else {
                    let sp = topo.vertex(edge.start())?.point();
                    let ep = topo.vertex(edge.end())?.point();
                    let ts = c.project(sp);
                    let mut te = c.project(ep);
                    if te <= ts {
                        te += std::f64::consts::TAU;
                    }
                    (ts, te)
                };
                sample_edge_curve(
                    &|t| c.evaluate(t),
                    t0,
                    t1,
                    n_samples,
                    oe.is_forward(),
                    tol,
                    &mut positions,
                );
            }
            EdgeCurve::Ellipse(e) => {
                let (t0, t1) = if edge.is_closed() {
                    (0.0, std::f64::consts::TAU)
                } else {
                    let sp = topo.vertex(edge.start())?.point();
                    let ep = topo.vertex(edge.end())?.point();
                    let ts = e.project(sp);
                    let mut te = e.project(ep);
                    if te <= ts {
                        te += std::f64::consts::TAU;
                    }
                    (ts, te)
                };
                sample_edge_curve(
                    &|t| e.evaluate(t),
                    t0,
                    t1,
                    n_samples,
                    oe.is_forward(),
                    tol,
                    &mut positions,
                );
            }
            EdgeCurve::NurbsCurve(nc) => {
                // The edge's own span, which may be part of the curve and may
                // run from the edge's end vertex back.
                let sp = topo.vertex(edge.start())?.point();
                let ep = topo.vertex(edge.end())?.point();
                for (a, b) in traversal_spans(edge, oe.is_forward(), sp, ep) {
                    for t in spline_sample_params(nc, (a, b), n_samples) {
                        let pt = nc.evaluate(t);
                        if positions
                            .last()
                            .is_none_or(|p: &Point3| (*p - pt).length() > tol)
                        {
                            positions.push(pt);
                        }
                    }
                }
            }
        }
    }
    Ok(positions)
}

/// The parameters `curve` is sampled at from `a` to `b`, both included:
/// `n_samples` even steps, each knot between them, and the eighths of each
/// knot span, since even steps can pass over a narrow one. A rational curve's
/// spans are read piece by piece: its weights can crowd one's shape into less
/// than a step.
fn spline_sample_params(curve: &NurbsCurve, (a, b): (f64, f64), n_samples: usize) -> Vec<f64> {
    const PER_SPAN: usize = 8;
    let (lo, hi) = (a.min(b), a.max(b));
    let mut cuts = vec![lo];
    if crate::revolve::has_uneven_weights(curve) {
        cuts.extend(crate::revolve::span_cuts(curve, (lo, hi)));
    } else {
        cuts.extend(curve.knots().iter().copied().filter(|&k| k > lo && k < hi));
    }
    cuts.push(hi);
    let step = (hi - lo) / n_samples as f64;
    let mut params: Vec<f64> = (0..=n_samples)
        .map(|i| lo + (hi - lo) * (i as f64) / (n_samples as f64))
        .collect();
    for span in cuts.windows(2) {
        params.push(span[0]);
        let width = span[1] - span[0];
        if width < step * PER_SPAN as f64 {
            params.extend((1..PER_SPAN).map(|i| span[0] + width * i as f64 / PER_SPAN as f64));
        }
    }
    params.sort_by(f64::total_cmp);
    params.dedup();
    if a > b {
        params.reverse();
    }
    params
}

/// Sample points along a parametric curve for area/distance calculations.
///
/// Uses open-endpoint sampling (`i / n_samples`, NOT `i / (n-1)`) so that
/// closed curves (full circles) do not duplicate the start/end point.
#[allow(clippy::cast_precision_loss)]
fn sample_edge_curve(
    evaluate: &dyn Fn(f64) -> Point3,
    t0: f64,
    t1: f64,
    n_samples: usize,
    forward: bool,
    tol: f64,
    positions: &mut Vec<Point3>,
) {
    // Endpoint-INCLUSIVE: the final sample is a polygon corner where the
    // next boundary edge attaches, and skipping it shortcuts the corner
    // with a chord whose area bite scales with the NEIGHBOUR edge's
    // length, not the sample pitch (a 256-sample quarter arc lost 0.064
    // of a notched cap's area this way). The dedup guard below absorbs
    // the coincidence with the next edge's start vertex.
    let indices: Box<dyn Iterator<Item = usize>> = if forward {
        Box::new(0..=n_samples)
    } else {
        Box::new((0..=n_samples).rev())
    };
    for i in indices {
        let t = t0 + (t1 - t0) * (i as f64) / (n_samples as f64);
        let pt = evaluate(t);
        if positions
            .last()
            .is_none_or(|p: &Point3| (*p - pt).length() > tol)
        {
            positions.push(pt);
        }
    }
}

/// Angular range `(u_start, u_end)` of a face on a surface periodic in `u`,
/// from the arcs its outer wire actually covers rather than from a sparse
/// sample of vertex angles.
///
/// Each circle or ellipse boundary edge is walked along its own span (counter-
/// clockwise in its parameter from its stored start to its stored end, past
/// half a turn as it may be), unwrapped so the walk never jumps a period, and
/// contributes the interval of `u` it covers (`project` returns the surface
/// `u` of a point); the union of those intervals is the face's extent and the
/// largest uncovered gap is its opening. A wall keeping 270 degrees around a
/// bracket sampled at its vertices and arc midpoints reads as five angles
/// with a 90 degree gap, which the density heuristic of
/// [`compute_angular_range`] calls a full turn. A spline edge is walked the
/// same way when its curve is open and the span found for it ends at its
/// vertices. Returns `None` when the wire has no curved edge, when a
/// spline's curve closes on itself (a blend band's rational arc keeps its
/// full circle as its domain, so the span between its vertices is ambiguous
/// and walking it could cover the whole turn, the second-pass fillet
/// fixture), or when a spline's span misses its vertices (a vertex off the
/// curve leaves the span its whole domain).
pub(super) fn angular_range_from_wire_arcs(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
    project: impl Fn(Point3) -> f64,
) -> Option<(f64, f64)> {
    use brepkit_topology::edge::EdgeCurve;
    use std::f64::consts::TAU;
    const SAMPLES: usize = 16;
    // The weld distance `EdgeCurve::domain_with_endpoints` accepts a
    // projected vertex within, and calls a curve open beyond.
    const SPLINE_END_TOL: f64 = 1e-5;
    let mut intervals: Vec<(f64, f64)> = Vec::new();
    for oe in wire.edges() {
        let Ok(edge) = topo.edge(oe.edge()) else {
            continue;
        };
        match edge.curve() {
            EdgeCurve::Line => continue,
            EdgeCurve::NurbsCurve(nc) => {
                let (a, b) = nc.domain();
                if (nc.evaluate(a) - nc.evaluate(b)).length() < SPLINE_END_TOL {
                    return None;
                }
            }
            EdgeCurve::Circle(_) | EdgeCurve::Ellipse(_) => {}
        }
        let (Ok(sv), Ok(ev)) = (topo.vertex(edge.start()), topo.vertex(edge.end())) else {
            continue;
        };
        let (sp, ep) = (sv.point(), ev.point());
        if edge.is_closed() {
            return Some((0.0, TAU));
        }
        let (t0, t1) = edge.curve().domain_with_endpoints(sp, ep);
        if let EdgeCurve::NurbsCurve(nc) = edge.curve() {
            let (a, b) = (nc.evaluate(t0), nc.evaluate(t1));
            let near = |p: Point3, q: Point3| (p - q).length() < SPLINE_END_TOL;
            if !((near(a, sp) && near(b, ep)) || (near(a, ep) && near(b, sp))) {
                return None;
            }
        }
        let point_at = |f: f64| -> Point3 {
            edge.curve()
                .evaluate_with_endpoints((t1 - t0).madd(f, t0), sp, ep)
        };
        let mut prev: Option<f64> = None;
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for k in 0..=SAMPLES {
            #[allow(clippy::cast_precision_loss)]
            let mut u = project(point_at(k as f64 / SAMPLES as f64));
            if let Some(p) = prev {
                u -= ((u - p) / TAU).round() * TAU;
            }
            prev = Some(u);
            lo = lo.min(u);
            hi = hi.max(u);
        }
        if hi - lo >= TAU - 1e-9 {
            return Some((0.0, TAU));
        }
        let shift = lo.rem_euclid(TAU) - lo;
        intervals.push((lo + shift, hi + shift));
    }
    if intervals.is_empty() {
        return None;
    }
    // Union on the circle: split intervals crossing the period end, sort,
    // merge, then find the widest uncovered gap.
    let mut pieces: Vec<(f64, f64)> = Vec::new();
    for (a, b) in intervals {
        if b > TAU {
            pieces.push((a, TAU));
            pieces.push((0.0, b - TAU));
        } else {
            pieces.push((a, b));
        }
    }
    pieces.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (a, b) in pieces {
        match merged.last_mut() {
            Some(last) if a <= last.1 + 1e-9 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let mut best_gap = 0.0_f64;
    let mut range = (0.0, TAU);
    for i in 0..merged.len() {
        let (_, end) = merged[i];
        let next_start = if i + 1 < merged.len() {
            merged[i + 1].0
        } else {
            merged[0].0 + TAU
        };
        let gap = next_start - end;
        if gap > best_gap {
            best_gap = gap;
            let start = next_start.rem_euclid(TAU);
            range = (start, start + (TAU - gap));
        }
    }
    if best_gap <= 1e-9 {
        return Some((0.0, TAU));
    }
    Some(range)
}

/// Compute the angular range `(u_start, u_end)` from a set of projected u values.
///
/// Detects the largest angular gap and treats it as the boundary between the
/// face's angular extent. For full revolutions (no significant gap), returns
/// `(0, 2*pi)`.
pub(super) fn compute_angular_range(u_vals: &mut Vec<f64>) -> (f64, f64) {
    use std::f64::consts::TAU;
    let tol_lin = brepkit_math::tolerance::Tolerance::default().linear;

    u_vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    u_vals.dedup_by(|a, b| (*a - *b).abs() < tol_lin);

    if u_vals.len() < 3 {
        return (0.0, TAU);
    }

    let mut max_gap = 0.0_f64;
    let mut gap_end_idx = 0_usize;
    for i in 0..u_vals.len() {
        let j = (i + 1) % u_vals.len();
        let gap = if j > i {
            u_vals[j] - u_vals[i]
        } else {
            u_vals[j] + TAU - u_vals[i]
        };
        if gap > max_gap {
            max_gap = gap;
            gap_end_idx = j;
        }
    }
    let n_angles = u_vals.len() as f64;
    let even_gap = TAU / n_angles;
    let gap_threshold = (2.5 * even_gap).min(TAU / 3.0);
    if max_gap < gap_threshold {
        (0.0, TAU)
    } else {
        let u_start = u_vals[gap_end_idx];
        let gap_start_idx = if gap_end_idx == 0 {
            u_vals.len() - 1
        } else {
            gap_end_idx - 1
        };
        let u_end = u_vals[gap_start_idx];
        if u_end > u_start {
            (u_start, u_end)
        } else {
            (u_start, u_end + TAU)
        }
    }
}

/// Green's-theorem signed doubled area (`∮(x dy − y dx)`) of one planar wire in
/// the `(ex, ey)` frame, plus its circular- and elliptic-arc edge count.
/// `Ok(None)` when an edge is neither a line nor a conic arc, so the caller
/// falls back to tessellation.
///
/// The segment between an arc and its chord is read in the arc's own plane
/// and projected by the cosine between that plane and the frame's. Read in
/// the frame, an arc seen edge on (a rim that bounds a narrow flat beside it)
/// lies in line with its centre, and its sweep is half a turn or none by
/// rounding.
pub fn planar_wire_signed_area2(
    topo: &Topology,
    wire_id: brepkit_topology::wire::WireId,
    ex: Vec3,
    ey: Vec3,
) -> Result<Option<(f64, usize)>, crate::OperationsError> {
    let to_2d = |p: Point3| {
        let v = Vec3::new(p.x(), p.y(), p.z());
        (v.dot(ex), v.dot(ey))
    };
    let tol_lin = brepkit_math::tolerance::Tolerance::default().linear;
    let mut area2: f64 = 0.0; // accumulates 2·A (Green's ∮(x dy − y dx))
    let mut arc_edges = 0_usize;
    let mut anchor: Option<(f64, f64)> = None;
    {
        let wire = topo.wire(wire_id)?;
        for oe in wire.edges() {
            let edge = topo.edge(oe.edge())?;
            let (sv, ev) = if oe.is_forward() {
                (edge.start(), edge.end())
            } else {
                (edge.end(), edge.start())
            };
            let pa = topo.vertex(sv)?.point();
            let pb = topo.vertex(ev)?.point();
            let (ax, ay) = to_2d(pa);
            let (bx, by) = to_2d(pb);
            // Chord term: triangle (anchor, a, b) doubled, about the wire's
            // first vertex so far-off coordinates do not cancel the area.
            let (qx, qy) = *anchor.get_or_insert((ax, ay));
            area2 += (ax - qx) * (by - qy) - (bx - qx) * (ay - qy);

            // A degenerate edge collapsed to a point that is NOT a closed circle
            // (e.g. the inner "arc" at the axis where a disc cap reaches r = 0, or
            // a zero-length line) contributes no chord and no bulge — skip it (and
            // do NOT let curve recognition on a zero-length arc decline the whole
            // cap). A CLOSED `Circle` rim also has coincident endpoints but bounds
            // a full disc, so it falls through to the arc handler below.
            let is_closed_circle =
                matches!(edge.curve(), brepkit_topology::edge::EdgeCurve::Circle(_))
                    && edge.start() == edge.end();
            if let brepkit_topology::edge::EdgeCurve::Ellipse(e) = edge.curve() {
                // An ellipse is a circle stretched along its minor axis, so the
                // segment between an arc and its chord is `a b / 2 (Δ − sin Δ)`
                // over its parametric sweep Δ, which runs from its u axis to its
                // v axis: a curve's stored normal can point against that.
                let nat_start = topo.vertex(edge.start())?.point();
                let nat_end = topo.vertex(edge.end())?.point();
                let (t0, t1) = edge.curve().domain_with_endpoints(nat_start, nat_end);
                let sweep = t1 - t0;
                let facing = e.u_axis().cross(e.v_axis()).normalize()?.dot(ex.cross(ey));
                let turn = if oe.is_forward() { facing } else { -facing };
                area2 += turn * e.semi_major() * e.semi_minor() * (sweep - sweep.sin());
                arc_edges += 1;
                continue;
            }
            if (pa - pb).length() < tol_lin && !is_closed_circle {
                continue;
            }

            // Circular-arc bulge correction (segment between the arc and its
            // chord). A `Line` has no bulge. A `Circle`/arc-`NurbsCurve` adds
            // sign·ρ²·(|α| − sin|α|), α the signed sweep about the arc centre.
            let arc = match edge.curve() {
                brepkit_topology::edge::EdgeCurve::Line => None,
                // An ellipse took its bulge above.
                brepkit_topology::edge::EdgeCurve::Ellipse(_) => None,
                brepkit_topology::edge::EdgeCurve::Circle(c) => Some((
                    c.center(),
                    c.radius(),
                    c.u_axis().cross(c.v_axis()).normalize()?,
                )),
                brepkit_topology::edge::EdgeCurve::NurbsCurve(nc) => {
                    let tol = brepkit_math::tolerance::Tolerance::default().linear * 100.0;
                    match brepkit_geometry::convert::recognize_curve(nc, tol) {
                        brepkit_geometry::convert::RecognizedCurve::Circle {
                            center,
                            normal,
                            radius,
                        } => Some((center, radius, normal)),
                        brepkit_geometry::convert::RecognizedCurve::Line { .. } => None,
                        _ => return Ok(None),
                    }
                }
            };

            if let Some((center, radius, normal)) = arc {
                arc_edges += 1;
                // The bulge correction (circular segment between the arc and its
                // chord) is `sign·ρ²·(|α| − sin|α|)`. Compute the sweep in the
                // curve's NATURAL direction (start→mid→end), then flip its sign for
                // a reversed `OrientedEdge`, so the bulge is consistent with the
                // chord term above (which uses the oriented endpoints). Without the
                // flip, a reversed inner rim of an annulus ADDS its segment instead
                // of subtracting it (inflated area).
                let nat_alpha = if is_closed_circle {
                    // A full circle sweeps 2π counterclockwise about its own
                    // axis → the bulge gives the disc area πρ². (The seam
                    // endpoint's antipode is NOT the domain midpoint, so the
                    // open-arc disambiguation below does not apply.)
                    std::f64::consts::TAU
                } else {
                    let nat_start = topo.vertex(edge.start())?.point();
                    let nat_end = topo.vertex(edge.end())?.point();
                    match edge.curve() {
                        brepkit_topology::edge::EdgeCurve::NurbsCurve(nc) => {
                            // A recognized arc's parameter is no angle.
                            let walked = traversal_spans(edge, true, nat_start, nat_end);
                            // A piece too short to place reads as the whole
                            // curve, whose ends stand off the edge's own.
                            let reaches = |t: Option<f64>, vertex: Point3| {
                                t.is_some_and(|t| {
                                    let reach = edge.tolerance().unwrap_or(0.0).max(1e-4);
                                    let off = (nc.evaluate(t) - vertex).length();
                                    off <= reach
                                        .min(0.5 * (nat_start - nat_end).length())
                                        .max(tol_lin)
                                })
                            };
                            if !reaches(walked.first().map(|s| s.0), nat_start)
                                || !reaches(walked.last().map(|s| s.1), nat_end)
                            {
                                return Ok(None);
                            }
                            let mut swept = 0.0;
                            for (from, to) in walked {
                                let (lo, hi) = (from.min(to), from.max(to));
                                let Some(turn) = spline_arc_turn(nc, center, normal, lo, hi) else {
                                    return Ok(None);
                                };
                                swept += if from < to { turn } else { -turn };
                            }
                            swept
                        }
                        // The edge's own range, which its mesh follows too.
                        brepkit_topology::edge::EdgeCurve::Circle(_) => {
                            let (t0, t1) = edge.curve().domain_with_endpoints(nat_start, nat_end);
                            t1 - t0
                        }
                        brepkit_topology::edge::EdgeCurve::Line
                        | brepkit_topology::edge::EdgeCurve::Ellipse(_) => 0.0,
                    }
                };
                let alpha = if oe.is_forward() {
                    nat_alpha
                } else {
                    -nat_alpha
                };
                let facing = normal.dot(ex.cross(ey));
                area2 +=
                    facing * alpha.signum() * radius * radius * (alpha.abs() - alpha.abs().sin());
            }
        }
    }
    Ok(Some((area2, arc_edges)))
}

/// How far a spline on a circle turns about its axis from parameter `lo` to
/// `hi`, or `None` where that cannot be told.
///
/// The turn between two points is known only within half a turn either way, and
/// a spline may take any part of its arc in any part of its parameters. A piece
/// whose Bezier points all lie to one side of the centre stays there with them,
/// so it turns less than half a turn: each knot span is halved until its pieces
/// do. A spline no larger than its own error about the centre never gets there.
fn spline_arc_turn(
    curve: &brepkit_math::nurbs::NurbsCurve,
    center: Point3,
    normal: Vec3,
    lo: f64,
    hi: f64,
) -> Option<f64> {
    const PIECES_PER_SPAN: usize = 256;
    let mut breaks = vec![lo];
    breaks.extend(curve.knots().iter().copied().filter(|&k| k > lo && k < hi));
    breaks.push(hi);
    breaks.dedup_by(|a, b| *a <= *b);
    let mut pieces: Vec<(f64, f64)> = breaks.windows(2).map(|w| (w[0], w[1])).collect();
    let mut left = PIECES_PER_SPAN * pieces.len();
    let mut turned = 0.0;
    while let Some((from, to)) = pieces.pop() {
        left = left.checked_sub(1)?;
        let spokes: Option<Vec<Vec3>> =
            brepkit_math::nurbs::decompose::curve_bezier_between(curve, from, to)
                .ok()?
                .into_iter()
                .map(|[x, y, z, w]| (w > 0.0).then(|| Point3::new(x / w, y / w, z / w) - center))
                .collect();
        let one_sided = spokes.is_some_and(|spokes| {
            let middle = spokes
                .iter()
                .fold(Vec3::new(0.0, 0.0, 0.0), |sum, &spoke| sum + spoke);
            spokes.iter().all(|spoke| spoke.dot(middle) > 0.0)
        });
        if one_sided {
            let (a, b) = (curve.evaluate(from) - center, curve.evaluate(to) - center);
            turned += normal.dot(a.cross(b)).atan2(a.dot(b));
        } else {
            let middle = f64::midpoint(from, to);
            pieces.extend([(from, middle), (middle, to)]);
        }
    }
    Some(turned)
}

/// Parameter spans that walk `edge` from its traversal-start vertex to its
/// traversal-end vertex. `domain_with_endpoints` gives a whole NURBS edge its
/// curve's own domain even where the curve runs from the edge's end vertex,
/// and a closed edge the span from its curve's origin; either would walk a
/// wire out of order in the unwrapped `(u, v)` plane.
pub(super) fn traversal_spans(
    edge: &brepkit_topology::edge::Edge,
    forward: bool,
    sp: Point3,
    ep: Point3,
) -> Vec<(f64, f64)> {
    use brepkit_topology::edge::EdgeCurve;

    let curve = edge.curve();
    let (t0, t1) = curve.domain_with_endpoints(sp, ep);
    let spans = if edge.start() == edge.end() {
        match curve {
            EdgeCurve::Circle(c) => {
                let tv = c.project(sp);
                vec![(tv, tv + (t1 - t0))]
            }
            EdgeCurve::Ellipse(e) => {
                let tv = e.project(sp);
                vec![(tv, tv + (t1 - t0))]
            }
            EdgeCurve::NurbsCurve(n) => {
                match brepkit_math::nurbs::projection::project_point_to_curve(n, sp, 1e-9) {
                    Ok(hit) => vec![(hit.parameter, t1), (t0, hit.parameter)],
                    Err(_) => vec![(t0, t1)],
                }
            }
            EdgeCurve::Line => vec![(t0, t1)],
        }
    } else {
        let at = |t: f64| curve.evaluate_with_endpoints(t, sp, ep);
        if (at(t0) - sp).length() <= (at(t0) - ep).length() {
            vec![(t0, t1)]
        } else {
            vec![(t1, t0)]
        }
    };
    if forward {
        spans
    } else {
        spans.into_iter().rev().map(|(a, b)| (b, a)).collect()
    }
}

/// Whether `p` lies on a torus's axis, where its ring angle `u` is undefined:
/// the pinch of a horn torus, where a fillet's corner patch closes, or a
/// spindle torus's tube crossing the axis.
pub(super) fn on_torus_axis(torus: &brepkit_math::surfaces::ToroidalSurface, p: Point3) -> bool {
    let from_center = p - torus.center();
    let axis = torus.z_axis();
    let radial = from_center - axis * axis.dot(from_center);
    radial.length()
        <= brepkit_math::tolerance::Tolerance::new().linear
            * (torus.major_radius() + torus.minor_radius()).max(1.0)
}

/// The tube-angle range `(v0, v1)`, `v0 < v1 < v0 + 2 pi`, of a torus band
/// bounded by two closed rim circles at distinct `v` and seamed by open arcs
/// along a meridian: of the two arcs of `v` between the rims, the one holding
/// a seam arc's middle (open arcs run counterclockwise from their start
/// vertex). `None` for any other torus face.
pub(super) fn torus_band_v_range(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<(f64, f64)>, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;
    use std::f64::consts::TAU;

    if !face.inner_wires().is_empty() {
        return Ok(None);
    }
    let mut rims: Vec<f64> = Vec::new();
    let mut middle: Option<f64> = None;
    for oe in topo.wire(face.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let EdgeCurve::Circle(circle) = edge.curve() else {
            return Ok(None);
        };
        let start = topo.vertex(edge.start())?.point();
        if edge.start() == edge.end() {
            if circle.normal().cross(torus.z_axis()).length() > 1e-9 {
                return Ok(None);
            }
            let (_, v) = torus.project_point(start);
            rims.push(v.rem_euclid(TAU));
        } else {
            let end = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            let mid = edge
                .curve()
                .evaluate_with_endpoints(f64::midpoint(t0, t1), start, end);
            middle = Some(torus.project_point(mid).1.rem_euclid(TAU));
        }
    }
    let ([a, b], Some(m)) = (rims.as_slice(), middle) else {
        return Ok(None);
    };
    let (lo, hi) = if a < b { (*a, *b) } else { (*b, *a) };
    if hi - lo < 1e-9 {
        return Ok(None);
    }
    Ok(Some(if lo < m && m < hi {
        (lo, hi)
    } else {
        (hi, lo + TAU)
    }))
}

/// The ring-angle and tube-angle ranges `((u0, u1), (v0, v1))` of a torus
/// face bounded by open arcs of parallels and meridians, as far round as the
/// arcs themselves run. `None` for any other torus face, one with a whole
/// circle or another curve on its boundary, one whose outline is a single
/// rim, and for a torus whose tube reaches its axis, where the ring angle is
/// undefined.
pub(super) fn torus_patch_ranges(
    topo: &Topology,
    wire: &brepkit_topology::wire::Wire,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> Option<((f64, f64), (f64, f64))> {
    use brepkit_topology::edge::EdgeCurve;

    if on_torus_axis(torus, torus.evaluate(0.0, std::f64::consts::PI))
        || torus.minor_radius() > torus.major_radius()
    {
        return None;
    }
    for oe in wire.edges() {
        let edge = topo.edge(oe.edge()).ok()?;
        let EdgeCurve::Circle(circle) = edge.curve() else {
            return None;
        };
        let along = circle.normal().dot(torus.z_axis()).abs();
        let on_grid = along < 1e-9 || circle.normal().cross(torus.z_axis()).length() < 1e-9;
        if edge.is_closed() || !on_grid {
            return None;
        }
    }
    let wide = |&(from, to): &(f64, f64)| to - from > 1e-9;
    Some((
        angular_range_from_wire_arcs(topo, wire, |p| torus.project_point(p).0).filter(wide)?,
        angular_range_from_wire_arcs(topo, wire, |p| torus.project_point(p).1).filter(wide)?,
    ))
}

/// The ring-angle range `(u0, u1)`, `u0 < u1 < u0 + 2 pi`, of a torus sector
/// bounded by two tube cross-sections (meridian circles) and seamed by open
/// arcs along a latitude: of the two arcs of `u` between the cross-sections,
/// the one holding a seam arc's middle. `None` for any other torus face.
pub(super) fn torus_sector_u_range(
    topo: &Topology,
    face: &brepkit_topology::face::Face,
    torus: &brepkit_math::surfaces::ToroidalSurface,
) -> Result<Option<(f64, f64)>, crate::OperationsError> {
    use brepkit_topology::edge::EdgeCurve;
    use std::f64::consts::TAU;

    if !face.inner_wires().is_empty() {
        return Ok(None);
    }
    let mut rims: Vec<f64> = Vec::new();
    let mut middle: Option<f64> = None;
    for oe in topo.wire(face.outer_wire())?.edges() {
        let edge = topo.edge(oe.edge())?;
        let EdgeCurve::Circle(circle) = edge.curve() else {
            return Ok(None);
        };
        let start = topo.vertex(edge.start())?.point();
        if edge.start() == edge.end() {
            if circle.normal().dot(torus.z_axis()).abs() > 1e-9 {
                return Ok(None);
            }
            let (u, _) = torus.project_point(circle.center());
            rims.push(u.rem_euclid(TAU));
        } else {
            let end = topo.vertex(edge.end())?.point();
            let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
            let mid = edge
                .curve()
                .evaluate_with_endpoints(f64::midpoint(t0, t1), start, end);
            middle = Some(torus.project_point(mid).0.rem_euclid(TAU));
        }
    }
    let ([a, b], Some(m)) = (rims.as_slice(), middle) else {
        return Ok(None);
    };
    let (lo, hi) = if a < b { (*a, *b) } else { (*b, *a) };
    if hi - lo < 1e-9 {
        return Ok(None);
    }
    Ok(Some(if lo < m && m < hi {
        (lo, hi)
    } else {
        (hi, lo + TAU)
    }))
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use brepkit_math::curves::{Circle3D, Ellipse3D};
    use brepkit_topology::edge::{Edge, EdgeCurve};
    use brepkit_topology::vertex::Vertex;
    use brepkit_topology::wire::{OrientedEdge, Wire};

    use super::*;

    const X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
    const Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
    const ORIGIN: Point3 = Point3::new(0.0, 0.0, 0.0);

    /// The doubled area, seen along z, of the arc of `curve` from `t0` to `t1`
    /// closed by its chord, read from the wire.
    fn area_read(curve: &EdgeCurve, t0: f64, t1: f64, forward: bool) -> f64 {
        let at = |t: f64| curve.evaluate_with_endpoints(t, ORIGIN, ORIGIN);
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(at(t0), 1e-7));
        let b = topo.add_vertex(Vertex::new(at(t1), 1e-7));
        let arc = topo.add_edge(Edge::new(a, b, curve.clone()));
        let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
        let mut edges = vec![
            OrientedEdge::new(arc, forward),
            OrientedEdge::new(chord, forward),
        ];
        if !forward {
            edges.reverse();
        }
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        let (read, arcs) = planar_wire_signed_area2(&topo, wire, X, Y)
            .unwrap()
            .unwrap();
        assert_eq!(arcs, 1);
        read
    }

    /// The area [`area_read`] reads, summed over many short chords.
    fn area_summed(curve: &EdgeCurve, t0: f64, t1: f64) -> f64 {
        let at = |t: f64| curve.evaluate_with_endpoints(t, ORIGIN, ORIGIN) - ORIGIN;
        let steps = 400_000_u32;
        let mut summed = 0.0;
        let start = at(t0);
        let mut from = start;
        for k in 1..=steps {
            let to = at(t0 + (t1 - t0) * f64::from(k) / f64::from(steps));
            summed += from.x() * to.y() - to.x() * from.y();
            from = to;
        }
        summed + from.x() * start.y() - start.x() * from.y()
    }

    /// The axes of a plane leaning `lean` from the one seen, turned in itself.
    fn leaning(lean: f64) -> (Vec3, Vec3, Vec3) {
        let (u, w) = (X, Vec3::new(0.0, lean.cos(), lean.sin()));
        let (s, c) = 0.4_f64.sin_cos();
        let (u, v) = (u * c + w * s, w * c - u * s);
        (u, v, u.cross(v))
    }

    #[test]
    fn an_arc_in_a_leaning_plane_adds_the_area_seen() {
        let quarter = std::f64::consts::FRAC_PI_2;
        for lean in [0.0, 0.7, 1.4, quarter - 1e-9, quarter, quarter + 1e-9, 2.5] {
            let (u, v, n) = leaning(lean);
            // A frame may come with a normal a hair off unit length.
            for stretch in [1.0, 1.0 + 9e-7] {
                let circle = Circle3D::with_axes(ORIGIN, n * stretch, 3.0, u, v).unwrap();
                let ellipse = Ellipse3D::with_axes(ORIGIN, n * stretch, 3.0, 1.2, u, v).unwrap();
                for curve in [EdgeCurve::Circle(circle), EdgeCurve::Ellipse(ellipse)] {
                    for (t0, t1) in [(0.2, 0.9), (1.0, 5.5), (2.0, 2.0 + 6.2)] {
                        let along = area_summed(&curve, t0, t1);
                        for forward in [true, false] {
                            let read = area_read(&curve, t0, t1, forward);
                            let summed = if forward { along } else { -along };
                            assert!(
                                (read - summed).abs() < 1e-8,
                                "{} leaning {lean}, {t0} to {t1}, forward {forward}: \
                                 {read} against {summed}",
                                curve.type_tag()
                            );
                        }
                    }
                }
            }
        }
    }

    /// A recognized arc whose knots give most of it to one span, stored along
    /// its edge and against it.
    #[test]
    fn a_spline_arc_with_uneven_knots_adds_the_area_seen() {
        use brepkit_math::nurbs::curve::NurbsCurve;

        let (u, v, n) = leaning(0.7);
        let circle = Circle3D::with_axes(ORIGIN, n, 3.0, u, v).unwrap();
        for sweep in [0.7, 3.0, 4.0, 5.5, 6.2] {
            let even =
                brepkit_geometry::convert::circle_to_nurbs(&circle, 0.3, 0.3 + sweep).unwrap();
            let (lo, hi) = even.domain();
            for power in [1, 4, 8] {
                let knots = even
                    .knots()
                    .iter()
                    .map(|k| ((k - lo) / (hi - lo)).powi(power));
                let arc = NurbsCurve::new(
                    even.degree(),
                    knots.collect(),
                    even.control_points().to_vec(),
                    even.weights().to_vec(),
                )
                .unwrap();
                for (t0, t1) in [(0.0, 1.0), (1.0, 0.0)] {
                    for forward in [true, false] {
                        let curve = EdgeCurve::NurbsCurve(arc.clone());
                        let read = area_read(&curve, t0, t1, forward);
                        let way = if forward == (t0 < t1) { 1.0 } else { -1.0 };
                        let want = way * 9.0 * (sweep - sweep.sin()) * n.z();
                        assert!(
                            (read - want).abs() < 1e-8,
                            "sweep {sweep}, knots to the {power}, {t0} to {t1}, \
                             forward {forward}: {read} against {want}"
                        );
                    }
                }
            }
        }
    }

    /// One Bezier piece of degree 4 that runs most of a circle, its weights
    /// graded so that nearly all of it passes in a small part of its
    /// parameters, at either end.
    #[test]
    fn a_spline_arc_run_in_a_small_part_of_its_parameters_adds_the_area_seen() {
        use brepkit_math::nurbs::curve::NurbsCurve;

        // With `s` the tangent of a quarter of the angle, the circle is a
        // quartic over a quartic in `s`: here its terms from `s^0` on.
        let [cosine, sine, weight] = [
            [1.0, 0.0, -6.0, 0.0, 1.0],
            [0.0, 4.0, 0.0, -4.0, 0.0],
            [1.0, 0.0, 2.0, 0.0, 1.0],
        ];
        let (u, v, n) = leaning(0.7);
        for sweep in [2.0_f64, 4.0, 5.5, 6.2] {
            let end = (sweep / 8.0).tan();
            // Bezier point `j` takes `4 - j` of its arguments from the start.
            let blossom = |terms: [f64; 5], j: usize| -> f64 {
                let mut symmetric = [1.0, 0.0, 0.0, 0.0, 0.0];
                for k in 0..4 {
                    let s = if k < 4 - j { -end } else { end };
                    for d in (1..5).rev() {
                        symmetric[d] += s * symmetric[d - 1];
                    }
                }
                let ways = [1.0, 4.0, 6.0, 4.0, 1.0];
                (0..5).map(|d| terms[d] * symmetric[d] / ways[d]).sum()
            };
            for grade in [1.0_f64, 100.0, 1e4, 1e-4] {
                let (mut points, mut weights) = (Vec::new(), Vec::new());
                let mut scale = 1.0;
                for j in 0..5 {
                    let w = blossom(weight, j);
                    let (x, y) = (blossom(cosine, j) / w, blossom(sine, j) / w);
                    points.push(ORIGIN + u * (3.0 * x) + v * (3.0 * y));
                    weights.push(w * scale);
                    scale *= grade;
                }
                let knots = [vec![0.0; 5], vec![1.0; 5]].concat();
                let arc = NurbsCurve::new(4, knots, points, weights).unwrap();
                for (t0, t1) in [(0.0, 1.0), (1.0, 0.0)] {
                    let curve = EdgeCurve::NurbsCurve(arc.clone());
                    let read = area_read(&curve, t0, t1, true);
                    let way = if t0 < t1 { 1.0 } else { -1.0 };
                    let want = way * 9.0 * (sweep - sweep.sin()) * n.z();
                    assert!(
                        (read - want).abs() < 1e-8,
                        "sweep {sweep}, weights graded by {grade}, {t0} to {t1}: \
                         {read} against {want}"
                    );
                }
            }
        }
    }

    /// A curve whose stored normal points against its own way round: its
    /// parameter runs from its u axis to its v axis all the same.
    #[test]
    fn an_arc_with_its_normal_turned_over_adds_the_area_seen() {
        let down = X.cross(Y) * -1.0;
        let circle = Circle3D::with_axes(ORIGIN, down, 3.0, X, Y).unwrap();
        let ellipse = Ellipse3D::with_axes(ORIGIN, down, 3.0, 2.0, X, Y).unwrap();
        for curve in [EdgeCurve::Circle(circle), EdgeCurve::Ellipse(ellipse)] {
            for (t0, t1) in [(0.3, 1.4), (0.3, 5.0)] {
                let expected = area_summed(&curve, t0, t1);
                for (forward, sign) in [(true, 1.0), (false, -1.0)] {
                    let read = area_read(&curve, t0, t1, forward);
                    assert!(
                        (read - sign * expected).abs() < 1e-6,
                        "{} from {t0} to {t1}, forward {forward}: {read} for {expected}",
                        curve.type_tag()
                    );
                }
            }
        }
    }

    /// An edge on so small a part of a spline that its ends cannot be placed on
    /// it reads as the whole curve, which is no reason to add its disc.
    #[test]
    fn a_spline_arc_too_short_to_place_is_not_read_as_the_whole_curve() {
        let circle = Circle3D::with_axes(ORIGIN, X.cross(Y), 1.0, X, Y).unwrap();
        let spline =
            brepkit_geometry::convert::circle_to_nurbs(&circle, 0.0, std::f64::consts::TAU)
                .unwrap();
        let mut topo = Topology::new();
        let a = topo.add_vertex(Vertex::new(spline.evaluate(0.3), 1e-7));
        let b = topo.add_vertex(Vertex::new(spline.evaluate(0.3 + 1e-7), 1e-7));
        let arc = topo.add_edge(Edge::new(a, b, EdgeCurve::NurbsCurve(spline)));
        let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
        let edges = vec![OrientedEdge::new(arc, true), OrientedEdge::new(chord, true)];
        let wire = topo.add_wire(Wire::new(edges, true).unwrap());
        if let Some((area2, _)) = planar_wire_signed_area2(&topo, wire, X, Y).unwrap() {
            assert!(area2.abs() < 1e-6, "{area2}");
        }
    }

    /// A spline whose every piece runs round the centre has no turn to tell:
    /// the search for pieces that stay to one side of it ends.
    #[test]
    fn a_spline_through_the_centre_has_no_turn() {
        use brepkit_math::nurbs::curve::NurbsCurve;

        let points = [-1.0, 0.0, 1.0].map(|x| Point3::new(x, 0.0, 0.0)).to_vec();
        let knots = vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let line = NurbsCurve::new(2, knots, points, vec![1.0; 3]).unwrap();
        assert_eq!(spline_arc_turn(&line, ORIGIN, X.cross(Y), 0.0, 1.0), None);
        let beside = spline_arc_turn(&line, ORIGIN, X.cross(Y), 0.6, 1.0).unwrap();
        let tol = brepkit_math::tolerance::Tolerance::default();
        assert!(tol.approx_eq(beside, 0.0), "{beside}");
    }

    /// Two points half a micron apart on a circle a kilometre wide: the arc
    /// between them is as good as its chord, not a whole turn.
    #[test]
    fn a_short_arc_of_a_wide_circle_is_no_whole_turn() {
        let wide = 1e6;
        let circle = Circle3D::with_axes(ORIGIN, X.cross(Y), wide, X, Y).unwrap();
        let ellipse = Ellipse3D::with_axes(ORIGIN, X.cross(Y), wide, 0.9 * wide, X, Y).unwrap();
        for curve in [EdgeCurve::Circle(circle), EdgeCurve::Ellipse(ellipse)] {
            for start in [0.0, 1e-13] {
                let at = |t: f64| curve.evaluate_with_endpoints(t, ORIGIN, ORIGIN);
                let mut topo = Topology::new();
                let a = topo.add_vertex(Vertex::new(at(start), 1e-7));
                let b = topo.add_vertex(Vertex::new(at(start + 5e-13), 1e-7));
                let arc = topo.add_edge(Edge::new(a, b, curve.clone()));
                let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
                let edges = [arc, chord].map(|e| OrientedEdge::new(e, true));
                let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
                let (read, _) = planar_wire_signed_area2(&topo, wire, X, Y)
                    .unwrap()
                    .unwrap();
                assert!(
                    read.abs() < 1e-3,
                    "{} from {start}: {read}",
                    curve.type_tag()
                );
            }
        }
    }

    /// A vertex on the curve and one a tolerance off it, square across, lie at
    /// one angle of it within rounding: the edge between them is the whole
    /// curve, whichever comes first.
    #[test]
    fn two_ends_at_one_angle_bound_the_whole_curve() {
        for center in [ORIGIN, Point3::new(70.0, -30.0, 0.0)] {
            let circle = Circle3D::with_axes(center, X.cross(Y), 3.0, X, Y).unwrap();
            let ellipse = Ellipse3D::with_axes(center, X.cross(Y), 3.0, 2.0, X, Y).unwrap();
            for (curve, across) in [
                (EdgeCurve::Circle(circle), 3.0),
                (EdgeCurve::Ellipse(ellipse), 2.0),
            ] {
                for k in 0..1000 {
                    let at = std::f64::consts::TAU * f64::from(k) / 1000.0;
                    let on = curve.evaluate_with_endpoints(at, ORIGIN, ORIGIN);
                    let along = curve.tangent_with_endpoints(at, ORIGIN, ORIGIN);
                    let off = on + along.cross(X.cross(Y)).normalize().unwrap() * 1e-6;
                    for (start, end) in [(on, off), (off, on)] {
                        let mut topo = Topology::new();
                        let a = topo.add_vertex(Vertex::new(start, 1e-6));
                        let b = topo.add_vertex(Vertex::new(end, 1e-6));
                        let round = topo.add_edge(Edge::new(a, b, curve.clone()));
                        let gap = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
                        let edges = [round, gap].map(|e| OrientedEdge::new(e, true));
                        let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
                        let (read, _) = planar_wire_signed_area2(&topo, wire, X, Y)
                            .unwrap()
                            .unwrap();
                        let want = std::f64::consts::TAU * 3.0 * across;
                        assert!(
                            (read - want).abs() < 1e-3,
                            "{} about {center:?} at {k}: {read} against {want}",
                            curve.type_tag()
                        );
                    }
                }
            }
        }
    }

    /// Two ends close together bound a short arc or the whole curve, and the
    /// area goes by the edge's own range, which the mesh follows: also where
    /// rounding far from the origin moves one end past the other.
    #[test]
    fn an_arc_between_close_ends_reads_by_its_edge_s_range() {
        let (mut arcs, mut wholes) = (0, 0);
        for (center, near) in [
            (ORIGIN, true),
            (Point3::new(0.0, 0.0, 1e8), true),
            (Point3::new(1e8, 0.0, 0.0), false),
            (Point3::new(0.0, -1e9, 0.0), false),
        ] {
            let circle = Circle3D::with_axes(center, X.cross(Y), 3.0, X, Y).unwrap();
            let ellipse = Ellipse3D::with_axes(center, X.cross(Y), 3.0, 2.0, X, Y).unwrap();
            for (curve, across) in [
                (EdgeCurve::Circle(circle), 3.0),
                (EdgeCurve::Ellipse(ellipse), 2.0),
            ] {
                for start in [0.0, 0.00314, 0.2, 2.5] {
                    let at = |t: f64, off: f64| {
                        let on = curve.evaluate_with_endpoints(t, ORIGIN, ORIGIN);
                        let along = curve.tangent_with_endpoints(t, ORIGIN, ORIGIN);
                        on + along.cross(X.cross(Y)).normalize().unwrap() * off
                    };
                    let ends = [at(start, 0.0), at(start + 3e-8, 1e-6)];
                    let mut topo = Topology::new();
                    let [a, b] = ends.map(|p| topo.add_vertex(Vertex::new(p, 1e-6)));
                    let arc = topo.add_edge(Edge::new(a, b, curve.clone()));
                    let chord = topo.add_edge(Edge::new(b, a, EdgeCurve::Line));
                    let edges = [arc, chord].map(|e| OrientedEdge::new(e, true));
                    let wire = topo.add_wire(Wire::new(edges.to_vec(), true).unwrap());
                    let (read, _) = planar_wire_signed_area2(&topo, wire, X, Y)
                        .unwrap()
                        .unwrap();
                    let (t0, t1) = curve.domain_with_endpoints(ends[0], ends[1]);
                    let want = 3.0 * across * ((t1 - t0) - (t1 - t0).sin());
                    let case = format!("{} about {center:?} from {start}", curve.type_tag());
                    assert!((read - want).abs() < 1e-5, "{case}: {read} against {want}");
                    assert!(!near || read < 1e-5, "{case}: {read}");
                    if read < 1.0 {
                        arcs += 1;
                    } else {
                        wholes += 1;
                    }
                }
            }
        }
        assert!(
            arcs > 0 && wholes > 0,
            "{arcs} arcs and {wholes} whole turns"
        );
    }

    /// An arc just short of a whole turn bounds its circle but for a sliver.
    #[test]
    fn an_arc_just_short_of_a_whole_turn_bounds_nearly_the_disc() {
        let turn = std::f64::consts::TAU;
        for start in [0.0, 0.3, 1.1, 2.7, 4.0] {
            for short in [1e-6, 1e-7, 4e-8] {
                for lean in [0.0, 0.7, 2.5] {
                    let (u, v, n) = leaning(lean);
                    let circle = Circle3D::with_axes(ORIGIN, n, 3.0, u, v).unwrap();
                    let want = 2.0 * 9.0 * std::f64::consts::PI * n.z();
                    let end = start + turn - short;
                    let spline =
                        brepkit_geometry::convert::circle_to_nurbs(&circle, start, end).unwrap();
                    for (curve, t0, t1) in [
                        (EdgeCurve::Circle(circle.clone()), start, end),
                        (
                            EdgeCurve::NurbsCurve(spline.clone()),
                            spline.domain().0,
                            spline.domain().1,
                        ),
                        (
                            EdgeCurve::NurbsCurve(spline.clone()),
                            spline.domain().1,
                            spline.domain().0,
                        ),
                    ] {
                        for forward in [true, false] {
                            let want = if forward == (t0 < t1) { want } else { -want };
                            let read = area_read(&curve, t0, t1, forward);
                            assert!(
                                (read - want).abs() < 1e-8,
                                "{} from {start}, {short} short, leaning {lean}: \
                                 {read} against {want}",
                                curve.type_tag()
                            );
                        }
                    }
                }
            }
        }
    }
}
