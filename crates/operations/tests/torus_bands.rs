//! Faces on a ring torus with a hole: a band between two parallels or two
//! tube circles, one rim its outline and the other a hole, and a patch with
//! a window cut in it. Each measures its exact area, whichever rim is the
//! outline, however the rims are split and wherever they start.
#![allow(clippy::unwrap_used)]

use std::f64::consts::{PI, TAU};

use brepkit_geometry::convert::circle_to_nurbs;
use brepkit_math::curves::Circle3D;
use brepkit_math::surfaces::ToroidalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::measure::{face_area, solid_surface_area, solid_volume};
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::face::{Face, FaceId, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::Solid;
use brepkit_topology::vertex::{Vertex, VertexId};
use brepkit_topology::wire::{OrientedEdge, Wire, WireId};

const RING: f64 = 5.0;
const TUBE: f64 = 1.0;

/// Which of the torus's two families of circles a rim is one of.
#[derive(Clone, Copy, Debug)]
enum Rim {
    /// Round the axis, at one tube angle.
    Parallel,
    /// Round the tube, at one ring angle.
    Meridian,
}

fn torus() -> FaceSurface {
    FaceSurface::Torus(ToroidalSurface::new(Point3::new(0.0, 0.0, 0.0), RING, TUBE).unwrap())
}

/// The circle `family` holds at the angle `at`, its parameter the other angle.
fn circle(family: Rim, at: f64) -> Circle3D {
    let (sin, cos) = at.sin_cos();
    let up = Vec3::new(0.0, 0.0, 1.0);
    let (center, normal, radius, reference) = match family {
        Rim::Parallel => (
            Point3::new(0.0, 0.0, TUBE * sin),
            up,
            TUBE.mul_add(cos, RING),
            Vec3::new(1.0, 0.0, 0.0),
        ),
        Rim::Meridian => {
            let out = Vec3::new(cos, sin, 0.0);
            let center = Point3::new(0.0, 0.0, 0.0) + out * RING;
            (center, out.cross(up), TUBE, out)
        }
    };
    Circle3D::new_with_ref(center, normal, radius, reference).unwrap()
}

/// How a whole rim is cut in edges.
#[derive(Clone, Copy, Debug)]
struct Cut {
    pieces: u32,
    /// The angle the first edge starts from.
    start: f64,
    /// Whether the edges are rational splines, as a revolve makes them.
    splines: bool,
}

/// The edges of one whole rim.
fn rim(topo: &mut Topology, family: Rim, at: f64, cut: Cut) -> Vec<EdgeId> {
    let circle = circle(family, at);
    let angle = |k: u32| TAU.mul_add(f64::from(k) / f64::from(cut.pieces), cut.start);
    let corners: Vec<VertexId> = (0..cut.pieces)
        .map(|k| topo.add_vertex(Vertex::new(circle.evaluate(angle(k)), 1e-7)))
        .collect();
    let next = corners.iter().cycle().skip(1);
    let ends: Vec<_> = corners.iter().copied().zip(next.copied()).collect();
    (0..cut.pieces)
        .zip(ends)
        .map(|(k, (from, to))| {
            let curve = if cut.splines {
                let arc = circle_to_nurbs(&circle, angle(k), angle(k + 1)).unwrap();
                EdgeCurve::NurbsCurve(arc)
            } else {
                EdgeCurve::Circle(circle.clone())
            };
            topo.add_edge(Edge::new(from, to, curve))
        })
        .collect()
}

/// A wire round `edges`, or back round them.
fn round(topo: &mut Topology, edges: &[EdgeId], forward: bool) -> WireId {
    let mut run: Vec<_> = edges
        .iter()
        .map(|&edge| OrientedEdge::new(edge, forward))
        .collect();
    if !forward {
        run.reverse();
    }
    topo.add_wire(Wire::new(run, true).unwrap())
}

/// The band from the rim `low` to the rim `high`, the way their angle grows.
/// A parallel runs forward with the band above it, a tube circle with the
/// band behind it.
fn band(
    topo: &mut Topology,
    family: Rim,
    low: &[EdgeId],
    high: &[EdgeId],
    outline_is_low: bool,
) -> FaceId {
    let low_forward = matches!(family, Rim::Parallel);
    let low = round(topo, low, low_forward);
    let high = round(topo, high, !low_forward);
    let (outline, hole) = if outline_is_low {
        (low, high)
    } else {
        (high, low)
    };
    topo.add_face(Face::new(outline, vec![hole], torus()))
}

/// The area of the torus between ring angles `u` and tube angles `v`.
fn area(u: (f64, f64), v: (f64, f64)) -> f64 {
    TUBE * (u.1 - u.0) * RING.mul_add(v.1 - v.0, TUBE * (v.1.sin() - v.0.sin()))
}

fn band_area(family: Rim, from: f64, to: f64) -> f64 {
    match family {
        Rim::Parallel => area((0.0, TAU), (from, to)),
        Rim::Meridian => area((from, to), (0.0, TAU)),
    }
}

/// Each band and the rest of its torus, from every pair of starts.
fn bands(family: Rim) {
    let mut wrong = Vec::new();
    for (from, to) in [(-0.5, 0.7), (0.3, 0.5), (3.0, 3.3), (1.0, 5.5), (-3.0, 3.0)] {
        for (pieces, splines) in [1, 2, 3].into_iter().zip([false; 3]).chain([(2, true)]) {
            for starts in [[0.0, 0.0], [0.4, 2.9], [PI, 5.0]] {
                let mut topo = Topology::new();
                let cuts = starts.map(|start| Cut {
                    pieces,
                    start,
                    splines,
                });
                let low = rim(&mut topo, family, from, cuts[0]);
                let high = rim(&mut topo, family, to, cuts[1]);
                let near = band_area(family, from, to);
                let whole = 4.0 * PI * PI * RING * TUBE;
                for outline_is_low in [true, false] {
                    let inside = band(&mut topo, family, &low, &high, outline_is_low);
                    let outside = band(&mut topo, family, &high, &low, outline_is_low);
                    for (face, truth) in [(inside, near), (outside, whole - near)] {
                        let read = face_area(&topo, face, 0.01).unwrap();
                        if (read - truth).abs() > 1e-9 * truth {
                            wrong.push(format!(
                                "{from}..{to}, rims cut as {cuts:?}, \
                                 outline low {outline_is_low}: {read}, not {truth}"
                            ));
                        }
                    }
                }
            }
        }
    }
    let count = wrong.len();
    assert!(wrong.is_empty(), "{count} wrong:\n{}", wrong.join("\n"));
}

#[test]
fn a_band_between_two_parallels_measures_its_area() {
    let halves = Cut {
        pieces: 2,
        start: 0.0,
        splines: false,
    };
    let mut topo = Topology::new();
    let low = rim(&mut topo, Rim::Parallel, -0.5, halves);
    let high = rim(&mut topo, Rim::Parallel, 0.7, halves);
    let face = band(&mut topo, Rim::Parallel, &low, &high, true);
    let read = face_area(&topo, face, 0.01).unwrap();
    assert!((read - 44.759_170).abs() < 1e-5, "{read}");
    bands(Rim::Parallel);
}

#[test]
fn a_band_between_two_tube_circles_measures_its_area() {
    bands(Rim::Meridian);
}

#[test]
fn a_torus_cut_in_two_bands_measures_its_skin_and_volume() {
    for family in [Rim::Parallel, Rim::Meridian] {
        for pieces in [1, 2, 3] {
            let cut = Cut {
                pieces,
                start: 0.3,
                splines: false,
            };
            let mut topo = Topology::new();
            let low = rim(&mut topo, family, -0.5, cut);
            let high = rim(&mut topo, family, 0.7, cut);
            let faces = vec![
                band(&mut topo, family, &low, &high, true),
                band(&mut topo, family, &high, &low, true),
            ];
            let shell = topo.add_shell(Shell::new(faces).unwrap());
            let solid = topo.add_solid(Solid::new(shell, vec![]));
            let label = format!("{family:?} rims in {pieces}");
            let skin = solid_surface_area(&topo, solid, 0.01).unwrap();
            let truth = 4.0 * PI * PI * RING * TUBE;
            assert!((skin - truth).abs() < 1e-9 * truth, "{label}: skin {skin}");
            let volume = solid_volume(&topo, solid, 0.01).unwrap();
            let truth = 2.0 * PI * PI * RING * TUBE * TUBE;
            assert!(
                (volume - truth).abs() < 1e-9 * truth,
                "{label}: volume {volume}, not {truth}"
            );
        }
    }
}

/// The loop round the patch between ring angles `u` and tube angles `v`,
/// the patch on its left, or on its right for a hole.
fn patch_loop(topo: &mut Topology, u: (f64, f64), v: (f64, f64), hole: bool) -> WireId {
    let FaceSurface::Torus(torus) = torus() else {
        unreachable!()
    };
    let corners = [(u.0, v.0), (u.1, v.0), (u.1, v.1), (u.0, v.1)]
        .map(|(u, v)| topo.add_vertex(Vertex::new(torus.evaluate(u, v), 1e-7)));
    let sides = [
        (Rim::Parallel, v.0, 0, 1),
        (Rim::Meridian, u.1, 1, 2),
        (Rim::Parallel, v.1, 3, 2),
        (Rim::Meridian, u.0, 0, 3),
    ];
    let mut run: Vec<_> = sides
        .into_iter()
        .zip([true, true, false, false])
        .map(|((family, at, from, to), forward)| {
            let curve = EdgeCurve::Circle(circle(family, at));
            let edge = topo.add_edge(Edge::new(corners[from], corners[to], curve));
            OrientedEdge::new(edge, forward != hole)
        })
        .collect();
    if hole {
        run.reverse();
    }
    topo.add_wire(Wire::new(run, true).unwrap())
}

#[test]
fn a_patch_with_a_window_measures_its_area_less_the_window() {
    for (u, v) in [
        ((0.3, 1.4), (-0.5, 0.7)),
        ((0.3, 5.4), (-0.5, 0.7)),
        ((0.3, 1.4), (1.0, 5.6)),
        ((-2.0, 3.0), (0.2, 4.9)),
    ] {
        let inset = |(from, to): (f64, f64)| {
            let part = |s: f64| s.mul_add(to - from, from);
            (part(0.25), part(0.6))
        };
        let mut topo = Topology::new();
        let outline = patch_loop(&mut topo, u, v, false);
        let whole = topo.add_face(Face::new(outline, vec![], torus()));
        let window = patch_loop(&mut topo, inset(u), inset(v), true);
        let cut = topo.add_face(Face::new(outline, vec![window], torus()));
        let truth = area(u, v);
        let read = face_area(&topo, whole, 0.01).unwrap();
        assert!((read - truth).abs() < 1e-9 * truth, "{read}, not {truth}");
        let truth = truth - area(inset(u), inset(v));
        let read = face_area(&topo, cut, 0.01).unwrap();
        assert!((read - truth).abs() < 1e-9 * truth, "{read}, not {truth}");
    }
}
