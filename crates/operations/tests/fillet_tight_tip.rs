//! A slab whose outline is an ellipse, its rims rounded at a radius past
//! the ellipse's tightest bend, `b^2 / a` at the ends of its major axis.
//!
//! No ball rolls round those ends: the round's contact on the cap, the
//! outline inset by the radius, runs backwards there and crosses itself.
//! The round carries on round each end and is cut off where it folds back
//! over itself, along a crease from the crossing on the cap down to where
//! the fold ends.
//!
//! The removed volume is the round's section, `r^2 (1 - pi / 4)`, swept
//! along the path of its centroid, `c` in from the wall: the outline less
//! `c` times its turning. That holds past the folds too, to within
//! `1e-4 r^3` a rim.
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::f64::consts::PI;

use brepkit_blend::fillet_builder::FilletBuilder;
use brepkit_blend::radius_law::RadiusLaw;
use brepkit_check::classify::{ClassifyOptions, PointClassification, classify_point};
use brepkit_geometry::convert::ellipse_to_nurbs;
use brepkit_math::curves::Ellipse3D;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::nurbs::surface::NurbsSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::primitives::make_box;
use brepkit_operations::tessellate::{is_watertight, tessellate, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::{Edge, EdgeCurve, EdgeId};
use brepkit_topology::explorer::{solid_edges, solid_entity_counts, solid_faces};
use brepkit_topology::face::{Face, FaceSurface};
use brepkit_topology::shell::Shell;
use brepkit_topology::solid::{Solid, SolidId};
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

const SEMI_MAJOR: f64 = 8.0;
const SEMI_MINOR: f64 = 5.0;
const HEIGHT: f64 = 8.0;

/// The outline in `z = 0`, starting `start` round from the major axis.
fn outline(start: f64) -> NurbsCurve {
    let ellipse = Ellipse3D::new(
        Point3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, 1.0),
        SEMI_MAJOR,
        SEMI_MINOR,
    )
    .unwrap();
    ellipse_to_nurbs(&ellipse, start, start + 2.0 * PI).unwrap()
}

/// The outline's length, summed from fine chords.
fn length(spline: &NurbsCurve) -> f64 {
    let (u0, u1) = spline.domain();
    let n: u32 = 200_000;
    let at = |k: u32| spline.evaluate((u1 - u0).mul_add(f64::from(k) / f64::from(n), u0));
    (0..n).map(|k| (at(k + 1) - at(k)).length()).sum()
}

/// The slab: the outline's disc `HEIGHT` thick, its wall one B-spline face
/// ruled between the outline and its copy `HEIGHT` up.
fn slab(topo: &mut Topology, spline: &NurbsCurve) -> SolidId {
    let up = Vec3::new(0.0, 0.0, HEIGHT);
    let lifted = NurbsCurve::new(
        spline.degree(),
        spline.knots().to_vec(),
        spline.control_points().iter().map(|&p| p + up).collect(),
        spline.weights().to_vec(),
    )
    .unwrap();
    let wall_surface = NurbsSurface::new(
        spline.degree(),
        1,
        spline.knots().to_vec(),
        vec![0.0, 0.0, 1.0, 1.0],
        spline
            .control_points()
            .iter()
            .map(|&p| vec![p, p + up])
            .collect(),
        spline.weights().iter().map(|&w| vec![w, w]).collect(),
    )
    .unwrap();
    let start = spline.evaluate(spline.domain().0);
    let vb = topo.add_vertex(Vertex::new(start, 1e-7));
    let vt = topo.add_vertex(Vertex::new(start + up, 1e-7));
    let bottom = topo.add_edge(Edge::new(vb, vb, EdgeCurve::NurbsCurve(spline.clone())));
    let top = topo.add_edge(Edge::new(vt, vt, EdgeCurve::NurbsCurve(lifted)));
    let seam = topo.add_edge(Edge::new(vb, vt, EdgeCurve::Line));
    let wire = |topo: &mut Topology, edges: &[(EdgeId, bool)]| {
        let edges = edges
            .iter()
            .map(|&(e, forward)| OrientedEdge::new(e, forward))
            .collect();
        topo.add_wire(Wire::new(edges, true).unwrap())
    };
    let wall_wire = wire(
        topo,
        &[(bottom, true), (seam, true), (top, false), (seam, false)],
    );
    let wall = topo.add_face(Face::new(
        wall_wire,
        vec![],
        FaceSurface::Nurbs(wall_surface),
    ));
    let floor_wire = wire(topo, &[(bottom, false)]);
    let floor = topo.add_face(Face::new(
        floor_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, -1.0),
            d: 0.0,
        },
    ));
    let lid_wire = wire(topo, &[(top, true)]);
    let lid = topo.add_face(Face::new(
        lid_wire,
        vec![],
        FaceSurface::Plane {
            normal: Vec3::new(0.0, 0.0, 1.0),
            d: HEIGHT,
        },
    ));
    let shell = topo.add_shell(Shell::new(vec![wall, floor, lid]).unwrap());
    topo.add_solid(Solid::new(shell, vec![]))
}

/// The slab's closed rim at height `z`.
fn rim_at(topo: &Topology, solid: SolidId, z: f64) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .find(|&e| {
            let edge = topo.edge(e).unwrap();
            edge.start() == edge.end()
                && (topo.vertex(edge.start()).unwrap().point().z() - z).abs() < 1e-9
        })
        .expect("a closed rim at that height")
}

/// Rounds the slab's rims at `zs` at radius `r`, and checks the result.
fn assert_tight_tips_round(zs: &[f64], r: f64) {
    // The wall's seam at the end of the minor axis, on the round.
    let spline = outline(PI / 2.0);
    assert!(r > SEMI_MINOR * SEMI_MINOR / SEMI_MAJOR);
    let mut topo = Topology::new();
    let solid = slab(&mut topo, &spline);
    let edges: Vec<EdgeId> = zs.iter().map(|&z| rim_at(&topo, solid, z)).collect();
    let before = solid_volume(&topo, solid, 1e-3).unwrap();
    let result = fillet_v2(&mut topo, solid, &edges, r).unwrap();
    assert!(
        result.failed.is_empty(),
        "r {r}, rims {zs:?}: {:?}",
        result.failed
    );
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "r {r}, rims {zs:?}: {:?}", report.issues);
    let mesh = tessellate_solid(&topo, result.solid, 0.01).unwrap();
    assert!(
        is_watertight(&mesh),
        "r {r}, rims {zs:?}: mesh not watertight"
    );
    // The floor, the lid and the wall, and for each rim the round in two
    // between the ends and two faces round each end, meeting at its crease.
    let faces = solid_faces(&topo, result.solid).unwrap().len();
    assert_eq!(faces, 3 + 6 * zs.len(), "r {r}, rims {zs:?}");

    let c = r * 3.0f64.mul_add(-PI, 10.0) / (3.0 * (4.0 - PI));
    #[allow(clippy::cast_precision_loss)]
    let removed =
        zs.len() as f64 * r * r * (1.0 - PI / 4.0) * 2.0f64.mul_add(-PI * c, length(&spline));
    let lost = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
    #[allow(clippy::cast_precision_loss)]
    // The bands' volume is read from their mesh, to about 1e-3 r^3 a rim.
    let allowance = zs.len() as f64 * r * r * r * 1e-3;
    assert!(
        (lost - removed).abs() <= allowance,
        "r {r}, rims {zs:?}: lost {lost}, the smooth round {removed}, allowed {allowance}"
    );
}

#[test]
fn a_round_past_the_outline_s_tightest_bend_folds_off_at_the_tips() {
    for r in [3.25, 3.5] {
        assert_tight_tips_round(&[HEIGHT], r);
        assert_tight_tips_round(&[0.0, HEIGHT], r);
    }
}

#[test]
fn a_tip_across_the_wall_s_seam_is_refused() {
    // The wall's seam at the end of the major axis, on a tip.
    let spline = outline(0.0);
    let mut topo = Topology::new();
    let solid = slab(&mut topo, &spline);
    let rim = rim_at(&topo, solid, HEIGHT);
    match fillet_v2(&mut topo, solid, &[rim], 3.5) {
        Err(_) => {}
        Ok(result) => assert!(!result.failed.is_empty(), "rounded a tip across the seam"),
    }
}

#[test]
fn a_rim_rounded_past_its_tightest_bend_is_reported_as_the_rim_picked() {
    let spline = outline(PI / 2.0);
    for zs in [&[HEIGHT][..], &[0.0, HEIGHT]] {
        let mut topo = Topology::new();
        let solid = slab(&mut topo, &spline);
        let edges: Vec<EdgeId> = zs.iter().map(|&z| rim_at(&topo, solid, z)).collect();
        let result = fillet_v2(&mut topo, solid, &edges, 3.5).unwrap();
        assert!(result.failed.is_empty(), "rims {zs:?}: {:?}", result.failed);
        assert_eq!(result.succeeded, edges, "rims {zs:?}");
        assert!(!result.is_partial, "rims {zs:?}");
    }
}

/// A closed cubic B-spline in `z = 0`, smooth all round, on an egg 13 long
/// along x and 10 across, which it starts at the top of: it bends to about
/// 2.6 at its end out along x and to about 3.8 at the other.
fn smooth_egg() -> NurbsCurve {
    let n = 24_u32;
    let q: Vec<Point3> = (0..n)
        .map(|k| {
            let t = 2.0f64.mul_add(PI * f64::from(k) / f64::from(n), PI / 2.0);
            Point3::new(
                1.5f64.mul_add(t.cos() * t.cos(), 6.5 * t.cos()),
                5.0 * t.sin(),
                0.0,
            )
        })
        .collect();
    let mut points = q.clone();
    points.extend_from_slice(&q[..3]);
    let knots: Vec<f64> = (0..n + 7).map(f64::from).collect();
    let periodic = NurbsCurve::new(3, knots, points, vec![1.0; q.len() + 3]).unwrap();
    let (_, tail) = curve_split(&periodic, 3.0).unwrap();
    curve_split(&tail, f64::from(n + 3)).unwrap().0
}

/// For each face of `solid`, the middle of its largest mesh triangle, `step`
/// off it either way: outside the solid on the face's outward side, inside
/// on the other.
fn assert_faces_face_out(topo: &Topology, solid: SolidId, step: f64, what: &str) {
    let options = ClassifyOptions::default();
    for face in solid_faces(topo, solid).unwrap() {
        let mesh = tessellate(topo, face, 1e-3).unwrap();
        let (middle, normal) = mesh
            .indices
            .chunks(3)
            .map(|t| {
                let [a, b, c] = [0, 1, 2].map(|k| mesh.positions[t[k] as usize]);
                (a + ((b - a) + (c - a)) * (1.0 / 3.0), (b - a).cross(c - a))
            })
            .max_by(|x, y| x.1.length().total_cmp(&y.1.length()))
            .unwrap();
        let out = normal.normalize().unwrap();
        for (point, expected) in [
            (middle + out * step, PointClassification::Outside),
            (middle - out * step, PointClassification::Inside),
        ] {
            assert_eq!(
                classify_point(topo, solid, point, &options).unwrap(),
                expected,
                "{what}: face {face:?} at {point:?}"
            );
        }
    }
}

/// One end of the egg bends tighter than the round and the other does not,
/// so each rim has one tip, and the round's two ends meet at one corner on
/// the cap. The round comes out with the cap's loop along the round's
/// contact running the same way as the round's, and the shell does not
/// close: the fillet is refused, each pick fails, and the slab is left as
/// it was.
#[test]
fn a_round_past_one_tight_end_is_refused_not_left_open() {
    let egg = smooth_egg();
    for zs in [&[HEIGHT][..], &[0.0, HEIGHT]] {
        let mut topo = Topology::new();
        let solid = slab(&mut topo, &egg);
        let counts = solid_entity_counts(&topo, solid).unwrap();
        let edges: Vec<EdgeId> = zs.iter().map(|&z| rim_at(&topo, solid, z)).collect();
        let result = fillet_v2(&mut topo, solid, &edges, 3.5).unwrap();
        assert!(
            result.succeeded.is_empty(),
            "rims {zs:?}: {:?}",
            result.succeeded
        );
        let failed: Vec<EdgeId> = result.failed.iter().map(|(e, _)| *e).collect();
        assert_eq!(failed, edges, "rims {zs:?}");
        assert!(
            result
                .failed
                .iter()
                .all(|(_, error)| error.to_string().contains("rounding a tight tip")),
            "rims {zs:?}: {:?}",
            result.failed
        );
        assert_eq!(result.solid, solid, "rims {zs:?}");
        assert_eq!(
            solid_entity_counts(&topo, solid).unwrap(),
            counts,
            "rims {zs:?}"
        );
    }
}

/// A rim picked in two sets of one call, at two radii, is refused as any
/// edge picked twice is: the pre-pass leaves it whole, so the builder sees
/// the one rim twice.
#[test]
fn a_tight_rim_picked_in_two_sets_is_refused() {
    let spline = outline(PI / 2.0);
    let mut topo = Topology::new();
    let solid = slab(&mut topo, &spline);
    let rim = rim_at(&topo, solid, HEIGHT);
    let mut builder = FilletBuilder::new(&mut topo, solid);
    builder.add_edges_with_law(&[rim], RadiusLaw::Constant(3.5));
    builder.add_edges_with_law(&[rim], RadiusLaw::Constant(3.25));
    let result = builder.build().unwrap();
    assert!(result.succeeded.is_empty(), "{:?}", result.succeeded);
    assert_eq!(result.solid, solid);
    let [(edge, error)] = &result.failed[..] else {
        panic!("{:?}", result.failed);
    };
    assert_eq!(*edge, rim);
    assert!(
        error.to_string().contains("requested more than once"),
        "{error}"
    );
}

/// Where the slab lies when it is rounded.
#[derive(Clone, Copy, Debug)]
enum Pose {
    AsBuilt,
    Moved(f64),
    Mirrored,
}

/// Rounds the rims at `zs` of the slab on `spline`, in `pose`, at radius
/// `r`, and checks that the result has `faces` faces and that each of its
/// faces faces out. The volume the round takes off, read back where the
/// slab was built, and the smooth round's.
fn round_in(
    spline: &NurbsCurve,
    zs: &[f64],
    r: f64,
    pose: Pose,
    faces: usize,
    what: &str,
) -> (f64, f64) {
    let mut topo = Topology::new();
    let built = slab(&mut topo, spline);
    let before = solid_volume(&topo, built, 1e-3).unwrap();
    let solid = match pose {
        Pose::AsBuilt => built,
        Pose::Moved(x) => {
            transform_solid(&mut topo, built, &Mat4::translation(x, 0.0, 0.0)).unwrap();
            built
        }
        Pose::Mirrored => mirror(
            &mut topo,
            built,
            Point3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
        )
        .unwrap(),
    };
    let what = format!("{what}, r {r}, rims {zs:?}, {pose:?}");
    let edges: Vec<EdgeId> = zs.iter().map(|&z| rim_at(&topo, solid, z)).collect();
    let result = fillet_v2(&mut topo, solid, &edges, r).unwrap();
    assert!(result.failed.is_empty(), "{what}: {:?}", result.failed);
    assert_eq!(result.succeeded, edges, "{what}");
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    let mesh = tessellate_solid(&topo, result.solid, 0.01).unwrap();
    assert!(is_watertight(&mesh), "{what}: mesh not watertight");
    assert_eq!(
        solid_faces(&topo, result.solid).unwrap().len(),
        faces,
        "{what}"
    );
    assert_faces_face_out(&topo, result.solid, 0.01 * r, &what);
    if let Pose::Moved(x) = pose {
        transform_solid(&mut topo, result.solid, &Mat4::translation(-x, 0.0, 0.0)).unwrap();
    }
    let c = r * 3.0f64.mul_add(-PI, 10.0) / (3.0 * (4.0 - PI));
    #[allow(clippy::cast_precision_loss)]
    let removed =
        zs.len() as f64 * r * r * (1.0 - PI / 4.0) * 2.0f64.mul_add(-PI * c, length(spline));
    let lost = before - solid_volume(&topo, result.solid, 1e-3).unwrap();
    (lost, removed)
}

/// Both rims rounded six million along x and mirrored, as where the slab was
/// built: each face faces out, and the volume taken off is the smooth
/// round's, within the allowance of the test above (the volume is read from
/// a mesh, which moving the result back by six million changes by about
/// 0.025 here). A tolerance read from how far the outline lay from the
/// origin, a millionth of it, took two of a tip's corners as one six million
/// out.
#[test]
fn a_round_past_the_tightest_bend_is_the_same_far_from_the_origin_and_mirrored() {
    let spline = outline(PI / 2.0);
    let r = 3.5;
    for pose in [Pose::AsBuilt, Pose::Moved(6.0e6), Pose::Mirrored] {
        let (lost, removed) = round_in(&spline, &[0.0, HEIGHT], r, pose, 15, "8 by 5");
        assert!(
            (lost - removed).abs() <= 2.0 * r * r * r * 1e-3,
            "{pose:?}: lost {lost}, the smooth round {removed}"
        );
    }
}

/// An ellipse's outline in `z = 0`, semi-axes `a` along x and `b` along y,
/// starting at the end of its minor axis.
fn ellipse_outline(a: f64, b: f64) -> NurbsCurve {
    let ellipse =
        Ellipse3D::new(Point3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), a, b).unwrap();
    ellipse_to_nurbs(&ellipse, PI / 2.0, 2.5 * PI).unwrap()
}

/// An 8 by 2 slab rounded at 1.25, 2.5 times its outline's tightest bend of
/// 0.5: each face round each tip faces out, as built and mirrored.
#[test]
fn a_round_far_past_the_tightest_bend_faces_out_round_its_tips() {
    let spline = ellipse_outline(8.0, 2.0);
    for zs in [&[HEIGHT][..], &[0.0, HEIGHT]] {
        for pose in [Pose::AsBuilt, Pose::Mirrored] {
            round_in(&spline, zs, 1.25, pose, 3 + 6 * zs.len(), "8 by 2");
        }
    }
}

/// The 8 by 2 slab rounded at 1.8, 3.6 times its tightest bend. The faces
/// round each tip are fitted through their sections, and their edges along
/// the crease lie about 1e-4 off them, past the 1e-5 that the builder lets a
/// walked round's sections lie off its faces: the call is refused, and the
/// slab is left as it was.
#[test]
fn a_round_whose_tip_faces_lie_off_their_edges_is_refused() {
    let spline = ellipse_outline(8.0, 2.0);
    let mut topo = Topology::new();
    let solid = slab(&mut topo, &spline);
    let counts = solid_entity_counts(&topo, solid).unwrap();
    let edges = [rim_at(&topo, solid, 0.0), rim_at(&topo, solid, HEIGHT)];
    let result = fillet_v2(&mut topo, solid, &edges, 1.8).unwrap();
    assert!(result.succeeded.is_empty(), "{:?}", result.succeeded);
    let failed: Vec<EdgeId> = result.failed.iter().map(|(e, _)| *e).collect();
    assert_eq!(failed, edges);
    assert!(
        result
            .failed
            .iter()
            .all(|(_, error)| error.to_string().contains("off its edges")),
        "{:?}",
        result.failed
    );
    assert_eq!(result.solid, solid);
    assert_eq!(solid_entity_counts(&topo, solid).unwrap(), counts);
}

/// The slab on `spline` less a box cavity at `corner` of `size`.
fn slab_with_cavity(
    topo: &mut Topology,
    spline: &NurbsCurve,
    corner: (f64, f64, f64),
    size: (f64, f64, f64),
) -> SolidId {
    let built = slab(topo, spline);
    let cube = make_box(topo, size.0, size.1, size.2).unwrap();
    transform_solid(topo, cube, &Mat4::translation(corner.0, corner.1, corner.2)).unwrap();
    // The box's faces, each facing the other way, bound the cavity.
    let box_faces = topo
        .shell(topo.solid(cube).unwrap().outer_shell())
        .unwrap()
        .faces()
        .to_vec();
    let cavity_faces = box_faces
        .into_iter()
        .map(|f| {
            let face = topo.face(f).unwrap().clone();
            let (wire, surface) = (face.outer_wire(), face.surface().clone());
            topo.add_face(if face.is_reversed() {
                Face::new(wire, vec![], surface)
            } else {
                Face::new_reversed(wire, vec![], surface)
            })
        })
        .collect();
    let cavity = topo.add_shell(Shell::new(cavity_faces).unwrap());
    let outer = topo.solid(built).unwrap().outer_shell();
    let solid = topo.add_solid(Solid::new(outer, vec![cavity]));
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    solid
}

/// An 8 by 2 slab less a box cavity just in from its tip at +x, near the
/// lid: in the material that the tip's round takes off, and past the boxes
/// round the stripes in which the builder looks for a cavity. The builder
/// left the cavity outside the rounded solid. The pick fails, and the slab
/// is left as it was.
#[test]
fn a_round_past_the_tightest_bend_is_refused_on_a_solid_with_a_cavity() {
    let spline = ellipse_outline(8.0, 2.0);
    let mut topo = Topology::new();
    let solid = slab_with_cavity(&mut topo, &spline, (7.35, -0.05, 7.5), (0.3, 0.1, 0.3));
    let counts = solid_entity_counts(&topo, solid).unwrap();
    let rim = rim_at(&topo, solid, HEIGHT);
    let mut builder = FilletBuilder::new(&mut topo, solid);
    builder.add_edges_with_law(&[rim], RadiusLaw::Constant(1.8));
    let result = builder.build().unwrap();
    assert!(result.succeeded.is_empty(), "{:?}", result.succeeded);
    let failed: Vec<EdgeId> = result.failed.iter().map(|(e, _)| *e).collect();
    assert_eq!(failed, vec![rim], "{:?}", result.failed);
    assert_eq!(result.solid, solid);
    assert_eq!(solid_entity_counts(&topo, solid).unwrap(), counts);
}
