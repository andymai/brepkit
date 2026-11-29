//! A cone cut by a plane, written as STEP writers write it: the cut's edge is
//! a `HYPERBOLA` (a plane parallel to the axis) or a `PARABOLA` (parallel to a
//! generator). These curves run without end; an edge holds the arc between
//! its vertices. The reader refused both entities, so every body cut so
//! could not be read.
//!
//! The cone: base radius `R` on z = 0, apex at z = `H`. Each slice has three
//! faces (the cone, the base and the cut plane) on three edges between the
//! two vertices where the cut meets the base circle: the conic, the chord
//! across the base, and the base arc.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_algo::FaceClass;
use brepkit_algo::classifier::classify_analytic;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::surfaces::ConicalSurface;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::{make_box, make_cone, make_cylinder};
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeCurve;
use brepkit_topology::explorer::{solid_edges, solid_faces, solid_vertices};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;
use std::f64::consts::PI;
use std::fmt::Write;

const R: f64 = 10.0;
const H: f64 = 20.0;

/// A slice: `conic` is the cut's curve record (on placement `#46`, the
/// `conic_frame`), `cut_frame` the cut plane's placement (its normal out of
/// the slice), and `v1`, `v2` the cut's ends on the base circle.
struct Slice<'a> {
    conic: &'a str,
    conic_frame: ([f64; 3], [f64; 3], [f64; 3]),
    cut_frame: ([f64; 3], [f64; 3], [f64; 3]),
    v1: [f64; 3],
    v2: [f64; 3],
    /// The base arc runs from `v1` to `v2` counter-clockwise about +z
    /// (`true`), or from `v2` to `v1`.
    arc_from_v1: bool,
    /// (cut: conic, chord), (base: chord, arc), (cone: arc, conic).
    senses: [[bool; 2]; 3],
    /// The cone's and the base circle's reference direction: their seam,
    /// which a file keeps off the face.
    seam: [f64; 3],
}

fn p(v: [f64; 3]) -> String {
    format!("({:.15},{:.15},{:.15})", v[0], v[1], v[2])
}

fn tf(b: bool) -> &'static str {
    if b { ".T." } else { ".F." }
}

fn file(s: &Slice<'_>) -> String {
    let mut out = String::new();
    let mut put = |k: u64, record: String| {
        writeln!(out, "#{k} = {record};").unwrap();
    };
    put(1, "MANIFOLD_SOLID_BREP('',#2)".into());
    put(2, "CLOSED_SHELL('',(#3,#4,#5))".into());
    // The cut plane: the conic, then the chord.
    put(3, "ADVANCED_FACE('',(#10),#40,.T.)".into());
    put(10, "FACE_OUTER_BOUND('',#11,.T.)".into());
    let [cut, base, cone] = s.senses;
    put(11, "EDGE_LOOP('',(#13,#12))".into());
    put(13, format!("ORIENTED_EDGE('',*,*,#50,{})", tf(cut[0])));
    put(12, format!("ORIENTED_EDGE('',*,*,#51,{})", tf(cut[1])));
    // The base: the chord, then the arc.
    put(4, "ADVANCED_FACE('',(#20),#42,.T.)".into());
    put(20, "FACE_OUTER_BOUND('',#21,.T.)".into());
    put(21, "EDGE_LOOP('',(#22,#23))".into());
    put(22, format!("ORIENTED_EDGE('',*,*,#51,{})", tf(base[0])));
    put(23, format!("ORIENTED_EDGE('',*,*,#52,{})", tf(base[1])));
    // The cone: the arc, then the conic.
    put(5, "ADVANCED_FACE('',(#30),#44,.T.)".into());
    put(30, "FACE_OUTER_BOUND('',#31,.T.)".into());
    put(31, "EDGE_LOOP('',(#32,#33))".into());
    put(32, format!("ORIENTED_EDGE('',*,*,#52,{})", tf(cone[0])));
    put(33, format!("ORIENTED_EDGE('',*,*,#50,{})", tf(cone[1])));
    // Surfaces.
    put(40, "PLANE('',#41)".into());
    let (o, z, x) = s.cut_frame;
    put(41, "AXIS2_PLACEMENT_3D('',#71,#81,#82)".into());
    put(71, format!("CARTESIAN_POINT('',{})", p(o)));
    put(81, format!("DIRECTION('',{})", p(z)));
    put(82, format!("DIRECTION('',{})", p(x)));
    put(42, "PLANE('',#43)".into());
    put(43, "AXIS2_PLACEMENT_3D('',#70,#83,#84)".into());
    // A cone narrowing up, its radius R on its placement, opening down.
    put(
        44,
        format!("CONICAL_SURFACE('',#45,{R:.1},{:.15})", (R / H).atan()),
    );
    put(45, "AXIS2_PLACEMENT_3D('',#70,#83,#89)".into());
    put(89, format!("DIRECTION('',{})", p(s.seam)));
    let (o, z, x) = s.conic_frame;
    put(46, "AXIS2_PLACEMENT_3D('',#72,#85,#86)".into());
    put(72, format!("CARTESIAN_POINT('',{})", p(o)));
    put(85, format!("DIRECTION('',{})", p(z)));
    put(86, format!("DIRECTION('',{})", p(x)));
    put(47, "AXIS2_PLACEMENT_3D('',#70,#87,#89)".into());
    // Edges: the conic v1 -> v2, the chord v2 -> v1, the base arc.
    put(50, "EDGE_CURVE('',#53,#54,#60,.T.)".into());
    put(51, "EDGE_CURVE('',#54,#53,#61,.T.)".into());
    let (a, b) = if s.arc_from_v1 { (53, 54) } else { (54, 53) };
    put(52, format!("EDGE_CURVE('',#{a},#{b},#62,.T.)"));
    put(53, "VERTEX_POINT('',#73)".into());
    put(54, "VERTEX_POINT('',#74)".into());
    put(73, format!("CARTESIAN_POINT('',{})", p(s.v1)));
    put(74, format!("CARTESIAN_POINT('',{})", p(s.v2)));
    put(60, s.conic.to_owned());
    let chord = [s.v1[0] - s.v2[0], s.v1[1] - s.v2[1], s.v1[2] - s.v2[2]];
    let len = (chord[0].powi(2) + chord[1].powi(2) + chord[2].powi(2)).sqrt();
    put(61, "LINE('',#74,#63)".into());
    put(63, format!("VECTOR('',#88,{len:.15})"));
    put(
        88,
        format!(
            "DIRECTION('',{})",
            p([chord[0] / len, chord[1] / len, chord[2] / len])
        ),
    );
    put(62, format!("CIRCLE('',#47,{R:.1})"));
    put(70, "CARTESIAN_POINT('',(0.,0.,0.))".into());
    put(83, "DIRECTION('',(0.,0.,-1.))".into());
    put(84, "DIRECTION('',(1.,0.,0.))".into());
    put(87, "DIRECTION('',(0.,0.,1.))".into());
    format!("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n{out}ENDSEC;\nEND-ISO-10303-21;\n")
}

/// The slice x >= `D`: its cut, on the plane x = `D`, is the hyperbola
/// `(D, 0, H) + a cosh t (0, 0, -1) + D sinh t (0, 1, 0)`, a = D H / R.
const D: f64 = 4.0;

fn hyperbola_slice() -> String {
    let a = D * H / R;
    let y = (R * R - D * D).sqrt();
    file(&Slice {
        conic: &format!("HYPERBOLA('',#46,{a:.15},{D:.15})"),
        conic_frame: ([D, 0.0, H], [1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
        cut_frame: ([D, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        v1: [D, -y, 0.0],
        v2: [D, y, 0.0],
        arc_from_v1: true,
        senses: [[true, true], [false, false], [true, false]],
        seam: [-1.0, 0.0, 0.0],
    })
}

/// The slice 2x + z <= `C`: its cut is the parabola with vertex
/// (-2.5, 0, 15) whose axis runs down the plane, (1, 0, -2) / sqrt 5, of
/// focal distance sqrt 5 / 2.
const C: f64 = 10.0;

fn parabola_slice() -> String {
    let s5 = 5.0_f64.sqrt();
    let f = s5 / 2.0;
    let y = 75.0_f64.sqrt();
    file(&Slice {
        conic: &format!("PARABOLA('',#46,{f:.15})"),
        conic_frame: (
            [-2.5, 0.0, 15.0],
            [2.0 / s5, 0.0, 1.0 / s5],
            [1.0 / s5, 0.0, -2.0 / s5],
        ),
        cut_frame: ([5.0, 0.0, 0.0], [2.0 / s5, 0.0, 1.0 / s5], [0.0, 1.0, 0.0]),
        v1: [5.0, -y, 0.0],
        v2: [5.0, y, 0.0],
        arc_from_v1: false,
        senses: [[false, false], [true, false], [true, true]],
        seam: [1.0, 0.0, 0.0],
    })
}

/// Simpson's rule over `[a, b]`.
fn integrate(f: impl Fn(f64) -> f64, a: f64, b: f64) -> f64 {
    let n = 200_000;
    let h = (b - a) / f64::from(n);
    let mut sum = f(a) + f(b);
    for k in 1..n {
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + h * f64::from(k));
    }
    sum * h / 3.0
}

/// The area of the disc of radius `r` beyond the chord x = `d`.
fn segment(r: f64, d: f64) -> f64 {
    if d >= r {
        0.0
    } else if d <= -r {
        PI * r * r
    } else {
        r * r * (d / r).acos() - d * (r * r - d * d).sqrt()
    }
}

fn radius(z: f64) -> f64 {
    R * (1.0 - z / H)
}

/// The hyperbola slice's volume from the base up to `top`.
fn hyperbola_volume(top: f64) -> f64 {
    integrate(|z| segment(radius(z), D), 0.0, top)
}

/// The parabola slice's volume from the base up to `top`.
fn parabola_volume(top: f64) -> f64 {
    integrate(
        |z| {
            let r = radius(z);
            PI * r * r - segment(r, (C - z) / 2.0)
        },
        0.0,
        top,
    )
}

fn read(text: &str, topo: &mut Topology) -> SolidId {
    let solids = brepkit_io::step::read_step(text, topo).unwrap();
    assert_eq!(solids.len(), 1);
    solids[0]
}

fn check(topo: &Topology, solid: SolidId, want: f64, what: &str) {
    let report = validate_solid(topo, solid).unwrap();
    assert!(report.is_valid(), "{what}: {:?}", report.issues);
    let volume = solid_volume(topo, solid, 0.001).unwrap();
    assert!(
        (volume - want).abs() < 1e-6 * want,
        "{what}: volume {volume}, want {want}"
    );
    let mesh = tessellate_solid(topo, solid, 0.05).unwrap();
    assert!(is_watertight(&mesh), "{what}: open mesh");
}

/// Cuts a blind pocket 2 deep and of radius 1 up through the base at
/// (`x`, 0), clear of the conic.
fn pocket(topo: &mut Topology, solid: SolidId, x: f64, what: &str) -> SolidId {
    let rod = make_cylinder(topo, 1.0, 3.0).unwrap();
    transform_solid(topo, rod, &Mat4::translation(x, 0.0, -1.0)).unwrap();
    let before = mesh_fallback_count();
    let cut = boolean(topo, BooleanOp::Cut, solid, rod).unwrap();
    assert_eq!(mesh_fallback_count(), before, "{what}: mesh fallback");
    cut
}

const POCKET: f64 = 2.0 * PI;

#[test]
fn a_cone_cut_along_its_axis_reads_its_hyperbola() {
    let mut topo = Topology::new();
    let slice = read(&hyperbola_slice(), &mut topo);
    check(&topo, slice, hyperbola_volume(H * (1.0 - D / R)), "slice");
    let cut = pocket(&mut topo, slice, 7.0, "hyperbola");
    check(
        &topo,
        cut,
        hyperbola_volume(H * (1.0 - D / R)) - POCKET,
        "pocketed slice",
    );
}

#[test]
fn a_cone_cut_along_a_generator_reads_its_parabola() {
    let mut topo = Topology::new();
    let slice = read(&parabola_slice(), &mut topo);
    check(&topo, slice, parabola_volume(15.0), "slice");
    let cut = pocket(&mut topo, slice, -5.0, "parabola");
    check(&topo, cut, parabola_volume(15.0) - POCKET, "pocketed slice");
}

/// [`hyperbola_slice`] with its hyperbola placed by the reference direction
/// `x`, and its second vertex at `v2`.
fn hyperbola_slice_with(x: [f64; 3], v2: [f64; 3]) -> String {
    let a = D * H / R;
    let y = (R * R - D * D).sqrt();
    file(&Slice {
        conic: &format!("HYPERBOLA('',#46,{a:.15},{D:.15})"),
        conic_frame: ([D, 0.0, H], [1.0, 0.0, 0.0], x),
        cut_frame: ([D, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),
        v1: [D, -y, 0.0],
        v2,
        arc_from_v1: true,
        senses: [[true, true], [false, false], [true, false]],
        seam: [-1.0, 0.0, 0.0],
    })
}

/// [`parabola_slice`] with its parabola placed by the reference direction
/// `x`, and its first vertex at `v1`.
fn parabola_slice_with(x: [f64; 3], v1: [f64; 3]) -> String {
    let s5 = 5.0_f64.sqrt();
    let f = s5 / 2.0;
    let y = 75.0_f64.sqrt();
    file(&Slice {
        conic: &format!("PARABOLA('',#46,{f:.15})"),
        conic_frame: ([-2.5, 0.0, 15.0], [2.0 / s5, 0.0, 1.0 / s5], x),
        cut_frame: ([5.0, 0.0, 0.0], [2.0 / s5, 0.0, 1.0 / s5], [0.0, 1.0, 0.0]),
        v1,
        v2: [5.0, y, 0.0],
        arc_from_v1: false,
        senses: [[false, false], [true, false], [true, true]],
        seam: [1.0, 0.0, 0.0],
    })
}

/// A placement's reference direction need be neither of unit length nor
/// square to its axis: the conic's frame is that direction squared to the
/// axis and made unit, as an ellipse's is.
#[test]
fn a_conic_placed_by_a_loose_reference_direction_reads_its_arc() {
    let y = (R * R - D * D).sqrt();
    for x in [[0.0, 0.0, -2.0], [0.5, 0.0, -1.0]] {
        let mut topo = Topology::new();
        let slice = read(&hyperbola_slice_with(x, [D, y, 0.0]), &mut topo);
        check(
            &topo,
            slice,
            hyperbola_volume(H * (1.0 - D / R)),
            &format!("hyperbola placed by {x:?}"),
        );
    }
    let s5 = 5.0_f64.sqrt();
    let y = 75.0_f64.sqrt();
    for x in [[3.0 / s5, 0.0, -6.0 / s5], [2.4 / s5, 0.0, -1.3 / s5]] {
        let mut topo = Topology::new();
        let slice = read(&parabola_slice_with(x, [5.0, -y, 0.0]), &mut topo);
        check(
            &topo,
            slice,
            parabola_volume(15.0),
            &format!("parabola placed by {x:?}"),
        );
    }
}

/// An edge with a vertex off its conic, on the hyperbola's other branch or
/// beside the parabola, is refused rather than read as an arc that misses
/// the vertex.
#[test]
fn a_conic_edge_with_a_vertex_off_its_curve_is_refused() {
    let y = (R * R - D * D).sqrt();
    let a = D * H / R;
    assert!(((H / a).powi(2) - (y / D).powi(2) - 1.0).abs() < 1e-9);
    let other_branch = hyperbola_slice_with([0.0, 0.0, -1.0], [D, y, 2.0 * H]);
    let s5 = 5.0_f64.sqrt();
    let y = 75.0_f64.sqrt();
    let beside = parabola_slice_with([1.0 / s5, 0.0, -2.0 / s5], [5.0, -y, 1.0]);
    for (text, what) in [(other_branch, "HYPERBOLA"), (beside, "PARABOLA")] {
        let mut topo = Topology::new();
        let err = brepkit_io::step::read_step(&text, &mut topo).unwrap_err();
        assert!(
            matches!(&err, brepkit_io::IoError::ParseError { reason } if reason.contains(what)),
            "{what}: {err:?}"
        );
    }
}

/// A cone narrowing up to its apex at z = 15, of radius 10 on z = 0, kept
/// above the plane z = 0.2 x, its apex vertex moved `nudge` up past its
/// surface's apex. With `flip` the cone face's surface carries its axis up
/// instead of down: the same cone.
fn slanted_cone(topo: &mut Topology, nudge: f64, flip: bool) -> SolidId {
    let cone = make_cone(topo, 40.0 / 3.0, 0.0, 20.0).unwrap();
    transform_solid(topo, cone, &Mat4::translation(0.0, 0.0, -5.0)).unwrap();
    let above = make_box(topo, 100.0, 100.0, 50.0).unwrap();
    let tilt = Mat4::rotation_y(-(0.2_f64.atan())) * Mat4::translation(-50.0, -50.0, 0.0);
    transform_solid(topo, above, &tilt).unwrap();
    let solid = boolean(topo, BooleanOp::Intersect, cone, above).unwrap();
    let apex = Point3::new(0.0, 0.0, 15.0);
    let mut cones = 0;
    for f in solid_faces(topo, solid).unwrap() {
        let FaceSurface::Cone(c) = topo.face(f).unwrap().surface().clone() else {
            continue;
        };
        assert!((c.apex() - apex).length() < 1e-12);
        cones += 1;
        if flip {
            let turned = ConicalSurface::new(c.apex(), -c.axis(), c.half_angle()).unwrap();
            topo.face_mut(f)
                .unwrap()
                .set_surface(FaceSurface::Cone(turned));
        }
    }
    assert_eq!(cones, 1);
    let tips: Vec<_> = solid_vertices(topo, solid)
        .unwrap()
        .into_iter()
        .filter(|&v| (topo.vertex(v).unwrap().point() - apex).length() < 1e-9)
        .collect();
    assert_eq!(tips.len(), 1);
    topo.vertex_mut(tips[0])
        .unwrap()
        .set_point(apex + Vec3::new(0.0, 0.0, nudge));
    solid
}

/// A pointed cone's heights from its apex along its axis start a hair below
/// zero when its apex vertex lies past the surface's apex (1e-12 here). Its
/// radius must still follow the cone: 5 below the apex the cone's radius is
/// 10/3, so a point 3.38 off the axis there lies outside, one 10/3 off on
/// it and one 3 off inside, whichever way the surface's axis runs.
#[test]
fn a_cone_whose_apex_vertex_lies_past_its_apex_reads_its_radius() {
    for flip in [false, true] {
        for nudge in [0.0, 1e-12] {
            let mut topo = Topology::new();
            let cone = slanted_cone(&mut topo, nudge, flip);
            let read = |r: f64| classify_analytic(&topo, cone, Point3::new(r, 0.0, 10.0));
            let what = format!("flip {flip}, apex {nudge:e} past");
            assert_eq!(read(3.38), Some(FaceClass::Outside), "{what}");
            assert_eq!(read(10.0 / 3.0), Some(FaceClass::On), "{what}");
            assert_eq!(read(3.0), Some(FaceClass::Inside), "{what}");
        }
    }
}

/// The parabola slice with its parabola run unevenly: weights 1, 1e6 and
/// 1e12 give the same curve with nearly all of its parameter by one end,
/// so samples spaced evenly in its parameter miss its crown. The cone's
/// range must still reach the crown: a point of the slice just below it
/// reads inside.
#[test]
fn a_cone_bounded_by_an_unevenly_run_parabola_reaches_its_crown() {
    let mut topo = Topology::new();
    let slice = read(&parabola_slice(), &mut topo);
    let below_crown = Point3::new(-2.5, 0.0, 14.0);
    assert_eq!(
        classify_analytic(&topo, slice, below_crown),
        Some(FaceClass::Inside)
    );
    let mut parabolas = 0;
    for e in solid_edges(&topo, slice).unwrap() {
        let EdgeCurve::NurbsCurve(c) = topo.edge(e).unwrap().curve().clone() else {
            continue;
        };
        assert_eq!(c.weights(), [1.0; 3]);
        let uneven = NurbsCurve::new(
            2,
            c.knots().to_vec(),
            c.control_points().to_vec(),
            vec![1.0, 1e6, 1e12],
        )
        .unwrap();
        for k in 0..=16 {
            let p = uneven.evaluate(f64::from(k) / 16.0);
            let foot =
                brepkit_math::nurbs::projection::project_point_to_curve(&c, p, 1e-12).unwrap();
            assert!(foot.distance < 1e-9, "{p:?} off the parabola");
        }
        topo.edge_mut(e)
            .unwrap()
            .set_curve(EdgeCurve::NurbsCurve(uneven));
        parabolas += 1;
    }
    assert_eq!(parabolas, 1);
    assert_eq!(
        classify_analytic(&topo, slice, below_crown),
        Some(FaceClass::Inside)
    );
}
