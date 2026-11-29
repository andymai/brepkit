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

use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean, mesh_fallback_count};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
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
