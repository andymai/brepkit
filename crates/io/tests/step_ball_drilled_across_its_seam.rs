//! A bead read from STEP: a ball of radius 5 with a bore of radius 3 along
//! x, so that one mouth lies across the ball's seam. The ball's outline then
//! runs round that mouth, up the seam to a pole and back, and down it to the
//! other pole and back. Followed in the ball's parameters it closes about the
//! mouth, not about the rest of the ball. The bore's wall is the only
//! neighbour, and it has a seam too, so the ball told its own way round: it
//! was turned inside out, and the wall after it. (The mouths are B-spline
//! arcs, as for any opening that is not round: about a circle the reader
//! puts the ball on axes of its own.)
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::f64::consts::PI;

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::FaceSurface;

/// The bead, its two faces listed as `faces`: `#80` the ball, `#90` the wall.
fn bead(faces: &str) -> String {
    format!(
        "ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('CONFIG_CONTROL_DESIGN'));
ENDSEC;
DATA;
#1=CARTESIAN_POINT('',(0.,0.,0.));
#4=DIRECTION('',(1.,0.,0.));
#5=DIRECTION('',(0.,-1.,0.));
#6=DIRECTION('',(0.,0.,1.));
#7=DIRECTION('',(-1.,0.,0.));
#8=DIRECTION('',(0.,1.,0.));
#11=CARTESIAN_POINT('',(4.,0.,3.));
#12=CARTESIAN_POINT('',(4.,0.,-3.));
#13=CARTESIAN_POINT('',(-4.,0.,3.));
#16=CARTESIAN_POINT('',(-4.,0.,-3.));
#14=CARTESIAN_POINT('',(0.,0.,5.));
#15=CARTESIAN_POINT('',(0.,0.,-5.));
#21=VERTEX_POINT('',#11);
#22=VERTEX_POINT('',#12);
#23=VERTEX_POINT('',#13);
#26=VERTEX_POINT('',#16);
#24=VERTEX_POINT('',#14);
#25=VERTEX_POINT('',#15);
#31=AXIS2_PLACEMENT_3D('',#1,#5,#4);
#34=AXIS2_PLACEMENT_3D('',#1,#6,#4);
#35=AXIS2_PLACEMENT_3D('',#1,#4,#6);
#36=AXIS2_PLACEMENT_3D('',#1,#8,#4);
#41=CIRCLE('',#31,5.);
#100=CARTESIAN_POINT('',(4.,0.,3.));
#101=CARTESIAN_POINT('',(4.,-3.,3.));
#102=CARTESIAN_POINT('',(4.,-3.,0.));
#103=CARTESIAN_POINT('',(4.,-3.,-3.));
#104=CARTESIAN_POINT('',(4.,0.,-3.));
#42=(BOUNDED_CURVE() B_SPLINE_CURVE(2,(#100,#101,#102,#103,#104),.UNSPECIFIED.,.F.,.F.)
 B_SPLINE_CURVE_WITH_KNOTS((3,2,3),(0.,1.,2.),.UNSPECIFIED.) CURVE()
 GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1.,0.707106781186547524,1.,0.707106781186547524,1.))
 REPRESENTATION_ITEM(''));
#105=CARTESIAN_POINT('',(4.,0.,-3.));
#106=CARTESIAN_POINT('',(4.,3.,-3.));
#107=CARTESIAN_POINT('',(4.,3.,0.));
#108=CARTESIAN_POINT('',(4.,3.,3.));
#109=CARTESIAN_POINT('',(4.,0.,3.));
#43=(BOUNDED_CURVE() B_SPLINE_CURVE(2,(#105,#106,#107,#108,#109),.UNSPECIFIED.,.F.,.F.)
 B_SPLINE_CURVE_WITH_KNOTS((3,2,3),(0.,1.,2.),.UNSPECIFIED.) CURVE()
 GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1.,0.707106781186547524,1.,0.707106781186547524,1.))
 REPRESENTATION_ITEM(''));
#110=CARTESIAN_POINT('',(-4.,0.,3.));
#111=CARTESIAN_POINT('',(-4.,-3.,3.));
#112=CARTESIAN_POINT('',(-4.,-3.,0.));
#113=CARTESIAN_POINT('',(-4.,-3.,-3.));
#114=CARTESIAN_POINT('',(-4.,0.,-3.));
#47=(BOUNDED_CURVE() B_SPLINE_CURVE(2,(#110,#111,#112,#113,#114),.UNSPECIFIED.,.F.,.F.)
 B_SPLINE_CURVE_WITH_KNOTS((3,2,3),(0.,1.,2.),.UNSPECIFIED.) CURVE()
 GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1.,0.707106781186547524,1.,0.707106781186547524,1.))
 REPRESENTATION_ITEM(''));
#115=CARTESIAN_POINT('',(-4.,0.,-3.));
#116=CARTESIAN_POINT('',(-4.,3.,-3.));
#117=CARTESIAN_POINT('',(-4.,3.,0.));
#118=CARTESIAN_POINT('',(-4.,3.,3.));
#119=CARTESIAN_POINT('',(-4.,0.,3.));
#48=(BOUNDED_CURVE() B_SPLINE_CURVE(2,(#115,#116,#117,#118,#119),.UNSPECIFIED.,.F.,.F.)
 B_SPLINE_CURVE_WITH_KNOTS((3,2,3),(0.,1.,2.),.UNSPECIFIED.) CURVE()
 GEOMETRIC_REPRESENTATION_ITEM() RATIONAL_B_SPLINE_CURVE((1.,0.707106781186547524,1.,0.707106781186547524,1.))
 REPRESENTATION_ITEM(''));
#44=VECTOR('',#7,1.);
#45=LINE('',#11,#44);
#46=CIRCLE('',#36,5.);
#51=EDGE_CURVE('',#21,#24,#41,.T.);
#52=EDGE_CURVE('',#22,#25,#46,.T.);
#53=EDGE_CURVE('',#21,#22,#42,.T.);
#54=EDGE_CURVE('',#22,#21,#43,.T.);
#55=EDGE_CURVE('',#23,#26,#47,.T.);
#57=EDGE_CURVE('',#26,#23,#48,.T.);
#56=EDGE_CURVE('',#21,#23,#45,.T.);
#61=ORIENTED_EDGE('',*,*,#53,.F.);
#62=ORIENTED_EDGE('',*,*,#51,.T.);
#63=ORIENTED_EDGE('',*,*,#51,.F.);
#64=ORIENTED_EDGE('',*,*,#54,.F.);
#65=ORIENTED_EDGE('',*,*,#52,.T.);
#66=ORIENTED_EDGE('',*,*,#52,.F.);
#67=ORIENTED_EDGE('',*,*,#55,.T.);
#68=ORIENTED_EDGE('',*,*,#57,.T.);
#71=EDGE_LOOP('',(#61,#62,#63,#64,#65,#66));
#72=EDGE_LOOP('',(#67,#68));
#73=FACE_OUTER_BOUND('',#71,.T.);
#74=FACE_BOUND('',#72,.T.);
#79=SPHERICAL_SURFACE('',#34,5.);
#80=ADVANCED_FACE('',(#73,#74),#79,.T.);
#81=ORIENTED_EDGE('',*,*,#53,.T.);
#82=ORIENTED_EDGE('',*,*,#54,.T.);
#83=ORIENTED_EDGE('',*,*,#56,.T.);
#84=ORIENTED_EDGE('',*,*,#57,.F.);
#88=ORIENTED_EDGE('',*,*,#55,.F.);
#85=ORIENTED_EDGE('',*,*,#56,.F.);
#86=EDGE_LOOP('',(#81,#82,#83,#84,#88,#85));
#87=FACE_OUTER_BOUND('',#86,.T.);
#89=CYLINDRICAL_SURFACE('',#35,3.);
#90=ADVANCED_FACE('',(#87),#89,.F.);
#91=CLOSED_SHELL('',({faces}));
#92=MANIFOLD_SOLID_BREP('',#91);
ENDSEC;
END-ISO-10303-21;
"
    )
}

#[test]
fn a_ball_drilled_across_its_seam_reads_the_right_way_out() {
    // A bead's volume is that of a ball as wide as its bore is long.
    let want = 4.0 / 3.0 * PI * 64.0;
    let poses = [
        ("as written", Mat4::identity()),
        (
            "turned",
            Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4) * Mat4::translation(3.0, -2.0, 5.0),
        ),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    for faces in ["#80,#90", "#90,#80"] {
        for (name, pose) in &poses {
            let mut topo = Topology::new();
            let solid = read_step(&bead(faces), &mut topo).unwrap()[0];
            transform_solid(&mut topo, solid, pose).unwrap();
            let report = validate_solid(&topo, solid).unwrap();
            assert!(report.is_valid(), "{faces} {name}: {:?}", report.issues);
            let volume = solid_volume(&topo, solid, 1e-3).unwrap();
            assert!(
                (volume - want).abs() < 1e-3 * want,
                "{faces} {name}: volume {volume}, not {want}"
            );
            let at = |x: f64, y: f64, z: f64| {
                let p = pose.mul_point(Point3::new(x, y, z));
                classify_point(&topo, solid, p, 1e-3, 1e-6).unwrap()
            };
            assert_eq!(at(0.1, 0.2, 4.0), PointClassification::Inside);
            assert_eq!(at(0.1, 0.2, 0.3), PointClassification::Outside);
        }
    }
}

/// The ball's hole at x = -4 runs clockwise seen from outside the ball, that
/// is anticlockwise about +x, and the wall's use of that rim the other way.
#[test]
fn the_loops_run_as_the_file_has_them() {
    for faces in ["#80,#90", "#90,#80"] {
        let mut topo = Topology::new();
        let solid = read_step(&bead(faces), &mut topo).unwrap()[0];
        for id in solid_faces(&topo, solid).unwrap() {
            let face = topo.face(id).unwrap();
            let ball = matches!(face.surface(), FaceSurface::Sphere(_));
            let wires =
                std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied());
            let mut read = 0;
            for wire in wires {
                for oe in topo.wire(wire).unwrap().edges() {
                    let edge = topo.edge(oe.edge()).unwrap();
                    let [start, end] =
                        [edge.start(), edge.end()].map(|v| topo.vertex(v).unwrap().point());
                    if (start.x() + 4.0).abs() > 1e-9 || (end.x() + 4.0).abs() > 1e-9 {
                        continue;
                    }
                    let (t0, t1) = edge.curve().domain_with_endpoints(start, end);
                    let middle = edge
                        .curve()
                        .evaluate_with_endpoints(0.5 * (t0 + t1), start, end);
                    let centre = Point3::new(-4.0, 0.0, 0.0);
                    let turn = (start - centre).cross(middle - centre).x();
                    let forward = oe.is_forward() != face.is_reversed();
                    let about_x = (turn > 0.0) == forward;
                    assert_eq!(about_x, ball, "{faces}: {}", face.surface().type_tag());
                    read += 1;
                }
            }
            assert_eq!(read, 2, "{faces}: the rim's two arcs on each face");
        }
    }
}

#[test]
fn a_box_cuts_the_bead_in_two() {
    for faces in ["#80,#90", "#90,#80"] {
        for op in [BooleanOp::Cut, BooleanOp::Intersect] {
            let mut topo = Topology::new();
            let solid = read_step(&bead(faces), &mut topo).unwrap()[0];
            let block = make_box(&mut topo, 12.0, 12.0, 12.0).unwrap();
            transform_solid(&mut topo, block, &Mat4::translation(-12.5, -6.0, -6.0)).unwrap();
            let part = boolean(&mut topo, op, solid, block).unwrap();
            // The bead's cross-section at x is a ring, pi (16 - x^2) in area.
            let left = PI * (16.0 * 3.5 - (64.0 - 0.125) / 3.0);
            let want = if op == BooleanOp::Intersect {
                left
            } else {
                4.0 / 3.0 * PI * 64.0 - left
            };
            let volume = solid_volume(&topo, part, 1e-3).unwrap();
            assert!(
                (volume - want).abs() < 1e-3 * want,
                "{faces} {op:?}: {volume}, not {want}"
            );
        }
    }
}
