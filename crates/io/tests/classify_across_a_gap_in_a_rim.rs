//! A file can end two edges of a rim on a vertex each, a little apart. A ray
//! that runs out through the gap still has to count the rim.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fmt::Write;

use brepkit_check::classify::face_contains_each;
use brepkit_io::step::{read_step, write_step};
use brepkit_math::frame::Frame3;
use brepkit_math::mat::Mat4;
use brepkit_math::nurbs::curve::NurbsCurve;
use brepkit_math::nurbs::knot_ops::curve_split;
use brepkit_math::predicates::point_in_polygon;
use brepkit_math::vec::{Point2, Point3, Vec3};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::extrude::extrude;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;
use brepkit_topology::builder::make_planar_face_from_wire;
use brepkit_topology::edge::{Edge, EdgeCurve};
use brepkit_topology::explorer::solid_faces;
use brepkit_topology::face::{FaceId, FaceSurface};
use brepkit_topology::solid::SolidId;
use brepkit_topology::vertex::Vertex;
use brepkit_topology::wire::{OrientedEdge, Wire};

/// The directions `classify_point` casts its rays in.
const RAYS: [Vec3; 3] = [
    Vec3::new(
        0.573_576_436_351_046,
        0.740_535_693_464_567_5,
        0.350_889_803_483_932_2,
    ),
    Vec3::new(
        -0.350_889_803_483_932_2,
        0.573_576_436_351_046,
        0.740_535_693_464_567_5,
    ),
    Vec3::new(
        0.740_535_693_464_567_5,
        -0.350_889_803_483_932_2,
        0.573_576_436_351_046,
    ),
];

fn outline() -> NurbsCurve {
    let points = [
        (20.0, 0.0),
        (20.0, 12.0),
        (0.0, 14.0),
        (-20.0, 12.0),
        (-20.0, -12.0),
        (0.0, -14.0),
        (20.0, -12.0),
        (20.0, 0.0),
    ]
    .map(|(x, y)| Point3::new(x, y, 0.0));
    let knots = vec![0.0, 0.0, 0.0, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0];
    NurbsCurve::new(3, knots, points.to_vec(), vec![1.0; 8]).unwrap()
}

/// `step` with each rim edge given an end vertex of its own, `gap` short of
/// the vertex the next edge starts on.
fn unshared(step: &str, gap: f64) -> String {
    let body = |id: &str| {
        let head = format!("#{id} =");
        let line = step
            .lines()
            .find(|l| l.trim_start().starts_with(&head))
            .unwrap();
        line.split_once('=').unwrap().1.trim().to_string()
    };
    let refs = |s: &str| -> Vec<String> {
        s.split('#')
            .skip(1)
            .map(|r| r.chars().take_while(char::is_ascii_digit).collect())
            .collect()
    };
    let at = |vertex: &str| -> [f64; 3] {
        let point = body(&refs(&body(vertex))[0]);
        let inner = point.split('(').nth(2).unwrap().split(')').next().unwrap();
        let v: Vec<f64> = inner
            .split(',')
            .map(|x| x.trim().parse().unwrap())
            .collect();
        [v[0], v[1], v[2]]
    };
    let (mut out, mut added, mut next) = (String::new(), String::new(), 900_000);
    for line in step.lines() {
        if line.contains("= EDGE_CURVE(") {
            let r = refs(line.split_once('=').unwrap().1);
            let (a, b) = (at(&r[0]), at(&r[1]));
            if (a[2] - b[2]).abs() < 1e-9 {
                let d = [a[0] - b[0], a[1] - b[1]];
                let k = gap / d[0].hypot(d[1]);
                writeln!(
                    added,
                    "#{next} = CARTESIAN_POINT('', ({:.15}, {:.15}, {:.15}));\n#{} = VERTEX_POINT('', #{next});",
                    b[0] + d[0] * k,
                    b[1] + d[1] * k,
                    b[2],
                    next + 1
                )
                .unwrap();
                let (from, to) = (format!("#{},", r[1]), format!("#{},", next + 1));
                let head = line.find("EDGE_CURVE(").unwrap();
                let second = line[head..].find(',').unwrap() + head + 1;
                let third = line[second..].find(',').unwrap() + second + 1;
                out += &line[..third];
                out += &line[third..].replacen(&from, &to, 1);
                out += "\n";
                next += 2;
                continue;
            }
        }
        out += line;
        out += "\n";
    }
    out.replacen("DATA;\n", &format!("DATA;\n{added}"), 1)
}

/// A prism of height 30 on `outline` cut into four edges, as a file.
fn prism_file() -> String {
    let mut topo = Topology::new();
    let mut rest = outline();
    let mut pieces = Vec::new();
    for cut in [0.3, 0.55, 0.8] {
        let (piece, after) = curve_split(&rest, cut).unwrap();
        pieces.push(piece);
        rest = after;
    }
    pieces.push(rest);
    let corners: Vec<_> = pieces
        .iter()
        .map(|c| topo.add_vertex(Vertex::new(c.evaluate(c.domain().0), 1e-7)))
        .collect();
    let edges = pieces
        .into_iter()
        .enumerate()
        .map(|(i, piece)| {
            let curve = EdgeCurve::NurbsCurve(piece);
            let edge = topo.add_edge(Edge::new(corners[i], corners[(i + 1) % 4], curve));
            OrientedEdge::new(edge, true)
        })
        .collect();
    let wire = topo.add_wire(Wire::new(edges, true).unwrap());
    let base = make_planar_face_from_wire(&mut topo, wire).unwrap();
    let prism = extrude(&mut topo, base, Vec3::new(0.0, 0.0, 1.0), 30.0).unwrap();
    write_step(&topo, &[prism]).unwrap()
}

/// The prism's face at height 30, its normal, and the middle of the gap at
/// each of its corners.
fn top_face(
    topo: &Topology,
    solid: SolidId,
    up: Vec3,
    foot: Point3,
) -> (FaceId, Vec3, Vec<Point3>) {
    let faces = solid_faces(topo, solid).unwrap();
    let found = faces.into_iter().find_map(|id| {
        let face = topo.face(id).unwrap();
        let FaceSurface::Plane { normal, .. } = face.surface() else {
            return None;
        };
        let edges = topo.wire(face.outer_wire()).unwrap().edges();
        let ends: Vec<(Point3, Point3)> = edges
            .iter()
            .map(|oe| {
                let edge = topo.edge(oe.edge()).unwrap();
                let at = |v| topo.vertex(v).unwrap().point();
                (at(oe.oriented_start(edge)), at(oe.oriented_end(edge)))
            })
            .collect();
        let corners: Vec<Point3> = (0..ends.len())
            .map(|i| {
                let (a, b) = (ends[i].1, ends[(i + 1) % ends.len()].0);
                a + (b - a) * 0.5
            })
            .collect();
        (up.dot(corners[0] - foot) > 15.0).then_some((id, *normal, corners))
    });
    found.unwrap()
}

/// Points of the top face, and of the space round the solid, whose rays pass
/// a corner where two rim edges end apart.
#[test]
fn a_file_with_two_vertices_at_a_corner_reads_as_it_does_with_one() {
    let step = prism_file();
    let polygon: Vec<Point2> = (0..4000)
        .map(|k| outline().evaluate(f64::from(k) / 4000.0))
        .map(|p| Point2::new(p.x(), p.y()))
        .collect();
    // Whether the prism's own point holds, where it lies clear of its wall.
    let truth = |p: Point3| {
        let q = Point2::new(p.x(), p.y());
        let near = polygon
            .iter()
            .map(|&a| (a - q).length())
            .fold(f64::INFINITY, f64::min);
        (near > 0.1).then(|| point_in_polygon(q, &polygon))
    };
    let turned = Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(0.4);
    let poses = [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", turned * Mat4::scale(-1.0, 1.0, 1.0)),
    ];
    let mut wrong = Vec::new();
    for gap in [0.0, 5e-7, 1e-5] {
        for (name, pose) in poses {
            let mut topo = Topology::new();
            let text = if gap > 0.0 {
                unshared(&step, gap)
            } else {
                step.clone()
            };
            let solid = read_step(&text, &mut topo).unwrap()[0];
            transform_solid(&mut topo, solid, &pose).unwrap();
            let back = pose.inverse().unwrap();
            let foot = pose.mul_point(Point3::new(0.0, 0.0, 0.0));
            let up = pose.mul_point(Point3::new(0.0, 0.0, 1.0)) - foot;
            let (top, normal, corners) = top_face(&topo, solid, up, foot);
            // The direction the face's region counts its crossings along.
            let frame = Frame3::from_normal(corners[0], normal).unwrap();
            let along = frame.x * 0.613_f64.cos() + frame.y * 0.613_f64.sin();
            let across = normal.cross(along);
            let (mut of, mut bad) = ([0; 2], [0; 2]);
            for &a in &corners {
                for k in 1..60 {
                    let hit = a - along * (0.5 * f64::from(k));
                    if let Some(inside) = truth(back.mul_point(hit)) {
                        of[0] += 1;
                        let read = face_contains_each(&topo, top, &[hit]).unwrap()[0];
                        bad[0] += usize::from(read != inside);
                    }
                    // The points that send one ray to `hit` and another to
                    // the line out through the gap at `b`.
                    for &b in &corners {
                        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                            let slope = normal.dot(RAYS[i]) / normal.dot(RAYS[j]);
                            let shift = RAYS[j] * slope - RAYS[i];
                            let p = hit - RAYS[i] * (across.dot(b - a) / across.dot(shift));
                            let local = back.mul_point(p);
                            if !(0.1..29.9).contains(&local.z()) {
                                continue;
                            }
                            if let Some(inside) = truth(local) {
                                of[1] += 1;
                                let found = classify_point(&topo, solid, p, 0.01, 1e-6).unwrap();
                                bad[1] +=
                                    usize::from((found == PointClassification::Inside) != inside);
                            }
                        }
                    }
                }
            }
            assert!(
                of[0] > 100 && of[1] > 300,
                "{name}, gap {gap}: {of:?} points"
            );
            if bad != [0, 0] {
                wrong.push(format!("{name}, gap {gap}: {bad:?} of {of:?}"));
            }
        }
    }
    assert!(wrong.is_empty(), "face and solid points wrong: {wrong:#?}");
}
