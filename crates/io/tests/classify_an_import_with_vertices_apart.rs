//! A file can give each edge vertices of its own, at the places of those of
//! the edges beside it. The points of such a solid read as those of the solid
//! with shared vertices.
#![allow(clippy::unwrap_used, clippy::panic)]

use std::f64::consts::FRAC_PI_2;
use std::fmt::Write;

use brepkit_io::step::{read_step, write_step};
use brepkit_math::mat::Mat4;
use brepkit_math::vec::Point3;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::classify::{PointClassification, classify_point};
use brepkit_operations::primitives::make_cylinder;
use brepkit_operations::transform::transform_solid;
use brepkit_topology::Topology;

const RADIUS: f64 = 6.0;
const HEIGHT: f64 = 6.0;

/// `step` with a vertex of its own at each end of each edge.
fn unshared(step: &str) -> String {
    let id = |line: &str| -> Option<u64> {
        let head = line.trim_start().strip_prefix('#')?.split('=').next()?;
        head.trim().parse().ok()
    };
    let mut next = step.lines().filter_map(id).max().unwrap() + 1;
    let point_of = |vertex: &str| {
        let own = vertex.strip_prefix('#').unwrap().parse().ok();
        let line = step.lines().find(|line| id(line) == own).unwrap();
        let point = line.rsplit('#').next().unwrap();
        point
            .chars()
            .take_while(char::is_ascii_digit)
            .collect::<String>()
    };
    let mut out = String::new();
    for line in step.lines() {
        if let Some((head, tail)) = line.split_once("EDGE_CURVE(") {
            let parts: Vec<&str> = tail.splitn(4, ',').map(str::trim).collect();
            let [name, start, end, rest] = parts[..] else {
                panic!("an edge without its two vertices: {line}")
            };
            let mut own = |vertex: &str| {
                writeln!(out, "#{next} = VERTEX_POINT('', #{});", point_of(vertex)).unwrap();
                next += 1;
                next - 1
            };
            let first = own(start);
            let last = if start == end { first } else { own(end) };
            writeln!(out, "{head}EDGE_CURVE({name}, #{first}, #{last}, {rest}").unwrap();
        } else {
            out += line;
            out += "\n";
        }
    }
    out
}

/// A cylinder with a round channel of radius `r` across its top, the
/// channel's axis at the height `axis`. The points keep 0.01 clear of every
/// face.
fn check(r: f64, axis: f64) {
    let turned = Mat4::translation(0.4, -0.3, 0.2) * Mat4::rotation_y(0.7) * Mat4::rotation_x(0.4);
    for (name, pose) in [
        ("upright", Mat4::identity()),
        ("turned", turned),
        ("mirrored", Mat4::scale(-1.0, 1.0, 1.0)),
    ] {
        let mut topo = Topology::new();
        let post = make_cylinder(&mut topo, RADIUS, HEIGHT).unwrap();
        let tool = make_cylinder(&mut topo, r, 30.0).unwrap();
        let across = Mat4::translation(-15.0, 0.0, axis) * Mat4::rotation_y(FRAC_PI_2);
        transform_solid(&mut topo, tool, &across).unwrap();
        let part = boolean(&mut topo, BooleanOp::Cut, post, tool).unwrap();
        transform_solid(&mut topo, part, &pose).unwrap();
        let file = unshared(&write_step(&topo, &[part]).unwrap());
        let mut read = Topology::new();
        let part = read_step(&file, &mut read).unwrap()[0];
        let mut wrong = Vec::new();
        for (i, j, k) in
            (-10..=10).flat_map(|i| (-10..=10).flat_map(move |j| (-1..=8).map(move |k| (i, j, k))))
        {
            let (x, y) = (
                f64::from(i).mul_add(0.7, 0.037),
                f64::from(j).mul_add(0.7, 0.041),
            );
            let z = f64::from(k).mul_add(0.9, 0.019);
            let off = [RADIUS - x.hypot(y), z, HEIGHT - z, y.hypot(z - axis) - r];
            if off.iter().any(|d| d.abs() < 0.01) {
                continue;
            }
            let expected = if off.iter().all(|&d| d > 0.0) {
                PointClassification::Inside
            } else {
                PointClassification::Outside
            };
            let p = pose.mul_point(Point3::new(x, y, z));
            if classify_point(&read, part, p, 1e-3, 1e-7).unwrap() != expected {
                wrong.push((x, y, z));
            }
        }
        assert!(
            wrong.is_empty(),
            "{name}, channel {r} at {axis}: {} points wrong, first {:?}",
            wrong.len(),
            wrong[0]
        );
    }
}

#[test]
fn a_channel_as_deep_as_its_radius_reads_right() {
    check(2.0, HEIGHT);
    check(3.0, HEIGHT);
}

#[test]
fn a_channel_with_its_axis_over_the_top_reads_right() {
    check(4.0, 6.5);
}
