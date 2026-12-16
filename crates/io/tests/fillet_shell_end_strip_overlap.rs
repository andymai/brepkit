//! Both long edges of a shell's end face rounded, the rounds overlapping.
//!
//! The part is a curved shell 2 thick between coaxial cylinders, its end a
//! plane strip 2.02 wide. Both of the strip's long edges are rounded at
//! r = 1.5: together the rounds are wider than the strip, and the walking
//! engine refuses them as crossing. Each edge is straight between a plane
//! and a cylinder along it, so its round is a cylinder and the material it
//! takes off is a prism; the prisms are cut in pick order, a later round
//! passing through the earlier one's contact where the strip left to it is
//! too narrow. The strip goes, and the rounds meet along the outer round's
//! contact, as a reference kernel builds it.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use brepkit_io::step::reader::read_step;
use brepkit_math::vec::Point3;
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::solid_edges;
use brepkit_topology::solid::SolidId;

const SHELL: &str = include_str!("data/shell_end_strip.step");

/// A point on the outer edge, then on the inner one: the pick order.
const PICKS: [(f64, f64, f64); 2] = [(0.0, 14.4495, 32.9304), (0.0, 13.399, 31.1989)];

/// The edge of `solid` passing nearest `p`, read at sampled points.
fn edge_near(topo: &Topology, solid: SolidId, p: Point3) -> EdgeId {
    solid_edges(topo, solid)
        .unwrap()
        .into_iter()
        .map(|edge_id| {
            let edge = topo.edge(edge_id).unwrap();
            let (a, b) = (
                topo.vertex(edge.start()).unwrap().point(),
                topo.vertex(edge.end()).unwrap().point(),
            );
            let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
            let near = (0..=200)
                .map(|k| {
                    let t = t0 + (t1 - t0) * f64::from(k) / 200.0;
                    (edge.curve().evaluate_with_endpoints(t, a, b) - p).length()
                })
                .fold(f64::INFINITY, f64::min);
            (edge_id, near)
        })
        .min_by(|x, y| x.1.total_cmp(&y.1))
        .unwrap()
        .0
}

#[test]
fn overlapping_rounds_on_a_shell_end_meet_along_the_first_one() {
    let mut topo = Topology::new();
    let shell = read_step(SHELL, &mut topo).unwrap()[0];
    let edges: Vec<EdgeId> = PICKS
        .iter()
        .map(|&(x, y, z)| edge_near(&topo, shell, Point3::new(x, y, z)))
        .collect();
    let result = fillet_v2(&mut topo, shell, &edges, 1.5).expect("the fillet builds");
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    // A reference kernel's volume of the same rounds.
    let volume = solid_volume(&topo, result.solid, 0.01).unwrap();
    assert!(
        (volume - 30_185.256).abs() < 2e-4 * 30_185.256,
        "volume {volume}, a reference kernel's 30185.256"
    );
}
