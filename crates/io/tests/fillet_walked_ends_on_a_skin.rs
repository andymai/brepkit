//! A wing's thin rib whose two top edges, B-splines between its sides and
//! its top strip, are rounded at r = 0.15; each round ends on the rib's
//! tilted end faces.
//!
//! The walked rounds run past their end faces and are cut back where their
//! contacts cross them, on each end face's edges with the sides. Those
//! edges stand off the sides by up to 2e-4 (a file's B-spline skin), and
//! the contacts, which lie on the sides, missed them by up to 5e-5: past
//! the walk's own tolerance, so the ends were left to runout patches, and
//! the top strip's outline ran out along a contact past its end edge and
//! back, a loop crossing itself. A contact now ends on its corner edge
//! within as far as the edge stands off its face.
//!
//! And a wing's top rounded along its rim at r = 7.5, the top narrowing to
//! a tip at the round's end, whose skin there leans back from the corner:
//! the round is cut back to the tip's skin, its contact on the wing's side
//! ending on the leaning edge the two skins meet in. That edge stands off
//! both skins by 1e-3, and the contact, cut on the tip's skin, missed it by
//! more than its stand-off from the side alone, so the end was left to a
//! runout patch whose line on the top crossed the top's outline. A contact
//! now ends on its corner edge within the edge's stand-off from its face
//! and the cap together. The part is rounded as read, turned, and mirrored.
//!
//! Read from STEP, as a file gives the part.
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use brepkit_check::validate::{CheckId, ValidateOptions, validate_solid as check_solid};
use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_math::vec::{Point3, Vec3};
use brepkit_operations::blend_ops::fillet_v2;
use brepkit_operations::measure::solid_volume;
use brepkit_operations::mirror::mirror;
use brepkit_operations::tessellate::{is_watertight, tessellate_solid};
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::edge::EdgeId;
use brepkit_topology::explorer::{solid_edges, solid_faces};
use brepkit_topology::face::FaceSurface;
use brepkit_topology::solid::SolidId;

fn load(topo: &mut Topology, name: &str) -> SolidId {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data")
        .join(name);
    read_step(&std::fs::read_to_string(path).unwrap(), topo).unwrap()[0]
}

/// The edge of `solid` passing nearest `p`.
fn edge_through(topo: &Topology, solid: SolidId, p: Point3) -> EdgeId {
    let off = |e: EdgeId| {
        let edge = topo.edge(e).unwrap();
        let (a, b) = (
            topo.vertex(edge.start()).unwrap().point(),
            topo.vertex(edge.end()).unwrap().point(),
        );
        let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
        (0..=20_000)
            .map(|k| {
                let t = (t1 - t0).mul_add(f64::from(k) / 20_000.0, t0);
                (edge.curve().evaluate_with_endpoints(t, a, b) - p).length()
            })
            .fold(f64::MAX, f64::min)
    };
    let edges = solid_edges(topo, solid).unwrap();
    let best = edges
        .iter()
        .copied()
        .min_by(|&a, &b| off(a).total_cmp(&off(b)))
        .unwrap();
    assert!(off(best) < 0.005, "no edge through {p:?}: {}", off(best));
    best
}

/// How many times the plane faces' wires cross themselves, each edge
/// sampled in the plane.
fn self_crossings(topo: &Topology, solid: SolidId) -> usize {
    let mut hits = 0;
    for face_id in solid_faces(topo, solid).unwrap() {
        let face = topo.face(face_id).unwrap();
        let FaceSurface::Plane { normal, .. } = face.surface() else {
            continue;
        };
        let across = if normal.x().abs() < 0.9 {
            Vec3::new(1.0, 0.0, 0.0)
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let u = normal.cross(across).normalize().unwrap();
        let v = normal.cross(u);
        for wire in std::iter::once(face.outer_wire()).chain(face.inner_wires().iter().copied()) {
            let mut poly: Vec<(f64, f64)> = Vec::new();
            for oe in topo.wire(wire).unwrap().edges() {
                let edge = topo.edge(oe.edge()).unwrap();
                let a = topo.vertex(edge.start()).unwrap().point();
                let b = topo.vertex(edge.end()).unwrap().point();
                let (t0, t1) = edge.curve().domain_with_endpoints(a, b);
                for k in 0..32 {
                    let f = f64::from(k) / 32.0;
                    let f = if oe.is_forward() { f } else { 1.0 - f };
                    let p = edge
                        .curve()
                        .evaluate_with_endpoints((t1 - t0).mul_add(f, t0), a, b);
                    let p = Vec3::new(p.x(), p.y(), p.z());
                    poly.push((p.dot(u), p.dot(v)));
                }
            }
            let n = poly.len();
            let side = |a: (f64, f64), b: (f64, f64), c: (f64, f64)| {
                (b.0 - a.0).mul_add(c.1 - a.1, -((b.1 - a.1) * (c.0 - a.0)))
            };
            for i in 0..n {
                for j in i + 2..n {
                    if i == 0 && j == n - 1 {
                        continue;
                    }
                    let (a, b, c, d) = (poly[i], poly[(i + 1) % n], poly[j], poly[(j + 1) % n]);
                    // Strictly on either side: samples of one straight
                    // edge lie on a line, within rounding.
                    let ab = (b.0 - a.0).hypot(b.1 - a.1);
                    let cd = (d.0 - c.0).hypot(d.1 - c.1);
                    let eps = 1e-9 * ab.max(cd).powi(2).max(1e-300);
                    let apart = |x: f64, y: f64| (x > eps && y < -eps) || (x < -eps && y > eps);
                    if apart(side(a, b, c), side(a, b, d)) && apart(side(c, d, a), side(c, d, b)) {
                        hits += 1;
                    }
                }
            }
        }
    }
    hits
}

#[test]
fn walked_rounds_end_on_a_skin_s_corner_edges() {
    let mut topo = Topology::new();
    let rib = load(&mut topo, "wing_rib_ends.step");
    let picks = [
        Point3::new(
            -7.747_083_556_110_797,
            0.975_900_261_934_440_2,
            -6.363_172_033_051_238,
        ),
        Point3::new(
            -5.776_142_361_535_313,
            0.696_770_838_483_505_1,
            -6.860_575_198_545_542,
        ),
    ]
    .map(|p| edge_through(&topo, rib, p));
    let result = fillet_v2(&mut topo, rib, &picks, 0.15).unwrap();
    assert!(result.failed.is_empty(), "{:?}", result.failed);
    let report = validate_solid(&topo, result.solid).unwrap();
    assert!(report.is_valid(), "{:?}", report.issues);
    assert_eq!(
        self_crossings(&topo, result.solid),
        0,
        "a loop crosses itself"
    );
    // The part's twenty faces and the two bands, no runout patches.
    assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 22);
    let mesh = tessellate_solid(&topo, result.solid, 0.01).unwrap();
    assert!(is_watertight(&mesh), "mesh not watertight");
    // Another kernel's measure of its result of the same fillet.
    let volume = solid_volume(&topo, result.solid, 0.001).unwrap();
    let expected = 2.059_604;
    assert!(
        (volume - expected).abs() < 1e-3 * expected,
        "volume {volume}, expected {expected}"
    );
}

/// The part as read, turned, or mirrored through a slanted plane, with the
/// pick point taken along.
fn posed(topo: &mut Topology, solid: SolidId, p: Point3, pose: usize) -> (SolidId, Point3) {
    match pose {
        0 => (solid, p),
        1 => {
            let turn =
                Mat4::translation(3.0, -7.0, 2.0) * Mat4::rotation_z(0.7) * Mat4::rotation_x(-1.1);
            transform_solid(topo, solid, &turn).unwrap();
            (solid, turn.mul_point(p))
        }
        _ => {
            let (at, n) = (
                Point3::new(0.3, -0.2, 0.1),
                Vec3::new(1.0, 0.4, -0.3).normalize().unwrap(),
            );
            let image = mirror(topo, solid, at, n).unwrap();
            (image, p - n * (2.0 * (p - at).dot(n)))
        }
    }
}

#[test]
fn a_rim_round_run_off_a_tip_ends_on_the_tip_s_leaning_skin() {
    for pose in 0..3 {
        let mut topo = Topology::new();
        let wing = load(&mut topo, "wing_tip_rim_round.step");
        let (wing, at) = posed(
            &mut topo,
            wing,
            Point3::new(
                -87.632_942_610_794_05,
                5.038_403_081_347_64,
                -53.895_161_789_232_574,
            ),
            pose,
        );
        let pick = edge_through(&topo, wing, at);
        let result = fillet_v2(&mut topo, wing, &[pick], 7.5).unwrap();
        assert!(result.failed.is_empty(), "pose {pose}: {:?}", result.failed);
        let report = validate_solid(&topo, result.solid).unwrap();
        assert!(report.is_valid(), "pose {pose}: {:?}", report.issues);
        // No face's wire runs against its surface's normal.
        let checked = check_solid(&topo, result.solid, &ValidateOptions::default()).unwrap();
        let wound_back: Vec<_> = checked
            .issues
            .iter()
            .filter(|issue| issue.check == CheckId::FaceOrientationConsistency)
            .collect();
        assert!(wound_back.is_empty(), "pose {pose}: {wound_back:?}");
        assert_eq!(
            self_crossings(&topo, result.solid),
            0,
            "pose {pose}: a loop crosses itself"
        );
        // The part's sixty faces and the band, no runout patch.
        assert_eq!(solid_faces(&topo, result.solid).unwrap().len(), 61);
        let mesh = tessellate_solid(&topo, result.solid, 0.5).unwrap();
        assert!(is_watertight(&mesh), "pose {pose}: mesh not watertight");
        // Another kernel's measure of its result of the same fillet.
        let volume = solid_volume(&topo, result.solid, 0.1).unwrap();
        let expected = 1_968_939.47;
        assert!(
            (volume - expected).abs() < 1e-4 * expected,
            "pose {pose}: volume {volume}, expected {expected}"
        );
    }
}
