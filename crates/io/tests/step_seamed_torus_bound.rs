//! A rod with its top rim rounded, as some STEP writers write it: the round
//! is a torus face whose outline runs its seam both ways, and its bound is
//! flagged reversed although the loop already runs as the face needs. Read
//! with the flag, the torus used the cap's rim and the wall's rim the same
//! way as the cap and the wall do. Such a loop, at odds with every
//! neighbour, is read turned round, and the part is valid at its closed-form
//! volume. The same part with the bound unflagged and the loop written the
//! other way reads the same.
#![allow(clippy::unwrap_used, clippy::expect_used)]

#[path = "support/step_text.rs"]
mod step_text;

use std::f64::consts::PI;

use brepkit_io::step::reader::read_step;
use brepkit_math::mat::Mat4;
use brepkit_operations::boolean::{BooleanOp, boolean};
use brepkit_operations::measure::solid_volume;
use brepkit_operations::primitives::make_box;
use brepkit_operations::transform::transform_solid;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use brepkit_topology::solid::SolidId;
use step_text::StepText;

/// The rod's radius, the round's radius and the rod's height, along -y from
/// its top at y = 0.
const RADIUS: f64 = 8.0;
const ROUND: f64 = 2.5;
const HEIGHT: f64 = 13.0;
/// The radius that rounds a tube's ends over, half its wall.
const TUBE: f64 = 2.0;

/// The rod, its torus bound flagged reversed as such writers write it, or
/// (`plain`) the same loop unflagged, as it runs.
fn rounded_rod(plain: bool) -> String {
    let mut s = StepText::new();
    let (top, foot) = (-ROUND, -HEIGHT);
    let inner = RADIUS - ROUND;
    let cap_v = s.vertex([inner, 0.0, 0.0]);
    let wall_v = s.vertex([RADIUS, top, 0.0]);
    let foot_v = s.vertex([RADIUS, foot, 0.0]);

    // The cap's rim, the round's seam (a quarter of its tube circle), the
    // wall's top rim, the wall's seam and the foot's rim.
    let cap_c = s.circle([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], inner);
    let cap_rim = s.edge(cap_v, cap_v, cap_c);
    let seam_c = s.circle([inner, top, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0], ROUND);
    let round_seam = s.edge(cap_v, wall_v, seam_c);
    let top_c = s.circle([0.0, top, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], RADIUS);
    let top_rim = s.edge(wall_v, wall_v, top_c);
    let wall_l = s.line([RADIUS, top, 0.0], [0.0, -1.0, 0.0]);
    let wall_seam = s.edge(wall_v, foot_v, wall_l);
    let foot_c = s.circle([0.0, foot, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0], RADIUS);
    let foot_rim = s.edge(foot_v, foot_v, foot_c);

    let cap_plane = s.plane([0.0; 3], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]);
    let cap_loop = s.edge_loop(&[(cap_rim, true)]);
    let cap = s.face(&[cap_loop], cap_plane, true);

    let torus_at = s.placement([0.0, top, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
    let torus = s.add(format!(
        "TOROIDAL_SURFACE('',#{torus_at},{inner:?},{ROUND:?})"
    ));
    // The loop as such writers write it; only the flag differs.
    let uses = [
        (round_seam, false),
        (cap_rim, false),
        (round_seam, true),
        (top_rim, true),
    ];
    let flag = if plain { ".T." } else { ".F." };
    let round_loop = s.edge_loop(&uses);
    let bound = s.add(format!("FACE_BOUND('',#{round_loop},{flag})"));
    let round = s.add(format!("ADVANCED_FACE('',(#{bound}),#{torus},.T.)"));

    let wall_at = s.placement([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
    let wall_cyl = s.add(format!("CYLINDRICAL_SURFACE('',#{wall_at},{RADIUS:?})"));
    let wall_loop = s.edge_loop(&[
        (wall_seam, true),
        (foot_rim, false),
        (wall_seam, false),
        (top_rim, false),
    ]);
    let wall = s.face(&[wall_loop], wall_cyl, true);

    let foot_plane = s.plane([0.0, foot, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]);
    let foot_loop = s.edge_loop(&[(foot_rim, true)]);
    let bottom = s.face(&[foot_loop], foot_plane, true);

    let solid = s.solid(&[cap, round, wall, bottom]);
    let origin = s.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    s.representation("ADVANCED_BREP_SHAPE_REPRESENTATION", &[origin, solid]);
    s.finish()
}

/// The rod with both its rims rounded, each round's bound flagged reversed,
/// its faces listed in `order`: cap, round, wall, round, cap.
fn rod_rounded_at_both_ends(order: [usize; 5]) -> String {
    let mut s = StepText::new();
    let inner = RADIUS - ROUND;
    let mut faces = Vec::new();
    let mut rims = Vec::new();
    // Each end: the level of its cap, and the way out of the rod there. The
    // foot's is the top's turned half a turn about x.
    for (level, up) in [(0.0, 1.0), (-HEIGHT, -1.0)] {
        let low = level - up * ROUND;
        let cap_v = s.vertex([inner, level, 0.0]);
        let wall_v = s.vertex([RADIUS, low, 0.0]);
        let cap_c = s.circle([0.0, level, 0.0], [0.0, up, 0.0], [1.0, 0.0, 0.0], inner);
        let cap_rim = s.edge(cap_v, cap_v, cap_c);
        let seam_c = s.circle([inner, low, 0.0], [0.0, 0.0, -up], [1.0, 0.0, 0.0], ROUND);
        let seam = s.edge(cap_v, wall_v, seam_c);
        let wall_c = s.circle([0.0, low, 0.0], [0.0, up, 0.0], [1.0, 0.0, 0.0], RADIUS);
        let wall_rim = s.edge(wall_v, wall_v, wall_c);

        let cap_plane = s.plane([0.0, level, 0.0], [0.0, up, 0.0], [0.0, 0.0, -up]);
        let cap_loop = s.edge_loop(&[(cap_rim, true)]);
        faces.push(s.face(&[cap_loop], cap_plane, true));

        let torus_at = s.placement([0.0, low, 0.0], [0.0, -up, 0.0], [1.0, 0.0, 0.0]);
        let torus = s.add(format!(
            "TOROIDAL_SURFACE('',#{torus_at},{inner:?},{ROUND:?})"
        ));
        let round_loop = s.edge_loop(&[
            (seam, false),
            (cap_rim, false),
            (seam, true),
            (wall_rim, true),
        ]);
        let bound = s.add(format!("FACE_BOUND('',#{round_loop},.F.)"));
        faces.push(s.add(format!("ADVANCED_FACE('',(#{bound}),#{torus},.T.)")));
        rims.push((wall_v, wall_rim));
    }
    let [(top_v, top_rim), (foot_v, foot_rim)] = rims[..] else {
        unreachable!()
    };
    let wall_l = s.line([RADIUS, -ROUND, 0.0], [0.0, -1.0, 0.0]);
    let wall_seam = s.edge(top_v, foot_v, wall_l);
    let wall_at = s.placement([0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
    let wall_cyl = s.add(format!("CYLINDRICAL_SURFACE('',#{wall_at},{RADIUS:?})"));
    let wall_loop = s.edge_loop(&[
        (wall_seam, true),
        (foot_rim, false),
        (wall_seam, false),
        (top_rim, false),
    ]);
    faces.insert(2, s.face(&[wall_loop], wall_cyl, true));

    let solid = s.solid(&order.map(|k| faces[k]));
    let origin = s.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    s.representation("ADVANCED_BREP_SHAPE_REPRESENTATION", &[origin, solid]);
    s.finish()
}

/// A tube 4 thick, both its ends rounded over whole, so that it has no plane
/// face: two walls and two half torus faces, listed in `order` (outer wall,
/// inner wall, round, round). `flagged` rounds have their bound reversed. The
/// walls run a seam, or (`rims_alone`) are bounded by their two rims.
fn tube_rounded_over(order: [usize; 4], flagged: [bool; 2], rims_alone: bool) -> String {
    const THICK: f64 = 2.0 * TUBE;
    let mut s = StepText::new();
    let mut rounds = Vec::new();
    let mut rims = Vec::new();
    for ((level, up), flagged) in [(0.0, 1.0), (-HEIGHT, -1.0)].into_iter().zip(flagged) {
        let low = level - up * TUBE;
        let [inner, outer] = [RADIUS - THICK, RADIUS].map(|r| {
            let v = s.vertex([r, low, 0.0]);
            let c = s.circle([0.0, low, 0.0], [0.0, up, 0.0], [1.0, 0.0, 0.0], r);
            (v, s.edge(v, v, c))
        });
        let middle = RADIUS - TUBE;
        let seam_c = s.circle([middle, low, 0.0], [0.0, 0.0, -up], [1.0, 0.0, 0.0], TUBE);
        let seam = s.edge(inner.0, outer.0, seam_c);
        let torus_at = s.placement([0.0, low, 0.0], [0.0, -up, 0.0], [1.0, 0.0, 0.0]);
        let torus = s.add(format!(
            "TOROIDAL_SURFACE('',#{torus_at},{middle:?},{TUBE:?})"
        ));
        let uses = [
            (seam, false),
            (inner.1, false),
            (seam, true),
            (outer.1, true),
        ];
        let round_loop = s.edge_loop(&uses);
        let flag = if flagged { ".F." } else { ".T." };
        let bound = s.add(format!("FACE_BOUND('',#{round_loop},{flag})"));
        rounds.push(s.add(format!("ADVANCED_FACE('',(#{bound}),#{torus},.T.)")));
        rims.push([outer, inner]);
    }
    let mut faces = Vec::new();
    for (k, radius) in [RADIUS, RADIUS - THICK].into_iter().enumerate() {
        let ((top_v, top_rim), (foot_v, foot_rim)) = (rims[0][k], rims[1][k]);
        let inside = k == 1;
        let at = s.placement([0.0; 3], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]);
        let wall = s.add(format!("CYLINDRICAL_SURFACE('',#{at},{radius:?})"));
        let loops = if rims_alone {
            [top_rim, foot_rim]
                .map(|rim| s.edge_loop(&[(rim, inside)]))
                .to_vec()
        } else {
            let line = s.line([radius, -TUBE, 0.0], [0.0, -1.0, 0.0]);
            let seam = s.edge(top_v, foot_v, line);
            vec![s.edge_loop(&[
                (seam, true),
                (foot_rim, inside),
                (seam, false),
                (top_rim, inside),
            ])]
        };
        faces.push(s.face(&loops, wall, !inside));
    }
    faces.extend(rounds);
    let solid = s.solid(&order.map(|k| faces[k]));
    let origin = s.placement([0.0; 3], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]);
    s.representation("ADVANCED_BREP_SHAPE_REPRESENTATION", &[origin, solid]);
    s.finish()
}

/// The rod less the ring each of its `rounds` takes off: the square of side
/// `ROUND` at the rim less a quarter disc, swept about the axis at the
/// distance of its centroid.
fn closed_form(rounds: f64) -> f64 {
    let ring = (1.0 - PI / 4.0) * ROUND * ROUND;
    let from_corner = ROUND * (10.0 - 3.0 * PI) / (12.0 - 3.0 * PI);
    PI * RADIUS * RADIUS * HEIGHT - rounds * 2.0 * PI * (RADIUS - from_corner) * ring
}

fn assert_reads_valid(step: &str, truth: f64, what: &str) -> (Topology, SolidId) {
    let mut topo = Topology::new();
    let solids = read_step(step, &mut topo).unwrap();
    assert_eq!(solids.len(), 1, "{what}");
    let report = validate_solid(&topo, solids[0]).unwrap();
    assert!(
        report.is_valid(),
        "{what}: {:?}",
        report
            .issues
            .iter()
            .map(|i| &i.description)
            .collect::<Vec<_>>()
    );
    let volume = solid_volume(&topo, solids[0], 0.01).unwrap();
    assert!(
        (volume - truth).abs() < 1e-3 * truth,
        "{what}: volume {volume} for {truth}"
    );
    (topo, solids[0])
}

#[test]
fn a_torus_bound_flagged_reversed_reads_with_its_neighbours() {
    assert_reads_valid(&rounded_rod(false), closed_form(1.0), "the flagged bound");
}

#[test]
fn a_torus_bound_written_plainly_reads_the_same() {
    assert_reads_valid(&rounded_rod(true), closed_form(1.0), "the plain bound");
}

#[test]
fn a_rod_rounded_at_both_ends_reads_the_same_whatever_face_comes_first() {
    for order in [
        [0, 1, 2, 3, 4],
        [2, 0, 1, 3, 4],
        [1, 3, 2, 0, 4],
        [2, 1, 3, 4, 0],
    ] {
        let step = rod_rounded_at_both_ends(order);
        assert_reads_valid(
            &step,
            closed_form(2.0),
            &format!("faces in the order {order:?}"),
        );
    }
}

/// With no plane face, a wall bounded by its rims alone tells the way round,
/// and where both walls run seams one face is read from its own surface. A
/// shell with every loop the wrong way round is valid too, so a box is cut
/// from each part: that cut is valid only where the loops run the right way.
#[test]
fn a_tube_rounded_over_at_both_ends_reads_valid() {
    let middle = RADIUS - TUBE;
    let section = 2.0 * TUBE * (HEIGHT - 2.0 * TUBE) + PI * TUBE * TUBE;
    let truth = 2.0 * PI * middle * section;
    for order in [[0, 1, 2, 3], [2, 3, 0, 1], [2, 0, 3, 1]] {
        for flagged in [[false; 2], [true, false], [false, true], [true; 2]] {
            for rims_alone in [true, false] {
                let step = tube_rounded_over(order, flagged, rims_alone);
                let what = format!("faces {order:?}, flagged {flagged:?}, rims {rims_alone}");
                let (mut topo, tube) = assert_reads_valid(&step, truth, &what);
                let tool = make_box(&mut topo, 5.0, 5.0, 30.0).unwrap();
                let at = Mat4::translation(4.0, -9.0, -15.0);
                transform_solid(&mut topo, tool, &at).unwrap();
                let cut = boolean(&mut topo, BooleanOp::Cut, tube, tool).unwrap();
                let report = validate_solid(&topo, cut).unwrap();
                assert!(report.is_valid(), "{what}, cut: {:?}", report.issues);
            }
        }
    }
}
