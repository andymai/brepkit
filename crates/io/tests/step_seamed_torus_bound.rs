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
use brepkit_operations::measure::solid_volume;
use brepkit_operations::validate::validate_solid;
use brepkit_topology::Topology;
use step_text::StepText;

/// The rod's radius, the round's radius and the rod's height, along -y from
/// its top at y = 0.
const RADIUS: f64 = 8.0;
const ROUND: f64 = 2.5;
const HEIGHT: f64 = 13.0;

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

/// The rod less the ring its rounded rim takes off: the square of side
/// `ROUND` at the rim less a quarter disc, swept about the axis at the
/// distance of its centroid.
fn closed_form() -> f64 {
    let ring = (1.0 - PI / 4.0) * ROUND * ROUND;
    let from_corner = ROUND * (10.0 - 3.0 * PI) / (12.0 - 3.0 * PI);
    PI * RADIUS * RADIUS * HEIGHT - 2.0 * PI * (RADIUS - from_corner) * ring
}

fn assert_reads_valid(step: &str, what: &str) {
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
    let truth = closed_form();
    assert!(
        (volume - truth).abs() < 1e-3 * truth,
        "{what}: volume {volume} for {truth}"
    );
}

#[test]
fn a_torus_bound_flagged_reversed_reads_with_its_neighbours() {
    assert_reads_valid(&rounded_rod(false), "the flagged bound");
}

#[test]
fn a_torus_bound_written_plainly_reads_the_same() {
    assert_reads_valid(&rounded_rod(true), "the plain bound");
}
